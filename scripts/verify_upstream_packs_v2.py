#!/usr/bin/env python3
"""Read-only validator for v2 upstream-prs packs (stdlib only).

Checks the frozen v2 contract:
  1. all 5 manifests exist and match the manifest schema
  2. no Co-authored-by: trailer in any markdown or patch under upstream-prs-v2/
  3. no private local paths or user emails in upstream-prs-v2/ or docs/upstream-v2/
  4. PR_DIRECT items have patch + draft; every patch passes git apply --check
     against the right mirror (parent repo or submodule)
  5. every draft exists, is non-empty, has no placeholder markers, and includes
     a verification/validation note
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

PACK_DIRS = {
    "extensa": "dialectmaterial/extensa",
    "dunno-engine": "lotar/dunno-engine",
    "sd-cpp": "leejet/stable-diffusion.cpp",
    "parakeet": "mudler/parakeet.cpp",
    "audio-cpp": "0xShug0/audio.cpp",
}
MIRROR_DIRS = {
    "extensa": "extensa",
    "dunno-engine": "dunno-engine",
    "sd-cpp": "stable-diffusion.cpp",
    "parakeet": "parakeet.cpp",
    "audio-cpp": "audio.cpp",
}
TARGET_DIRS = {
    ("sd-cpp", "root"): ".upstream-cache/stable-diffusion.cpp",
    ("sd-cpp", "ggml"): ".upstream-cache/stable-diffusion.cpp/ggml",
    ("parakeet", "root"): ".upstream-cache/parakeet.cpp",
    ("parakeet", "third_party/ggml"): ".upstream-cache/parakeet.cpp/third_party/ggml",
    ("extensa", "root"): ".upstream-cache/extensa",
    ("dunno-engine", "root"): ".upstream-cache/dunno-engine",
    ("audio-cpp", "root"): ".upstream-cache/audio.cpp",
}
DISPOSITIONS = {
    "PR_DIRECT",
    "ISSUE_FIRST",
    "NEEDS_REBENCH",
    "ALREADY_UPSTREAM",
    "KEEP_LOCAL",
}
PATCH_TARGETS = {"root", "ggml", "third_party/ggml"}
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
PRIVATE_RE = re.compile(r"/home/[^/\s]+|/mnt/ssd|[A-Za-z0-9._%+-]+@")
PLACEHOLDER_RE = re.compile(r"\b(TODO|TBD|FIXME|PLACEHOLDER)\b|<fill", re.IGNORECASE)
VERIFY_RE = re.compile(r"(verif|validat|not run|unverified|check)", re.IGNORECASE)


class Validator:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.errors: list[str] = []
        self.peer_cache: dict[Path, str] = {}

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def rel(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.root))
        except ValueError:
            return str(path)

    def text(self, path: Path) -> str:
        if path not in self.peer_cache:
            self.peer_cache[path] = path.read_text(encoding="utf-8", errors="replace")
        return self.peer_cache[path]

    def inventory_ids(self) -> set[str]:
        path = self.root / "docs" / "upstream" / "LOCAL_INVENTORY.json"
        if not path.is_file():
            self.err(f"missing v1 inventory: {self.rel(path)}")
            return set()
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data.get("items")
        if isinstance(items, dict):
            return set(items)
        if isinstance(items, list):
            ids: set[str] = set()
            for item in items:
                if isinstance(item, dict):
                    for key in ("id", "inventory_id"):
                        if isinstance(item.get(key), str):
                            ids.add(item[key])
            return ids
        self.err("LOCAL_INVENTORY.json items has unexpected shape")
        return set()

    def check_no_coauthored(self) -> None:
        base = self.root / "upstream-prs-v2"
        if not base.is_dir():
            self.err("upstream-prs-v2/ directory missing")
            return
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in {".md", ".patch"}:
                continue
            if "co-authored-by:" in self.text(path).lower():
                self.err(f"{self.rel(path)}: contains forbidden Co-authored-by: trailer")

    def check_privacy(self) -> None:
        for dirname in ("upstream-prs-v2", "docs/upstream-v2"):
            base = self.root / dirname
            if not base.is_dir():
                self.err(f"{dirname}/ directory missing")
                continue
            for path in sorted(base.rglob("*")):
                if not path.is_file():
                    continue
                match = PRIVATE_RE.search(self.text(path))
                if match:
                    self.err(f"{self.rel(path)}: private local path leak {match.group(0)!r}")

    def check_manifest(self, dirname: str, inventory_ids: set[str]) -> None:
        manifest_path = self.root / "upstream-prs-v2" / dirname / "manifest.json"
        if not manifest_path.is_file():
            self.err(f"missing manifest: {self.rel(manifest_path)}")
            return
        try:
            data = json.loads(self.text(manifest_path))
        except Exception as exc:  # noqa: BLE001 - report exact parse failure
            self.err(f"{self.rel(manifest_path)}: invalid JSON: {exc}")
            return
        if not isinstance(data, dict):
            self.err(f"{self.rel(manifest_path)}: top level must be an object")
            return
        expected_repo = PACK_DIRS[dirname]
        if data.get("upstream_repo") != expected_repo:
            self.err(
                f"{self.rel(manifest_path)}: upstream_repo must be {expected_repo!r}, "
                f"got {data.get('upstream_repo')!r}"
            )
        sha = data.get("upstream_base_sha")
        if not isinstance(sha, str) or not SHA_RE.match(sha):
            self.err(f"{self.rel(manifest_path)}: upstream_base_sha must be 40 hex, got {sha!r}")
        sub_target = data.get("submodule_target")
        if not isinstance(sub_target, str) or sub_target not in {"none", "ggml", "third_party/ggml"}:
            self.err(
                f"{self.rel(manifest_path)}: submodule_target must be none|ggml|third_party/ggml, "
                f"got {sub_target!r}"
            )
        if sub_target == "none":
            if data.get("submodule_base_sha") is not None:
                self.err(f"{self.rel(manifest_path)}: submodule_base_sha must be null when submodule_target is none")
        else:
            sub_sha = data.get("submodule_base_sha")
            if not isinstance(sub_sha, str) or not SHA_RE.match(sub_sha):
                self.err(f"{self.rel(manifest_path)}: submodule_base_sha must be 40 hex, got {sub_sha!r}")
        items = data.get("items")
        if not isinstance(items, list) or not items:
            self.err(f"{self.rel(manifest_path)}: items must be a non-empty list")
            return
        seen_pack_ids: set[str] = set()
        for idx, item in enumerate(items):
            where = f"{self.rel(manifest_path)} items[{idx}]"
            if not isinstance(item, dict):
                self.err(f"{where}: item must be an object")
                continue
            pack_id = item.get("pack_id")
            if not isinstance(pack_id, str) or not pack_id.strip():
                self.err(f"{where}: missing pack_id")
            elif pack_id in seen_pack_ids:
                self.err(f"{where}: duplicate pack_id {pack_id!r}")
            else:
                seen_pack_ids.add(pack_id)
            src_ids = item.get("source_inventory_ids")
            if not isinstance(src_ids, list) or not src_ids:
                self.err(f"{where}: source_inventory_ids must be a non-empty list")
            else:
                for sid in src_ids:
                    if not isinstance(sid, str) or sid not in inventory_ids:
                        self.err(f"{where}: source_inventory_ids references unknown {sid!r}")
            disp = item.get("disposition")
            if disp not in DISPOSITIONS:
                self.err(f"{where}: invalid disposition {disp!r}")
            title = item.get("title")
            if not isinstance(title, str) or not title.strip():
                self.err(f"{where}: missing title")
            related = item.get("related_upstream_issues")
            if not isinstance(related, list) or any(not isinstance(x, str) for x in related):
                self.err(f"{where}: related_upstream_issues must be a list of strings")
            if not isinstance(item.get("changes_defaults"), bool):
                self.err(f"{where}: changes_defaults must be bool")
            opt = item.get("opt_in_flag")
            if opt is not None and not isinstance(opt, str):
                self.err(f"{where}: opt_in_flag must be string or null")
            if item.get("requires_human_confirmation") is not True:
                self.err(f"{where}: requires_human_confirmation must be true")
            footer_rule = item.get("commit_footer_rule")
            if not isinstance(footer_rule, str) or not footer_rule.strip():
                self.err(f"{where}: missing commit_footer_rule")
            patch_target = item.get("patch_target")
            if patch_target not in PATCH_TARGETS:
                self.err(f"{where}: invalid patch_target {patch_target!r}")
            elif (dirname, patch_target) not in TARGET_DIRS:
                self.err(f"{where}: patch_target {patch_target!r} not valid for {dirname}")
            patch_file = item.get("patch_file")
            draft_file = item.get("draft_file")
            if patch_file is not None and (not isinstance(patch_file, str) or not patch_file.strip()):
                self.err(f"{where}: patch_file must be a non-empty string or null")
                patch_file = None
            if draft_file is not None and (not isinstance(draft_file, str) or not draft_file.strip()):
                self.err(f"{where}: draft_file must be a non-empty string or null")
                draft_file = None
            if disp == "PR_DIRECT":
                if not patch_file:
                    self.err(f"{where}: PR_DIRECT requires a patch_file")
                if not draft_file:
                    self.err(f"{where}: PR_DIRECT requires a draft_file")
            if patch_file:
                self.check_patch(dirname, patch_target, manifest_path.parent, patch_file, where)
            if draft_file:
                self.check_draft(manifest_path.parent, draft_file, where)

    def check_patch(
        self,
        dirname: str,
        patch_target: str,
        pack_dir: Path,
        patch_file: str,
        where: str,
    ) -> None:
        path = pack_dir / patch_file
        if not path.is_file():
            self.err(f"{where}: patch_file does not exist: {self.rel(path)}")
            return
        if path.stat().st_size == 0:
            self.err(f"{where}: patch_file is empty: {self.rel(path)}")
            return
        target_rel = TARGET_DIRS.get((dirname, patch_target))
        if target_rel is None:
            self.err(f"{where}: cannot resolve target dir for {dirname}/{patch_target}")
            return
        target_dir = self.root / target_rel
        if not (target_dir / ".git").exists():
            self.err(f"{where}: target repo missing: {target_rel}")
            return
        proc = subprocess.run(
            ["git", "-C", str(target_dir), "apply", "--check", str(path.resolve())],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip().replace("\n", " | ")
            self.err(
                f"{where}: git apply --check failed for {self.rel(path)} "
                f"in {target_rel} (exit {proc.returncode}): {detail}"
            )

    def check_draft(self, pack_dir: Path, draft_file: str, where: str) -> None:
        path = pack_dir / draft_file
        if not path.is_file():
            self.err(f"{where}: draft_file does not exist: {self.rel(path)}")
            return
        if path.stat().st_size == 0:
            self.err(f"{where}: draft_file is empty: {self.rel(path)}")
            return
        text = self.text(path)
        if not text.strip():
            self.err(f"{where}: draft_file has only whitespace: {self.rel(path)}")
            return
        placeholder = PLACEHOLDER_RE.search(text)
        if placeholder:
            self.err(
                f"{where}: draft contains placeholder marker {placeholder.group(0)!r}: {self.rel(path)}"
            )
        if not VERIFY_RE.search(text):
            self.err(
                f"{where}: draft lacks a verification/validation note or explicit 'Not run': "
                f"{self.rel(path)}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".", help="repository root (default: .)")
    args = parser.parse_args()
    validator = Validator(Path(args.repo_root))
    inventory_ids = validator.inventory_ids()
    validator.check_no_coauthored()
    validator.check_privacy()
    for dirname in PACK_DIRS:
        validator.check_manifest(dirname, inventory_ids)
    if validator.errors:
        print("VERIFY_UPSTREAM_PACKS_V2_FAILED", file=sys.stderr)
        for error in validator.errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print("VERIFY_UPSTREAM_PACKS_V2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
