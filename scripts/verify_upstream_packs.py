#!/usr/bin/env python3
"""Read-only validator for upstream-prs packs (stdlib only).

Implements the Wave 1 verification contract:
  1. manifests exist and match the manifest schema
  2. no Co-authored-by: in any draft/*.patch under upstream-prs/
  3. llama.cpp PR drafts carry Assisted-by:, AI usage disclosure and _Written with _ footer
  4. Strata/PolyStrata draft titles carry the required [Area] prefix
  5. every patch_file exists, is non-empty and passes git apply --check against its mirror
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

MANIFEST_DIRS = {
    "llama-cpp": "ggml-org/llama.cpp",
    "strata": "Niko1221/Strata",
    "polystrata": "simplexai-labs/PolyStrata",
}
MIRROR_DIRS = {
    "llama-cpp": "llama.cpp",
    "strata": "Strata",
    "polystrata": "PolyStrata",
}
DISPOSITIONS = {
    "PR_DIRECT",
    "ISSUE_FIRST",
    "BENCH_REPORT",
    "ALREADY_UPSTREAM",
    "WRONG_REPO_ROUTE",
    "KEEP_LOCAL",
}
NULL_PATCH_DISPOSITIONS = {"ISSUE_FIRST", "BENCH_REPORT", "ALREADY_UPSTREAM", "WRONG_REPO_ROUTE", "KEEP_LOCAL"}
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
AREA_RE = re.compile(r"\[(Engine|GUI|TUI|Benchmark|Docs|Other)\]")
TITLE_LINE_RE = re.compile(r"^\s*(?:#\s+|\*\*Title:\*\*\s*|Title:\s*)?(\[(?:Engine|GUI|TUI|Benchmark|Docs|Other)\]\s+.+?)\s*$")
FOOTER_RE = re.compile(r"_Written with [^_\n]+_")


class Validator:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def rel(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.root))
        except ValueError:
            return str(path)

    def check_no_coauthored(self) -> None:
        base = self.root / "upstream-prs"
        if not base.is_dir():
            self.err("upstream-prs/ directory missing")
            return
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in {".md", ".patch"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "co-authored-by:" in text.lower():
                self.err(f"{self.rel(path)}: contains forbidden Co-authored-by: trailer")

    def check_manifest(self, dirname: str, inventory_ids: set[str], areas: set[str]) -> None:
        manifest_path = self.root / "upstream-prs" / dirname / "manifest.json"
        if not manifest_path.is_file():
            self.err(f"missing manifest: {self.rel(manifest_path)}")
            return
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - report exact parse failure
            self.err(f"{self.rel(manifest_path)}: invalid JSON: {exc}")
            return
        if not isinstance(data, dict):
            self.err(f"{self.rel(manifest_path)}: top level must be an object")
            return
        expected_repo = MANIFEST_DIRS[dirname]
        if data.get("upstream_repo") != expected_repo:
            self.err(f"{self.rel(manifest_path)}: upstream_repo must be {expected_repo!r}, got {data.get('upstream_repo')!r}")
        sha = data.get("upstream_base_sha")
        if not isinstance(sha, str) or not SHA_RE.match(sha):
            self.err(f"{self.rel(manifest_path)}: upstream_base_sha must be a 40-hex SHA, got {sha!r}")
        items = data.get("items")
        if not isinstance(items, list) or not items:
            self.err(f"{self.rel(manifest_path)}: items must be a non-empty list")
            return
        seen_ids: set[str] = set()
        for idx, item in enumerate(items):
            where = f"{self.rel(manifest_path)} items[{idx}]"
            if not isinstance(item, dict):
                self.err(f"{where}: item must be an object")
                continue
            pack_id = item.get("pack_id")
            if not isinstance(pack_id, str) or not pack_id.strip():
                self.err(f"{where}: missing pack_id")
            elif pack_id in seen_ids:
                self.err(f"{where}: duplicate pack_id {pack_id!r}")
            else:
                seen_ids.add(pack_id)
            src_ids = item.get("source_inventory_ids")
            if not isinstance(src_ids, list):
                self.err(f"{where}: source_inventory_ids must be a list")
            elif src_ids:
                for sid in src_ids:
                    if sid not in inventory_ids:
                        self.err(f"{where}: source_inventory_ids references unknown {sid!r}")
            else:
                # Audit-derived follow-ups have no SM61 inventory ID; require an explicit origin.
                if item.get("audit_followup") is not True:
                    self.err(f"{where}: empty source_inventory_ids requires audit_followup: true")
                if not isinstance(item.get("audit_source"), str) or not item.get("audit_source", "").strip():
                    self.err(f"{where}: audit_followup item requires a non-empty audit_source string")
            disp = item.get("disposition")
            if disp not in DISPOSITIONS:
                self.err(f"{where}: invalid disposition {disp!r}")
            title = item.get("title")
            if not isinstance(title, str) or not title.strip():
                self.err(f"{where}: missing title")
            else:
                if dirname in {"strata", "polystrata"}:
                    if not AREA_RE.match(title.strip()):
                        self.err(f"{where}: title must start with a valid [Area] prefix: {title!r}")
                    elif areas:
                        prefix = title.strip().split("]")[0].lstrip("[")
                        if prefix not in areas:
                            self.err(f"{where}: title area [{prefix}] is not in UPSTREAM_RULES.md areas {sorted(areas)}")
                elif dirname == "llama-cpp":
                    if AREA_RE.match(title.strip()):
                        self.warn(f"{where}: llama.cpp title should not use a Strata/PolyStrata [Area] prefix")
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
            patch_file = item.get("patch_file")
            draft_file = item.get("draft_file")
            if patch_file is not None and not isinstance(patch_file, str):
                self.err(f"{where}: patch_file must be string or null")
            if draft_file is not None and not isinstance(draft_file, str):
                self.err(f"{where}: draft_file must be string or null")
            if disp == "PR_DIRECT" and not patch_file:
                self.err(f"{where}: PR_DIRECT requires a patch_file")
            if disp == "PR_DIRECT" and not draft_file:
                self.err(f"{where}: PR_DIRECT requires a draft_file")
            if patch_file is None and disp not in NULL_PATCH_DISPOSITIONS:
                self.err(f"{where}: patch_file null is only allowed for ISSUE_FIRST/BENCH_REPORT/non-patch dispositions")
            if isinstance(patch_file, str):
                self.check_patch(dirname, manifest_path.parent, patch_file, where)
            if isinstance(draft_file, str):
                self.check_draft(dirname, manifest_path.parent, draft_file, where)

    def check_patch(self, dirname: str, pack_dir: Path, patch_file: str, where: str) -> None:
        path = pack_dir / patch_file
        if not path.is_file():
            self.err(f"{where}: patch_file does not exist: {self.rel(path)}")
            return
        if path.stat().st_size == 0:
            self.err(f"{where}: patch_file is empty: {self.rel(path)}")
            return
        mirror = self.root / ".upstream-cache" / MIRROR_DIRS[dirname]
        if not mirror.is_dir():
            self.err(f"{where}: mirror missing for {dirname}: {self.rel(mirror)}")
            return
        proc = subprocess.run(
            ["git", "-C", str(mirror), "apply", "--check", str(path.resolve())],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip().replace("\n", " | ")
            self.err(f"{where}: git apply --check failed for {self.rel(path)} (exit {proc.returncode}): {detail}")

    def check_draft(self, dirname: str, pack_dir: Path, draft_file: str, where: str) -> None:
        path = pack_dir / draft_file
        if not path.is_file():
            self.err(f"{where}: draft_file does not exist: {self.rel(path)}")
            return
        if path.stat().st_size == 0:
            self.err(f"{where}: draft_file is empty: {self.rel(path)}")
            return
        text = path.read_text(encoding="utf-8", errors="replace")
        if dirname == "llama-cpp":
            is_pr = draft_file.startswith("PR-")
            if is_pr and "Assisted-by:" not in text:
                self.err(f"{where}: llama.cpp PR draft lacks Assisted-by: trailer: {self.rel(path)}")
            if not re.search(r"AI usage disclosure", text, re.IGNORECASE):
                self.err(f"{where}: llama.cpp draft lacks AI usage disclosure line: {self.rel(path)}")
            last_line = text.rstrip().splitlines()[-1].strip() if text.strip() else ""
            if not FOOTER_RE.fullmatch(last_line):
                self.err(f"{where}: llama.cpp draft must end with a _Written with <name>_ footer: {self.rel(path)}")
            if not is_pr:
                for lineno, line in enumerate(text.splitlines(), 1):
                    stripped = line.strip()
                    if stripped.startswith("#") or "**" in line or re.match(r"^\s*(?:[-*+]|\d+\.)\s+", line):
                        self.err(f"{where}: llama.cpp issue draft must not use headings, bold, or lists ({self.rel(path)}:{lineno})")
        if dirname in {"strata", "polystrata"}:
            first_title = self.first_title_line(text)
            if not first_title:
                self.err(f"{where}: {self.rel(path)} has no title with [Area] prefix")
            elif not AREA_RE.match(first_title):
                self.err(f"{where}: {self.rel(path)} title lacks [Area] prefix: {first_title!r}")

    @staticmethod
    def first_title_line(text: str) -> str | None:
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("<!--"):
                # skip a leading HTML comment block if present on its own line
                if "-->" in stripped:
                    continue
                return None
            m = TITLE_LINE_RE.match(line)
            if m:
                return m.group(1).strip()
            if stripped.startswith("#"):
                return stripped.lstrip("#").strip()
            return stripped
        return None

    def load_inventory_ids(self) -> set[str]:
        path = self.root / "docs" / "upstream" / "LOCAL_INVENTORY.json"
        if not path.is_file():
            self.err(f"missing {self.rel(path)}")
            return set()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            self.err(f"{self.rel(path)}: invalid JSON: {exc}")
            return set()
        items = data.get("items") if isinstance(data, dict) else None
        if not isinstance(items, list) or not items:
            self.err(f"{self.rel(path)}: items missing or empty")
            return set()
        ids: set[str] = set()
        for idx, item in enumerate(items):
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                self.err(f"{self.rel(path)} items[{idx}]: missing string id")
                continue
            if item["id"] in ids:
                self.err(f"{self.rel(path)}: duplicate id {item['id']}")
            ids.add(item["id"])
        return ids

    def load_areas(self) -> set[str]:
        path = self.root / "docs" / "upstream" / "UPSTREAM_RULES.md"
        if not path.is_file():
            self.err(f"missing {self.rel(path)}")
            return set()
        text = path.read_text(encoding="utf-8", errors="replace")
        return set(AREA_RE.findall(text))

    def run(self) -> int:
        inventory_ids = self.load_inventory_ids()
        areas = self.load_areas()
        self.check_no_coauthored()
        for dirname in MANIFEST_DIRS:
            self.check_manifest(dirname, inventory_ids, areas)
        for w in self.warnings:
            print(f"WARN: {w}")
        for e in self.errors:
            print(f"ERROR: {e}", file=sys.stderr)
        if self.errors:
            print(f"FAIL: {len(self.errors)} error(s)")
            return 1
        print("OK: 3 packs validated")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".", help="sm61-ai-stack root (default: .)")
    args = parser.parse_args(argv)
    return Validator(Path(args.repo_root)).run()


if __name__ == "__main__":
    raise SystemExit(main())
