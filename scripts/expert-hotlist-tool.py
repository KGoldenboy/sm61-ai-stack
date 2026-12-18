#!/usr/bin/env python3
"""Parse expert profiles (strata, polystrata, extensa) and build a static hotlist."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path

EXTENSA_MAGIC = b"EXWP0001"
EXTENSA_N_EXP = 10240
EXTENSA_LAYERS = 40
EXTENSA_EXPERTS = 256
EXTENSA_SIZE = 8 + 4 + 8 + 4 * EXTENSA_N_EXP
TEXT_ALLOWED = set(b"0123456789 \t\r\n-")
INT_RE = re.compile(r"^-?[0-9]+$")


class ProfileError(ValueError):
    pass


def detect_format(data: bytes) -> str | None:
    if data.startswith(b"STRP"):
        return "strata"
    if data.startswith(b"EXWP0001"):
        return "extensa"
    try:
        data.decode("ascii")
    except UnicodeDecodeError:
        return None
    return "polystrata"


def parse_strata(data: bytes) -> dict:
    if len(data) < 24:
        raise ProfileError("strata: file too short for 24-byte header")
    if data[:4] != b"STRP":
        raise ProfileError("strata: bad magic (expected STRP)")
    version, n_layers, n_expert, slots, n_ranked = struct.unpack_from("<5I", data, 4)
    if version != 1:
        raise ProfileError(f"strata: unsupported version {version} (expected 1)")
    if n_layers == 0 or n_expert == 0:
        raise ProfileError(f"strata: invalid shape n_layers={n_layers} n_expert={n_expert}")
    if n_ranked > min(slots, n_layers * n_expert):
        raise ProfileError(
            f"strata: n_ranked={n_ranked} exceeds min(slots={slots}, n_layers*n_expert={n_layers * n_expert})"
        )
    pairs_end = 24 + 4 * n_ranked
    if len(data) < pairs_end:
        raise ProfileError(
            f"strata: truncated ranked list (need {pairs_end} bytes, got {len(data)})"
        )
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for index in range(n_ranked):
        layer, expert = struct.unpack_from("<HH", data, 24 + 4 * index)
        if layer >= n_layers or expert >= n_expert:
            raise ProfileError(
                f"strata: pair {index} ({layer}, {expert}) out of range for {n_layers}x{n_expert}"
            )
        if (layer, expert) in seen:
            raise ProfileError(f"strata: duplicate pair ({layer}, {expert})")
        seen.add((layer, expert))
        pairs.append((layer, expert))
    trailing = data[pairs_end:]
    table_present = False
    if trailing:
        table_count = n_layers * n_expert
        expected_len = 4 * table_count
        if len(trailing) != expected_len:
            raise ProfileError(
                f"strata: unexpected trailing data length {len(trailing)} (expected 0 or {expected_len})"
            )
        table = struct.unpack(f"<{table_count}i", trailing)
        expected = [-1] * table_count
        for rank, (layer, expert) in enumerate(pairs):
            expected[layer * n_expert + expert] = rank
        if list(table) != expected:
            raise ProfileError("strata: inverse rank table does not match ranked pairs")
        table_present = True
    return {
        "format": "strata",
        "n_layers": n_layers,
        "n_expert": n_expert,
        "slots": slots,
        "n_ranked": n_ranked,
        "pairs": pairs,
        "table_present": table_present,
    }


def parse_polystrata(data: bytes) -> dict:
    try:
        data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ProfileError(f"polystrata: profile is not strict ASCII ({exc})") from None
    for byte in data:
        if byte not in TEXT_ALLOWED:
            raise ProfileError(f"polystrata: disallowed character 0x{byte:02x}")
    text = data.decode("ascii").replace("\r\n", "\n")
    if "\r" in text:
        raise ProfileError("polystrata: bare CR is not allowed")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        raise ProfileError("polystrata: profile has no entries")
    entries: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for lineno, line in enumerate(lines, 1):
        if line.strip(" \t") == "":
            raise ProfileError(f"polystrata: line {lineno}: blank line")
        tokens = line.split()
        if len(tokens) != 3:
            raise ProfileError(f"polystrata: line {lineno}: expected 3 integers, got {len(tokens)}")
        values: list[int] = []
        for token in tokens:
            if not INT_RE.match(token) or len(token.lstrip("-")) > 20:
                raise ProfileError(f"polystrata: line {lineno}: invalid integer {token!r}")
            values.append(int(token))
        layer, expert, count = values
        if layer < 0 or layer > 40:
            raise ProfileError(f"polystrata: line {lineno}: layer {layer} out of range 0..40")
        if expert < 0 or expert > 255:
            raise ProfileError(f"polystrata: line {lineno}: expert {expert} out of range 0..255")
        if count <= 0 or count >= (1 << 62):
            raise ProfileError(
                f"polystrata: line {lineno}: count {count} out of range 1..{(1 << 62) - 1}"
            )
        if (layer, expert) in seen:
            raise ProfileError(f"polystrata: duplicate pair ({layer}, {expert})")
        seen.add((layer, expert))
        entries.append({"layer": layer, "expert": expert, "count": count})
    return {
        "format": "polystrata",
        "entries": entries,
        "has_layer40": any(entry["layer"] == 40 for entry in entries),
    }


def parse_extensa(data: bytes) -> dict:
    if len(data) != EXTENSA_SIZE:
        raise ProfileError(f"extensa: expected {EXTENSA_SIZE} bytes, got {len(data)}")
    if data[:8] != EXTENSA_MAGIC:
        raise ProfileError("extensa: bad magic (expected EXWP0001)")
    (n_exp,) = struct.unpack_from("<I", data, 8)
    if n_exp != EXTENSA_N_EXP:
        raise ProfileError(f"extensa: n_exp={n_exp}, expected {EXTENSA_N_EXP}")
    (total_samples,) = struct.unpack_from("<Q", data, 12)
    scores = struct.unpack_from(f"<{EXTENSA_N_EXP}f", data, 20)
    candidates: list[dict] = []
    for gid, score in enumerate(scores):
        if not math.isfinite(score) or score < 0.0:
            raise ProfileError(f"extensa: score[{gid}] invalid ({score!r}; must be finite and >= 0)")
        if score > 0.0:
            candidates.append(
                {"layer": gid // EXTENSA_EXPERTS, "expert": gid % EXTENSA_EXPERTS, "score": float(score)}
            )
    max_score = max((entry["score"] for entry in candidates), default=0.0)
    return {
        "format": "extensa",
        "n_exp": n_exp,
        "total_samples": total_samples,
        "candidates": candidates,
        "max_score": max_score,
    }


def _group_layers(selected: list[tuple[int, int]]) -> dict[str, list[int]]:
    layers: dict[str, list[int]] = {}
    for layer, expert in selected:
        layers.setdefault(str(layer), []).append(expert)
    return {key: layers[key] for key in sorted(layers, key=int)}


def select_strata(parsed: dict, vram_slots: int) -> dict:
    pairs = parsed["pairs"]
    k = min(vram_slots, len(pairs))
    selected = pairs[:k]
    coverage = (k / len(pairs)) if pairs else 0.0
    return {
        "layers": _group_layers(selected),
        "k": k,
        "coverage": coverage,
        "coverage_note": "rank-only K/n_ranked",
    }


def select_weighted(candidates: list[dict], weight_key: str, vram_slots: int) -> dict:
    ordered = sorted(candidates, key=lambda entry: (-entry[weight_key], entry["layer"], entry["expert"]))
    k = min(vram_slots, len(ordered))
    top = ordered[:k]
    total_weight = sum(entry[weight_key] for entry in ordered)
    coverage = (sum(entry[weight_key] for entry in top) / total_weight) if total_weight > 0 else 0.0
    selected = [(entry["layer"], entry["expert"]) for entry in top]
    return {
        "layers": _group_layers(selected),
        "k": k,
        "coverage": coverage,
        "coverage_note": "sum(top-K weights)/sum(positive weights)",
    }


def print_summary(fmt: str, parsed: dict, selected: dict, profile: str, vram_slots: int) -> None:
    print(f"format: {fmt}")
    print(f"profile: {profile}")
    print(f"vram_slots: {vram_slots}")
    if fmt == "strata":
        print(
            "shape: "
            f"n_layers={parsed['n_layers']} n_expert={parsed['n_expert']} "
            f"slots={parsed['slots']} n_ranked={parsed['n_ranked']} "
            f"table={'present' if parsed['table_present'] else 'absent'}"
        )
        print(f"ranked pairs: {parsed['n_ranked']} (no routing counts)")
        print(f"selected: K={selected['k']}")
        print(
            f"coverage: {selected['coverage']:.6f} "
            f"(rank-only K/n_ranked = {selected['k']}/{parsed['n_ranked']})"
        )
    elif fmt == "polystrata":
        total_count = sum(entry["count"] for entry in parsed["entries"])
        print(
            f"shape: layers=0..40 experts=0..255 entries={len(parsed['entries'])} "
            f"total_count={total_count}"
        )
        print(f"nonzero candidates: {len(parsed['entries'])}")
        print(f"selected: K={selected['k']}")
        print(f"coverage: {selected['coverage']:.6f} (sum top-K counts / sum counts)")
    else:
        print(
            f"shape: layers={EXTENSA_LAYERS} experts={EXTENSA_EXPERTS} n_exp={parsed['n_exp']} "
            f"total_samples={parsed['total_samples']} max_score={parsed['max_score']}"
        )
        print(f"nonzero candidates: {len(parsed['candidates'])}")
        print(f"selected: K={selected['k']}")
        print(f"coverage: {selected['coverage']:.6f} (sum top-K scores / sum positive scores)")
    print("layers:")
    for layer, experts in selected["layers"].items():
        print(f"  {layer}: {' '.join(str(expert) for expert in experts)}")


def write_json_atomic(path: str, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="profile file to read")
    parser.add_argument(
        "--format",
        choices=["auto", "strata", "polystrata", "extensa"],
        default="auto",
        help="expected profile format (auto-detect by default)",
    )
    parser.add_argument("--vram-slots", required=True, type=int, help="number of hotlist slots")
    parser.add_argument("--out-hotlist", help="write static hotlist JSON atomically")
    args = parser.parse_args(argv)
    try:
        if args.vram_slots <= 0:
            raise ProfileError("--vram-slots must be a positive integer")
        data = Path(args.profile).read_bytes()
        detected = detect_format(data)
        if detected is None:
            raise ProfileError("unrecognized profile format (expected STRP, EXWP0001, or ASCII text)")
        if args.format != "auto" and args.format != detected:
            raise ProfileError(f"format mismatch: --format {args.format} but detected {detected}")
        fmt = detected
        if fmt == "strata":
            parsed = parse_strata(data)
            selected = select_strata(parsed, args.vram_slots)
        elif fmt == "polystrata":
            parsed = parse_polystrata(data)
            if parsed["has_layer40"]:
                print(
                    "warning: polystrata profile contains layer 40 (MTP/draft) entries; included in selection",
                    file=sys.stderr,
                )
            selected = select_weighted(parsed["entries"], "count", args.vram_slots)
        else:
            parsed = parse_extensa(data)
            if parsed["total_samples"] < parsed["max_score"]:
                print(
                    f"warning: extensa total_samples ({parsed['total_samples']}) is smaller than "
                    f"max_score ({parsed['max_score']})",
                    file=sys.stderr,
                )
            selected = select_weighted(parsed["candidates"], "score", args.vram_slots)
        payload = {
            "format": fmt,
            "profile": args.profile,
            "vram_slots": args.vram_slots,
            "layers": selected["layers"],
        }
        if args.out_hotlist is not None:
            if Path(args.out_hotlist).resolve() == Path(args.profile).resolve():
                raise ProfileError("--out-hotlist must not point at the profile file")
        print_summary(fmt, parsed, selected, args.profile, args.vram_slots)
        if args.out_hotlist is not None:
            write_json_atomic(args.out_hotlist, payload)
        return 0
    except BrokenPipeError:
        return 0
    except (ProfileError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
