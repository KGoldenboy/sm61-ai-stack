#!/usr/bin/env python3
"""Validate a steering pair JSON file and emit position/negative prompt files.

Schema:
    {"name": str, "description": str, "recommended_layers": [int, int],
     "pairs": [{"pos": str, "neg": str}, ...]}

The output files contain one stripped prompt per line, in order, with no
comments or blank lines.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MIN_PAIRS = 24
MAX_PAIRS = 32
TOP_KEYS = frozenset({"name", "description", "recommended_layers", "pairs"})
PAIR_KEYS = frozenset({"pos", "neg"})


def validate_schema(data: object) -> tuple[list[str], list[str]]:
    if not isinstance(data, dict):
        raise ValueError("top-level JSON value must be an object")

    missing = TOP_KEYS - data.keys()
    if missing:
        raise ValueError("missing key(s): " + ", ".join(sorted(missing)))
    extra = data.keys() - TOP_KEYS
    if extra:
        raise ValueError("unexpected key(s): " + ", ".join(sorted(extra)))

    for key in ("name", "description"):
        value = data[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")

    layers = data["recommended_layers"]
    if (
        not isinstance(layers, list)
        or len(layers) != 2
        or not all(isinstance(x, int) and not isinstance(x, bool) for x in layers)
    ):
        raise ValueError("recommended_layers must be a list of two integers")
    if layers[0] < 1 or layers[1] < 1 or layers[0] >= layers[1]:
        raise ValueError("recommended_layers must be two increasing integers >= 1")

    pairs = data["pairs"]
    if not isinstance(pairs, list):
        raise ValueError("pairs must be a list")
    if not (MIN_PAIRS <= len(pairs) <= MAX_PAIRS):
        raise ValueError(
            f"pairs must contain {MIN_PAIRS} to {MAX_PAIRS} entries (got {len(pairs)})"
        )

    positives: list[str] = []
    negatives: list[str] = []
    seen: set[tuple[str, str]] = set()
    for index, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            raise ValueError(f"pairs[{index}] must be an object")
        missing = PAIR_KEYS - pair.keys()
        if missing:
            raise ValueError(
                f"pairs[{index}] missing key(s): " + ", ".join(sorted(missing))
            )
        extra = pair.keys() - PAIR_KEYS
        if extra:
            raise ValueError(
                f"pairs[{index}] has unexpected key(s): " + ", ".join(sorted(extra))
            )

        cleaned: list[str] = []
        for key in ("pos", "neg"):
            value = pair[key]
            if not isinstance(value, str):
                raise ValueError(f"pairs[{index}].{key} must be a string")
            if "\n" in value or "\r" in value:
                raise ValueError(f"pairs[{index}].{key} contains a literal newline")
            text = value.strip()
            if not text:
                raise ValueError(f"pairs[{index}].{key} is empty after stripping")
            cleaned.append(text)

        pos, neg = cleaned
        if (pos, neg) in seen:
            raise ValueError(f"duplicate pair content at pairs[{index}]")
        seen.add((pos, neg))
        positives.append(pos)
        negatives.append(neg)

    return positives, negatives


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate steering pair JSON and write pos/neg prompt files."
    )
    parser.add_argument("--in", dest="infile", required=True, help="pair JSON file")
    parser.add_argument("--out-pos", required=True, help="output positive prompts file")
    parser.add_argument("--out-neg", required=True, help="output negative prompts file")
    args = parser.parse_args(argv)

    in_path = Path(args.infile)
    out_pos = Path(args.out_pos)
    out_neg = Path(args.out_neg)

    try:
        if out_pos.resolve() == out_neg.resolve():
            raise ValueError("--out-pos and --out-neg must be different files")
        data = json.loads(in_path.read_text(encoding="utf-8"))
        positives, negatives = validate_schema(data)
        write_lines(out_pos, positives)
        write_lines(out_neg, negatives)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        print(f"steering-build-pairs.py: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
