#!/usr/bin/env python3
"""Copy the pinned DUNNO proxy and apply the sm61 add-on's local patches.

Always:
  * make tool canonicalization deterministic even when the input already
    compares equal to the canonical object (Python dict equality ignores key
    order, so the upstream code skipped replacing it and two key orders could
    tokenize differently).

Optional (--loop-guard):
  * enable LOOP_GUARD in minimal mode, which upstream hardcodes to False.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

CANON_OLD = """        if canon_tools != tools:
            body = dict(body)
            body["tools"] = canon_tools
            changed = True"""
CANON_NEW = """        body = dict(body)
        body["tools"] = canon_tools
        if canon_tools != tools:
            changed = True"""

LOOP_OLD = "allow_loop_guard=False,"
LOOP_NEW = "allow_loop_guard=cfg.loop_guard,"


def replace_exact(text: str, old: str, new: str, label: str, expected: int) -> str:
    count = text.count(old)
    if count != expected:
        print(
            f"refusing to patch {label}: expected {expected} occurrence(s), "
            f"found {count}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return text.replace(old, new)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop-guard", action="store_true")
    ap.add_argument("src", type=pathlib.Path)
    ap.add_argument("dst", type=pathlib.Path)
    args = ap.parse_args()

    text = args.src.read_text(encoding="utf-8")
    text = replace_exact(text, CANON_OLD, CANON_NEW, "tools canonicalization", 1)
    applied = ["tools-canonicalization"]
    if args.loop_guard:
        text = replace_exact(text, LOOP_OLD, LOOP_NEW, "minimal loop guard", 2)
        applied.append("minimal-loop-guard")

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text(text, encoding="utf-8")
    print(f"prepared {args.dst} ({', '.join(applied)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
