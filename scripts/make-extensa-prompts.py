#!/usr/bin/env python3
"""Build long, mixed (non-repetitive) Extensa prompts from the stack docs.

The old prompts were HARDWARE.md repeated 20 times, which biases the Suffix
Automaton and DFlash2. This concatenates different docs in a fixed shuffled
order, so the 16K/32K contexts contain varied material.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

STACK = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/opencode/extensa-bench")
TARGETS = {"prompt16k-mixed.txt": 36_000, "prompt32k-mixed.txt": 78_000}

paths = sorted((STACK / "docs").glob("*.md"))
paths += [STACK / n for n in ("README.md", "architecture.md", "architectures.md", "strata_poly_kindi_configs.md")]
texts = []
for p in paths:
    if not p.is_file():
        continue
    t = p.read_text(encoding="utf-8", errors="ignore").strip()
    if len(t) >= 1_500:
        texts.append(f"# {p.name}\n\n{t}")

rng = random.Random(42)
rng.shuffle(texts)
corpus = "\n\n---\n\n".join(texts)
if len(corpus) < max(TARGETS.values()):
    raise SystemExit(f"corpus too short: {len(corpus)} chars")

OUT.mkdir(parents=True, exist_ok=True)
question = (
    "\n\nQuestion: compare the hardware limits, the measured engine trade-offs, "
    "and the rejected optimizations described above. Give three concrete conclusions.\nAnswer:"
)
for name, target in TARGETS.items():
    body = corpus[: target - len(question)]
    (OUT / name).write_text(body + question, encoding="utf-8")
    print(f"{OUT / name}: {target} chars")
