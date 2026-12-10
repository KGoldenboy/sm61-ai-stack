#!/usr/bin/env python3
"""Blind randomized A/B/C ear gate for gguf_reverb/out/gate/*_s{4,6,8}.wav."""
import random
import subprocess
from collections import Counter
from pathlib import Path

GATE_DIR = Path(__file__).resolve().parent / "out" / "gate"
STEPS = (4, 6, 8)


def play(wav: Path) -> None:
    subprocess.run(
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", str(wav)],
        check=False,
    )


def main() -> int:
    stems = sorted({p.name.rsplit("_s", 1)[0] for p in GATE_DIR.glob("*_s8.wav")})
    if not stems:
        raise SystemExit(f"no *_s8.wav under {GATE_DIR}; generate takes first")
    rng = random.Random(20261209)
    rng.shuffle(stems)
    wins = Counter()
    acceptable = Counter()
    results = []
    cmd = ""

    print(f"Found {len(stems)} prompts. Controls: [a/b/c] replay, "
          f"'<best> <ok set>' (e.g. '= abc' or 'b bc'), [q] quit.\n")
    for idx, stem in enumerate(stems, 1):
        order = list(STEPS)
        rng.shuffle(order)
        labels = dict(zip("abc", order))
        print(f"=== [{idx}/{len(stems)}] {stem} ===")
        for k in "abc":
            print(f"  Playing {k.upper()}...")
            play(GATE_DIR / f"{stem}_s{labels[k]}.wav")

        while True:
            cmd = input("  Replay (a/b/c) or enter '<best> <acceptable_set>' (e.g. '= abc' or 'b bc'): ").strip().lower()
            if cmd == "q":
                break
            if cmd in ("a", "b", "c"):
                play(GATE_DIR / f"{stem}_s{labels[cmd]}.wav")
                continue
            parts = cmd.split()
            if len(parts) == 2 and parts[0] in ("a", "b", "c", "=") and set(parts[1]) <= set("abc"):
                best_k, ok_ks = parts
                best_s = "tie" if best_k == "=" else f"s{labels[best_k]}"
                ok_s = sorted(labels[k] for k in ok_ks)
                wins[best_s] += 1
                for s in ok_s:
                    acceptable[s] += 1
                results.append((stem, best_s, ok_s))
                break
            print("  Invalid input. Example: '= abc' (all identical/good) or 'a ab' (A best, A&B production-ready).")
        if cmd == "q":
            break

    n = len(results)
    if not n:
        return 0
    print("\n================ UNBLINDED SCORECARD ================")
    for stem, best_s, ok_s in results:
        print(f"  {stem:10s}  best={best_s:4s}  acceptable={ok_s}")
    print("\nWins:", dict(wins))
    for s in STEPS:
        print(f"  steps={s}: acceptable on {acceptable[s]}/{n} ({100.0 * acceptable[s] / n:.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
