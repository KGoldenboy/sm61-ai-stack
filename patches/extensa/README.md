# Extensa — P0–P5A patches (beyond PR #7)

These patches are the local `sm61-opt-v2` work on top of the merged PR #7
(`4fd5ecf`). They are **not** upstream yet.

| Patch | Commits | Contents |
|---|---|---|
| `0001-p0-hardening.patch` | `326911b`, `5828bbc` | fail-safe deferred-slot lifecycle; reject `EXTENSA_DENSE_BF16=1` in batched quantized ops; OOB/scratch/null fixes; tests |
| `0002-p1-p4-perf.patch` | `18d9c16`, `2ce46f1`, `f08fd04`, `3caaa2b` | FP8→per-row INT8; SMEM Q6_32; SGEMM sparse indexer; tiled prefill MoE |
| `0003-p5a-negative.patch` | `6e01452` | q8 Flash-Tile-16 QSA prefill — bit-exact but slower, opt-in only |

## Before submitting

- Upstream `main` is now `ec6aa0a` (Phases 7–9), not the `4fd5ecf` base. Rebase
  P0/P1–P4 onto `ec6aa0a`; some P0 hunks may already be in `18cdfbf`.
- Re-run `extensa-test` and the idle 418/16K/32K benchmark on the rebased tree.
- The P5A patch is a **negative result**: submit it as an opt-in flag or a docs
  note, not as a default optimization.
- The `+1u` dflash2 OOB fix is already merged (PR #6 / `24ae532`); do not resubmit.
