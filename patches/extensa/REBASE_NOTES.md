# Extensa rebase notes — `sm61-opt-v2` onto `ec6aa0a`

The local P0–P5A branch was based on `4fd5ecf` (PR #7). Upstream `main` is now
`ec6aa0a` and has **modularized** the engine:

```text
src/models/qwen4_moe/engine.cpp  ->  engine_init.cpp, engine_decode.cpp,
                                      engine_prefill.cpp, engine_cache.cpp
src/ops/gemv.cu / ops.cu        ->  gemv_sm61.cu, gemv_q6.cu,
                                      gemv_fp8_bf16.cu, gemv_moe_nvfp4.cu,
                                      ops_qsa.cu, ops_hc_ple.cu, ...
```

A naive `git cherry-pick 326911b` conflicts on `engine.cpp` (deleted upstream).
A clean rebase is a **port**, not a cherry-pick.

## What is already upstream

Verified in the `ec6aa0a` tree:

- Deferred-slot fields (`deferred_active_slots_`, `deferred_prompt_hits_`) and
  `flush_deferred_borrowed_slots()` are in `engine_prefill.cpp` / `engine_cache.cpp`
  (integrated from PR #7 as `18cdfbf`).
- `reset_sm61_q8_scratch_state()` is called from both `sleep_now` lambdas in
  `src/main.cpp` — the idle-sleep dangling-scratch fix is present.
- `enqueue_gids_h2d` uses `PinnedArena::H2DBatchCopy`; the pageable-H2D part of
  the P0 fix appears integrated.
- The `+1u` dflash2 OOB fix is upstream (`24ae532`, PR #6).
- The sm_61 backend is upstream (`f69677e`, `src/ops/gemv_sm61.cu`).

## What still needs porting

| P0 item | Upstream target | Status |
|---|---|---|
| `f32_shared_gate` OOB write | `engine_prefill.cpp` `L.off_shared_gate = bump(batch * sizeof(float))` | verify the 320/576 batch cap; local fix reduced the allocation |
| 6 `flush_deferred_keep_err` early-exit leaks | `engine_prefill.cpp` (new file) | symbol absent upstream; port the fail-safe flush on every abort path |
| `pick_restore_candidates` zombie-slot leak | `engine_cache.cpp`/`engine_prefill.cpp` | verify |
| `EXTENSA_DENSE_BF16=1` clean rejection | `gemv_q6.cu`, `gemv_fp8_bf16.cu`, `gemm.cu`, `engine_prefill.cpp` | **not upstream**; port the 13 reject checks + tests |
| `alignas(16)` / subnormal guard | split `gemv_*.cu` | verify which split file owns each quantizer |
| async H2D `enqueue_gids_h2d` | `engine_prefill.cpp` | verify; pinned batch copy is present |

## P1–P4 / P5A

- P1 (FP8→INT8 `hc`), P2 (SMEM Q6), P3 (SGEMM indexer), P4 (tiled prefill MoE)
  target code that Phases 7–9 have since changed (`engine_prefill.cpp`,
  `gemv_moe_nvfp4.cu`, `gemm.cu`). **Re-measure before claiming the old gains.**
- P5A (single-token GQA q8 attention) is bit-exact but slower. Submit it as an
  opt-in flag or a negative-result note, not as a default optimization.

## Baseline `ec6aa0a` (2026-12-10, x16, idle)

Built in a separate worktree with `configure.py --cuda-arch 61`; the local
toolchain needed `-I/usr/include` for CXX (liburing), `-ccbin` for nvcc, and
`-L/usr/lib` at link (pcre2/uring). No code changes.

| Run | Prefill (418 tok) | Decode (224 tok) | Accept |
|---|---:|---:|---:|
| 1 | 358.8 tok/s | 43.24 tok/s | 74.6 % |
| 2 | 394.4 tok/s | 47.73 tok/s | 74.6 % |
| 16K prompt | **411.5 tok/s** (15,862 tok / 38.55 s) | — | — |

VRAM returned to **3 MiB** after each process. For comparison, local
`sm61-opt-v2` on the same box: **332–338 prefill / 77.3–81.0 decode**. So the
P0–P5A decode gain is real, but upstream `ec6aa0a` already has a **higher
prefill** than the local branch — porting P0/P1–P4 must not regress it.

`extensa-test` **panicked** on this host in `tests/test_qwen4_phases.cpp`
(two runs: `max_diff < 1e-5f` in `run_prefill_misses` vs `run_grouped_misses`,
then `pa.is_partially_pinned()`). The upstream baseline is **not green here**;
investigate before opening a PR.

## Suggested PR order

1. **P0 hardening** — port the remaining safety fixes + tests onto `ec6aa0a`.
2. **P1–P4 perf** — one commit per phase, each with an idle post-x16 A/B and no
   regression on sm_120a.
3. **P5A** — opt-in / docs only.

Do not open a PR until `extensa-test` passes and the post-x16 idle numbers are
recorded.
