# Extensa Audit — Scope A (`SM61-026`..`SM61-032`)

Live mirror: `.upstream-cache/extensa` at HEAD `5aef5e8805ac0b4ed5921d6af3af43902453ba33` (`main`). License Apache-2.0; `AGENTS.md` present, `CONTRIBUTING.md` = `NONE_AT_HEAD`. All items route as `patch_target: "root"` (self-contained repo, no submodule).

`gh` live status: **LIVE_VERIFIED** on 2026-12-20 (read-only `gh issue list` / `gh pr list` / `gh search` succeeded; no rate limit). No duplicate open/closed issue or PR covers deferred-slot restore, zombie slots, dense-BF16 guards, FP8->INT8, SMEM Q6, SGEMM indexer, or tiled prefill MoE. Open PR #18 (`fix(tests): improve Windows compatibility and prefill kernel coverage`) is test-only on `tests/test_prefill_moe.hpp` and `tests/test_qwen4_kernels.cpp`; coordinate if merged. Merged/closed relevant history: PR #6 (`+1u` OOB), #7 (Pascal dp4a), #10 (Q6 bitplane cleanup), #9 (AVX2 layouts).

## What already landed at HEAD (v0.7.3 modularized tree)

- `engine.cpp` split into `engine_{init,decode,prefill,cache}.cpp`; `gemv.cu` split into `gemv_sm61.cu`, `gemv_q6.cu`, `gemv_fp8_bf16.cu`, `gemv_moe_nvfp4.cu`, `gemv_dense_nvfp4.cu`; `ops.cu` split into `ops_qsa.cu`, `ops_hc_ple.cu`, `ops_gdn.cu`; tests split into `test_qwen4_kernels.cpp`, `test_qwen4_phases.cpp`, `test_core_server.cpp`.
- P0 `f32_shared_gate` bound already structurally fixed: `engine_prefill.cpp:134` allocates `bump(batch * sizeof(float))`; writes are exactly `batch` rows at `engine_prefill.cpp:2722` and `:2736`; no fixed 320/576 buffer exists.
- Most early-exit `flush_deferred_keep_err` leaks fixed via `flush_ignore` lambda (`engine_prefill.cpp:475-478`). **Residual: `engine_prefill.cpp:588` bare `if (!cuda_stream_sync(stream_, err)) return false;` with no `flush_ignore()`** (reachable after a prior >4K chunk left deferred slots).
- P0 `alignas(16)` / subnormal `am > 1e-30f` guards exist in `gemv_sm61.cu:87,265,366,424,1632`, `ops_qsa.cu:92,1506-1509,1826-1829,3868,4096,4335,4540`, `gemm.cu:622,675,724,793,835,3303-3305`, `fp8_pack.cu:58,94,208,301,469,574`, `gemv_moe_nvfp4.cu:1723-1724`, `gemv_q6.cu:53,9604,9795,10250`.
- Grouped q8 hidden/inter shape guard already upstream at `gemv_sm61.cu:2638-2641` (`hidden % 32 != 0 || inter % 16 != 0`); test absent upstream.
- `x_q8_ready` prefill call fixed at `engine_prefill.cpp:3202-3213`; reset flush fixed at `engine_init.cpp:2073-2076`; release clears deferred sentinel at `engine_init.cpp:168`.

## P0 sub-item classification (`SM61-026`, `SM61-027`, `SM61-028`)

| P0 sub-item | Status at HEAD | Evidence |
|---|---|---|
| `f32_shared_gate` bound | ALREADY_UPSTREAM | `engine_prefill.cpp:134,2722,2736` |
| 6 `flush_deferred_keep_err` early-exit leaks | MOSTLY_UPSTREAM; 1 site missing | `flush_ignore` used at `:482-501,567-577,592-594,789-795,972-1022,3652-3655,3757-3761,4217-4221`; bare sync at `:588` |
| `pick_restore_candidates` / zombie-slot restore | STILL_MISSING (both restore paths) | `pick_restore_candidates`/`top_up_zero_score` absent; `engine_prefill.cpp:887-889,3506-3508` require `expert_lrfu_ > 0.0f`, so zero-score zombies are never topped up and cursor is not rewound. Restore paths `:803-960` and `:3440-3622` lack detach-first on non-seed copy failure, map/heap consistency rollback, and cross-chunk `deferred_prompt_hits_` (local `prompt_hits` at `:800` is per-call). |
| 13 `EXTENSA_DENSE_BF16=1` reject checks + tests | PARTIALLY_UPSTREAM; 6 still missing + engine guards | Upstream converted 7 ops to BF16 fallback: `gemv_q6_batch` (`gemv_q6.cu:8587-8589`), `gemv_fp8_batch` (`gemv_fp8_bf16.cu:2021-2023`), `gemm_q6_batch` (`gemm.cu:1753-1755`), `dequant_q6_to_bf16` (`gemm.cu:1812-1820`), `dequant_fp8_to_bf16` (`gemm.cu:1854-1862`), `dequant_q6_to_f32` (`gemm.cu:2755-2757`), `dequant_fp8_to_f32` (`gemm.cu:2792-2794`). Still unguarded: `gemv_q6_gather_batch` (`gemv_q6.cu:8843-8862`), `gemv_q6_lmhead_argmax_batch` (`:8902-8930`), `gemv_q6_lmhead_topk_batch` (`:8950-8980`), `hc_read_fused_q6_fp8_batch` (`:9314-9348`), `hc_read_fused_fp8_batch` (`gemv_fp8_bf16.cu:2079-2110`), `shared_expert_fused_fp8_batch` (`gemv_fp8_bf16.cu:2254-2288`). Engine missing guards: `forward_batch` no `lm_head.bf16_ref` route-to-`forward_token` (`engine_prefill.cpp:3700-3712`); `speculative_step` no early reject (`engine_decode.cpp:2760-2776`); `run_hyper_conn_read_batch` unconditionally calls `hc_read_fused_q6_fp8_batch` (`engine_decode.cpp:647`). MxFP8 fallbacks already exist (`gemv_fp8_bf16.cu:2294,2334,2408-2416`; test `test_core_server.cpp:3898-3918`). |
| `alignas(16)` / subnormal guards | ALREADY_UPSTREAM for existing kernels; carry-forward requirement for new P1/P2/P4 kernels | `0001` patch itself has no alignas/`1e-30f` hunks; those are in new kernels from `0002` |
| async H2D `enqueue_gids_h2d` / pageable bounce | PARTIALLY_UPSTREAM; residual pageable path | `engine_prefill.cpp:1383-1455` coalescing + bounce; `can_unpinned_bounce` requires `!file_backed_experts && batch >= 512` (`:1503-1504`), so `--expert-store mmap` and small batches still copy from pageable host via `memory.cu:309-348,377-450` |

## P1–P4 mapping (`SM61-029`..`SM61-032`, all `NEEDS_REBENCH`)

All target symbols absent at HEAD (`quantize_bf16_to_i8_rowwise`, `sm61_use_int8_fp8`, `is_int8`, `qsa_indexer_select_window_gemm`, `nvfp4_grouped_gate_up_tiled_q8_dp4a_sm61_kernel`, `gemv_q6_sm61_smem_batch_dp4a_kernel`, `EXTENSA_SM61_FP8_INT8`, `EXTENSA_INDEXER_GEMM`, `EXTENSA_SM61_MOE_TILED`): these are re-port/re-measure candidates, not cherry-picks.

- **SM61-029 (P1 FP8->per-row INT8 `__dp4a`)** — `Fp8Matrix` now also carries `nvfp4_gscales`/`q6_256` (`fp8_pack.hpp:40-60`), new `MxFp8Matrix` owns shared expert weights (`fp8_pack.hpp:88-102`, `weights.cpp:1517-1530`), and engine uses `shared_expert_fused_mxfp8_batch_sm61` (`gemv_sm61.cu:2810-2875`) + `gemv_mxfp8` (`gemv_fp8_bf16.cu:2294`). Re-scope the shared-expert hunk to MxFP8 or drop it; gate only on `sm61_use_int8_fp8()` and avoid `q6_256`/NVFP4 layouts. Target files: `fp8_pack.cu:82-109`, `gemm.cu:1852,2791`, `gemv_sm61.cu:907,982,1143,2723-2875,3278-3335`, `weights.cpp:411-445`, `engine_prefill.cpp:3202`; tests `test_qwen4_kernels.cpp`.
- **SM61-030 (P2 SMEM-tiled Q6 `__dp4a` + V=1 routes)** — kernels live in `gemv_sm61.cu:1694-2489`; wrappers `gemv_q6.cu:8537-8600` (still no sm61 V=1 dp4a route for `gemv_q6`), `gemv_moe_nvfp4.cu:5180-5235` (no sm61 V=1 dp4a route for `gemv_nvfp4`). `gemv_q6.cu:8585-8600`, `gemv_moe_nvfp4.cu:5197` already dispatch batch to sm61. Tests `test_qwen4_kernels.cpp:700-776,1116-1200,1346-1420,1537+`.
- **SM61-031 (P3 SGEMM sparse indexer + QSA sub-timers)** — `ops.hpp:989-1055` now has changed `select_window` signature plus new `qsa_indexer_score_fp8_prefill`/`qsa_indexer_topk_prefill`; `ops_qsa.cu:10144-10365`; sm61 `pf_f32` still loops per-sub-batch at `engine_prefill.cpp:2240,2604`, while fp8-tc path already uses new prefill functions (`:2378-2390,2501-2512`). Borrow layout changed (`off_w_extra = 64 MiB`); timers mostly superseded by `EXTENSA_QSA_SUBPROFILE` (`:1463-1465,3670-3690`). Re-port into `ops_qsa.cu`, re-measure 16K/32K.
- **SM61-032 (P4 register-tiled prefill MoE)** — grouped kernel is `nvfp4_experts_batch_grouped_q8` in `gemv_sm61.cu:2599-2710` (new signature with `zero_out, x_q8_ready, num_unique_dev, gate_softcap, up_softcap`; no `max_cnt` yet); declaration `gemv.hpp:583-610`. Engine now has a single `launch_moe_wave` lambda (`engine_prefill.cpp:3200-3265`); old split resident/miss loops no longer exist; derive `max_cnt` from `w.nu`/`h_all_ucnt[w.u0+u]`. MoE timers partly replaced by `EXTENSA_MOE_SUBPROFILE` (`:1446-1447`).

## Routing table

| ID | Target Repo | patch_target | disposition | Proposed PR/Issue slug | Priority | Dedup status | Blocker |
|---|---|---|---|---|---|---|---|
| `SM61-026` | `dialectmaterial/extensa` | root | `PR_DIRECT` (reduced residual P0 scope) | `extensa-deferred-tail-slot-restore-hardening` | P0 | LIVE_VERIFIED PASS | Residual P0 only: line 588 flush, zombie top-up/cursor rewind, non-seed detach-first, copy-failure map/heap consistency, cross-chunk `prompt_hits`, mmap/batch<512 pageable bounce; baseline `extensa-test` failures (`run_prefill_misses` vs `run_grouped_misses`, `pa.is_partially_pinned()`) must be isolated/resolved before PR |
| `SM61-027` | `dialectmaterial/extensa` | root | `PR_DIRECT` (residual guards only; 7/13 ops superseded by BF16 fallbacks) | `extensa-dense-bf16-batched-guards` | P0 | LIVE_VERIFIED PASS | 6 unguarded batched ops + `forward_batch`/`speculative_step` guards; rewrite P0 test without reject assertions for fallback ops; same baseline `extensa-test` blocker |
| `SM61-028` | `dialectmaterial/extensa` | root | `ALREADY_UPSTREAM` | none (optional test-only follow-up `extensa-p0-guard-tests`) | P0 | LIVE_VERIFIED PASS | Code already upstream (`engine_prefill.cpp:134`, `gemv_sm61.cu:2638`, alignas/subnormal guards, scratch reset); only P0 tests absent; do not resubmit production hunks |
| `SM61-029` | `dialectmaterial/extensa` | root | `NEEDS_REBENCH` | `extensa-sm61-fp8-int8-dp4a` | P1 | LIVE_VERIFIED PASS | Layout changed to MxFP8/`Fp8Matrix` variants; re-port to `gemv_sm61.cu`/`gemm.cu`/`fp8_pack.cu`; post-x16 paired A/B/B/A on sm_61; KLD <= 0.025; sm_75..120a bit-identical; baseline test blocker |
| `SM61-030` | `dialectmaterial/extensa` | root | `NEEDS_REBENCH` | `extensa-sm61-q6-smem-dp4a` | P1 | LIVE_VERIFIED PASS | Kernels/dispatch moved (`gemv_sm61.cu:1694-2489`, `gemv_q6.cu`, `gemv_moe_nvfp4.cu`); re-port + re-measure; sm_75..120a untouched; baseline test blocker |
| `SM61-031` | `dialectmaterial/extensa` | root | `NEEDS_REBENCH` | `extensa-qsa-indexer-sgemm` | P1 | LIVE_VERIFIED PASS | `ops_qsa.cu` refactored (`select_window` signature changed; `score_fp8_prefill`/`topk_prefill` exist); re-port into `ops_qsa.cu` + re-measure 16K/32K; baseline test blocker |
| `SM61-032` | `dialectmaterial/extensa` | root | `NEEDS_REBENCH` | `extensa-sm61-tiled-prefill-moe` | P1 | LIVE_VERIFIED PASS | Grouped kernel moved to `gemv_sm61.cu:2599`; engine has one `launch_moe_wave`; old +3.1% moe/+0.6% prefill gain needs re-measure; resolve baseline `extensa-test` panic before PR |

Explicitly excluded: `SM61-033` (`0003-p5a-negative.patch`, slower negative result; `KEEP_LOCAL`) and `SM61-034` (`pr1411-gdn-cudagraph-mtp.patch`, noisy/no clear gain; `KEEP_LOCAL`).

## Non-Pascal risk (`sm_75`, `sm_86`, `sm_89`, `sm_120a`)

- `SM61-026`: low; host-side state/error paths only, no kernel changes. Verify happy-path deferred prompt seed unchanged on sm_120a.
- `SM61-027`: low; guards are cross-arch (same null packed pointers on sm_75..sm_120a under `EXTENSA_DENSE_BF16=1`).
- `SM61-028`: none (already upstream).
- `SM61-029`: medium-high; `Fp8Matrix` is shared layout. Gate packing on `sm61_use_int8_fp8()` (`major==6 && minor==1` + `EXTENSA_SM61_FP8_INT8=0` escape); do not touch `MxFp8Matrix`/NVFP4/FP8-TC used on sm_80+; verify KLD <= 0.025 or bit-identical on sm_75/sm_86/sm_89/sm_120a.
- `SM61-030`: medium; new SMEM kernels stay in `gemv_sm61.cu`, dispatch gated behind `detail::sm61_device()` / `blas_.is_sm61()`; non-sm61 paths byte-for-byte unchanged.
- `SM61-031`: medium; new `qsa_indexer_select_window_gemm` in `ops_qsa.cu` called only on sm61 `pf_f32` branch; keep fallback when scratch < 4 MiB or shape mismatch; verify sm_120a prefill and `test_prefill_qsa_gdn_v4` unchanged.
- `SM61-032`: low-medium; tiled kernel inside `gemv_sm61.cu` invoked only from sm61 `nvfp4_experts_batch_grouped_q8`; gate `EXTENSA_SM61_MOE_TILED` + `sm61_device`; do not alter head-7x scheduler/grouped NVFP4 path on sm_120a; parity `rel < 5.9e-7` target.

## Minimal patch plan for PR_DIRECT P0 items

### PR A — `extensa-deferred-tail-slot-restore-hardening` (`SM61-026` residual)

- `include/extensa/models/qwen4_moe/engine.hpp`: add `std::vector<float> deferred_prompt_hits_;` next to `deferred_active_slots_` (~`:966-967`); declare `pick_restore_candidates(...)`.
- `src/models/qwen4_moe/engine_prefill.cpp`:
  - `:588`: wrap early return with `flush_ignore()`.
  - Replace local `prompt_hits` (`:800`) with `deferred_prompt_hits_` sized to expert count; accumulate across chunks in hit loops (`:2867,2920,2972,3029,3117`); clear in flush branches (`:436-438,453-455`), release (`engine_init.cpp:168`), reset (`engine_init.cpp:2074-2076`), and after successful restore in both paths.
  - Add `pick_restore_candidates` preserving `!w_->is_expert_cpu_only(g)` filter (`:888`); `top_up_zero_score=false` for cold fill, `true` for full-cache refill; rewind `free_slot_cursor_` when cursor exhausted and refill possible (local hunk `@4494`).
  - Both restore paths (`:803-960`, `:3440-3622`): non-seed restore detaches tail gids from both maps before H2D and reattaches only after successful copy+sync; on failure set `device_expert_map_dirty_ = true`, call `heap_rebuild()`, return false. On fill/refill copy failure (`:920-921,950-951`, overlap-2 `:3570-3592`), roll back/detach failed slots and rebuild heap; move `deferred_active_slots_ = 0xFFFFFFFFu` after successful copy+sync or roll back deterministically.
  - Pageable H2D residual: add bounce path for `!w_->pinned_experts.is_pinned()` (or extend `can_unpinned_bounce` for mmap / small batch) using pinned bounce ring; keep pageable/mmap correctness (`memory.cu:309-348,377-450`).
- Tests: port `test_p0_pick_restore_candidates_no_zombie` to `tests/test_qwen4_phases.cpp`/`test_qwen4_kernels.cpp` + registration in `tests/test_main.cpp`; optional grouped-q8 shape test with current signature.

### PR B — `extensa-dense-bf16-batched-guards` (`SM61-027` residual)

- `src/ops/gemv_q6.cu:8843,8902,8950,9314`: reject cleanly when packed Q6 weights are absent under `EXTENSA_DENSE_BF16=1` (`bf16_ref != nullptr` / null `blocks` / null `data`), including `hc_read_fused_q6_fp8_batch` (`down.bf16_ref || down.blocks == nullptr || up.bf16_ref || up.data == nullptr`).
- `src/ops/gemv_fp8_bf16.cu:2079,2254`: same clean rejects for `hc_read_fused_fp8_batch` and `shared_expert_fused_fp8_batch` (leave MxFP8 fallback intact).
- `src/models/qwen4_moe/engine_prefill.cpp:3700-3712`: `forward_batch` routes to per-token `forward_token` when `w_->lm_head.bf16_ref != nullptr` (local hunk `@5389`); apply to second batched entry as well.
- `src/models/qwen4_moe/engine_decode.cpp:2760-2776`: `speculative_step` early reject when `lm_head.bf16_ref != nullptr` with actionable error; guard `run_hyper_conn_read_batch` (`:647`) or rely on reject.
- Tests: rewrite `test_p0_bf16_ref_batched_guards` asserting clean rejection for the 6 remaining ops plus `forward_batch`/`speculative_step`; do not add reject assertions for the 7 ops that now fall back to BF16.

## Verification plan

- Build: `python3 configure.py --models=qwen4_moe --cuda-arch=61 && ninja`; also compile-check `--cuda-arch=75` and `--cuda-arch=120a` (per README/ROADMAP clean compile); Windows configure check if available.
- Unit tests: `./build/extensa-test` on sm_61 and sm_120a. Pre-existing baseline failures observed in `REBASE_NOTES` (`tests/test_qwen4_phases.cpp:5046-5117` `run_prefill_misses` vs `run_grouped_misses`; `:4439-4590` `pa.is_partially_pinned()`) are host/tolerance-dependent and must be isolated on clean HEAD before claiming green; do not fold test-only workarounds into P0 patch.
- Dense-BF16 check: targeted guard tests, `EXTENSA_DENSE_BF16=1 ./build/extensa dump-logits/generate`, confirm clean error with `--dflash`/batched path instead of device fault; prefill BF16 fallback (`engine_prefill.cpp:1025,1241-1280`) unchanged.
- P0 runtime hardening: abort mid-prefill (>4.5K prompt), immediate follow-up request; verify tail slots restored, root error preserved plus restore failure appended, `--idle-sleep` wake reset flush, `--expert-store mmap` partial-pin no host-blocking H2D.
- Paired A/B/B/A: `tools/bench_ab.py` with `--aa` noise floor, `--min-gain-ms`, interleaved `A/B/B/A`, idle post-x16. sm_61 fixed 418-token prompt (`--ctx 131072 --max-tokens 224 --temp 0 --profile`) and 16K/32K; report prefill/decode and phase timings; sm_120a same paired runs for perf candidates, KLD <= 0.025 or bit-exactness. Do not claim old gains without fresh paired runs.
