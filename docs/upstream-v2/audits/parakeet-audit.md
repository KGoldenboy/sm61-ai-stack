# parakeet.cpp Audit — Scope D (`SM61-040`..`SM61-046`)

Live mirrors: parent `.upstream-cache/parakeet.cpp` at HEAD `01abde80dd018570f7590bf59fcb46a495e8c0c2` (`master`, MIT); submodule `.upstream-cache/parakeet.cpp/third_party/ggml` at `e705c5fed490514458bdd2eaddc43bd098fcce9b` (`ggml` v0.13.0, MIT). Local patch base `patches/parakeet/BASE_COMMIT.txt` = `2eac2e7`.

Patch apply checks at HEAD: `0000` applies clean to `third_party/ggml`; `0001`, `0002`, `0003` apply clean to parent; `0004` fails standalone (`src/conformer.cpp:39` depends on `0001`; `src/mel.cpp:35` already upstream).

Policy: upstream `AGENTS.md` preserves persistent `ggml_gallocr`, zero-copy weights, backend pool opt-in (A/B proof required before default changes); AI commits need `Assisted-by: AGENT_NAME:MODEL_VERSION [TOOL1] [TOOL2]`, no `Co-Authored-By`, human `Signed-off-by`. Tests: `cmake -B build -DPARAKEET_BUILD_TESTS=ON -DGGML_NATIVE=OFF && cmake --build build -j`; `ctest --test-dir build --output-on-failure -LE model`; model tests use `PARAKEET_TEST_*` env vars and skip 77 when absent. GPU backends are not exercised in CI. `third_party/ggml` is pinned v0.13.0 and CMake applies `third_party/ggml-patches` in-tree; submodule patches separated from root and record base SHA.

## `gh` live cross-check (read-only, 2026-12-20; pages 1-2 enumerated, 126 entries, no API error)

- **PR #121** OPEN, `mel: fix use-after-free of the window tensor on device backends`, base `2eac2e7`, identical diff to `0004` mel hunk. **Already fixed in HEAD** by commit `8a27154` (`src/mel.cpp:42` `const int wlen = (int)w->ne[0];` before `:43` `pk::weight_to_host_f32(...)`). Stale duplicate; drop mel hunk.
- **PR #46** OPEN, `perf(decode): replayable transducer CUDA graphs (per-step + batched)` — overlaps `SM61-044` GPU decode performance; coordinate, do not duplicate.
- **PR #102** OPEN, `perf: faster GPU decode ...` (conformer/relpos/tdt/mel_gpu) — adjacent GPU decode perf; coordinate.
- **Issue #101** OPEN, Vulkan batched encoder rel-pos matmul on CPU (`ne3` broadcast rejected) — relevant to batching/Vulkan fallback.
- **Issue #126** OPEN, CUDA graphs disabled due to GPU architecture on pre-Ampere — relevant to custom ops/sm_70+ graphs.
- **Issue #51** OPEN, CUDA 12 / sm70 release tracking; PR #52 (cuda12/linux release images) MERGED 2026-07-29. Release workflow `.github/workflows/release.yml:94-99,146-175` uses CUDA 12.9 with empty `CUDA_ARCHS`, so ggml default arch list includes `50-virtual 61-virtual 70-virtual ...` (`third_party/ggml/src/ggml-cuda/CMakeLists.txt:27-56`).
- No live PR/issue implements `pk-conformer-sm61` or `pk-tdt-sm61` custom kernels or fused glue. `ggml-org/ggml` upstream duplicate search for custom dispatch was not exhaustive; mark that part `UNVERIFIED_OFFLINE`.

## Hunk audit and routing recommendations

### `SM61-040` — `PATTERN` custom-op dispatch + profiler (`third_party/ggml`)

`0000-ggml-cuda-dispatch-profile.patch` lines 5-22 (`ggml-cuda.cu` include + `case GGML_OP_CUSTOM: pk_cuda_compute_custom`) and 126-134 (`ggml_backend_cuda_device_supports_op` `pk_cuda_is_custom_op`) are the functional dispatch hunks. Lines 23-123 (`GGML_CUDA_OP_PROFILE`, `op_prof_rec`, `op_prof_enabled`, `op_prof_dump`, graph evaluation profiler hooks) are **debug instrumentation to strip completely** (`SM61-005`/`SM61-057` exclusions). `pk_cuda_compute_custom` currently lives inside `pk-conformer-sm61.cu` (line 1514-1532) and dispatches both conformer and TDT kernels; split symbols carefully or combine with 041/042 in coordinated submodule PR.

### `SM61-041` — `pk-conformer-sm61` kernels (`third_party/ggml`)

New files `third_party/ggml/src/ggml-cuda/pk-conformer-sm61.{cu,cuh}` (`0000:135-1546`) absent at HEAD; CMake globs `*.cu`/`*.cuh` automatically (`CMakeLists.txt:102-105`). Contains conv/relpos attention v1 + experimental v2/W34B path (`0000:659-972`, regressed WER 6.22% -> 7.25%, not default), glue kernels (`:1211-1437`: layernorm/bias-silu/bias-half-add), SGEMM attention launcher, dispatch. Strip `PK_DEBUG_V`/`debug_v`, W34B v2 path. Verify sm_61 0-stack/0-spill and sm_70+ compile; no direct `__dp4a` in this file but uses `__shfl_*` and launch bounds. Glue ops required by `SM61-046`.

### `SM61-042` — `pk-tdt-sm61` kernel (`third_party/ggml`)

New files `third_party/ggml/src/ggml-cuda/pk-tdt-sm61.{cu,cuh}` (`0000:1547-2260`) absent at HEAD. Uses unguarded `__dp4a` at `0000:1641-1645,1665` and `__shfl_*`; cooperative launch (`cudaDevAttrCooperativeLaunch` + `cudaLaunchCooperativeKernel` at `:2176-2245`, `grid.sync()` multiple sites) with `kMaxCtas=80` and `kMaxBatch=4`; 0-spill claim self-reported only. **CUDA 12 release build risk:** default arch list includes `50-virtual`, where `__dp4a` is unavailable; use `ggml_cuda_dp4a` wrapper or `#if __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A`. Verify HIP/ROCm (`GGML_HIP` shares ggml-cuda sources), graphs (`GGML_CUDA_GRAPHS` forced ON for CUDA at `CMakeLists.txt:32-34`), ptxas `0 stack / 0 spill` across sm_61/sm_70/sm_75/sm_80/sm_86/sm_89/sm_90/sm_120a. No compiled/GPU verification was run in this read-only audit: `UNVERIFIED_OFFLINE`.

### `SM61-043` — `0001-fused-conformer.patch` (root)

Applies clean to HEAD; absent upstream. Includes `common.hpp` profiler helpers (`PARAKEET_PROFILE`, `profile_enabled`, `profile_ms_since`, `0001:5-29`) — strip. Functional hunks: `conformer.cpp` fused conv/pwconv + guards (`:30-280`), `graph_builder.hpp` `alloc_i32` (`:281-305`), `joint.hpp` `loader()` accessor (`:307-319`), `model_loader.cpp` Q8 pwconv/Q8 TDT/BN fold/split blobs (`:320-621`), `relpos_attention.cpp` fused relpos attention custom op (`:622-700`). **Guard flaw:** uses `use_fused_conv_gpu() && !pk::active_backend_is_cpu()` / `use_fused_attn_gpu() && !pk::active_backend_is_cpu()` (`0001:86,193,661,685`), so Metal/Vulkan emit CUDA-only custom op; unsupported op falls to CPU scheduler and throws via `pk_conv_fused_cpu_abort`. Must gate on explicit CUDA backend (or opt-in CUDA predicate), not `!active_backend_is_cpu()`. Preserve CPU early return (`model_loader.cpp:99-116`). Custom kernels live in `third_party/ggml` (`SM61-041`); root PR must coordinate with submodule patch. W3.5 parity self-reported 99.9886% char / 99.86% word (not bit-exact); re-measure WER/RTF on HEAD before PR.

### `SM61-044` — `0002-coop-tdt-batch.patch` (root)

Applies clean to HEAD; not upstream. `src/model.cpp` hunks (`0002:1-81`) are entirely `PARAKEET_PROFILE` instrumentation — strip. `src/tdt.cpp` (`:83-180`) contains profiler timers plus hook `try_gpu_transducer_greedy_batch(...)`; `src/transducer_batch.cpp` (`:182-340`) adds include/early hook plus GPU helper (`use_gpu_tdt()`, `PARAKEET_NO_GPU_TDT`, `kMaxSlice=4`, custom op `pk_tdt_greedy_q8`, `run_graph`). **Overlap with upstream `docs/batching.md`:** upstream already ships batching APIs (`Model::transcribe_16k_batch` `src/model.cpp:624-681`, `transcribe_16k_batch_with_timestamps` `:829-891`, C-API `parakeet_capi.h:170-192,387-398`) and `transducer_greedy_batch` already called at `src/model.cpp:666,812,871`; this patch accelerates the existing batched decoder, not a duplicate API feature. Must preserve CPU bit-exact / GPU tolerance contract in `docs/batching.md:5`; guard `try_gpu_transducer_greedy_batch` on explicit CUDA backend (currently only `current_route() != nullptr || active_backend_is_cpu()` at `0002:235`, breaking Metal/Vulkan); verify B=1..16 including `kMaxSlice=4` slicing and fallback `ids/toks`/`enc_proj`; coordinate open #46 and #101.

### `SM61-045` — `0003-bench-tests.patch` (root)

Adds three executables in `tests/CMakeLists.txt` (`bench_encoder_blocks`, `bench_mmq_q8`, `bench_attn_parity`) not registered as ctest. `bench_attn_parity.cpp:89-90` has `PK_DUMP_ONLY` debug branch and empty abort callback; `bench_encoder_blocks.cpp:165-176` assumes GPU mel; `bench_mmq_q8.cpp` prints timings only with no assertions. Do not bundle with kernel/perf PRs; strip debug and keep local or separate optional dev-tool PR if reduced to portable tools.

### `SM61-046` — `0004-sm61-glue-mel-fix.patch` (root, P0 guard requirement)

Fails standalone at `src/conformer.cpp:39` (depends on `0001` fused conv) and `src/mel.cpp:35` (already upstream). **Mel hunk already upstream** (`8a27154`; `src/mel.cpp:42-43`; PR #121 stale duplicate) — drop. Conformer fused-glue hunks (`0004:4-167`) add `use_fused_glue_gpu`, fused layernorm/bias-silu/bias-half-add custom ops and `fmaf(0.5f, v + bv, res)`, with same non-CUDA GPU guard flaw (`!pk::active_backend_is_cpu()` at `:25,99`); parity self-reported 99.9886% char / 99.86% word, not bit-exact. No standalone HEAD guard patch exists; glue feature depends on `SM61-043`+`SM61-041`. P0 requirement is: if glue ships, gate on explicit CUDA backend, preserve CPU/Metal/Vulkan fallback, and verify parity/opt-in policy.

## Routing table

| ID | Target Repo | patch_target | disposition | Proposed PR/Issue slug | Priority | Dedup status | Blocker |
|---|---|---|---|---|---|---|---|
| `SM61-040` | `mudler/parakeet.cpp` (ggml submodule) | third_party/ggml | `ISSUE_FIRST` (dispatch only; strip profiler) | `parakeet-ggml-cuda-custom-op-dispatch` | P1 | No live parakeet duplicate; ggml upstream search `UNVERIFIED_OFFLINE` | Strip `GGML_CUDA_OP_PROFILE`/`op_prof_*`; coordinate dispatch symbol ownership with `SM61-041`/`042` and submodule base `e705c5f` |
| `SM61-041` | `mudler/parakeet.cpp` (ggml submodule) | third_party/ggml | `PR_DIRECT` | `parakeet-ggml-conformer-sm61-kernels` | P1 | No live duplicate; #102 adjacent GPU decode perf | Strip `PK_DEBUG_V`, W34B v2; move/coordinate shared dispatch; verify sm_61 0-stack/0-spill and sm_70+ compile; no GPU CI; parent guard fixes in `SM61-043` |
| `SM61-042` | `mudler/parakeet.cpp` (ggml submodule) | third_party/ggml | `PR_DIRECT` | `parakeet-ggml-tdt-sm61-kernel` | P1 | No live duplicate; coordinate #46 | Guard raw `__dp4a` for CUDA 12 default `50-virtual`; verify cooperative launch/grid sync on sm_70+/graphs; HIP unverified; ptxas/GPU evidence required |
| `SM61-043` | `mudler/parakeet.cpp` | root | `PR_DIRECT` | `parakeet-cuda-fused-conformer` | P1 | No live duplicate; #102 adjacent; `docs/batching.md` not touched | Strip `PARAKEET_PROFILE`; replace `!active_backend_is_cpu()` guards with explicit CUDA gate or fallback; scope Q8 pwconv/TDT to CUDA/opt-in; preserve CPU/Metal/Vulkan; depends `SM61-041`; re-measure WER/RTF |
| `SM61-044` | `mudler/parakeet.cpp` | root | `PR_DIRECT` | `parakeet-cuda-coop-tdt-batch` | P1 | Overlap with upstream `docs/batching.md` / `transcribe_16k_batch`: complementary acceleration, not duplicate; coordinate #46/#101 | Strip `PARAKEET_PROFILE` (`0002:1-180`); CUDA-only guard; preserve fallback; verify B=1..16 parity vs CPU/upstream batch; `kMaxSlice=4`; no GPU CI; depends `SM61-042`/`043` |
| `SM61-045` | `mudler/parakeet.cpp` | root | `PR_DIRECT` (optional dev-tool split) or keep local | `parakeet-sm61-dev-bench-tools` | P2 | No live duplicate; not a batching PR | No ctest assertions; strip `PK_DUMP_ONLY`, empty callback; `bench_encoder_blocks` assumes GPU mel; must compile CPU/Metal/Vulkan or drop from pack |
| `SM61-046` | `mudler/parakeet.cpp` | root | `ISSUE_FIRST` (P0 guard requirement; mel `ALREADY_UPSTREAM`) | `parakeet-cuda-sm61-fused-glue-guard` (glue folds into `SM61-043` if accepted) | P0 | Mel hunk `ALREADY_UPSTREAM` (`8a27154`; #121 stale dup); no duplicate glue feature | `0004` fails standalone; drop mel hunk; guard fix cannot patch HEAD alone; glue needs `SM61-043` + `SM61-041`; explicit CUDA gate + parity/opt-in required |

## Minimal patch/test plan

1. `SM61-040`: minimal `third_party/ggml` dispatch-only patch from `0000:5-22,126-134` with all profiler hunks removed; verify there is zero `GGML_CUDA_OP_PROFILE` text; combine symbol definitions with `SM61-041/042` or use a shared dispatch unit.
2. `SM61-041`: isolate `pk-conformer-sm61.{cu,cuh}` from `0000:135-1546`; strip debug/W34B v2; keep glue kernels for `SM61-046`; ptxas verify sm_61 and sm_70+ 0 stack/0 spill; build CPU and non-CUDA backends unaffected.
3. `SM61-042`: isolate `pk-tdt-sm61.{cu,cuh}` from `0000:1547-2260`; wrap `__dp4a` with `GGML_CUDA_CC_DP4A` guard; verify CUDA 12 default arch build, explicit `61-real` + `70-real;90-real`, cooperative launch under graphs; GPU parity B=1/4/16 vs CPU oracle; HIP build.
4. `SM61-043`: root fused conformer patch from `0001` stripped of profiler; explicit CUDA gate predicate; scope Q8 prep to CUDA/opt-in; keep CPU early return; compile CPU/Metal/Vulkan/CUDA; run model-independent and model tests; A/B WER/RTF with opt-outs (`PARAKEET_NO_FUSED_CONV`, `PARAKEET_NO_FUSED_ATTN`, `PARAKEET_NO_Q8_PWCONV`, `PARAKEET_NO_Q8_TDT`).
5. `SM61-044`: root coop TDT batch patch from `0002` stripped of `model.cpp` profiler and TDT timers; explicit CUDA gate; preserve fallback; verify `test_transducer_greedy_batch`, `test_transducer_greedy_batch_rnnt`, `test_exact_batch`, `test_capi_batch`, `test_capi_batch_json`, `test_transcribe_batch_ts`; WER/RTF vs upstream generic GPU batch and CPU.
6. `SM61-045`: optional separate dev-tool patch from `0003`; strip `PK_DUMP_ONLY` and empty abort; ensure CPU compile; do not add as ctest unless converted to real skip-77 tests.
7. `SM61-046`: no standalone code patch. Document mel already upstream (`src/mel.cpp:42-43`), drop mel hunk; for glue guard, fix predicate to explicit CUDA and fold into `SM61-043` only after `SM61-041` accepted; add parity/opt-in evidence.

Common verification gates:

```sh
cmake -B build -DPARAKEET_BUILD_TESTS=ON -DGGML_NATIVE=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure -LE model
# model-dependent (skip 77 if absent)
PARAKEET_TEST_GGUF=/tmp/parakeet.gguf PARAKEET_TEST_BASELINE=/tmp/baseline.gguf \
PARAKEET_TEST_BASELINE_SPEECH=/tmp/baseline_speech.gguf \
  ctest --test-dir build --output-on-failure
# zero debug/profiler gate on packaged files (must print no matches)
! grep -R -n -E 'GGML_CUDA_OP_PROFILE|op_prof_|PK_DEBUG_V|PK_DUMP_ONLY|PARAKEET_PROFILE|PARAKEET_ATTN_W34B' upstream-prs-v2/parakeet
```

CUDA/PTX gates (not run in this read-only audit; `UNVERIFIED_OFFLINE`): build with `-DPARAKEET_GGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61-real`, then `70-real;80-real;86-real;89-real;90-real;120a-real`; inspect ptxas `-v`/`cuobjdump` for 0 stack/0 spill; build with METAL/VULKAN/HIP; test model reference transcript on `tests/fixtures/speech.wav`: `Well, I don't wish to see it any more, observed Phoebe, turning away her eyes. It is certainly very like the old portrait.` No self-reported numbers from `docs/ASR.md` count as validation until rerun on HEAD.
