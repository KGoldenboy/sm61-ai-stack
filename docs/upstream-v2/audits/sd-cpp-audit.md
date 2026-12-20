# stable-diffusion.cpp Audit — Scope C (`SM61-056`, `SM61-058`..`SM61-060`, `SM61-062`, `SM61-063`)

Live mirrors: parent `.upstream-cache/stable-diffusion.cpp` at HEAD `3bde50d5f0dc2b148b37b8bd154fb72930a9beb8` (`master`, MIT); submodule `.upstream-cache/stable-diffusion.cpp/ggml` at `a40bdf1511f543cf722e34be2378e80351c90835` (detached, MIT). `gh` live status: **OK/online read-only** on 2026-12-20 (no rate limit).

## Patch applicability at HEAD (read-only checks)

| Local patch | Target | Result |
|---|---|---|
| `patches/sd.cpp/ttv-cumulative.patch` | root | FAIL exit 1 (stale base `f036d77`; fails `CMakeLists.txt:27`, `registration.cu:28`, `ggml_extend.cpp:1`, `ffmpeg.cpp:181`) |
| `patches/sd.cpp/bb5af6a-head...` -> `patches/sd.cpp/head-bb5af6a/ttv-head-cumulative.patch` | root | exit 0 at parent HEAD; still contains excluded `op_prof.h` / `SD_I8_DEBUG` / `SD_PROFILE_OPS` (must strip) |
| `patches/sd.cpp/ttv-ggml-cumulative.patch` | ggml | exit 0 at `ggml` HEAD; still contains excluded `SM61-061` graph hunks, `SD_PROFILE_OPS`, `SD_PROFILE_CONV3D`, debug env code (must strip) |

Policy: `CONTRIBUTING.md:175` forbids PRs updating `ggml`; `AGENTS.md:30` agents must not modify `ggml/` unless necessary; `ggml/CONTRIBUTING.md:1-3` routes core `ggml` changes to `llama.cpp`. Parent vs submodule separation is mandatory.

## Parent-repo vs ggml-submodule hunk split

### Parent (`patch_target: root`)

- `src/core/cuda/CMakeLists.txt`: keep `i8_gemm_sm61.cu`, `SD_CUDA_I8_SM61` define on `int8_cuda.cu`, `--use_fast_math`; **strip** `sage_attention_sm61.cu` additions and `-Xptxas;-v`.
- `src/core/cuda/i8_gemm_sm61.cu` + `.h`: absent at HEAD; keep root `sm61` `__dp4a` GEMM (`SM61-056`). Fix anonymous namespace to static/named namespace (`CONTRIBUTING.md:138-140`); wrap raw `__dp4a` with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610` (default CUDA <13 arch list includes `50-virtual` at `ggml/src/ggml-cuda/CMakeLists.txt:44`); preserve `#if !defined(SD_CUDA_VENDOR_HIP) && !defined(SD_CUDA_VENDOR_MUSA)`.
- `src/core/cuda/int8.cu`: keep Plan/execute sm61 dispatch, `use_sm61`, aligned gates, fused GEMM state, epilogue conditions; **strip** `op_prof` includes/scopes and `SD_I8_DEBUG` prints.
- `src/core/ggml_extend_backend.cpp` + `.h` and `src/core/ggml_extend.cpp` direct-conv2d eligibility: root companion for `SM61-059`, applies at HEAD (`ggml_extend_backend.cpp:756-768`, `ggml_extend.cpp:471-475`), but **blocked until ggml Winograd/SIMT lands**; keep `#ifdef SD_USE_CUDA` and non-CUDA fallback unchanged. Strip debug/profiler hunks from `ggml_extend.cpp`.
- In head patch, `src/core/cuda/registration.cu`, `requantize.cu` contain only excluded sage/debug hunks; `src/dgl/ops/ffmpeg.cpp` hunk is already upstream (`SM61-062`). Drop `op_prof.h` (`SM61-057`), `sage_attention_sm61.cu` (1.66x slower draft), `SM61-061` graph hunks, and `patches/sd.cpp/archive/` (`SM61-064`).

### `ggml` submodule (`patch_target: ggml`, route to `ggml-org/llama.cpp`)

- `src/ggml-cuda/conv3d.cu`: Winograd Conv3D `SM61-058`; strip `SD_PROFILE_CONV3D` print at patch lines 508-518; keep `!GGML_USE_HIP && !GGML_USE_MUSA` guards.
- `src/ggml-cuda/conv2d.cu`: Pascal Winograd/SIMT `SM61-059`; note matrix said `use_simt` already upstream but at HEAD `conv2d.cu:376-389` `use_simt` does **not** include Pascal yet; `common.cuh:399-405` `ggml_cuda_i8_blas_available` also lacks Pascal and remains required. Preserve `!GGML_USE_HIP && !GGML_USE_MUSA` guards.
- `src/ggml-cuda/fattn-sm61-i8.cuh` + `fattn.cu`: maskless FP32 attention `SM61-060`; add `__CUDA_ARCH__ >= 610` guard on raw `__dp4a` (default `50-virtual`); strip `SD_SM61_FA2_DEBUG`; preserve HIP/MUSA guards.
- `src/ggml-cuda/ggml-cuda.cu`: only `SM61-061` graph hunks + `SD_PROFILE_OPS`/`cuda_native_prof`; **drop entirely** (duplicate open `ggml-org/llama.cpp#27721`; profiler excluded).

## Item classification

| ID | Status at HEAD | Evidence / blockers | Disposition |
|---|---|---|---|
| `SM61-056` | `i8_gemm_sm61.*` absent; `int8.cu` still has generic Plan/`use_blas`/CUTLASS/`run_i8_dot` (`int8.cu:786-789,842,1184-1256`); non-CUTLASS local build uses `-DSD_CUDA_CUTLASS_PATH=""` | Strip `sage_attention_sm61.cu`, `registration.cu`, `op_prof.h`, `requantize.cu`, `SD_I8_DEBUG`, `SD_PROFILE_OPS`, `-Xptxas;-v`; rebase from `head-bb5af6a/ttv-head-cumulative.patch`; add arch guard, style (no anonymous namespace) | `PR_DIRECT` (root); slug `sd-cuda-sm61-i8-gemm`; priority P1; dedup PASS (existing #2435/#2452/#2524/#2547 are other INT8 paths; #611 unrelated) |
| `SM61-058` | No Winograd in `ggml/src/ggml-cuda`; `conv3d.cu:300-348` uses MMA else SIMT GEMM; `use_blas` false on sm_61 (`common.cuh:338-339`) | Strip `SD_PROFILE_CONV3D`; keep guards; opt-in/gating policy for new algorithm. Fits sd.cpp TTV VAE better (`docs/TTI_TTV.md:88-89`: VAE 33f 70.8 -> 38.7 s, Conv3D 48.3 -> 16.1 s, PSNR 56.17 dB, SSIM 0.99950) but is core `ggml` code | `ISSUE_FIRST` (ggml route / secondary cross-check); slug `llama-cuda-winograd-conv3d-sm61`; P2; dedup PASS (no open llama.cpp duplicate; #611 closed CPU-only) |
| `SM61-059` | `conv2d.cu:376-389` has `use_simt` but no Pascal clause; `common.cuh:399-405` no Pascal `i8_blas`; no Winograd | ggml patch: `conv2d.cu` + `common.cuh`; root companion `ggml_extend_backend.cpp/.h` + `ggml_extend.cpp` eligible `>= 610` direct path is blocked until ggml pin updates | `ISSUE_FIRST` (ggml route / secondary cross-check); slug `llama-cuda-winograd-conv2d-sm61`; P2; dedup PASS (#611 closed CPU; PR #2529 closed not merged; no open CUDA sm_61 duplicate). Root companion `BLOCKED_ON_GGML` |
| `SM61-060` | No `fattn-sm61-i8.cuh`; `fattn.cu:1-6,832-847` no sm61 hook; `ggml-cuda.cu` hunks are `SM61-061`/profiler only | Maskless/non-causal FP32 attention fits diffusion; opt-in `SD_SM61_FA2=1`, rollback `SD_DISABLE_SM61_FA2=1`; strip `SD_SM61_FA2_DEBUG`; add arch guard; coordinate | `ISSUE_FIRST` (ggml route / secondary cross-check); slug `llama-cuda-fa2-pascal-int8`; P2; dedup **FAIL** open `llama.cpp#34201`, `#34930`, issue `#34204`; do not duplicate |
| `SM61-061` | Pascal CUDA graphs dup of open `ggml-org/llama.cpp#27721` | `ggml-cuda.cu:5766,5891` graph gates; drop graph hunks | `KEEP_LOCAL`/drop; no upstream PR |
| `SM61-062` | **ALREADY_UPSTREAM** via merged PR #2616 (`bb5af6a8ae0eb55b76586a1b0874e11dfdd701b3`, 2026-12-14) | `src/dgl/ops/ffmpeg.cpp:202` uses `-fps_mode cfr`; `:207-216` catches `Unrecognized option 'fps_mode'` and falls back to `-vsync 1`; `:197-200` `-vf fps=...`. Local hunk is stale and fails apply at `:181` | `ALREADY_UPSTREAM`; drop local hunk; no PR |
| `SM61-063` | `head-bb5af6a` snapshot applies clean at parent HEAD; delta = root subset `i8_gemm_sm61`+`int8.cu` (`SM61-056`) plus `SM61-059` root eligibility; no `sage`/ffmpeg/ggml bump; still contains `op_prof`/debug | Local `bb5af6a` measurement neutral except ideogram (`docs/TTI_SM61.md:86-93`; `docs/REJECTED.md:93`) | `KEEP_LOCAL` / folded into `SM61-056` root patch and blocked `SM61-059` companion; no separate PR |

## Live `#611` and recent PR/issue cross-check

- Issue `#611` (`Implement Winograd as a replacement for ggml_conv_2d`) is **CLOSED** (2025-03-01, completed), CPU-only discussion referencing `SealAILab/stable-diffusion-cpp` and `ggml-org/ggml#971`; not an open duplicate/blocker for CUDA sm_61 Winograd.
- Merged: PR #2616 (`fps_mode` + legacy fallback), #2547 (CUDA INT8 attention Turing+ with masks), #2663 (SageAttention3 NVFP4).
- Closed: PR #2529 (CPU Winograd F(2x2,3x3), not merged).
- Open: PR #2661 (SeedVR2 single-frame VAE 2D conv reshape); issue #2543 (WebM FFmpeg error, unrelated).
- llama.cpp open: PR #34201 (int8 K.Q FA tile Pascal), PR #34930 (DP4A BFP MUL_MAT + FA Pascal), issue #34204 (research int8 FA Pascal), PR #27721 (Pascal CUDA graphs = `SM61-061` dup).

## Routing table

| ID | Target Repo | patch_target | disposition | Proposed PR/Issue slug | Priority | Dedup status | Blocker |
|---|---|---|---|---|---|---|---|
| `SM61-056` | `leejet/stable-diffusion.cpp` | root | `PR_DIRECT` | `sd-cuda-sm61-i8-gemm` | P1 | PASS | Strip debug/profiler/sage/registration/requantize; rebase from `head-bb5af6a`; arch guard `__CUDA_ARCH__ >= 610`; no anonymous namespace; compile HIP/MUSA/Vulkan/Metal/macOS/Windows |
| `SM61-058` | `leejet/stable-diffusion.cpp` (ggml submodule -> `ggml-org/llama.cpp`) | ggml | `ISSUE_FIRST` (secondary cross-check) | `llama-cuda-winograd-conv3d-sm61` | P2 | PASS | Strip `SD_PROFILE_CONV3D`; preserve HIP/MUSA guards; opt-in/gating; submodule route/coordination |
| `SM61-059` | `leejet/stable-diffusion.cpp` (ggml submodule -> `ggml-org/llama.cpp`) | ggml | `ISSUE_FIRST` (secondary cross-check; root companion `BLOCKED_ON_GGML`) | `llama-cuda-winograd-conv2d-sm61` | P2 | PASS | Keep Pascal `use_simt` and `ggml_cuda_i8_blas_available` hunks; compose with `SM61-058`/`060`; root companion cannot submit until ggml lands |
| `SM61-060` | `leejet/stable-diffusion.cpp` (ggml submodule -> `ggml-org/llama.cpp`) | ggml | `ISSUE_FIRST` (secondary cross-check) | `llama-cuda-fa2-pascal-int8` | P2 | **FAIL**: open llama.cpp #34201/#34930/#34204 | Coordinate; maskless/non-causal only; strip `SD_SM61_FA2_DEBUG`; add arch guard; drop `ggml-cuda.cu` graph/profiler hunks |
| `SM61-062` | `leejet/stable-diffusion.cpp` | root | `ALREADY_UPSTREAM` | none (merged PR #2616, `bb5af6a`) | n/a | MERGED | Drop local hunk; no PR; `fps_mode` + fallback already at `ffmpeg.cpp:202,207-216` |
| `SM61-063` | `leejet/stable-diffusion.cpp` | root | `KEEP_LOCAL` (superseded; fold into `SM61-056` + `059`) | none | n/a | Applies clean; neutral except ideogram | No separate PR; use only as rebase source; strip debug/profiler |

Exclusions: `SM61-057` (`op_prof.h`/`SD_PROFILE_*`; keep local/drop), `SM61-061` (dup `llama.cpp#27721`), `sage_attention_sm61.cu` (slower draft), `SD_I8_DEBUG`, `SM61-064` archive. All `ggml` hunks separate from root.

## Verification and 512² A/B protocol

- Policy: `CONTRIBUTING.md:19,21,23,129,138-140,165-171,175` — one focused PR, no test code/scripts in commits (report evidence in PR body), Conventional Commit subject, run `scripts/format-code.sh`, no anonymous namespaces, human review required, no AI co-author trailers, do not update `ggml` in PR.
- Compile guards: root `.cu` keep `SD_CUDA_VENDOR_HIP`/`MUSA` guards; CMake additions inside `if(SD_CUDA)`; define `SD_CUDA_I8_SM61` only on `int8_cuda.cu`; shared C++ keep `#ifdef SD_USE_CUDA` and non-CUDA fallback; `__dp4a` kernels guarded or use `GGML_CUDA_CC_DP4A` wrapper; verify default CUDA arch build (includes `50-virtual`) plus `61-real`; build CPU, Vulkan, macOS, Windows, HIP/MUSA, Metal. Strip all `SD_I8_DEBUG`, `SD_PROFILE_*`, `SD_SM61_FA2_DEBUG`, `op_prof` symbols.
- TTI A/B: use **512² only** (never 1024² for A/B timing; 1024² varies 57-90 s same workload). Seed 42, warm second run, compare `i8` vs `TTI_DISABLE_I8=1`; interleaved `A/B/B/A`, `<=50 C`, fan 75%. Record raw timings and parity PSNR/SSIM. Existing evidence: 512² `klein2` 6.04 -> 4.61 s (-24%), `z` 9.96 -> 7.50 s (-25%), `anima` 4.95 -> 4.43 s (-10.5%), PSNR `inf`; ideogram `vae_decode` 2.73 -> 1.19 s, 512² raw 24.22 -> 22.56 s, `--linear-type dit=i8` 18.58 s (-23.3%), 1024² control 111.85 -> 85.86 s, SSIM 0.9738, peak 6,083 MiB. Do not claim 1024² for A/B; TTV 640x384 33f/49f for FA2 (FA2 x2.10 49f, x2.50 33f; opt-in `SD_SM61_FA2=1`, rollback `SD_DISABLE_SM61_FA2=1`; TTI keeps stock FA2 off default due 8-step artifacts).
- `test-backend-ops` coverage for `ggml` patches: conv3d/conv2d sm_61 + sm_70, stride/dilation/padding/small conv/odd-even tiles/F16-F32 weights; FA2 maskless non-causal D64/128 F16/F32, GQA divisibility, reject masks/sinks/kv_rows/max_bias/logit_softcap; compile HIP/MUSA/Vulkan/Metal/macOS/Windows.
