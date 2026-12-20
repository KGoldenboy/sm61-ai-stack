# PR-01: CUDA sm_61 INT8 DP4A GEMM (SM61-056)

- Disposition: `PR_DIRECT` (root repository `leejet/stable-diffusion.cpp`)
- Priority: P1
- Inventory ID: `SM61-056`
- Patch: `01-sm61-i8-gemm.patch`
- Patch target: root parent tree at `3bde50d5f0dc2b148b37b8bd154fb72930a9beb8`
- Commit subject: `feat(cuda): add sm_61 int8 dp4a GEMM path`
- Suggested branch: `sd-cuda-sm61-i8-gemm`
- Related upstream issues: none open for this path (dedup check passed; existing INT8 PRs cover other paths, `#611` is unrelated)

## Summary

Add a Pascal (`sm_61`) INT8 GEMM kernel for `int8.cu`:

- `src/core/cuda/i8_gemm_sm61.h` and `src/core/cuda/i8_gemm_sm61.cu` add a `__dp4a` INT8 GEMM with a fused FP32 rescale/bias epilogue and INT32 register accumulation.
- `src/core/cuda/int8.cu` selects this path for eligible CUDA `sm_61` plans (`use_sm61`), reuses it for fused GEMM state, and keeps the existing CUTLASS, cuBLAS, dot-product, and epilogue paths as fallbacks.
- `src/core/cuda/CMakeLists.txt` adds the new source with `--use_fast_math` and defines `SD_CUDA_I8_SM61` for `int8_cuda.cu` only.
- Existing `SD_DISABLE_SM61_GEMM=1` rollback and `SD_SM61_SQUARE` tuning gate behavior are preserved.
- Default behavior changes only on CUDA `sm_61` devices when the eligibility checks pass. Other architectures and backends keep the existing path.

## Stripped from the local cumulative snapshot

This patch is rebased from `patches/sd.cpp/head-bb5af6a/ttv-head-cumulative.patch` and its folded local snapshot (`SM61-063`) and removes unrelated local material:

- `sage_attention_sm61.cu` and its CMake registration (slower draft, not an optimization).
- `registration.cu` hunk.
- `op_prof.h`, `SD_PROFILE_OPS`, and all profiler scopes/labels.
- `SD_I8_DEBUG` prints, debug includes, and `requantize.cu` changes.
- `-Xptxas;-v` build flag.
- `ffmpeg.cpp` hunk (already upstream via merged PR `#2616`, `SM61-062`).
- Any `ggml` submodule bump or `ggml/` file change.
- `SM61-059` direct-conv eligibility changes in `src/core/ggml_extend_backend.cpp`, `.h`, and `src/core/ggml_extend.cpp`; those remain blocked on the `ggml` Winograd/SIMT patch and are not part of this root PR.
- Local archive patches and profiler/debug test artifacts.

## Style and compile guards

- The new CUDA file uses a named `sm61_i8` namespace instead of an anonymous namespace, following `CONTRIBUTING.md`.
- Raw `__dp4a` is wrapped by `sm61_i8::dp4a`, which uses `__dp4a` only when `defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610` and provides a scalar fallback for lower device virtual arch passes. This keeps default multi-arch builds such as CUDA 12 `50-virtual` compilable; runtime eligibility still requires compute capability 6.1.
- The implementation and stub definitions keep the `!defined(SD_CUDA_VENDOR_HIP) && !defined(SD_CUDA_VENDOR_MUSA)` vendor split.
- `SD_CUDA_I8_SM61` is applied to `int8_cuda.cu` only, and all changes are inside the `SD_CUDA` build scope.
- No test code or test scripts are included in the patch, per `CONTRIBUTING.md`.

## Review and AI policy statement

Per `CONTRIBUTING.md`:

- Keep this PR focused on one change: the root `sm_61` INT8 GEMM path and its `int8.cu` integration.
- The human contributor must perform a thorough human review before submitting, understand every changed line, and remain the sole responsible author. AI tools are not listed as authors.
- Run `scripts/format-code.sh` (or `scripts/format-code.ps1`) before opening the PR.
- Do not update `ggml` in this PR; submodule changes route separately through the `ggml` coordination issues.
- Do not include test code, local benchmark scripts, model weights, secrets, or local absolute paths.
- Report verification results in the PR description. Do not push or open the PR from an agent session; a human submits it.

## Compile and guard checks

These checks are required before opening the PR. Build commands use relative paths from `$STACK` or the repository checkout. Use `$(pwd)` only as a shell variable, never a machine-specific path.

```sh
# Default CUDA multi-arch build must compile lower virtual arch (includes 50-virtual)
cmake -S . -B build-cuda-guard -DSD_CUDA=ON -DSD_CUDA_CUTLASS_PATH="" \
  -DCMAKE_CUDA_ARCHITECTURES="50-virtual;61-real"
cmake --build build-cuda-guard --target sd-cli -j

# CUDA sm_61 real target with no CUTLASS dependency
cmake -S . -B build-cuda-sm61 -DSD_CUDA=ON -DSD_CUDA_CUTLASS_PATH="" \
  -DCMAKE_CUDA_ARCHITECTURES="61-real"
cmake --build build-cuda-sm61 --target sd-cli -j

# CPU-only build must not include or require the new CUDA source
cmake -S . -B build-cpu -DSD_CUDA=OFF
cmake --build build-cpu --target sd-cli -j
```

Guard checks after building:

- Verify the new file is compiled only in `SD_CUDA` builds and `SD_CUDA_I8_SM61` is defined only for `int8_cuda.cu`.
- Verify the `__CUDA_ARCH__ >= 610` branch is used for `61-real` and the scalar fallback compiles for the `50-virtual` pass.
- Verify HIP and MUSA builds select their existing paths and link against the stub `sm61_i8_gemm_*` functions.
- Verify no `SD_I8_DEBUG`, `SD_PROFILE_OPS`, `op_prof`, `sage_attention_sm61`, `op_prof.h`, or `-Xptxas;-v` symbols remain in the patch.

Cross-platform compile matrix to run and report before submission:

- Linux CUDA `50-virtual;61-real` and `61-real` (required).
- CPU-only Linux (required).
- Vulkan, Metal/macOS, Windows MSVC, HIP/ROCm, and MUSA builds (required if available; record exact result).

## A/B verification protocol (512² only)

Follow `bench-plan.md` in this directory for the full protocol:

- Use 512² only for A/B wall-time comparisons. Never use 1024² for A/B timing; the same 1024² workload varies widely with thermals.
- Seed 42, fixed fan (75%), start temperature at or below 50 C, warm second run after model staging.
- Run interleaved `A/B/B/A` comparing the `i8` path against `TTI_DISABLE_I8=1`.
- Record raw per-run timings, temperature, peak VRAM/RSS, and PSNR/SSIM parity for every run.
- Report both wins and regressions; do not average away a thermal outlier.

## Local evidence (prior, not rerun for this pack)

The following local measurements are recorded from prior local work and were not rerun during pack generation:

- 512² seed 42, warm second run, `i8` vs `TTI_DISABLE_I8=1`: `klein2` 6.04 s -> 4.61 s (-24%); `z` 9.96 s -> 7.50 s (-25%); `anima` 4.95 s -> 4.43 s (-10.5%); PSNR `inf`.
- Prior ideogram `--linear-type dit=i8` at 512²: 18.58 s (-23.3%); prior 1024² control 111.85 s -> 85.86 s, SSIM 0.9738, peak 6083 MiB. The 1024² control is not used for A/B timing per protocol.
- Prior kernel-level result: BK=64 reaches 14.8-22.6 TOPS, 79 regs, 0 stack/0 spill on the local Pascal card.

## Not run in this pack

- Build commands above: `Not run` during pack generation.
- Hardware A/B and PSNR/SSIM runs: `Not run` during pack generation; prior results above are labelled as prior.
- CUDA sm_61 runtime: `Not run` in this session.
- Vulkan, Metal/macOS, Windows MSVC, CPU, HIP/ROCm, and MUSA builds and runtime: `Not run` in this session.
- `scripts/format-code.sh` human formatting check: `Not run` in this session.

## Submission checklist

- [ ] Human contributor reviewed every changed line and understands the full diff.
- [ ] `scripts/format-code.sh` run and clean.
- [ ] Focused PR description with raw verification output and explicit `Not run` list.
- [ ] No test scripts, local logs, or absolute paths committed.
- [ ] Dedup check repeated against live upstream before posting; no conflicting open INT8 `sm_61` PR.
- [ ] Human submits the PR from a personal fork with maintainer edits enabled.
