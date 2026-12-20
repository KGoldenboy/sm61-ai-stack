# ISSUE-05: CUDA sm_61 Winograd Conv2D and INT8 BLAS availability (SM61-059)

- Disposition: `ISSUE_FIRST`
- Priority: P2
- Inventory ID: `SM61-059`
- Patch: `05-winograd-conv2d-sm61.patch`
- Patch target: `ggml` submodule at `a40bdf1511f543cf722e34be2378e80351c90835`
- Suggested topic: `llama-cuda-winograd-conv2d-sm61`
- Draft status: human coordination issue and maintainer routing required before any upstream PR

## Routing and coordination

This patch edits `src/ggml-cuda/common.cuh` and `src/ggml-cuda/conv2d.cu` in the `ggml` submodule. Per `ggml/CONTRIBUTING.md`, core `ggml` changes route to `https://github.com/ggml-org/llama.cpp`. Per `stable-diffusion.cpp/CONTRIBUTING.md`, do not submit a parent PR that updates `ggml`; the maintainer performs submodule updates only after local validation.

Action required before posting:

1. Coordinate the `ggml` maintainers first and confirm whether Pascal `use_simt`, `ggml_cuda_i8_blas_available`, and Winograd Conv2D belong together in one patch or should be split further.
2. Confirm gating policy. The current patch auto-enables Winograd on eligible pre-Turing devices unless `SD_DISABLE_SM61_WINOGRAD2D=1`; this pack sets `changes_defaults` to `false` until maintainers agree on an opt-in/default policy.
3. Dedup status passed: issue `#611` is closed CPU-only, PR `#2529` is closed without merge, and no open CUDA `sm_61` Conv2D duplicate was found.
4. Do not open a `ggml`-only PR until the issue outcome is recorded.

## Summary of patch

- `src/ggml-cuda/conv2d.cu`: extends `use_simt` to Pascal `sm_61`, adds pointwise 1x1 FP32 cuBLAS SGEMM on pre-Turing GPUs when `use_blas` is false, and adds Winograd F(2x2, 3x3) transforms plus cuBLAS strided batched FP32 GEMM for stride-1 dilation-1 3x3 convolutions.
- `src/ggml-cuda/common.cuh`: makes `ggml_cuda_i8_blas_available` return true for NVIDIA Pascal (`cc >= 610 && cc < VOLTA`), matching the validated cuBLAS INT8 path.
- Preserves `!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` guards around the added Winograd implementation.
- Keeps existing rollback/tuning controls used by the patch: `SD_DISABLE_SM61_WINOGRAD2D=1` and `SD_SM61_WINOGRAD2D_MIN_CH`.
- No debug/profiler blocks, no `ggml-cuda.cu` graph hunks, and no test scripts are included.

## Blocked root companion

The matching parent-repository eligibility changes for `SM61-059` are in `src/core/ggml_extend_backend.cpp`, `src/core/ggml_extend_backend.h`, and `src/core/ggml_extend.cpp` (direct-conv2d eligibility for `>= 610` and `sd_backend_supports_conv_implicit_gemm` arch threshold). That root companion is `BLOCKED_ON_GGML`:

- It is intentionally excluded from `01-sm61-i8-gemm.patch` and cannot be submitted until this `ggml` patch lands or maintainers approve a coordinated parent change.
- Keep the root companion separate and local until the `ggml` submodule pin includes this patch.

## Expected validation before any upstream PR

- `test-backend-ops` Conv2D coverage on `sm_61` and `sm_70`: stride, dilation, padding, small convs, odd/even tile shapes, pointwise 1x1, F16 and F32 weights, and fallback comparison.
- Verify `ggml_cuda_i8_blas_available` does not widen non-Pascal architectures.
- Cross-backend compile matrix: CPU, Vulkan, Metal/macOS, HIP/ROCm, MUSA, macOS, and Windows MSVC.
- TTI/TTV protocol from `bench-plan.md` with raw per-run timings and PSNR/SSIM.

## Local evidence (prior, not rerun for this pack)

- Prior local `sm_61` ideogram run with the composite local build: `vae_decode` 2.73 s -> 1.19 s; 512² raw 24.22 s -> 22.56 s; 512² `--linear-type dit=i8` 18.58 s (-23.3%); 1024² control 111.85 s -> 85.86 s, SSIM 0.9738, peak 6083 MiB.
- These numbers are prior local results and were not rerun during pack generation. The 1024² row is not an A/B timing result under the pack protocol.

## Verification note

- Patch `apply --check` on the `ggml` base SHA: passed during pack generation.
- Builds, `test-backend-ops`, cross-backend compile matrix, and hardware timing/parity: `Not run` during pack generation.
- Explicit `Not run`: CUDA `sm_61` runtime, Vulkan, Metal/macOS, HIP/ROCm, MUSA, Windows MSVC, and CPU builds/tests.
