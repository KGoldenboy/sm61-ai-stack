# ISSUE-04: CUDA sm_61 Winograd Conv3D (SM61-058)

- Disposition: `ISSUE_FIRST`
- Priority: P2
- Inventory ID: `SM61-058`
- Patch: `04-winograd-conv3d-sm61.patch`
- Patch target: `ggml` submodule at `a40bdf1511f543cf722e34be2378e80351c90835`
- Suggested topic: `llama-cuda-winograd-conv3d-sm61`
- Draft status: human coordination issue and maintainer routing required before any upstream PR

## Routing and coordination

This change edits `src/ggml-cuda/conv3d.cu` in the `ggml` submodule. Per `ggml/CONTRIBUTING.md`, core `ggml` changes route to `https://github.com/ggml-org/llama.cpp`. Per `stable-diffusion.cpp/CONTRIBUTING.md`, do not submit a parent PR that updates `ggml`; the maintainer performs submodule updates only after local validation.

Action required before posting:

1. Open or coordinate an issue with the `ggml` maintainers (secondary cross-check through the `stable-diffusion.cpp` maintainer) describing the pre-Turing Conv3D gap.
2. Confirm whether maintainers accept the algorithm and the gating policy. The current patch auto-enables on pre-Turing non-MMA devices unless `SD_DISABLE_SM61_WINOGRAD=1`; this pack sets `changes_defaults` to `false` until maintainers agree on an opt-in/default policy.
3. Dedup status passed: no open `llama.cpp` duplicate for CUDA `sm_61` Conv3D Winograd; issue `#611` is closed CPU-only Winograd discussion and is not a duplicate.
4. Do not open a `ggml`-only PR until the issue outcome is recorded.

## Summary of patch

- Adds Winograd F(2x2, 3x3) transforms plus cuBLAS FP32 SGEMM / strided batched GEMM for 3x3xKD stride-1 dilation-1 Conv3D on pre-Turing CUDA devices, and a pointwise 1x1x1 FP32 cuBLAS SGEMM path.
- Keeps the existing MMA and fallback paths unchanged when the Winograd path is disabled or ineligible.
- Strips the local `SD_PROFILE_CONV3D` debug block; no profiler output, no local debug env prints, and no test scripts are included.
- Preserves `!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` guards around the new Winograd implementation.
- Keeps existing rollback/tuning controls used by the patch: `SD_DISABLE_SM61_WINOGRAD=1` and `SD_SM61_WINOGRAD_MIN_CH`.
- Does not include any `ggml-cuda.cu` graph hunks, profiler hunks, or parent-repository changes.

## Expected validation before any upstream PR

- `test-backend-ops` Conv3D coverage on `sm_61` and `sm_70`: stride, dilation, padding, small convs, odd/even tile shapes, F16 and F32 weights, and comparison against the existing fallback.
- Compile checks with `!HIP`/`!MUSA` CUDA only and with HIP/MUSA guards intact.
- Cross-backend compile matrix: CPU, Vulkan, Metal/macOS, HIP/ROCm, MUSA, macOS, and Windows MSVC.
- TTV protocol from `bench-plan.md` at 640x384, 33 and 49 frames, with raw per-run timings and PSNR/SSIM.

## Local evidence (prior, not rerun for this pack)

- Prior local TTV TTI measure on `sm_61` with the Winograd VAE path: 33 frames at 640x384, VAE 70.8 s -> 38.7 s, Conv3D 48.3 s -> 16.1 s; PSNR 56.17 dB, SSIM 0.99950.
- These numbers are prior local results and were not rerun during pack generation.

## Verification note

- Patch `apply --check` on the `ggml` base SHA: passed during pack generation.
- Builds, `test-backend-ops`, cross-backend compile matrix, and hardware timing/parity: `Not run` during pack generation.
- Explicit `Not run`: CUDA `sm_61` runtime, Vulkan, Metal/macOS, HIP/ROCm, MUSA, Windows MSVC, and CPU builds/tests.
