# cuda : opt-in Winograd Conv3D path for Pascal sm_61

This issue asks whether llama.cpp should add an opt-in Winograd Conv3D path for pre-Turing CUDA devices. The local prototype comes from a stable-diffusion.cpp ggml fork, is not upstream at HEAD `80d05b1e`, and changes convolution numerics, so scope agreement is needed before a PR.

The local hunk in `patches/sd.cpp/ttv-ggml-cumulative.patch` targets `ggml/src/ggml-cuda/conv3d.cu` from ggml base `5db9ef67`. It adds spatial Winograd F(2x2, 3x3) for 3x3xKD convolutions with stride 1 and dilation 1, plus a pointwise 1x1x1 FP32 cuBLAS SGEMM path, under `!use_mma` on CUDA. The patch already has a `#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` compile guard, but its code is default-on for all `!use_mma` CUDA devices, including Volta sm_70 and pre-Turing parts. It also carries `SD_DISABLE_SM61_WINOGRAD`, `SD_SM61_WINOGRAD_MIN_CH`, and unrelated `SD_PROFILE_CONV3D` debug output. These findings are unconfirmed static analysis of the local patch against HEAD. No matching Winograd issue or PR was found by the 2026-12-20 audit, but duplicate checks must be repeated before filing.

Proposed behavior if accepted: one opt-in patch rebased to HEAD `conv3d.cu`, default off via a `GGML_CUDA_*` opt-in switch, with the debug print removed and no `SD_*` names. The tradeoff is a numerics change and an additional code path for a convolution op that text LLM inference does not exercise. CUDA devices with `!use_mma` are in scope, including sm_70+; HIP/MUSA must remain compile-clean; CPU, Vulkan, and Metal are unaffected.

Validation plan, not run for this issue draft (no GPU build, test, or benchmark was performed): run `./build/bin/test-backend-ops test -b CUDA0 -o 'CONV_2D.*,CONV_3D.*'` against the CPU reference and `./build/bin/test-backend-ops perf -b CUDA0 -o 'CONV_2D.*,CONV_3D.*'` on sm_61 and on at least one sm_70+ CUDA device. Keep full raw outputs. Because `llama-bench` and `llama-perplexity` do not exercise Conv3D in text models, the PR must state that limitation and may add fixed-input image/video checks with PSNR/SSIM and wall time under the A/B/B/A protocol. Build with CUDA 12.8.61, GCC 14.4.0, CMake 4.4.3, and `-DCMAKE_CUDA_ARCHITECTURES=61` on the audit GTX 1080 8 GiB sm_61 host (driver 580.196.11, kernel 7.3.7-arch1-1, PCIe Gen3 x16).

Evidence gaps: local Conv3D numbers are self-reported from stable-diffusion.cpp TTI/TTV VAE workloads only, with no stored raw logs, prompts, or reproducible scripts in this repository. There is no `test-backend-ops` output, no CUDA-versus-CPU correctness output, no sm_70+ run, and no measurement for this exact HEAD. Current local code is default-on, which conflicts with the opt-in proposal.

Proposed commit trailer for any follow-up PR: Assisted-by: DeepSeek

AI usage disclosure: YES - DeepSeek helped with the static source analysis and this issue draft. All code findings are unconfirmed static analysis; local figures are self-reported and unverified. The human submitter must review and run the validation before posting.

_Written with DeepSeek_
