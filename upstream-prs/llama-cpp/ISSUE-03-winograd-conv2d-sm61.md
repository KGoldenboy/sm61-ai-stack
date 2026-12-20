# cuda : opt-in Winograd Conv2D and pointwise SGEMM path for pre-Turing CUDA

This issue asks whether llama.cpp wants an opt-in Winograd Conv2D and pointwise FP32 cuBLAS SGEMM path for pre-Turing CUDA devices. The local prototype is from a stable-diffusion.cpp ggml fork, is not upstream at HEAD `80d05b1e`, and changes convolution numerics, so scope agreement is requested before a PR.

The local patch in `patches/sd.cpp/ttv-ggml-cumulative.patch` targets `ggml/src/ggml-cuda/conv2d.cu`. Two parts of that local patch are already resolved at HEAD and must not be re-sent: the `use_simt` eligibility gate is already upstream at `conv2d.cu:394`, and the `common.cuh` helper `ggml_cuda_i8_blas_available` does not exist at HEAD. The remaining candidate is the Winograd F(2x2, 3x3) path plus pointwise 1x1 FP32 `cublasSgemm`, under `!use_mma` on CUDA. The local code is default-on, uses `SD_DISABLE_SM61_WINOGRAD2D` and `SD_SM61_WINOGRAD2D_MIN_CH`, and has a `#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` guard. These findings are unconfirmed static analysis of the local patch against HEAD. No matching Winograd issue or PR was found by the 2026-12-20 audit; repeat the duplicate search before filing.

Proposed behavior if accepted: drop the obsolete `common.cuh` and `use_simt` hunks, rebase one focused opt-in change to HEAD `conv2d.cu`, default off, rename `SD_*` switches to `GGML_CUDA_*`, and add backend-op coverage. The tradeoff is changed convolution numerics and a new code path under `!use_mma`, which includes Volta sm_70+; HIP/MUSA must stay compile-clean; CPU, Vulkan, and Metal are unaffected.

Validation plan, not run for this issue draft (no GPU build, test, or benchmark was performed): run `./build/bin/test-backend-ops test -b CUDA0 -o 'CONV_2D.*,CONV_3D.*'` against the CPU reference and `./build/bin/test-backend-ops perf -b CUDA0 -o 'CONV_2D.*,CONV_3D.*'` on sm_61 and on at least one sm_70+ CUDA device. Record `GGML_CUDA_FORCE_MMQ` and all CMake flags. Since `llama-bench` and `llama-perplexity` do not exercise Conv2D in text models, state that limitation and use fixed-input image/video PSNR/SSIM plus wall time under A/B/B/A if perf claims are made. The audit build matrix is CUDA 12.8.61, GCC 14.4.0, CMake 4.4.3, `-DCMAKE_CUDA_ARCHITECTURES=61`, GTX 1080 8 GiB sm_61, driver 580.196.11, kernel 7.3.7-arch1-1, PCIe Gen3 x16.

Evidence gaps: existing local Conv2D figures are self-reported from stable-diffusion.cpp TTI/TTV workloads, with no raw logs, prompts, or reproducible scripts stored in the repository. There is no `test-backend-ops` output, no CUDA-versus-CPU test, no sm_70+ run, and no evidence for HEAD. The local default-on behavior conflicts with the proposed opt-in switch.

Proposed commit trailer for any follow-up PR: Assisted-by: DeepSeek

AI usage disclosure: YES - DeepSeek helped with the static source analysis and this issue draft. All code findings are unconfirmed static analysis; local figures are self-reported and unverified. The human submitter must review and run the validation before posting.

_Written with DeepSeek_
