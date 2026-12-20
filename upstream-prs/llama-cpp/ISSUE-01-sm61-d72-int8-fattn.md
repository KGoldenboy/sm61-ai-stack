# cuda : sm_61 D=72 int8 flash-attention kernel for PaddleOCR-VL ViT

PaddleOCR-VL-1.8 uses a ViT attention shape with head dimension D=72 and F32 queries plus F16 K/V on sm_61. HEAD currently sends this shape to the generic tile flash-attention kernel. This issue asks for scope agreement on a dedicated opt-in D=72 int8 kernel for Pascal, and I will not open a PR while #34204, #34201, and #34930 are open.

The local prototype adds `ggml/src/ggml-cuda/fattn-d72-sm61.cuh` and a dispatch hook in `ggml/src/ggml-cuda/fattn.cu`. The kernel uses BQ=64 and BK=32, quantizes Q and K per 36-element half on the fly, computes K*Q with `__dp4a`, and keeps softmax and P*V in FP32. Findings from reading the local patch are unconfirmed static analysis: it does not apply to HEAD `80d05b1e`; it defaults to mode 1 when `GGML_FA_D72_SM61` is unset; it lacks a HIP/MUSA compile guard; it includes the unrelated `GGML_CUDA_OP_PROFILE` instrumentation; it uses `std::memcpy` on `dst->op_params`; and it has French comments and no backend-op test evidence.

The proposed submission, if maintainers accept the scope, is one minimal patch that rebases only the kernel and hook to HEAD, defaults to off (`GGML_FA_D72_SM61=1` opt-in), guards CUDA-only code for HIP/MUSA, removes the debug profiler and non-ASCII comments, and adds or extends a D=72 `FLASH_ATTN_EXT` backend-op case. The runtime gate is `cc >= 610 && cc < 700`, so sm_70+ devices are unaffected at runtime; CPU, Vulkan, and Metal are unchanged. The kernel rejects sinks, max_bias, logit_softcap, kv_rows, sparse sources, K/V types other than F16, and `Q->ne[1] < 64`, and it requires `Q->type == F32` and `dst->type == F32`. It is a numerics change for the supported D=72 path because Q/K are quantized, so it must remain opt-in.

Related upstream work: open research issue #34204 is the scope thread for Pascal int8 flash attention; open draft PR #34201 adds int8 K/Q to the tile kernel on Pascal; open PR #34930 adds DP4A BFP MUL_MAT and FlashAttention for Pascal. Please coordinate here or in #34204 rather than duplicating those efforts. Issue #22032 and open PR #33881 are context for Pascal flash-attention mask handling, not duplicates of this D=72 path.

Validation plan, not run for this issue draft (no GPU build or test was performed): build the minimal patch with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61` and record `GGML_CUDA_FORCE_MMQ`. Run `./build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=72.*hsv=72.*type_KV=f16'`, the full `test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT` against the CPU reference, and `./build/bin/test-backend-ops perf -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=72.*hsv=72'`. For OCR, use one binary with identical MMQ and build flags for both arms, `GGML_FA_D72_SM61=0` and `=1`, the same fixed image and prompt bytes, and 5 repetitions in A/B/B/A order.

Evidence gaps: existing local OCR timings are self-reported and unverified. They compare different commits and mixed `GGML_CUDA_FORCE_MMQ` settings, so they are not upstream-grade evidence. There are no raw server logs, saved prompt/image bytes, backend-op outputs, or falsifiable correctness results in the repository. Those measurements and logs must be produced on the audit hardware (GTX 1080 8 GiB sm_61, driver 580.196.11, kernel 7.3.7-arch1-1, CUDA 12.8.61, GCC 14.4.0, CMake 4.4.3, PCIe Gen3 x16) before any PR claim.

Proposed commit trailer for any follow-up PR: Assisted-by: DeepSeek

AI usage disclosure: YES - DeepSeek helped with the static source analysis and this issue draft. All code findings are unconfirmed static analysis; local figures are self-reported and unverified. The human submitter must review and run the validation before posting.

_Written with DeepSeek_
