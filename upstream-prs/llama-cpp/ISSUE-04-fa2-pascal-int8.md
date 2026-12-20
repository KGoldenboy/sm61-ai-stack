# cuda : Pascal sm_61 int8 flash-attention (FA2) kernel, non-causal maskless scope

This issue asks for scope agreement on an opt-in int8 flash-attention kernel for Pascal sm_61. The local prototype comes from a stable-diffusion.cpp ggml fork, is not upstream at HEAD `80d05b1e`, and is currently maskless and non-causal, so it cannot yet serve standard causal llama.cpp inference.

The local patch in `patches/sd.cpp/ttv-ggml-cumulative.patch` adds `ggml/src/ggml-cuda/fattn-sm61-i8.cuh` and dispatch in `ggml/src/ggml-cuda/fattn.cu`, enabled by `SD_SM61_FA2`. It requires F32 Q and F32 output, D=64 or D=128, K/V F16 or F32, `Q->ne[1] >= 64`, and `K->ne[1] >= 64`; it rejects a non-null mask, sinks, kv_rows, non-zero max_bias, and non-zero logit_softcap. The support check does not reject the causal mask path, so only maskless non-causal use is covered by the local tests. The kernel code is guarded by `#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)`, and the runtime gate is sm_61 only (`cc >= PASCAL && cc < VOLTA`). These findings are unconfirmed static analysis of the local patch against HEAD.

Related upstream work: open research issue #34204 covers Pascal int8 flash attention; open draft PR #34201 adds int8 K/Q to the tile kernel on Pascal; open PR #34930 adds DP4A BFP MUL_MAT and FlashAttention for Pascal. Do not open a competing PR while those are open. Please state in #34204 whether this D=64/128 maskless path is materially distinct enough to pursue, and whether causal/masked support is required before any PR.

If maintainers accept the scope, the proposed submission is one opt-in patch rebased to HEAD fattn API, default off via a `GGML_CUDA_*` env switch, with the `SD_*` names removed, the kernel and dispatch guarded for HIP/MUSA, and new `test-backend-ops` D=64/128 cases. The tradeoff is an int8 Q/K quantization numerics change, sm_61-only runtime scope, and no usable causal LLM path until causal/mask handling exists. sm_70+, CPU, Vulkan, and Metal are unaffected at runtime.

Validation plan, not run for this issue draft (no GPU build, test, or benchmark was performed): run `./build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=128.*hsv=128.*type_KV=f16'` and matching D=64, F16/F32 KV cases against the CPU reference, plus `./build/bin/test-backend-ops perf -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=128.*hsv=128'`. If causal or masked support is added, add explicit causal-mask and mask-shape tests, then run `llama-perplexity` and `llama-bench` on a causal LLM before any performance claim. Build on the audit matrix: GTX 1080 8 GiB sm_61, 580.196.11, kernel 7.3.7-arch1-1, CUDA 12.8.61, GCC 14.4.0, CMake 4.4.3, `-DCMAKE_CUDA_ARCHITECTURES=61`, PCIe Gen3 x16.

Evidence gaps: local TTV/TTI measurements are self-reported and unverified, cover maskless non-causal workloads only, and have no raw logs, prompts, or backend-op outputs in the repository. There is no CUDA-versus-CPU test output, no causal correctness test, no sm_70+ test, and no `llama-perplexity` or `llama-bench` result. The patch also carries no alloc-size diff despite the local inventory summary.

Proposed commit trailer for any follow-up PR: Assisted-by: DeepSeek

AI usage disclosure: YES - DeepSeek helped with the static source analysis and this issue draft. All code findings are unconfirmed static analysis; local figures are self-reported and unverified. The human submitter must review and run the validation before posting.

_Written with DeepSeek_
