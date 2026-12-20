# ISSUE-06: CUDA sm_61 INT8 FA2 attention (SM61-060)

- Disposition: `ISSUE_FIRST`
- Priority: P2
- Inventory ID: `SM61-060`
- Patch: `06-fa2-pascal-int8.patch`
- Patch target: `ggml` submodule at `a40bdf1511f543cf722e34be2378e80351c90835`
- Suggested topic: `llama-cuda-fa2-pascal-int8`
- Status: `NOT READY TO POST` until coordination with open llama.cpp work is complete

## Coordination requirement (do not duplicate)

Dedup status is FAIL because related work is open in `llama.cpp`:

- `llama.cpp#34201`: int8 K.Q FA tile Pascal.
- `llama.cpp#34930`: DP4A BFP MUL_MAT and FA Pascal.
- `llama.cpp#34204`: research int8 FA Pascal issue.

This patch must not be posted as a competing PR or issue. `NOT READY TO POST` applies to every public action until a human coordinates with those threads and confirms whether this maskless/non-causal path should be folded into one of them or proposed separately. No public PR, issue, or comment should be created from this pack.

## Routing

This change affects `src/ggml-cuda/fattn.cu` and a new `src/ggml-cuda/fattn-sm61-i8.cuh` in the `ggml` submodule. Per `ggml/CONTRIBUTING.md`, core `ggml` changes route to `https://github.com/ggml-org/llama.cpp`. Per `stable-diffusion.cpp/CONTRIBUTING.md`, do not submit a parent PR that updates `ggml`.

## Summary of patch

- Adds `fattn-sm61-i8.cuh`: maskless, non-causal FP32 flash-attention path using symmetric per-token INT8 quantization of Q and mean-centered K, tile-scaled INT8 V, FP32 online softmax, and `__dp4a` QK/PV inner loops.
- `fattn.cu`: includes the header and dispatches to it before the existing best-kernel switch. The dispatch is wrapped in `!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)`, matching the new header guard.
- Opt-in `SD_SM61_FA2=1`; rollback `SD_DISABLE_SM61_FA2=1`. This pack sets `changes_defaults` to `false`.
- Eligibility rejects masks, sinks, `kv_rows`, `max_bias`, and `logit_softcap`; accepts only FP32 Q/output, F16 or F32 KV, D=64 or D=128, Q and KV dimensions aligned for GQA divisibility, and `Q->ne[1] >= 64`, `K->ne[1] >= 64` with Pascal compute capability (`cc >= 610 && cc < VOLTA`).
- Strips `SD_SM61_FA2_DEBUG` and its debug prints.
- Wraps raw `__dp4a` in `fa2_sm61_dp4a` with a `defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610` guard and scalar fallback so default multi-arch CUDA 12 builds that include `50-virtual` compile cleanly; runtime eligibility still limited to sm_61.
- Drops `ggml-cuda.cu` graph hunks (`SM61-061`, duplicate of `llama.cpp#27721`) and all profiler hunks (`SD_PROFILE_OPS`/`cuda_native_prof`).
- No test code or test scripts are included.

## Expected validation before any upstream PR

- `test-backend-ops` flash-attention coverage: maskless non-causal D=64/128, F16/F32 KV, GQA divisibility, and explicit rejection cases for mask, sinks, `kv_rows`, `max_bias`, and `logit_softcap` on `sm_61` and `sm_70`.
- Compile checks for default multi-arch CUDA including `50-virtual`, plus `61-real`.
- Cross-backend compile matrix: CPU, Vulkan, Metal/macOS, HIP/ROCm, MUSA, macOS, and Windows MSVC.
- TTV protocol from `bench-plan.md` at 640x384, 33 and 49 frames, with raw per-run timings and PSNR/SSIM.
- Confirm TTI keeps stock FA2 off by default because 8-step TTI has known accumulation artifacts.

## Local evidence (prior, not rerun for this pack)

- Prior local TTV `sm_61` results: `flash_attn` speeding up x2.10 on 49 frames and x2.50 on 33 frames at 640x384; 121 registers and 0 spill at D=128.
- Prior TTI decision: keep stock FA2 off by default for 8-step TTI due to accumulation artifacts; opt-in only.
- These are prior local results and were not rerun during pack generation.

## Verification note

- Patch `apply --check` on the `ggml` base SHA: passed during pack generation.
- Builds, `test-backend-ops`, cross-backend compile matrix, and hardware timing/parity: `Not run` during pack generation.
- Explicit `Not run`: CUDA `sm_61` runtime, Vulkan, Metal/macOS, HIP/ROCm, MUSA, Windows MSVC, and CPU builds/tests.
