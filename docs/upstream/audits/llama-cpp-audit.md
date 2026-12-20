# Scope A — llama.cpp Audit

**Audit root:** `/home/arco/apps/sm61-ai-stack`  
**Upstream mirror:** `/home/arco/apps/sm61-ai-stack/.upstream-cache/llama.cpp` at `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7` (2026-12-19 23:01:27 -0800, `opencl: flash attention using on-chip global mem for Adreno (#34784)`)  
**Local repo HEAD:** `5dc725a21c2fc75cc5f48d5ca1b176d1d49bd237`; inventory has 91 items (6 `llama.cpp`, 17 `shared`, 63 `local`, 3 `PolyStrata`, 2 `Strata`).  
**Rules read:** `/home/arco/apps/sm61-ai-stack/docs/upstream/UPSTREAM_RULES.md`, `/home/arco/apps/sm61-ai-stack/docs/upstream/LOCAL_INVENTORY.json`. No files were written or modified. No upstream write action was run.

Unless noted, `patches/...`, `scripts/...`, `docs/...`, `configs/...`, `ocr/...`, `tools/...`, `addons/...` paths below are under `/home/arco/apps/sm61-ai-stack/`; llama.cpp paths are under `/home/arco/apps/sm61-ai-stack/.upstream-cache/llama.cpp/`.

---

## 1. Method and versions

### 1.1 Sources inspected

- Local patches: `patches/llama-qwen4/0001-spark-dspark-aion.patch` (459 lines, base `72a780e6a6b5e64aee96379f67765760003d7948`), `0002-fattn-d72-sm61.patch` (813 lines, same base), `patches/parakeet/0000-ggml-cuda-dispatch-profile.patch`, `patches/sd.cpp/ttv-cumulative.patch`, `patches/sd.cpp/ttv-ggml-cumulative.patch`.
- Local sources/docs: `scripts/run_llama.sh`, `BUILD.md`, `docs/BENCH_METHOD.md`, `All_benchmarks.md`, `bench/results.metrics.jsonl`, `bench/bench.py`, `tools/repack_experts_type.py`, `scripts/check-sm61-ptx.sh`, `scripts/ple-pagecache-audit.py`, `scripts/expert-hotlist-tool.py`, `scripts/kv-trace-proxy.py`, `scripts/ds4_common.py`, `docs/DS4_GEMS_INTEGRATION.md`, `docs/DS4_PORT_CONTRACTS.md`, `docs/DS4_PR1411_PR1421_SM61_AUDIT.md`, `ocr/pad_mmproj_4320.py`, `ocr/nvml_inc/nvml.h`, `ocr/BUILD.md`, `docs/OCR.md`, `ocr/NOTES.md`, `addons/dunno-proxy/*`, `docs/HARDWARE.md`, `MANIFEST.md`, `MODELS.md`, `patches/README.md`, `strata_poly_kindi_configs.md`, `docs/REJECTED.md`.
- Upstream files inspected at `80d05b1e`: `AGENTS.md`/`CONTRIBUTING.md` rules via `UPSTREAM_RULES.md`; `common/arg.cpp`; `common/speculative.cpp`; `src/llama-arch.h/.cpp`; `src/llama-model.h/.cpp`; `src/llama-vocab.cpp`; `src/models/aion.cpp`, `dflash.cpp`, `dspark.cpp`, `spark2-5.cpp`, `models.h`, `qwen3.cpp`, `qwen4exp.cpp`; `conversion/aion.py`, `conversion/ernie.py`, `conversion/spark2_5.py`; `src/llama-quant.cpp`; `tools/cvector-generator/cvector-generator.cpp`; `tools/llama-bench/README.md` and source; `tools/perplexity/perplexity.cpp`; `tests/test-backend-ops/*`; `ggml/src/ggml-cuda/{ggml-cuda.cu,fattn.cu,fattn-tile.cuh,fattn-common.cuh,conv2d.cu,conv3d.cu,common.cuh,mm.cu,mmq-config-pascal-dp4a.cuh}`; `scripts/moe-cache-tune.py`.
- Live local GGUF metadata read without loading weights: `Spark-X2.6-4B-DSpark.gguf`, `dspark-lite32K-Paretrix-Balanced.gguf`, `Spark-X2.6-4B-abliterated-Q4_K_M.gguf`, `PaddleOCR-VL-1.8.mmproj-bf16.gguf` under `$HOME/apps/koboldcpp/models` and `$HOME/apps/OCR/models-paddle-18`. Local clones observed read-only: `~/apps/llama-qwen4` at `bce709a` (Dec 5, commit "feat(models): add Spark2.5 DSpark (fc_norm/attn_gate) and Aion-1.0 support"; dirty with `0002` files), `~/apps/llama.cpp-stock` at `f5b4584` (Dec 14).

### 1.2 `0001-spark-dspark-aion.patch` hunk-by-hunk vs HEAD

`git -C .upstream-cache/llama.cpp apply --check` **fails** at HEAD: `src/llama-arch.cpp:919`, `src/llama-arch.h:922`, `src/models/aion.cpp` exists, `src/models/dflash.cpp:116`, `src/models/spark2-5.cpp:63`; only the `dspark.cpp` and `models.h` hunks match context.

| Patch hunk | Local intent | HEAD `80d05b1e` status |
|---|---|---|
| `src/llama-arch.cpp` / `.h`: `LLM_ARCH_AION`, `LLM_TENSOR_FC_NORM` + tensor info | Add Aion arch and FC norm | **Present upstream**. `LLM_ARCH_AION` at `src/llama-arch.h:43`, `src/llama-arch.cpp:39`; `LLM_TENSOR_FC_NORM` at `.h:937`, `.cpp:934`, info at `.cpp:1381` (position/order differs). |
| `src/llama-model.cpp`: `case LLM_ARCH_AION`, rope type | Construct `llama_model_aion`; classify rope | **Present upstream** at `src/llama-model.cpp:114-115, 3530`. |
| `src/llama-model.h`: `fc_norm` tensor field | Shared DFlash FC norm | **Present upstream** at `src/llama-model.h:938` (under dspark block). |
| `src/models/aion.cpp` new file | Standalone Aion model with custom tensors/graph, type 2B for 28 layers | **Superseded by merged PR #34205** (`models: add Aion Instruct support`, commit `77aef257b3`, 2026-12-17). Upstream `src/models/aion.cpp` derives from `llama_model_qwen3`, validates sliding-window pattern/window, requires `rope.freq_base_swa`, sets `swa_type = NONE` when no SWA, and adds `conversion/aion.py`, vocab handling `src/llama-vocab.cpp:3844`, arch tests. Do not re-PR. |
| `src/models/models.h` `llama_model_aion` | Custom class | Present as `struct llama_model_aion : public llama_model_qwen3` at `models.h:639-644`; also `llama_model_maion_coder` exists. |
| `src/models/dflash.cpp`: `n_swa += 1` for `VARIANT_DSPARK`; `get_key(ROPE_FREQ_BASE_SWA)` | Raw-window and SWA rope compatibility | **Not upstream**. Upstream converter `conversion/spark2_5.py` (`Spark2_5DSparkModel`) writes `swa_window_size = ... + 1` into GGUF; loader does not add `+1`. Unconditional loader `+1` would double-count converter-produced GGUFs. Upstream dflash sets SWA rope base = main rope base; no `get_key(ROPE_FREQ_BASE_SWA)`. |
| `src/models/dflash.cpp`: `fc_norm` create/shape (`n_embd_inp / n_embd`), encoder and inject norm | Per-target-layer norm before `fc` | **Present upstream** via PR #34316 (merged `42db93ea2b`, 2026-12-10): `dflash.cpp:134` shape `{n_embd, target_layer_ids.size()}`; applied at `dflash.cpp:265-270, 310-315`. Local GGUF observed `fc_norm.weight` shape `[2560, 5]`, matching. |
| `src/models/dflash.cpp`: `has_attn_gate`, conditional `wqkv_gate` vs Q/K norms, gate sigmoid path, FFN GELU selection | Spark-X2.5 DSpark gate/norm support | **Present upstream** via PR #34316: optional `attn_q_norm`/`attn_k_norm` (`dflash.cpp:193-211`), optional `wqkv_gate`; gate path in `build_layers`; `hidden_act` mapping now includes `gelu`/`gelu_pytorch_tanh`. PR #34431 (`model : use erf GELU for Spark and DFlash`, merged `c67eecf646`, 2026-12-15) fixes GELU to erf. Local patch's hardcoded `LLM_FFN_GELU` for gate models is superseded. |
| `src/models/dflash.cpp`: `if (layer.attn_k_norm)` / `if (layer.attn_q_norm)` guards | Optional Q/K norm | **Present upstream** (upstream guards Q and K separately). |
| `src/models/dspark.cpp`: `if ((model.dspark_mask_embd || model.dspark_markov_w1) && use_iswa) block_uniform = true` | Shared anchor mask for markov-only DSpark | **Not upstream**. Upstream `dspark.cpp:529` only checks `model.dspark_mask_embd`. Local Spark-X2.6 DSpark GGUF has `markov_w1/w2` and **no `mask_embd` tensor**; its metadata has `dflash.attention.sliding_window = 512` and `hidden_activation = gelu`. |
| `src/models/spark2-5.cpp`: `res->t_layer_inp[il] = inpL` | Record per-layer inputs | **Present upstream** at `src/models/spark2-5.cpp:70` (also added by open PR #31295 diff). |
| `src/models/spark2-5.cpp`: `extract_final_inp`, skip last-row crop, `res->t_layer_inp[n_layer] = inpL` | Final layer input for DFlash/EAGLE target layers | **Not upstream**. Same pattern is present in other HEAD models (`nemotron-h.cpp:216/252`, `mimo2.cpp:98/219`, `minimax-m3.cpp:332/623`, `mistral-large4.cpp:242/472`, `deepseek4.cpp:1349`), but missing in `spark2-5.cpp`. |

### 1.3 `0002-fattn-d72-sm61.patch` hunk-by-hunk vs HEAD

`git apply --check` **fails** at HEAD because `ggml-cuda/fattn.cu:1` and `ggml-cuda/ggml-cuda.cu:79` context moved (HEAD added new includes/prelude); header file is new. Inventory summary claims "alloc-size handling", but the patch contains **no diff hunk modifying `ggml_cuda_flash_attn_ext_get_alloc_size`**; that function is only context at line 12 of the patch (HEAD has it at `fattn.cu:1185`).

| Patch hunk | HEAD status |
|---|---|
| `ggml-cuda/fattn.cu`: `#include "fattn-d72-sm61.cuh"`, `if (ggml_fa_d72_sm61::try_launch(ctx, dst)) return;` before best-kernel switch | **Not upstream**. HEAD dispatches D=72 to generic tile kernel (`fattn-tile.cuh` includes F16/F16 72x72 configs). |
| `ggml-cuda/fattn-d72-sm61.cuh` new 695-line kernel | **Not upstream**. Dedicated sm_61/sm_62 `D=72` ViT kernel: F32 Q, F16 K/V, `BQ=64/BK=32`, int8 Q/K quantization per 36-element half with `__dp4a`, FP32 `P*V`, optional FP32 mode; rejects sinks, max_bias, logit_softcap, sparse src5/6, K/V types other than F16, `Q->ne[1] < 64`. `get_mode()` returns **1 by default** when `GGML_FA_D72_SM61` is absent; code checks `cc >= 610 && cc < 700` only. Comments are French ASCII; `cudaFuncSetCacheConfig`/`__half22float2` etc used without a HIP/MUSA guard in `fattn.cu` include context. |
| `ggml-cuda/ggml-cuda.cu`: `GGML_CUDA_OP_PROFILE` instrumentation | **Not upstream**. Adds `unordered_map`/`string`, per-node `cudaEventRecord` + `cudaEventSynchronize` inside `ggml_cuda_graph_evaluate_and_capture`; active only when env set, requires graphs disabled to time real compute. This is SM61-005. |

### 1.4 Upstream feature checks (avoid duplicate PRs)

Verified in HEAD code, not just rules doc:

- `--moe-cache-mib`, `--moe-cache-cpu-share`, `--moe-cache-fit` exist in `common/arg.cpp:2813-2838`; `scripts/moe-cache-tune.py` exists; `--moe-cache-fit` implementation now in `common/common.cpp:1242` (`common_moe_cache_fit`). These are **ALREADY_UPSTREAM**; do not PR again. Note issue #30163 per-device `--moe-cache-mib` remains unimplemented (`--moe-cache-mib` still parses one `int`), #31911 fix not applied, #35042 open.
- `--ple` is an alias of `--shard` in `common/arg.cpp:3109-3111` ("may live anywhere... --ple is an alias for --shard"). This is **not** Strata/PolyStrata `--ple-gguf` PLE table loading. Local `docs/QWEN4_PACK.md`/Poly docs refer to `--ple-gguf`; do not route that to llama.cpp.
- Speculative types verified in `common/speculative.cpp:74-86`: `draft-simple`, `draft-eagle3`, `draft-mtp`, `draft-dflash`, `draft-dspark`, `draft-dflash2`, `draft-lilicorr`, `ngram-*`; flags `--spec-type`, `--spec-draft-n-max`, `--spec-draft-p-min`, `--spec-ngram-mod-n-match/min/max`, `-ctkd`, `-ctvd`, `-ngld` exist (`common/arg.cpp:4263,4276,4380,4447-4478`).
- All flags used by `scripts/run_llama.sh` were checked against `common/arg.cpp`: `--jinja`, `--mmproj`, `--lora`, `-ngl`, `-ngld`, `-np`, `-fa`, `-ctk`, `-ctv`, `-ctkd`, `-ctvd`, `--spec-type`, `--spec-draft-n-max`, `--spec-draft-p-min`, `--spec-ngram-mod-*`, `--reasoning-effort`, `--chat-template-kwargs`, `-c`, `-t`, `--host`, `--port`, `-fit` (used by `bench.py`) all exist.
- `GGML_OP_CUSTOM` exists upstream in `ggml/src/ggml-cuda/ggml-cuda.cu:2310,4097` using the newer `ggml_internal_op_id` / `ggml_cuda_op_internal` / `ggml_cuda_internal_op_supported` API; there is no `GGML_CUDA_OP_PROFILE`.
- `ggml_cuda_i8_blas_available` from the sd.cpp `ggml` fork base (`5db9ef67`) is **not present anywhere in HEAD**; `ggml-cuda/mm.cu` uses `cublasGemmEx`/`cublasSgemm` without that helper. That hunk needs redesign, not direct apply.
- `conv2d.cu:394` at HEAD already has `use_simt = MTHREADS || (!use_mma && IC * KW * KH >= 64)`, so the local "direct-conv eligibility/architecture gate" is **ALREADY_UPSTREAM**; Winograd/pointwise SGEMM paths are not.
- `ggml-cuda/ggml-cuda.cu:98` includes `<nvml.h>` unconditionally on non-HIP/MUSA; `ggml-cuda.cu:357` `dlopen("libnvidia-ml.so.1")` and resolves `nvmlInit_v2`, `nvmlShutdown`, `nvmlDeviceGetHandleByPciBusId_v2`, `nvmlDeviceGetBrand`. Upstream issue #32847 (open) documents missing-header/Typedef failures; local `ocr/nvml_inc/nvml.h` is a workaround matching those 4 symbols.
- `llama-quant.cpp:488-521`: `tensor_type_fallback` warns and falls back to F16 when `ne[0]` is not divisible by block size; for 4304 (not divisible by 32) it logs "must use F16 due to unusual shape". `conversion/ernie.py:160-215` (`PaddleOCRVisionModel`) does not pad vision FFN dimensions. Local `ocr/pad_mmproj_4320.py` pads BF16 4304 -> 4320 with zeros; local metadata confirms `clip.vision.feed_forward_length = 4304`, 27 `ffn_down` tensors.
- Control vectors: PR #33786 (`model : apply control vectors in qwen4exp`) is **MERGED** 2026-12-05; HEAD `src/models/qwen4exp.cpp:612-613` has `res_hc = build_cvec(res_hc, il); cb(res_hc, "l_last", il);`. Local `scripts/run-steering-vector.sh`/`docs/DS4_GEMS_INTEGRATION.md`/`docs/DS4_PORT_CONTRACTS.md` still say "#33786 missing" — stale local docs. `tools/cvector-generator/cvector-generator.cpp:331-338` still selects only tensors starting `l_out`; qwen4exp emits `l_last`/`ffn_out`. No matching PR found for generator `l_last`; related open issues: #32503 (cvector direction offset/final layer), #32341 (control vectors multi-turn KV). This is an upstream limitation candidate, but not backed by a local patch.

### 1.5 `patches/sd.cpp/ttv-ggml-cumulative.patch` and parakeet `0000` hunk status

- `common.cuh` Pascal `ggml_cuda_i8_blas_available`: **not applicable at HEAD** (function gone; base is sd.cpp ggml `5db9ef67`).
- `conv2d.cu`: `use_simt` eligibility **already upstream** at HEAD (generalized); Winograd Conv2D + pointwise FP32 `cublasSgemm` path **not upstream**; uses `SD_DISABLE_SM61_WINOGRAD2D`/`SD_SM61_WINOGRAD2D_MIN_CH`, active when `!use_mma` (includes Volta and other pre-Turing CUDA), default-on; no backend-op tests in local patch.
- `conv3d.cu`: Winograd Conv3D + pointwise FP32 `cublasSgemm` path **not upstream**; uses `SD_DISABLE_SM61_WINOGRAD`/`SD_SM61_WINOGRAD_MIN_CH` plus `SD_PROFILE_CONV3D` debug prints; default-on when `!use_mma`; numeric change (PSNR/SSIM measured, not bit-exact).
- `fattn-sm61-i8.cuh` + `fattn.cu` hook: **not upstream**; code guarded by `#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)`; runtime requires env `SD_SM61_FA2` (opt-in), sm_61 only (`cc < PASCAL || cc >= VOLTA` rejects), D=64/128, F16/F32 KV, rejects mask/sinks/kv_rows/max_bias/softcap; does not check causal flag; local measurements are diffusion TTV/TTI only.
- `ggml-cuda.cu` `ggml_cuda_min_graph_cc` (opt-in `GGML_CUDA_PASCAL_GRAPHS=1`) / `SD_PROFILE_OPS`: Pascal CUDA graph gate change **duplicates open PR #27721** (HEAD `ggml-cuda.cu:2903` still `cc < GGML_CUDA_CC_VOLTA`); local opt-in measurement in TTI is neutral (`4.58` vs `4.54/4.58 s`, `docs/REJECTED.md`). `SD_PROFILE_OPS` debug profiler not upstream.
- parakeet `0000`: `GGML_OP_CUSTOM` dispatch hook targets parakeet's vendored `third_party/ggml` at base `2eac2e7`, not llama.cpp; `pk_cuda_compute_custom`/`pk_cuda_is_custom_op` are parakeet-specific; HEAD llama.cpp already has internal custom-op support. `GGML_CUDA_OP_PROFILE` instrumentation not upstream and overlaps local SM61-005/057/061 debug profilers. `pk-conformer-sm61.cu`/`pk-tdt-sm61.cu` are parakeet-specific.

---

## 2. Duplicate-check results

`gh` is authenticated as `KGoldenboy` (read-only queries used). Queries ran 2026-12-20 against `ggml-org/llama.cpp`. Shallow mirrors lack history; upstream commit/PR dates were read from GitHub API.

### 2.1 Explicitly requested issue cross-checks

| Issue | State / reason | Last activity | Relevance to local items / decision |
|---|---|---|---|
| #30235 | **CLOSED / COMPLETED** 2026-11-18 | 0 comments | "CUDA: Pascal DP4A MMQ config uses I=64 for Q8_0; I=128 gives +12% pp512 on sm_61". HEAD `mmq-config-pascal-dp4a.cuh:98-108` inspected: 11 Q8_0 rows, only the two n=64 rows use `I=128`, the rest still `I=64`; no local SM61 item targets this file. No local action. |
| #30163 | **CLOSED / NOT_PLANNED** 2026-11-26 (stale) | comment 2026-12-18 asking for per-device support | "Allow --moe-cache-mib to be comma separated per-device". HEAD `common/arg.cpp:2813-2820` still parses a single `int`. No local item; do not claim local duplicate. |
| #31911 | **OPEN** | 1 comment | "scripts/moe-cache-tune.py: device_room() under-reports free VRAM when a draft model is loaded". HEAD `scripts/moe-cache-tune.py:505-513` still sums all device buffers across the whole log; issue body includes a fix diff. No local patch; not a local item. |
| #35042 | **OPEN** | comments 2026-12-17/18; linked contributor PR discussion | "--moe-cache-fit keeps all experts on the GPU when an unrelated -ot is given, then the load fails with OOM". HEAD moved fit logic to `common/common.cpp:1242`; no local item. |
| #28338 | **CLOSED / NOT_PLANNED** 2026-10-21 (stale) | JohannesGaessler comment 2026-09-05 | "CUDA OOM hard-abort in ggml_cuda_op_top_k ... GTX 1080 Ti". No local patch/item. |
| #22032 | **CLOSED / NOT_PLANNED** 2026-06-19 (stale) | comment notes local application of PR #22137 | "Pascal FA crash ... >24K context". PR #22137 is CLOSED unmerged; HEAD `ggml-cuda/fattn-common.cuh:924` still gates KV_max mask scan on `Q->ne[1] >= 1024 || Q->ne[3] > 1`; open PR #33881 (2026-12-06) touches FA mask scan for partial/shared masks. Relevant as context for Pascal FA; local SM61-004 kernel bypasses generic mask scan for its D=72 path (and rejects invalid mask shapes); no local PR duplicates #22137. |
| #19020 | **CLOSED / COMPLETED** 2026-01-23 | JohannesGaessler: expected slow for head size 576/512 on Pascal | "Flash Attention - GLM-4.7-FLASH || Pascal Slow". Context only; reinforces D=72 dedicated-kernel motivation but is not the same head size/profile. |
| #32718 | **OPEN** | 5 comments; Pascal 2x GTX 1070 data point 2026-11-25 | `inkling2_loop` multi-GPU layer split co-location. No local item/patch; unrelated to local Pascal kernels except sharing model family. |
| #32744 | **CLOSED / COMPLETED** 2026-12-16 | comments through 2026-11-26 | MoE cache shared experts on looped `inkling2` stored 3x. HEAD `src/llama-moe-cache.cpp:1071` has canonical physical-layer dedup logic; no local item. |

### 2.2 Additional relevant upstream issues/PRs

| Issue / PR | State | Relevance |
|---|---|---|
| #34205 | **MERGED** `77aef257b3` 2026-12-17 | Aion Instruct conversion/runtime/vocab/tests. Makes SM61-001 ALREADY_UPSTREAM. |
| #34316 | **MERGED** `42db93ea2b` 2026-12-10 | Spark2.5 DSpark: `fc_norm`, optional Q/K norms, `wqkv_gate`, converter `mask_embd` + `swa_window_size+1`. Supersedes main SM61-002 hunks. |
| #34254 / #34431 / #29286 / #32218 | **MERGED** | Optional attention biases; erf GELU for Spark/DFlash; `n_embd_inp_enc` sanity check; Inkling 2 DSpark. All main SM61-002/supporting hunks upstream. |
| #31985 | **OPEN** (stale label, updated 2026-12-11) | "Dspark not working with spark x2.6 architecture": load failed on missing `blk.0.attn_q_norm.weight` (pre-#34316); comment links XHToken fork. Local GGUF still has no `mask_embd` and raw `sliding_window=512`; residual local patch hunks (`block_uniform || markov_w1`, `n_swa += 1`) are not upstream. Do not open duplicate issue; validate on HEAD/comment there if maintaining old GGUF. |
| #31295 | **OPEN draft** (created 2026-10-28) | "spark: support Spark 4B 1026 DSpark draft model". Diff touches `src/models/spark2-5.cpp` only adding `res->t_layer_inp[il] = inpL` (already at HEAD line 70); does NOT add `t_layer_inp[n_layer]` (`extract_final_inp`). |
| #33875 | **OPEN** | ERNIE 5.5 + DSpark draft path; touches DSpark/dflash; not a duplicate of local residual unless compatibility logic overlaps. |
| #31472 / #33616 / #33091 | **OPEN** | DFlash/DSpark temp-0 identity divergence; Ergo DSpark missing `t_layer_inp`/NaN; Inkling padded vocab mismatch. Context for DSpark correctness; none duplicate local patches bit-for-bit. |
| #32847 | **OPEN** | Compile bug missing `nvml.h`/NVML typedefs on Jetson/CUDA 11.4; regression from #30672; comments point to `cuda-nvml-dev`. Local `ocr/nvml_inc/nvml.h` is a workaround; use existing issue, do not file duplicate. No PR found. |
| #27721 | **OPEN** (updated 2026-12-19) | "CUDA graphs on Pascal (sm_61): +40% on MoE, +7% on dense, no regression" — one-line gate `CC_VOLTA` -> `CC_DP4A`. Duplicate of SM61-061; do not open competing PR. |
| #34201 | **OPEN draft** (created/updated 2026-12-09) | "cuda : int8 K.Q for the flash-attention tile kernel on Pascal (sm_61)" by goodtiding5. Overlaps SM61-004 and SM61-060; local OCR notes explicitly call it "type PR llama.cpp#34201". |
| #34930 | **OPEN** (created 2026-12-16) | "cuda : add DP4A BFP MUL_MAT and FlashAttention for Pascal (sm_61)" by space192; D in {64,128,256}, F16/BF16/Q8_0 KV. Overlaps SM61-004/060. |
| #34204 | **OPEN** | "Research: int8 K.Q for the flash-attention tile kernel on Pascal (sm_61)" — issue-first thread for Pascal FA int8. Local kernel should be coordinated here. |
| #33786 | **MERGED** 2026-12-05 | `model : apply control vectors in qwen4exp`; HEAD has `build_cvec` in `qwen4exp.cpp:612`. Local docs claiming missing #33786 are stale. |
| #32503 / #32341 | **OPEN** | `llama-cvector-generator` direction/final-layer issue; control vectors vs LoRA KV cache behavior. Related to SM61-079's generator `l_out` limitation, not duplicates of a local patch. |
| #33881 | **OPEN** | FA mask scan for partial last Q tile/shared mask; related to #22032 context. |
| #32847, #35175, #34949, #34604, #32375, #33196 | **OPEN** | Pascal build/launch/slow/corruption/DP4A issues; context only. Open PRs #35224/#35227/#35228/#34930/#34201 exist for Pascal build/kernels; local pack should avoid conflicting entries. No Winograd PR/issue found by `gh search prs/issues` (open or closed). No PaddleOCR 4304/mmproj padding issue/PR found. |
| #31234 / #34122 named in `All_benchmarks.md` | Not revalidated individually | Referenced only in local benchmark notes; no local patch tied to them. |

**Duplicate-check verdicts for proposed actions:**
- `SM61-003` spark2-5 final-layer input: **pass** for a small focused PR (no matching issue/PR; other models already use the pattern; #31295 only adds `t_layer_inp[il]`). Still needs a test/repro with `target_layer_ids` containing `n_layer`.
- `SM61-004` / `SM61-060`: **fail for direct PR** — open draft #34201, open #34930, open research #34204; issue-first required.
- `SM61-058` / `SM61-059`: no matching Winograd PR/issue found -> **pass for issue**; still issue-first for new default-on CUDA algorithms.
- `SM61-061`: **duplicate** of #27721; no new PR.
- `SM61-072`: no matching issue/PR found -> **pass for issue**.
- `SM61-073`: **duplicate issue #32847**; do not file duplicate; comment/PR referencing it.
- `SM61-001` / `SM61-002`: **already upstream** (merged PRs); stop.
- `SM61-008`: flags already upstream; no PR.

---

## 3. Item-by-item table (llama.cpp, shared, and ggml/kernel/GGUF/build candidates)

**Legend.** `A` = commit gate: `Assisted-by: DeepSeek` required for llama.cpp (never `Co-authored-by:`), PR template AI disclosure `YES`, public text ends `_Written with DeepSeek_`; `D` = duplicate-check result (`pass`, `FAIL`, `dup #`, `N/A`). `H=yes` = http(s) body/human confirmation still required (llama.cpp AGENTS.md forbids autonomous submission without human oversight).

| SM61 ID | Source | Upstream HEAD status | Disposition | Target files (llama.cpp or other repo) | Non-Pascal backend risk | Minimal split / gate |
|---|---|---|---|---|---|---|
| **SM61-001** | `patches/llama-qwen4/0001-spark-dspark-aion.patch` (Aion hunks) | **ALREADY_UPSTREAM** via #34205 (`77aef257b3`): `src/models/aion.cpp`, `conversion/aion.py`, arch/vocab/model/tests. Local custom Aion implementation and 2B type are superseded. | **ALREADY_UPSTREAM** | None for PR; upstream files already changed. | None (upstream). CPU/Vulkan/Metal unaffected. | `patch_file: null`. Drop Aion hunks from local build stack. Verify local Aion GGUF loads on HEAD; local LUKS symlink was unmounted during audit, so not verified. A=N/A; D=dup #34205. |
| **SM61-002** | same 0001 patch (dflash.cpp/model fields) | Main hunks **ALREADY_UPSTREAM** via #34316/#34254/#34431/#29286: `fc_norm`, optional Q/K norms, `wqkv_gate`, gate graph, FFN hidden_act/erf GELU, `res->t_layer_inp[il]`. Residual NOT upstream: `hparams.n_swa += 1` for DSpark, `get_key(ROPE_FREQ_BASE_SWA)`, `dspark.cpp` `block_uniform` only for `dspark_mask_embd`. Local Spark-X2.6 DSpark GGUF observed: `sliding_window=512`, `hidden_activation=gelu`, `fc_norm.shape=[2560,5]`, `attn_gate` present, `markov_w1/w2` present, **no `mask_embd`**. | **ALREADY_UPSTREAM** (main); residual stays local / issue #31985 only if old-GGUF regression proven | None for PR. If old-GGUF compatibility is pursued: `src/models/dflash.cpp`, `src/models/dspark.cpp` (issue-only). | None for upstream hunks. Residual mask/graph change backend-neutral (CPU/CUDA/Metal same graph). Do not submit unconditional `n_swa +=1`: converter-produced GGUFs already have +1; would double-count. | `patch_file: null`. Drop main hunks; do not bundle residual into a PR. A=N/A; D=dup merged PRs + open #31985. |
| **SM61-003** | same 0001 patch (`spark2-5.cpp`, `dspark.cpp`) | `res->t_layer_inp[il] = inpL` **ALREADY_UPSTREAM** (`spark2-5.cpp:70`). Not upstream: `extract_final_inp`/`t_layer_inp[n_layer]` in `spark2-5.cpp`; `block_uniform || dspark_markov_w1` in `dspark.cpp`. Local Spark GGUFs have `target_layers=[3,11,19,26,34]`, `n_layer=36`, so final-layer hunk is not exercised locally. | **PR_DIRECT** (isolated `spark2-5` hunk) + **ISSUE_FIRST** for `dspark.cpp` residual | `src/models/spark2-5.cpp` for PR; `src/models/dspark.cpp` only via issue #31985 (patch null). | Low/none: graph-only opt-in path (`embeddings_layer_inp[n_layer]` false by default => byte-identical default); CPU/CUDA/Vulkan/Metal same ops. | Patch only `src/models/spark2-5.cpp` final-layer input capture (pattern from `nemotron-h`/`mimo2`/`mistral-large4`); do NOT include `dspark.cpp`, `dflash.cpp`, or Aion hunks. Add test/repro with `target_layer_ids` containing `n_layer`; if no model/repro, defer/drop. Split `dspark.cpp` `block_uniform` to #31985 issue (no patch until validated on HEAD with existing Spark GGUF). A=yes; D=pass for spark2-5 (no matching PR/issue; #31295 only adds `t_layer_inp[il]`); H=yes. |
| **SM61-004** | `patches/llama-qwen4/0002-fattn-d72-sm61.patch` (fattn.cu + new header) | **NOT upstream**. HEAD uses generic tile kernel for D=72. Open overlaps: draft #34201 (int8 K.Q tile Pascal), #34930 (DP4A BFP FA Pascal), research #34204. Code default `GGML_FA_D72_SM61` mode=1 (default-on for sm_61/sm_62), contrary to docs/inventory; no alloc-size diff; French comments; unguarded HIP/MUSA compile path; uses `std::memcpy` on `dst->op_params`. | **ISSUE_FIRST** | If approved: `ggml/src/ggml-cuda/fattn-d72-sm61.cuh` (new), `ggml/src/ggml-cuda/fattn.cu`; add/verify case in `tests/test-backend-ops/attention.cpp` (existing D72 F16 cases at lines 1847/1849/2162). | Runtime gate `cc >= 610 && cc < 700` => sm_70+ unaffected at runtime; CPU/Vulkan/Metal unaffected. **Compile risk** HIP/MUSA because header included in `fattn.cu` without guard (uses CUDA APIs/half types); sm_62 included; default-on changes Pascal behavior. | `patch_file: null` in Wave 3 until issue agreement on #34204/#34201/#34930. Then one patch: kernel + 4-line hook only; make opt-in default-off (or justify default change); wrap CUDA-only code for HIP/MUSA; remove French comments; no `GGML_CUDA_OP_PROFILE`. Evidence: isolated A/B `GGML_FA_D72_SM61=0` vs `=1` same binary, `test-backend-ops` D72, OCR recall parity. A=yes; D=**FAIL** (open PRs #34201/#34930 + issue #34204); H=yes. |
| **SM61-005** | same 0002 patch (`ggml-cuda.cu` `GGML_CUDA_OP_PROFILE`) | **NOT upstream**. Per-node event record + `cudaEventSynchronize` inside graph loop; requires `GGML_CUDA_DISABLE_GRAPHS=1` for real timings. Overlaps local `SM61-040`/`057`/`061` debug profilers. | **KEEP_LOCAL** | None. If ever, `ggml/src/ggml-cuda/ggml-cuda.cu` (not proposed). | None if excluded; CUDA-only debug, serializes graph if enabled. | `patch_file: null`; strip from 0002 patch. No upstream PR (debug-only/low value). A=N/A; D=N/A. |
| **SM61-008** | `scripts/run_llama.sh` | Every flag used verified in HEAD `common/arg.cpp`/`speculative.cpp`: `--spec-type draft-dspark/dflash/mtp/ngram-mod`, `--spec-draft-n-max/p-min`, `--spec-ngram-mod-n-match/min/max`, `-ctkd/-ctvd`, `--reasoning-effort`, `--chat-template-kwargs`, `--mmproj`, `--lora`, `-ngld`, `-np`, `-fa`, caches. No local code gap. Local docs drift: script has 18 profiles (comment says 12); `architecture.md` claims llama-qwen4 binary while default is stock `f5b4584`; aion fallback to `llama-qwen4` becomes unnecessary after #34205. | **KEEP_LOCAL** | None (rig launcher, `/home/arco/apps/...` paths, LUKS symlinks, private profiles). | None. | `patch_file: null`; no PR. Update local docs/profile count after dropping 0001. A=N/A; D=N/A. |
| **SM61-012** | `docs/BENCH_METHOD.md` | Local methodology (one engine at a time, PCIe tag, thermal A/B/B/A, >=5% adoption, NIAH/WER/PSNR gates, noise). No upstream equivalent; lacks required `llama-bench`/`llama-perplexity` full-output format. | **KEEP_LOCAL** | None. | None. | `patch_file: null`; use as local quality protocol only. A=N/A; D=N/A. |
| **SM61-014** | `All_benchmarks.md` | Mixed-engine report. llama.cpp rows are server chat/NIAH timings with private prompts, not `llama-bench`/`llama-perplexity`; some pre-x16/untagged; mixes Strata/Poly/Extensa/TTI/ASR/TTS. Useful local evidence source, not upstream-formatted benchmark report. | **KEEP_LOCAL** | None. | None. | `patch_file: null`; re-measure any llama.cpp perf claim per §5 before upstream use. A=N/A; D=N/A. |
| **SM61-015** | `bench/results.metrics.jsonl` | 182 rows; engines: pascallama 41, ringloop 38, strata 27, prism 26, kobold 24, strata-poly 15, llamacpp 5, kindi 4, unknown 2. Sanitized (no prompts/paths/raw logs); mostly legacy; no `llama-bench`/perplexity schema. | **KEEP_LOCAL** | None. | None. | `patch_file: null`; not reproducible upstream evidence. A=N/A; D=N/A. |
| **SM61-016** | `bench/bench.py` (+ `bench/vision.py`, README) | Local harness hardcodes `PRISM_DIR`/Kobold/Kindi paths, records `text[:1500]`, temp 0.6 chat completions. Not llama.cpp code; README says optional/not source of truth. | **KEEP_LOCAL** | None. | None. | `patch_file: null`. A=N/A; D=N/A. |
| **SM61-018** | `BUILD.md` | Local pinned build commands. llama.cpp section still applies 0001 to `72a780e`; obsolete for Aion/DFlash/Spark; OCR section applies 0002. Records CUDA 12.8 / CUDA 13 drops sm_61, conda GCC 14.4, `CMAKE_CUDA_HOST_COMPILER`. | **KEEP_LOCAL** | None (local docs). | None. | `patch_file: null`; update local docs after patch-stack cleanup. A=N/A; D=N/A. |
| **SM61-020** | `strata_poly_kindi_configs.md` | Strata/PolyStrata/Kindi configs, benchmarks, change log, rejected levers. Cross-repo overlap; no llama.cpp target. | **KEEP_LOCAL** (engine docs would route WRONG_REPO_ROUTE) | None for llama.cpp; Strata/PolyStrata docs if submitted. | None. | `patch_file: null`. A=N/A; D=N/A. |
| **SM61-025** | `docs/QWEN4_PACK.md`, `docs/POLY13.md` | Qwen4 trunk/pack/MTP/DFlash2/PLE artifact guide for Strata/PolyStrata; PLE `--ple-gguf` is not llama.cpp `--ple` (`--shard` alias). | **KEEP_LOCAL** (engine docs route WRONG_REPO_ROUTE) | None for llama.cpp; Strata/PolyStrata tooling/docs. | None. | `patch_file: null`. A=N/A; D=N/A. |
| **SM61-039** | `tools/repack_experts_type.py` | Qwen4 native-expert pack repack tool; imports `_paths` and `strata_quants`, neither present in this repo's `tools/` (only `repack_experts_type.py` exists); calls `iq_pack.py` (Strata terminal tooling). Q3_K repack rejected by measurement (`47.6 -> 20.0 tok/s`, `docs/REJECTED.md`). Not llama.cpp. | **WRONG_REPO_ROUTE** | Strata/PolyStrata tooling (`Niko1221/Strata` terminal/tools or `simplexai-labs/PolyStrata`), not llama.cpp. | None for llama.cpp. | `patch_file: null`; fix missing deps if retained locally. A=N/A; D=N/A. |
| **SM61-040** | `patches/parakeet/0000-ggml-cuda-dispatch-profile.patch` (ggml-cuda.cu hunks) | Target is parakeet.cpp vendored `third_party/ggml` at `2eac2e7`, not llama.cpp. HEAD llama.cpp already has generic `GGML_OP_CUSTOM` internal-op API (`ggml-cuda.cu:2310,4097`); `GGML_CUDA_OP_PROFILE` not upstream; parakeet custom dispatch app-specific. | **WRONG_REPO_ROUTE** (profiling part KEEP_LOCAL) | `mudler/parakeet.cpp` (`third_party/ggml/src/ggml-cuda/ggml-cuda.cu` and pk files), not llama.cpp. | None for llama.cpp; CUDA hook if ported would need parakeet adaptation to `ggml_internal_op_id`. | `patch_file: null`; no llama.cpp PR. A=N/A; D=N/A. |
| **SM61-041** | same 0000 patch (`pk-conformer-sm61.cu/.cuh`) | App-specific parakeet conformer sm_61 CUDA kernels; not llama.cpp. | **WRONG_REPO_ROUTE** | `mudler/parakeet.cpp`. | Only parakeet CUDA; no llama.cpp impact. | `patch_file: null`. |
| **SM61-042** | same 0000 patch (`pk-tdt-sm61.cu/.cuh`) | App-specific parakeet TDT decoder sm_61 kernels; not llama.cpp. | **WRONG_REPO_ROUTE** | `mudler/parakeet.cpp`. | Only parakeet CUDA. | `patch_file: null`. |
| **SM61-043** | `patches/parakeet/0001-fused-conformer.patch` | Parakeet.cpp fused conformer encoder; unrelated to llama.cpp. | **WRONG_REPO_ROUTE** | `mudler/parakeet.cpp` (`src/conformer.cpp`, `relpos_attention.cpp`, `joint.hpp`, `model_loader.cpp`, `common.hpp`, `graph_builder.hpp`). | None for llama.cpp. | `patch_file: null`. |
| **SM61-044** | `patches/parakeet/0002-coop-tdt-batch.patch` | Parakeet.cpp cooperative batched TDT; unrelated to llama.cpp. | **WRONG_REPO_ROUTE** | `mudler/parakeet.cpp` (`src/model.cpp`, `tdt.cpp`, `transducer_batch.*`). | None. | `patch_file: null`. |
| **SM61-045** | `patches/parakeet/0003-bench-tests.patch` | Parakeet benchmark/test targets; unrelated to llama.cpp. | **WRONG_REPO_ROUTE** | `mudler/parakeet.cpp` (`tests/CMakeLists.txt`, bench files). | None. | `patch_file: null`. |
| **SM61-046** | `patches/parakeet/0004-sm61-glue-mel-fix.patch` | Parakeet sm_61 fused glue/mel fix; unrelated to llama.cpp. | **WRONG_REPO_ROUTE** | `mudler/parakeet.cpp` (`src/conformer.cpp`, `src/mel.cpp`). | None. | `patch_file: null`. |
| **SM61-056** | `patches/sd.cpp/ttv-cumulative.patch` (i8 GEMM/int8/requantize/sage_attention) | App-level stable-diffusion.cpp CUDA code (`src/core/cuda/i8_gemm_sm61.*`, `int8.cu`, `requantize.cu`, `ggml_extend.cpp`, `sage_attention_sm61.cu`). `sage_attention_sm61.cu` measured slower draft (`1.66x` slower than ggml fattn-tile); `i8_gemm_sm61` adopted for TTI `--i8`. Not llama.cpp. | **WRONG_REPO_ROUTE** | `leejet/stable-diffusion.cpp` (`src/core/cuda/...`), not llama.cpp. | Only sd.cpp CUDA; no llama.cpp impact. | `patch_file: null`. A=N/A; D=N/A. |
| **SM61-057** | same `ttv-cumulative.patch` (`op_prof.h`, `SD_PROFILE_OPS`) | Local sd.cpp debug profiling; not upstream llama.cpp; overlaps SM61-005/040/061 profiler variants. | **KEEP_LOCAL** | None for llama.cpp; sd.cpp if ever. | None. | `patch_file: null`. |
| **SM61-058** | `patches/sd.cpp/ttv-ggml-cumulative.patch` (conv3d.cu) | **NOT upstream** at HEAD (no Winograd conv3d in `ggml-cuda/conv3d.cu`). Base is sd.cpp ggml `5db9ef67`; code default-on for `!use_mma` (includes Volta/sm_70+), `SD_DISABLE_SM61_WINOGRAD`/`SD_SM61_WINOGRAD_MIN_CH` env names, plus unrelated `SD_PROFILE_CONV3D` debug print. Local measurements: TTI/TTV VAE PSNR/SSIM/wall time only. Duplicate search: no Winograd PR/issue found. | **ISSUE_FIRST** | If accepted: `ggml/src/ggml-cuda/conv3d.cu` (rebase to HEAD; remove `SD_PROFILE_CONV3D`; rename env to `GGML_CUDA_*`). | **Medium**: `#if !HIP && !MUSA` compile guard exists, but CUDA `!use_mma` includes sm_70/Volta and pre-Turing; default-on changes numerics/performance there; CPU/Vulkan/Metal unaffected. | `patch_file: null` in Wave 3; open scope issue (new default-on conv algorithm + opt-in/default policy). If accepted, one patch for conv3d Winograd opt-in + test-backend-ops CUDA/CPU (`test` and `perf -o CONV_3D`) on sm_61 and sm_70+; llama-bench/perplexity cannot exercise conv-only kernels (state limitation). A=yes; D=pass for issue; H=yes. |
| **SM61-059** | same `ttv-ggml-cumulative.patch` (conv2d.cu + common.cuh) | `use_simt` gate **ALREADY_UPSTREAM** at HEAD `conv2d.cu:394`; `common.cuh` `ggml_cuda_i8_blas_available` **absent at HEAD** (old fork function; obsolete/needs redesign). Winograd Conv2D + pointwise FP32 cuBLAS SGEMM **NOT upstream**; default-on `!use_mma` (Pascal/Volta), `SD_*` env names, no tests. | **ISSUE_FIRST** (only Winograd/pointwise remainder) | If accepted: `ggml/src/ggml-cuda/conv2d.cu`; drop `common.cuh` hunk and `use_simt` hunk (already upstream). | **Medium**: same `!use_mma` CUDA scope includes Volta; HIP/MUSA code guarded out by `#if`; CPU/Vulkan/Metal unaffected. | `patch_file: null`. Split: (a) drop i8_blas/use_simt hunks; (b) if maintainers want Winograd/pointwise, separate opt-in PRs after issue, with `test-backend-ops test/perf -b CUDA0 -o CONV_2D` (also sm_70+/CPU ref) and no SD debug envs. A=yes; D=pass for issue; H=yes. |
| **SM61-060** | same `ttv-ggml-cumulative.patch` (fattn-sm61-i8.cuh/fattn.cu) | **NOT upstream**. `SD_SM61_FA2` opt-in, sm_61 only, D=64/128, F16/F32 KV, rejects mask/sinks/kv_rows/max_bias/softcap; no causal-flag check; guarded `#if !HIP && !MUSA` around kernel code; local TTV/TTI measurements only. Direct overlaps: #34201, #34930, #34204. | **ISSUE_FIRST** | If accepted: `ggml/src/ggml-cuda/fattn-sm61-i8.cuh` (new), `ggml/src/ggml-cuda/fattn.cu`; rebase to HEAD fattn API (alloc-size unchanged in local patch). Coordinate on #34204. | **Medium**: runtime gate sm61 only + opt-in; sm_70+/CPU/Vulkan/Metal unaffected; HIP/MUSA guarded but needs compile test; causal/maskless scope may limit LLM use; benchmark validity risk. | `patch_file: null`; comment/coordinate in #34204, do not open duplicate PR while #34201/#34930 open. If materially distinct, explain in issue first; then one kernel+dispatch patch without SD profile/sage code, add `test-backend-ops` D=64/128 cases + llama-perplexity/bench if causal LLM path supported (currently maskless only). A=yes; D=**FAIL** (open PRs #34201/#34930 + issue #34204); H=yes. |
| **SM61-061** | same `ttv-ggml-cumulative.patch` (`ggml-cuda.cu` Pascal graphs + `SD_PROFILE_OPS`) | Local opt-in `GGML_CUDA_PASCAL_GRAPHS=1`; HEAD `ggml-cuda.cu:2903` still gates `cc < GGML_CUDA_CC_VOLTA`. **Duplicate of open PR #27721** (`CC_VOLTA` -> `CC_DP4A`, GTX 1080 +40% MoE/+7% dense). Local TTI measurement neutral (`docs/REJECTED.md`). `SD_PROFILE_OPS` debug not upstream. | **KEEP_LOCAL** | None for llama.cpp; do not submit competing PR; coordinate/comment only on #27721 if useful. `SD_PROFILE_OPS` local only. | None if kept local; enabling graphs on sm61 default would affect Pascal only, but PR #27721 owns that decision. | `patch_file: null`. A=N/A; D=**dup #27721**. |
| **SM61-062** | `patches/sd.cpp/ttv-cumulative.patch` (`src/dgl/ops/ffmpeg.cpp`) | sd.cpp/dgl `-vsync 1` -> `-fps_mode cfr`; app-level, not llama.cpp. | **WRONG_REPO_ROUTE** | `leejet/stable-diffusion.cpp` (`src/dgl/ops/ffmpeg.cpp`), not llama.cpp. | None. | `patch_file: null`. |
| **SM61-072** | `ocr/pad_mmproj_4320.py` | **NOT upstream**. Local GGUF observed `clip.vision.feed_forward_length=4304`, `ffn_up/down` BF16; HEAD `llama-quant.cpp:488-521` falls back to F16 when `4304 % 32 != 0`; `conversion/ernie.py` `PaddleOCRVisionModel` does not pad. Local tool zero-pads to 4320 + sets crop metadata (model-specific paths/defaults); local OCR recall equal, faster Q8_0. Duplicate search: no 4304/PaddleOCR mmproj padding issue/PR. | **ISSUE_FIRST** | Design choice in llama.cpp: `conversion/ernie.py` (zero-pad vision FFN to block multiple) and/or `src/llama-quant.cpp` (document/handle non-divisible rows); not local hardcoded script as-is. | **Low/medium**: conversion affects all backends; zero-padding exact before quantization; Q8_0 approximation + ~0.37% extra channels; CPU/Vulkan/Metal support Q8_0; no sm_70+ breakage. | `patch_file: null` in Wave 3; open scope issue first (converter padding vs quantizer behavior; model-specific metadata cap changes stay local). If approved, one focused PR to conversion (pad only, no private paths/default caps) + test quantize Q8_0 succeeds; vision recall parity; no llama-perplexity path for vision mmproj (state limitation). A=yes; D=pass for issue; H=yes. |
| **SM61-073** | `ocr/nvml_inc/nvml.h` | Local minimal NVML stub (4 symbols) because conda CUDA 12.8 toolkit lacks `nvml.h`; HEAD `ggml-cuda.cu:98` includes `<nvml.h>` unconditionally on NVIDIA and `dlopen`s libnvidia-ml. Existing open upstream issue **#32847** covers missing `nvml.h`/`nvmlBrandType_t`/`nvmlDeviceGetBrand`; no duplicate PR found. | **ISSUE_FIRST** (existing #32847; do not open duplicate issue) | If a fix is pursued: `ggml/src/ggml-cuda/ggml-cuda.cu` (optional NVML header/typedef guard); keep local include path stub local. | None for CPU/Vulkan/Metal/HIP/MUSA; CUDA build-only change on NVIDIA. | `patch_file: null`; reference #32847, do not file duplicate. If PR later, guard optional NVML API/typedefs and test both with and without `nvml.h`; do not upstream local stub file blindly. A=yes; D=dup/ref #32847; H=yes. |
| **SM61-078** | `scripts/check-sm61-ptx.sh`, `tests/test_check_sm61_ptx.sh` | Local lexical sm_61 scanner + CUDA 12.8 PTX compile gate; hardcodes `/home/arco/cuda-12.8/bin/nvcc`, rejects CUDA 13.x, test asserts path; used for DS4/Extensa audit. Not llama.cpp source/CI; no upstream equivalent. | **KEEP_LOCAL** | None. | None (host-side Python/shell; PTX check). | `patch_file: null`. Could be generalized later if maintainers ask; not a local PR. A=N/A; D=N/A. |
| **SM61-079** | `configs/steering/*.json`, `scripts/steering-build-pairs.py`, `scripts/run-steering-vector.sh`, `tests/test_steering_pairs.py` | Local 30-pair prompt datasets and wrapper (hardcoded `/home/arco` generator paths). Underlying llama.cpp qwen4exp control vectors **already fixed** by merged #33786 (`qwen4exp.cpp:612 build_cvec`); local docs/scripts claim missing #33786 (stale). `llama-cvector-generator` still selects only `l_out` (`cvector-generator.cpp:331-338`); qwen4exp emits `l_last`/`ffn_out`. Related open issues #32503/#32341; no matching PR for generator `l_last`. | **KEEP_LOCAL** (optional separate upstream issue note) | None for local prompts; if pursuing generator limitation: `tools/cvector-generator/cvector-generator.cpp` / `src/models/qwen4exp.cpp` via new issue first (not in local pack). | None (host tool/GGUF vector). | `patch_file: null`; update local docs re #33786. Optional upstream issue candidate (issue-first) for cvector-generator `l_out` vs qwen4exp `l_last`; needs maintainer scope and real model test. A=N/A; D=N/A (no local patch; generator issue duplicate search pass for exact `l_last` query). |
| **SM61-080** | `scripts/ple-pagecache-audit.py`, `tests/test_ple_hotlist.py` | Linux `mmap`+`mincore` page-cache probe; warns >2048 MiB for PLE path. PLE file is Strata/PolyStrata/Extensa artifact (`--ple-gguf`), not llama.cpp (`--ple` = `--shard` alias). No llama.cpp target. | **KEEP_LOCAL** | None for llama.cpp; PLE domain Strata/PolyStrata. | None. | `patch_file: null`. A=N/A; D=N/A. |
| **SM61-081** | `scripts/expert-hotlist-tool.py`, `tests/test_ple_hotlist.py` | Parses Strata `STRP`, PolyStrata ASCII counts, Extensa `EXWP0001`; exports local JSON hotlist. Engine-profile formats, not llama.cpp. | **WRONG_REPO_ROUTE** | Strata/PolyStrata/Extensa tooling (split if ever upstreamed); no llama.cpp target. | None. | `patch_file: null`. A=N/A; D=N/A. |
| **SM61-082** | `scripts/kv-trace-proxy.py`, `scripts/kv-trace-report.py`, `tests/test_kv_trace_proxy.py` | Stdlib OpenAI/Anthropic streaming proxy with JSONL cache trace; imports `ds4_common`; local diagnostic (33 tests claimed in docs, not run in this audit). Not llama.cpp; no upstream tool request. | **KEEP_LOCAL** | None. | None. | `patch_file: null`. A=N/A; D=N/A. |
| **SM61-083** | `scripts/ds4_common.py` | Hardcoded `/home/arco/cuda-12.8`, `/mnt/ssd/qwen4-nvme`, `LLAMA_SWAP_URL`; helpers for ds4 local ports. Not llama.cpp. | **KEEP_LOCAL** | None. | None. | `patch_file: null`. A=N/A; D=N/A. |
| **SM61-084** | `docs/DS4_GEMS_INTEGRATION.md`, `docs/DS4_PORT_CONTRACTS.md`, `docs/DS4_PR1411_PR1421_SM61_AUDIT.md` | Local integration/audit docs for ds4 -> sm61 ports; overlap Extensa/Strata/Parakeet; no llama.cpp code. Contains stale claim that #33786 is missing (merged 2026-12-05; HEAD has `build_cvec`); says cvector generator not built. | **KEEP_LOCAL** (engine portions WRONG_REPO_ROUTE if submitted) | None for llama.cpp; Extensa/Strata docs if routed. | None. | `patch_file: null`; correct stale llama.cpp facts locally. A=N/A; D=N/A. |
| **SM61-085** | `addons/dunno-proxy/scripts/prepare_sidecar.py` | Patches pinned DUNNO proxy copy: deterministic tool canonicalization (upstream bug: dict equality ignores key order) and opt-in `LOOP_GUARD` in minimal mode. Not llama.cpp; belongs to DUNNO engine upstream (`lotar/dunno-engine`). | **WRONG_REPO_ROUTE** | `lotar/dunno-engine` (DUNNO proxy upstream), not llama.cpp. | None. | `patch_file: null`; keep local add-on if upstream is not accepting. A=N/A; D=N/A. |
| **SM61-086** | `addons/dunno-proxy/scripts/run_with_dunno.sh`, `bootstrap.sh`, `run.sh`, presets, bench, smoke | Local llama-swap wrapper/supervisor/presets/vendor bootstrap for DUNNO; `.runtime/` and `vendor/` gitignored. Not llama.cpp. | **KEEP_LOCAL** | None. | None. | `patch_file: null`. A=N/A; D=N/A. |

---

## 4. Cross-repo / other-engine items (remaining SM61 IDs)

These IDs are not llama.cpp code changes. They are listed to satisfy full inventory coverage and explicit cross-repo routing.

| SM61 ID | Source | Disposition | Route / reason (not llama.cpp) |
|---|---|---|---|
| **SM61-006** | `patches/historical/strata-qwen4/qwen4-sm61.patch` | **WRONG_REPO_ROUTE** | `Niko1221/Strata` (historical q4lite/Qwen4 sm_61 patch, base `781d7d55`); inventory/`patches/README.md` say rollback only, superseded by Strata v0.2.29 upstream sm_61 support. Drop, do not apply. |
| **SM61-007** | `patches/historical/polystrata/0001-ple-gguf-shard.patch` | **WRONG_REPO_ROUTE** | `simplexai-labs/PolyStrata` `engine/src/poly/*`; historical `--ple-gguf` shard loader, superseded by upstream PR #496; rollback only. Not llama.cpp `--ple`. |
| **SM61-009** | `configs/llama-swap.yaml.in` | **KEEP_LOCAL** | Rig router config template; local model routes/TTL/wrappers. |
| **SM61-010** | `sm61` CLI, `scripts/run-router.sh` | **KEEP_LOCAL** | Local facade for bootstrap/verify/router scripts. |
| **SM61-011** | `scripts/gpu-run.sh` | **KEEP_LOCAL** | Local VRAM-wait wrapper for llama-swap processes. |
| **SM61-013** | `docs/HARDWARE.md`, `SYSTEM.md` | **KEEP_LOCAL** | Machine-specific hardware/toolchain/thermal notes (GTX 1080, PCIe x16 fix, CUDA 12.8). |
| **SM61-017** | `MODELS.md`, `models.lock`, `MANIFEST.md` | **KEEP_LOCAL** | Local catalogue/pins/paths/ports/storage. |
| **SM61-019** | `README.md`, `architecture.md`, `architectures.md` | **KEEP_LOCAL** | Stack overview/architecture docs; some stale counts (12 vs 18 profiles; llama-qwen4 vs stock binary). |
| **SM61-021** | `scripts/run_qwen4.sh`, `configs/strata/strata-qwen4-obliteratus.json.in` | **KEEP_LOCAL** | Strata launcher/config; overlap Strata; engine-side knob findings route to `Niko1221/Strata`, not llama.cpp. |
| **SM61-022** | `scripts/run_polystrata_qwen4.sh`, `configs/polystrata/*.json.in` | **KEEP_LOCAL** | PolyStrata launcher/config; overlap PolyStrata; engine-side findings route `simplexai-labs/PolyStrata`. |
| **SM61-023** | `scripts/run_polystrata_poly13.sh`, `scripts/build-polystrata-poly13.sh`, poly13 configs | **KEEP_LOCAL** | PolyStrata poly.13 build/launcher; overlap PolyStrata. |
| **SM61-024** | `scripts/download-isvalorum-qwen4.sh`, `scripts/prepare-isvalorum-single-shard.sh` | **KEEP_LOCAL** | Local model acquisition/shard prep; `$QWEN4_ROOT`/`/mnt/ssd` paths. |
| **SM61-026** | `patches/extensa/0001-p0-hardening.patch` (deferred-slot lifecycle) | **WRONG_REPO_ROUTE** | `dialectmaterial/extensa` (`include/extensa/models/qwen4_moe/engine.hpp`, `src/models/qwen4_moe/engine.cpp`, ops, tests). Not llama.cpp/Strata/PolyStrata. |
| **SM61-027** | same 0001 patch (DENSE_BF16 validation) | **WRONG_REPO_ROUTE** | `dialectmaterial/extensa`; Extensa-specific validation/tests. |
| **SM61-028** | same 0001 patch (gate allocation/guards) | **WRONG_REPO_ROUTE** | `dialectmaterial/extensa`; Extensa-specific guards/tests. |
| **SM61-029** | `patches/extensa/0002-p1-p4-perf.patch` (P1 FP8->INT8 dp4a) | **WRONG_REPO_ROUTE** | `dialectmaterial/extensa`; Extensa-specific ops/engine. |
| **SM61-030** | same 0002 patch (P2 Q6_32 projection) | **WRONG_REPO_ROUTE** | `dialectmaterial/extensa`; Extensa-specific kernel. |
| **SM61-031** | same 0002 patch (P3 sparse indexer) | **WRONG_REPO_ROUTE** | `dialectmaterial/extensa`; Extensa-specific kernel. |
| **SM61-032** | same 0002 patch (P4 grouped Q8 MoE prefill) | **WRONG_REPO_ROUTE** | `dialectmaterial/extensa`; Extensa-specific kernel/host batching. |
| **SM61-033** | `patches/extensa/0003-p5a-negative.patch` | **WRONG_REPO_ROUTE** | `dialectmaterial/extensa`; opt-in negative result (slower, bit-exact), keep local/drop upstream. |
| **SM61-034** | `patches/ds4-sm61/pr1411-gdn-cudagraph-mtp.patch` | **WRONG_REPO_ROUTE** | `dialectmaterial/extensa` (`engine.hpp`, `engine.cpp`); measured no clear speedup, keep opt-in off. |
| **SM61-035** | `patches/extensa/README.md`, `REBASE_NOTES.md` | **KEEP_LOCAL** | Extensa patch maps/porting plan; Extensa docs if submitted. |
| **SM61-036** | `extensa/SM61_DP4A_REPORT.md`, `SM61_OPT_V2.md`, `extensa/README.md` | **KEEP_LOCAL** | Extensa sm_61 reports/tuning; Extensa docs if submitted. |
| **SM61-037** | `extensa/bench_extensa.sh`, `benchmark_prompt.txt` | **KEEP_LOCAL** | Extensa benchmark harness; Extensa benchmark report at most. |
| **SM61-038** | `scripts/bench-extensa-*`, `build-extensa-ec6aa0a.sh`, `make-extensa-prompts.py` | **KEEP_LOCAL** | Extensa benchmark scripts; local paths; not llama.cpp. |
| **SM61-047** | `asr/stt_client/fluid_q8.py`, `chunking.py` | **KEEP_LOCAL** | ASR Fluid Q8 Python client; parakeet/audio client-side, not llama.cpp. |
| **SM61-048** | `asr/build-sm61.sh`, `asr/README.md`, `docs/ASR.md` | **KEEP_LOCAL** | ASR build recipe/report for parakeet.cpp/audio.cpp; local paths. |
| **SM61-049** | `scripts/asr-cohere.sh` | **KEEP_LOCAL** | Cohere Transcribe launcher; local fallback. |
| **SM61-050** | `patches/audio.cpp/0001-reverb-wave2.patch` | **WRONG_REPO_ROUTE** | `0xShug0/audio.cpp` (`include/engine/community_models/reverb/generator.h`, `src/community_models/reverb/generator.cpp`, `session.cpp`). Not llama.cpp. |
| **SM61-051** | `tts/reverb_sm61/reverb_sm61.cu`, `build.sh` | **KEEP_LOCAL** | Standalone sm_61 W8A8 Reverb engine; not llama.cpp. |
| **SM61-052** | `tts/reverb_sm61/reverb_sm61_engine.py` | **KEEP_LOCAL** | ctypes Python engine for standalone Reverb library; not llama.cpp. |
| **SM61-053** | `tts/gguf_reverb/*` (blind_gate, gates, warm_bench, gemm_sm61_bench.cu) | **KEEP_LOCAL** | Local TTS A/B/quality tools; not llama.cpp. |
| **SM61-054** | `tts/gguf_reverb/server.json.in`, `tts_batch.py`, `scripts/tts-phonon.sh` | **KEEP_LOCAL** | Local TTS config/batch/fallback; not llama.cpp. |
| **SM61-055** | `docs/TTS.md` | **KEEP_LOCAL** | Local TTS report; not llama.cpp. |
| **SM61-063** | `patches/sd.cpp/head-bb5af6a/ttv-head-cumulative.patch` | **WRONG_REPO_ROUTE** | `leejet/stable-diffusion.cpp` (rebase of sm_61 patch for `bb5af6a`, ideogram); not llama.cpp. |
| **SM61-064** | `patches/sd.cpp/archive/0001..0004` | **KEEP_LOCAL** | Archived granular TTI-only patch series kept for reference; superseded by cumulative patches; not llama.cpp. |
| **SM61-065** | `scripts/run-tti.sh`, `run-vid.sh`, `stop-tti.sh`, `relayvsr_x2.dgl` | **KEEP_LOCAL** | TTI/TTV launchers/profiles; overlap sd.cpp; local paths. |
| **SM61-066** | `docs/TTI_SM61.md`, `docs/TTI_TTV.md` | **KEEP_LOCAL** | TTI/TTV reports/profiles; overlap sd.cpp; docs contain internal contradiction on TTV using stock vs sm61 build (`TTI_SM61.md` says stock, `TTI_TTV.md` says sm61 default). |
| **SM61-067** | `patches/kindi/pascal-v0.9.patch` | **WRONG_REPO_ROUTE** | `ahtx/kindi`; Kindi Pascal compatibility/perf patch; optional/unverified engine. Not llama.cpp. |
| **SM61-068** | `patches/kindi/0001-run-kindi-16k.patch` | **WRONG_REPO_ROUTE** | `ahtx/kindi` (`run_kindi.sh` 16K patch); not llama.cpp. |
| **SM61-069** | `scripts/run-kindi.sh`, `configs/kindi/kindi.conf`, `docs/requirements-kindi.txt` | **KEEP_LOCAL** | Optional unverified Kindi launcher/config. |
| **SM61-070** | `ocr/certify_fast.py`, `ocr/certif_run.sh` | **KEEP_LOCAL** | OCR workbench pipeline using llama.cpp server; local corpus/scorer; not llama.cpp code. |
| **SM61-071** | `ocr/mur_ppocrv6.py` | **KEEP_LOCAL** | PP-OCRv6 text-wall fallback; local OCR pipeline. |
| **SM61-074** | `ocr/bench_paddle_blocks.py`, `ocr/bench_paddle_hybrid.py` | **KEEP_LOCAL** | OCR experiment harnesses; local baseline. |
| **SM61-075** | `ocr/RESULTS-GTX1080.md`, `resultats-gtx1080.tsv`, `NOTES.md`, `ARCHITECTURE.md`, `BUILD.md`, `docs/OCR.md` | **KEEP_LOCAL** | OCR certification reports/notes; contain llama.cpp OCR perf claims needing §5 evidence; not upstream docs. |
| **SM61-076** | `scripts/check_gpu_free.sh`, `with-gpu-lock.sh` | **KEEP_LOCAL** | Local GPU safety/lease wrappers. |
| **SM61-077** | `scripts/swap-16g.sh` | **KEEP_LOCAL** | Machine-specific swap setup. |
| **SM61-087** | `scripts/bootstrap.sh`, `build-all.sh`, `download-models.sh`, `render-configs.sh`, `verify.sh`, `probe.sh` | **KEEP_LOCAL** | Stack setup/build pipeline; applies 0001 only for llama.cpp, 0002 only in OCR build; must update after patch-stack cleanup. |
| **SM61-088** | `scripts/run.sh`, `configs/kobold/*.txt` | **KEEP_LOCAL** | KoboldCpp launcher/configs. |
| **SM61-089** | `docs/ROUTER.md` | **KEEP_LOCAL** | Local router documentation. |
| **SM61-090** | `upstream/nvdriver-616-comment.md`, `upstream/README.md` | **KEEP_LOCAL** | Staging draft for nvdriver (#616), not llama.cpp; not posted. |
| **SM61-091** | `.env.example` | **KEEP_LOCAL** | Local paths/tokens template. |

---

## 5. Perf / benchmark evidence gaps and exact reproducible commands

### 5.1 Current evidence quality

- No `llama-bench` or `llama-perplexity` raw output exists in the local repo for any llama.cpp claim. `All_benchmarks.md` uses custom chat/NIAH/code/prose timings with prompts not stored in repo; `bench/results.metrics.jsonl` is sanitized, mostly legacy engines, and has only 5 `llamacpp` rows.
- `llama-bench` at HEAD **does not support** `-md`, `--spec-type`, or `--mmproj` (verified `tools/llama-bench/README.md` and `llama-bench.cpp`; `llama-bench` parses its own limited options). Therefore DSpark/DFlash/MTP/OCR-mmproj claims cannot be expressed as `llama-bench` commands. For text-only base models use `llama-bench`; for speculative/multimodal claims use deterministic `llama-server` request timings and say so in the PR.
- `SM61-004` OCR comparison is confounded: `build-fa72` (patches + `-DGGML_CUDA_FORCE_MMQ=ON`) is compared with `llama.cpp-stock f5b4584` with `MMQ=OFF` in `docs/OCR.md`/`docs/REJECTED.md`. It also compares different commits (`bce709a` + patch vs `f5b4584`). Kernel A/B must use one binary with `GGML_FA_D72_SM61=0` vs `1` and identical MMQ/build flags. Also code default is 1 while docs say "set =1"; `inventory changes_default_behavior=false` is inaccurate.
- Local `SM61-058/059/060` evidence is from `stable-diffusion.cpp` workloads (wall time + PSNR/SSIM); no `test-backend-ops`, no CUDA-vs-CPU correctness output, no `llama-perplexity`/`llama-bench`. `SM61-060` only covers maskless non-causal use in local tests; llama.cpp causal semantics are untested.
- `SM61-014/015/018/020/025/066/075` lack upstream benchmark format: no full command lines, commit SHA, raw output, or preserved prompt/corpus for several tables; some rows pre-x16 or one-run provisional.
- Local `bench/bench.py` writes generated text into `results.jsonl` (`text[:1500]`), while `bench/results.metrics.jsonl` claims a sanitized whitelist; do not confuse the two files.
- Environment to record with every upstream perf claim (from `docs/HARDWARE.md`, live `nvidia-smi`): GTX 1080 8 GiB `sm_61` (GP104, 20 SM, 130 W cap, PCIe Gen3 x16), driver `580.196.11`, kernel `7.3.7-arch1-1`, CUDA 12.8.61 (`/home/arco/cuda-12.8/bin/nvcc`), conda GCC 14.4.0, CMake 4.4.3, Ninja, `-DCMAKE_CUDA_ARCHITECTURES=61`, exact git SHA and CMake flags, idle GPU 3 MiB, start temp <=50 C, A/B/B/A or interleaved pairs, full outputs in `<details>`.

### 5.2 Text `llama-bench` command (valid for standard models only)

```bash
# run from a clean build of the exact commit under test
./build/bin/llama-bench \
  -m /path/to/model.gguf \
  -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -t 4 \
  -p 512 -n 128 -r 3 -d 0 -o md
# optional depth sweep: -d 0,4096,16384 ; interleaved A/B pairs:
./build/bin/llama-bench -m /path/to/model.gguf -ngl 999 -fa on -p 512 -n 128 -r 5 -o jsonl
```

For Aion/Spark base-model quality/perf comparisons (after dropping 0001), run this on the same GGUF and same flags on HEAD vs any fork. Do not use `llama-bench` for `-md`/`--spec-type`/`--mmproj` because those flags are not supported by that tool.

### 5.3 Text `llama-perplexity` command

```bash
sh scripts/get-wikitext-2.sh   # downloads wikitext-2-raw/wiki.test.raw
./build/bin/llama-perplexity \
  -m /path/to/model.gguf \
  -f wikitext-2-raw/wiki.test.raw \
  -c 2048 -b 2048 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -t 4
# For KL/logit comparison against baseline:
# add --kl-divergence-base /tmp/base.kld on baseline, then --kl-divergence on candidate
```

Paste full output in `<details>`; state model/quant, backend, commit, CUDA/driver, and whether `-fa on` was used. For Aion/DFlash/Spark changes, compare against the exact previous upstream build/commit; for quantized `SM61-072`, note perplexity does not exercise the vision mmproj.

### 5.4 Speculative/multimodal claims: fixed-prompt server timing (because `llama-bench` cannot pass draft/mmproj)

For Spark/MinCPM5 DSpark (SM61-002/003), Ornith/Nemotron DFlash/MTP (SM61-008), and PaddleOCR-VL mmproj (SM61-004/072):

```bash
# Start one server, idle GPU, record exact commit/args; adapt model/draft paths.
./build/bin/llama-server \
  -m /path/to/model.gguf \
  -md /path/to/draft.gguf --spec-type draft-dspark \
  --spec-draft-n-max 3 --spec-draft-p-min 0.75 \
  -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 \
  -c 65536 -np 1 -t 4 --host 127.0.0.1 --port 8099 --jinja
curl -s http://127.0.0.1:8099/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"<FIXED PROMPT TEXT>"}],"max_tokens":256,"temperature":0,"seed":42,"stream":false}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("timings"), d.get("usage"))'
```

Run the identical fixed prompt/image on both arms (same binary; for SM61-004 env `GGML_FA_D72_SM61=0` vs `=1`), 5 repetitions, A/B/B/A; report `timings.prompt_n/prompt_per_second`, `predicted_n/predicted_per_second`, wall time, peak VRAM, and draft acceptance from server logs. Save prompt/image bytes and commands. Current repo has no stored prompt/corpus for the published numbers; that is a blocker to treating them as reproducible upstream evidence.

### 5.5 Backend-op correctness and kernel perf commands (`ggml` changes)

Verified syntax from `tests/test-backend-ops/main.cpp` (`test` compares CUDA to CPU reference; `perf` reports timing):

```bash
# D=72 F32 Q / F16 KV attention kernel (SM61-004); existing test cases include 72x72 F16 at attention.cpp:1847,1849,2162
./build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=72.*hsv=72.*type_KV=f16'
./build/bin/test-backend-ops perf -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=72.*hsv=72'
# Also confirm stock fallback paths and other types: run full FLASH_ATTN_EXT on CUDA0 and CPU reference
./build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT

# FA2 Pascal INT8 (SM61-060): D=64/128, F16/F32 KV
./build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=128.*hsv=128.*type_KV=f16'
./build/bin/test-backend-ops perf -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=128.*hsv=128'

# Winograd Conv2D/Conv3D (SM61-058/059): correctness vs CPU + perf on sm_61 and at least one sm_70+ CUDA backend
./build/bin/test-backend-ops test -b CUDA0 -o 'CONV_2D.*,CONV_3D.*'
./build/bin/test-backend-ops perf -b CUDA0 -o 'CONV_2D.*,CONV_3D.*'
```

For Winograd, upstream perf rule asks `llama-bench`/`llama-perplexity`; these conv ops are not exercised by text LLM inference, so state that limitation explicitly and offer `test-backend-ops` + image/video PSNR/SSIM alternatives; this is another reason for issue-first.

### 5.6 Isolated SM61-004 OCR kernel A/B

1. Rebase the minimal kernel onto HEAD (see SM61-004); build once with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61`, record `GGML_CUDA_FORCE_MMQ` setting.
2. Same binary, two arms: `GGML_FA_D72_SM61=0` (stock path) vs `GGML_FA_D72_SM61=1`; do not compare a patched MMQ=ON build to stock MMQ=OFF.
3. Server command for PaddleOCR-VL 1.8:

```bash
GGML_FA_D72_SM61=0 ./build/bin/llama-server \
  -m /path/to/PaddleOCR-VL-1.8.Q8_0.gguf \
  --mmproj /path/to/PaddleOCR-VL-1.8.mmproj-q8_0-800k4320.gguf \
  -c 4096 -ngl 999 -fa on -ctk f16 -ctv f16 -np 1 -t 4 \
  --host 127.0.0.1 --port 8099
# Send the same fixed base64 encoded image + prompt for each run; parse timings.prompt_per_second, predicted_per_second
# Repeat with GGML_FA_D72_SM61=1; A/B/B/A, 5 runs; also verify OCR recall is identical on fixed pages.
```

4. Add/retain `test-backend-ops` D72 output in PR details. Note `GGML_CUDA_OP_PROFILE=1` + `GGML_CUDA_DISABLE_GRAPHS=1` is debug-only and not a substitute for upstream `llama-bench`/perplexity evidence.

### 5.7 `SM61-072` quantization/vision evidence

```bash
# Reproduce upstream fallback on BF16 mmproj (source model observed at 4304):
./build/bin/llama-quantize PaddleOCR-VL-1.8.mmproj-bf16.gguf /tmp/mmproj-q8.gguf q8_0
# Expected current behavior: warning "ncols 4304 not divisible by 32 ... must use F16 due to unusual shape"
# After any conversion padding change: verify metadata feed_forward_length and all ffn_up/down tensor types Q8_0,
# then compare OCR recall/timing on fixed pages (no llama-perplexity path for vision mmproj).
```

State clearly that local `pad_mmproj_4320.py` also overrides pixel caps (`112896/800000`) and uses private paths; those parts stay local.

---

## 6. Cross-repo overlaps and routing

- **Strata (`Niko1221/Strata`)**: `SM61-006` (historical `qwen4-sm61.patch`, superseded by v0.2.29), `SM61-021` launcher/config overlap, `SM61-020`/`025` config/pack docs, `SM61-039` repack tooling, `SM61-080` PLE audit, `SM61-081` STRP parser, `SM61-084` DS4/Extensa audit reference. Any Strata-engine fix belongs in Strata, not llama.cpp. `STRATA_*` switches are already upstream per `UPSTREAM_RULES.md`; do not duplicate.
- **PolyStrata (`simplexai-labs/PolyStrata`)**: `SM61-007` historical PLE shard patch (superseded by PR #496), `SM61-022`/`023` launchers/configs, `SM61-020`/`025` docs, `SM61-039`/`080`/`081`/`084` cross-overlap. `--ple-gguf` is a PolyStrata/Strata feature; llama.cpp `--ple` is just `--shard` alias.
- **Extensa (`dialectmaterial/extensa`)**: `SM61-026`–`SM61-038`, `SM61-034`, plus `SM61-081` EXWP0001 parser and `SM61-084` audit docs. Route Extensa kernel/engine fixes to Extensa upstream; P5A negative and GDN graph patch have no clear win and should stay opt-in/local. In particular `SM61-034` and `SM61-036` overlap Extensa; do not route to llama.cpp or Strata.
- **stable-diffusion.cpp / ggml fork**: `SM61-056`–`SM61-066`. `SM61-056`/`057`/`062`/`063`/`064` are app-level stable-diffusion.cpp changes (`WRONG_REPO_ROUTE`/local archive). `SM61-058`–`061` are `ggml-cuda` kernel/graph candidates; they live on sd.cpp's `ggml` submodule `5db9ef67`, not llama.cpp HEAD. `SM61-061` duplicates open llama.cpp PR #27721; `SM61-060` overlaps open #34201/#34930/#34204; `SM61-058`/`059` have no duplicate but need issue-first/rebase/tests. Upstream HEAD no longer has `ggml_cuda_i8_blas_available`; `conv2d.cu` `use_simt` gate is already upstream.
- **parakeet.cpp (`mudler/parakeet.cpp`)**: `SM61-040`–`SM61-046`; `040` `GGML_OP_CUSTOM` hook and `pk-*` kernels target parakeet's vendored ggml; HEAD llama.cpp has newer internal `GGML_OP_CUSTOM` API, so the hook should not be upstreamed as-is. Route all to parakeet.cpp; profiling part stays local.
- **audio.cpp (`0xShug0/audio.cpp`)**: `SM61-050` patch (`generator.h/.cpp`, `session.cpp`) → audio.cpp; `SM61-051`–`055` standalone TTS/local tools (`KEEP_LOCAL`).
- **Kindi (`ahtx/kindi`)**: `SM61-067`/`068` patches → Kindi; `SM61-069` local optional launcher; engine marked unverified since 2026-12-08.
- **DUNNO (`lotar/dunno-engine`)**: `SM61-085` sidecar canonicalization/loop-guard fix → DUNNO upstream; `SM61-086` local llama-swap wrapper → `KEEP_LOCAL`.
- **OCR/llama.cpp-adjacent**: `SM61-004` (D72 kernel), `SM61-072` (mmproj padding), `SM61-073` (NVML stub) are the only llama.cpp/GGUF/build-relevant OCR items; `SM61-070`/`071`/`074`/`075` are local Python pipeline/reports. `SM61-079` steering overlaps llama.cpp control vectors (PR #33786 merged; generator `l_last` gap remains).

---

## 7. Open risks

1. **Patch base drift:** Both llama.cpp patches were made against `72a780e` (Dec 5). At HEAD `80d05b1` `0001` cannot apply (Aion exists; arch/dflash/spark hunks moved), and `0002` cannot apply (fattn/ggml-cuda include context changed). `scripts/build-all.sh` applies only `0001`; OCR build applies `0001+0002`; local `llama-qwen4` `bce709a` and stock `f5b4584` create three-way version skew vs HEAD. Any future patch must be generated from HEAD, not local clones.
2. **SM61-004 default-on mismatch and backend assumptions:** code default enables the D72 kernel whenever `GGML_FA_D72_SM61` is absent (`get_mode` returns 1), while docs say set `=1` and inventory says defaults unchanged. The kernel header has no HIP/MUSA guard in `fattn.cu`, uses CUDA intrinsics/API and `std::memcpy` on `op_params`, and lacks upstream `test-backend-ops`/perf evidence. It also has no alloc-size diff despite the inventory summary. Must not submit as-is.
3. **Spark DSpark residual semantics:** local Spark-X2.6 DSpark GGUFs lack `mask_embd` and carry raw `sliding_window=512`; upstream converter (#34316) now writes `mask_embd` and `513`. Local patch's unconditional `n_swa += 1` would double-count converter GGUFs; `block_uniform || dspark_markov_w1` and `ROPE_FREQ_BASE_SWA` loader changes are unverified against HEAD. Issue #31985 remains open. The local production `spark` profile actually runs stock `llama.cpp-stock f5b4584` in `scripts/run_llama.sh`, not the patched `llama-qwen4` build (used for Aion), so earlier Spark benchmark numbers were not produced with these residual hunks.
4. **Stale local docs / broken local tool:** `scripts/run-steering-vector.sh`, `docs/DS4_GEMS_INTEGRATION.md`, and `docs/DS4_PORT_CONTRACTS.md` say qwen4exp control vectors miss #33786; #33786 is merged in HEAD. `architecture.md` says 12 profiles and llama-qwen4 binary while `run_llama.sh` has 18 profiles and defaults to stock except aion. `docs/TTI_SM61.md` and `docs/TTI_TTV.md` contradict each other on which TTV binary is default. `tools/repack_experts_type.py` imports missing `_paths`/`strata_quants` modules.
5. **Benchmark reproducibility gap:** no `llama-bench`/`llama-perplexity` raw outputs exist; `llama-bench` cannot express draft/mmproj/spec runs; OCR A/B entangles MMQ=ON with kernel patch and different commits; benchmark prompts/corpus/scorer are not stored in repo; local `All_benchmarks.md` mixes pre-x16/post-x16 and one-run numbers. All perf PR claims need the commands in §5 plus full raw output in `<details>` and a stated "not tested" list (CPU/Vulkan/Metal, sm_70+ for CUDA kernels, non-ASCII/NGram configs).
6. **Non-Pascal regression risks in ggml candidates:** Winograd Conv2D/Conv3D in local sd.cpp patch is default-on for all `!use_mma` CUDA archs (including sm_70 Volta), uses `SD_*` env names and no backend-op tests; FA2 int8 is maskless/non-causal and lives on old ggml base; Pascal CUDA graphs is already open PR #27721; `common.cuh` i8 blas helper is absent at HEAD. HIP/MUSA guards exist for sd.cpp kernels but not for local D72 header. Any upstream attempt needs rebase, guards, opt-in/default policy, and `test-backend-ops` on multiple backends.
7. **Upstream contribution policy:** llama.cpp `AGENTS.md` requires human confirmation before any `git commit`/`git push`/`gh pr create`/comment/review; autonomous agents without human oversight must not contribute; one logical change per PR, no one-off low-value PRs, PR template AI disclosure `YES`, commit `Assisted-by: DeepSeek` (never `Co-authored-by:`), and public footer `_Written with DeepSeek_`. Duplicate checks are current as of 2026-12-20 and must be re-run before any human submission; open drafts/PRs (#34201, #34930, #27721, #33881, etc.) can change.
8. **Audit limitations:** Shallow mirror has no git history; PR/issue dates came from GitHub API, not local history. Local GPU tests/builds/tests were not run (read-only scope); benchmark/test counts in docs are self-reported. Aion local GGUF symlink target was unmounted; MiniCPM5 DSpark GGUF symlink was also broken, so their metadata could not be re-read. No `gh` write call was made.
