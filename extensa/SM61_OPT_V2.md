# Master Engineering Summary: Baseline to Present (`extensa` on `sm_61`) & Cross-Domain Transferability

---

## Part I — Complete Project Summary: Baseline to Present (`qwen4-sm61` → `sm61-opt-v2`)

### 1. Hardware Target & Baseline Starting Point

**Workstation:** 2016 NVIDIA GTX 1080 8 GB (`sm_61`, GP104 Pascal: 0 Tensor Cores, 2 MiB L2, 96 KiB SMEM/SM, **1:64 FP16 rate [0.14 TFLOPS]**, **8.9 TFLOPS FP32**, **35.5 TOPS INT8 `__dp4a`**, ~260 GB/s GDDR5X) + 2015 i7-6700K (4C/4T Skylake, AVX2/FMA, no AVX-VNNI) + 32 GB DDR4 (originally stuck at **2133 MT/s**, bumped in BIOS to **2666 MT/s**) + PCIe 3.0 NVMe.

**Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` (35B total, ~3B active, 40 layers, 10,240 routed experts, 19.07 GiB FP8 PLE/Engram n-gram table) + `DFlash2` speculative drafter + `3,433` resident VRAM expert slots + `16.88 GiB` pinned RAM experts.

| Stage / Milestone | Short Decode (418 tok) | 16K Decode | Prefill Speed | Serial GPU / Round | Tests |
|---|---:|---:|---:|---:|---:|
| **0. Upstream `v0.1.0`** | *Did not compile* | — | — | — | — |
| **1. Initial `sm_61` bring-up (84 LoC)** | `18.65` (`V=1`) · `12.52–20.35` | — | `110.7` (418 tok) | `~167+ ms` | 61/61 |
| **2. Pure FP32 Rewrite (Phase 2)** | **`31.15 tok/s`** | — | `197.4` (418) · `294.1` (1.2K) · `185.5` (122K) | `87.7 ms` | 61/61 |
| **3. PR #7 (`qwen4-sm61`: `__dp4a` + BIOS OC + `pf_f32`)** | **`68.98 – 74.95 tok/s`** | **`45.67 tok/s`** | `225.5–238.4` (418) · `471` (16K) | `~30.5 ms` | 63/63 |
| **4. Sprint `sm61-opt-v2` (P0–P5A, under load)** | *Needs idle bench* *(~15–20% faster GPU path)* | *Needs idle bench* | **`239.4`** (418) · **`481.7`** (16K) · **`459.1`** (32K) | **`~27.4 ms`** *(quiet-equiv)* | **79/79** |

*(Simultaneously on the same box: **Strata** `0.1.73 → 0.1.77` reached **`47.6 tok/s`** @4K, **`46.8 tok/s (+32.6%)`** @24K, **`588 tok/s`** prefill; **PolyStrata** `poly.10 → poly.12` reached **`20.9 tok/s`** @128K, **14.8 s** TTFT, **16.0 GB** RSS.)*

---

### 2. Speed Improvements (Phase by Phase)

#### Phase A — Initial Port & Purging GP104's 1:64 FP16 Cliff (`qwen4-sm61`, PR #7)
* **FP32 Purging (18.65 → 31.15 tok/s):** Removed `mul.rn.f16x2` from `E2M1`/`E4M3` unpackers, replaced scalar-emulated `mma_m16n8k16_f16` (64 `F2F` + 64 shuffles + 87.5% zero-padding) with zero-padding FP32 grouped MoE (`moe_all` `99.5 → 28.0 ms`), switched dense batched kernels to FP32, and moved prefill from emulated BF16 cuBLAS to FP32 `cublasSgemm`.
* **`Q6_32` `__dp4a` + Loop-Invariant Hoist (`gemv.cu`):** Quantized activations to `int8` with pre-scaled `x_sum16 << 5` bias folding and hoisted weight unpacks outside `for (b = 0..B-1)` → `gdn` `34.8 → 10.5 ms`, `lm_head` `17.3 → 4.6 ms`, `qsa` `10.3 → 3.4 ms`.
* **Skylake AVX2 & BIOS DDR4 OC (`cpu_nvfp4.cpp`):** Pre-permuted `x_bias12`/`x_scales` to clear Port-5 shuffle contention, raised `kChunk6` (`16 → 64`), and bumped BIOS RAM **`2133 → 2666 MT/s`** (+36% raw copy bandwidth) → real MoE miss latency fell `0.136 → 0.084–0.090 ms/miss` (`miss_cpu` `89.3 → 21.7 ms`).
* **`pf_f32` Prefill Weight Hoist + `B2` `__dp4a` MoE:** Dequantized dense weights once per layer (`blas_ws = 0 MiB`), built dual-`__byte_perm` E2M1→`int8` LUT (`fp4x8_to_i8x2`), and deferred multi-chunk prefill restores (`chunks 1–3: 16 ms`).
* **Final PR #7 Polish:** Branchless FP8/UE4M3 (`fp8_e4m3_to_f32_fast`), DFlash2 NVFP4 `__dp4a` (`draft 7.27 → 4.93 ms`, −30%), QSA INT8 `__dp4a` attention (`6.16 ms` @16K).

#### Phase B — Deep Optimization Sprint (`sm61-opt-v2`, 4+2 Commits Ahead of PR #7)
* **P1 (`18d9c16`) — Dense `Fp8Matrix` → Per-Row Symmetric `INT8` `__dp4a` (`hc.up`, `shared_*`, `gemv_fp8`):**
  * Packed `Fp8Matrix` tensors at load time as `int8_t` (`scale = absmax/127`, **0 extra VRAM**, default ON on `sm_61`, env-toggle `EXTENSA_SM61_FP8_INT8`).
  * Fused `lo` quantization into `hc_up_mix_i8_dp4a_sm61_kernel<B>` SMEM prologue; added `shared_gate_up_swiglu_i8_dp4a_sm61_kernel<B>` + `shared_down_i8_dp4a_sm61_kernel<B>`; gated out **40 dead `f32_to_f16` launches/round**.
  * **Measured:** **`hc` −41% paired** (`11.33 → 6.73 ms` under load; `~8.6 → ~5.3 ms` quiet-equiv).
* **P2 (`2ce46f1`) — SMEM-Tiled `Q6_32` `__dp4a` + `batch == 1` `__dp4a`:**
  * Staged `K=1024` `x_q8/x_sum16/x_sc32` into SMEM (`16` rows/CTA for large rows, `4` for small rows, `16` for `hc.down`, full `2048`-col `22.5 KiB` SMEM prologue for `lm_head` `tile32` argmax & `topk`).
  * Wired `batch == 1` (`V=1`) in `gemv_q6` and `gemv_nvfp4` through `<B=1>` `__dp4a`.
  * **Measured (paired under load):** **`hc −8.5%`**, **`gdn −13.5%`**, **`qsa −10.5%`**, **`lm_head −15.5%`**, **Σ serial GPU −10.7%** (`32.3 → 28.9 ms`; quiet-equiv `~30.5 → ~27.4 ms`). **418-tok prefill hit `239.4 tok/s`** (best yet).
* **P3 (`f08fd04`) — `cublasSgemm` Long-Context Sparse Indexer + QSA Sub-Timers:**
  * Replaced per-token `pooled_k` scan in `forward_prefill_gpu` (`batch > 16`) with `cublasSgemm` over each `idx` page (`qsa_indexer_select_window_gemm`, borrowing unused tail of `d_w_f32_extra` = 0 extra VRAM).
  * **Measured (paired):** **`qsa_idx` −59% (2.4×) @16K** (`945 → 389 ms`), **−64% (2.8×, 3.0× last chunk `782 → 263 ms`) @32K**; 32K prefill `444.8 → 459.1 tok/s` (+3.2%).
* **P4 (`3caaa2b`) — Register-Tiled Prefill `gate_up` + MoE Sub-Timers:**
  * Split `moe` into `shared / group / res / staged` timers (proving `moe_res ≈ 2.5–2.8 s/chunk` dominates prefill).
  * Added `nvfp4_grouped_gate_up_tiled_q8_dp4a_sm61_kernel<BM=32>` (`BN=64, BK=32`, 8 independent `__dp4a` chains, half-warp fused SwiGLU + per-16 `q8`).
  * **Measured (paired @16K):** **`moe_res` −5.8%** (`10,595 → 9,981 ms`), **`moe` −3.1%** (`14,532 → 14,083 ms`), `478.9 → 481.7 tok/s`.

---

### 3. Accuracy, Quality & Precision Improvements

1. **Per-Row `INT8` > `FP8-E4M3` in `hc.up` & `shared_*` (P1):** FP8-E4M3 only has a 3-bit mantissa in top octaves, whereas symmetric per-row `int8` gives 7+1 bits linearly across the row. Paired A/B showed DFlash2 speculative acceptance **rose from `61.9%` (FP8) to `71.4%` (`INT8`)** while remaining bit-coherent at `V=1`.
2. **Lossless/Near-Exact Kernel Parity Gates:**
   * `fp4x8_to_i8x2` LUT: **16/16 exact** E2M1 codes.
   * `hc.up` (`INT8`) vs decomposed: `max_diff = 5.3e-4`; `shared` (`INT8`): **bit-identical** to decomposed.
   * `Q6_32` SMEM (`P2`): `V=1` vs batch `tb=0` **bit-exact**; `lm_head` argmax & top-16 **100% exact token IDs** (`rows=4113`).
   * GEMM Indexer (`P3`): `2.86e-6` max score diff; **`654,880 / 654,880` (100%) exact selected cells**.
   * Tiled Prefill MoE (`P4`): **`rel = 5.9e-7`** (model shape) and **`1.9e-7`** (small shape) vs `<16>` reference—effectively bit-identical.
   * Greedy token parity verified end-to-end across all changes (`V=1`, 418, 4.7K, 16K, 32K) + **122K NIAH passkey (`BOREALIS-6104-QUARTZ`)**.
3. **Multi-Chunk Prompt Cache Seeding Fix (`P0`):** `deferred_prompt_hits_` now accumulates across *all* chunks of a >4K prefill instead of only the last chunk, improving post-prefill VRAM cache hit rates.

---

### 4. Safety, Stability, & Memory Improvements

* **0 Extra VRAM:** Total runtime footprint unchanged (`3,433` resident VRAM expert slots; `--idle-sleep` still frees GPU down to **0–5 MiB**).
* **0 Stack/Local Spills:** `/opt/cuda/bin/cuobjdump -res-usage` confirms **`LOCAL:0`** across all 50+ `sm_61` kernels (only one pre-existing `STACK:8` fixed frame on `hc_down_q6_smem<6>` with `LOCAL:0`).
* **Universal Upstream Bug Fixed (`7c4500a`):** Fixed `topk_logprobs_scratch_floats()` missing `+ 1u` OOB memory corruption in `dflash2_ops.cu` (affects all GPUs).
* **P0 Memory & Cache Integrity Hardening (`326911b` + `5828bbc`):**
  * Fixed `f32_shared_gate` +1.5 MiB OOB GPU write (`576u → 320u`).
  * Fixed dangling `sm61_q8_scratch` across `--idle-sleep` `cudaDeviceReset()` + eager init outside CUDA Graph capture.
  * Added `alignas(16)` on SMEM `uint4` arrays and `am > 1e-30f` subnormal NaN guards.
  * Closed all 6 early-exit deferred-slot leaks (`flush_deferred_keep_err` preserving root error), non-seed restore detach-first bug, `pick_restore_candidates` zombie-slot leak, 13 `EXTENSA_DENSE_BF16=1` null-pointer crashes, and pageable H2D `enqueue_gids_h2d` blocking stall.
  * **Live-proven:** 15.8K prompt aborted mid-prefill (`curl --max-time 3`) cleanly restored tail slots; immediate follow-up returned 100% coherent reasoning + Python.

---

### 5. Complete Ledger of Rejected / Reverted / Parked Tweaks

| Tweak / Experiment | Measured Outcome | Why Rejected / Parked |
|---|---|---|
| **P5A (`6e01452`): `q8` Flash-Tile-16 QSA Prefill** | **+21.7% slower** at 16K–32K *(rel 0.0)* | At 16K–32K, all KV fits in VRAM (`cap=42` pages); `128` barriers + sequential warp scan hurt vs zero-barrier `q4`. Kept **opt-in OFF**; test at 64K–128K later. |
| **P6 (`EXTENSA_VRAM_KV_PAGES=4`)** | Confounded pair (`qsa` 56.2→31.7 ms) | Heavy background load distorted CPU/GPU arms. Needs clean idle repeat. |
| **`EXTENSA_PCIE_MOE=1`** (zero-copy PCIe misses) | Regressed all splits (`24.2`, `19.6 tok/s`) | PCIe DMA & 4C Skylake AVX2 fight over the shared DDR4 memory controller. |
| **`EXTENSA_DRAFT_VOCAB=32768`** | `61.26` vs `69–75 tok/s` | Saved 1 ms draft, collapsed acceptance `68.5% → 46.9%`. Keep `81920`. |
| **Tighter spec windows (`V=4/5`, `CUM_CUT=0.08`)** | `−3%` to `−27%` | Lost more accepted tokens/round than saved in miss time. |
| **Prefill layer-start prefetch (`B<512`)** | Dense `+88 ms`, streamed `8.05→11.34 GB` | Streamed unrouted experts; `B>=512` threshold kept. |
| **`EXTENSA_DISABLE_THP_PIN=0` / `CPU_THREADS=3`** | Neutral / risks 128K OOM | Kept `EXTENSA_DISABLE_THP_PIN=1` & `CPU_THREADS=4`. |

---

## Part II — Transferability to Other Engines & Model Domains

### 1. GGUF LLM Engines (`llama.cpp`, `Kindi`, `Strata`, `PolyStrata`)

The core hardware laws discovered here transfer immediately—**how much each engine benefits depends on what it already implements**:

| Technique from This Sprint | `llama.cpp` (`ggml-cuda`) | `Kindi` (`ahtx/kindi`) | `Strata` / `PolyStrata` |
|---|---|---|---|
| **Avoid 1:64 FP16 / use `__dp4a` + FP32 `cublasSgemm`** | **Partially done.** `ggml-cuda` already uses `__dp4a` (`mmvq`/`mmq`) for `Q4_0`/`Q4_K`/`Q6_K`/`Q8_0`/`IQ4_XS` on `sm_61`, and `FORCE_MMQ` avoids slow FP16 paths. **Gap:** BF16/FP16 heads, vision encoders, or newer MoE/GDN/attention ops that fall back to `half2` math on Pascal suffer the same 64× cliff. | **Already core to Kindi.** Kindi specifically writes `sm_61` `__dp4a` cubins (falling back to byte products on Kepler) and custom 2-bit/ternary packers, reaching `~758 tok/s` prefill on GTX 1080 for Nemotron 3.5. | **Already done on hot decode** (`Q8_0`/`Q6_K` `__dp4a`, 0 spill). **Gap:** `PolyStrata` at `20.9 tok/s` / `Strata` dense prefill where BF16/FP16 staging still runs. |
| **DDR4 Memory-Controller Law (`--pcie-frac 0` / no CPU+PCIe miss overlap)** | **Directly transferable** for `--n-cpu-moe` / partial GPU offload on 4-core DDR4 hosts: avoid overlapping mapped/pinned zero-copy GPU reads with AVX2 CPU MoE execution over the same memory bus. | **Transferable** when running large MoEs (`Qwen4-35B`, `DeepSeek-V4.1-Flash`) split across 8 GB VRAM + DDR4 RAM. | **Already proven & adopted in Strata (`+32.6%` at 24K with `--pcie-frac 0`)!** |
| **VRAM Slot Expansion Must Not Trade Away CPU Miss Speed** | **Critical warning:** Don't repack CPU-offloaded MoE experts to `Q3_K` or slow generic quants just to gain 10% more VRAM slots—if CPU `vec_dot` drops from ~15 GB/s to ~5 GB/s (as happened in Strata), net tok/s collapses by >2×! | Kindi solves this via custom SIMD-friendly 2-bit formats (`IQ2_XS_128`/`IQ2_XXS_128`)—fast enough to fit all experts in 8 GB or stream cleanly. | **Already proven (`Q3_K` rejected: `47.6 → 20.0 tok/s`).** |
| **SMEM `x_q8` Staging for `Q6_32`/`Q6_K` (`P2`)** | **Transferable** to `ggml_cuda_op_mul_mat_vec_q` for multi-column (`batch=2..8`) speculative verify in `llama.cpp` if `x_q8` isn't staged in SMEM per CTA across rows. | **Transferable** for multi-token MTP/DSpine verify batches (`B=2..8`) on `sm_61`. | Worth checking in `Strata` (`hc`/`gdn` `18.3 ms` decode) if `mmvq` multi-col still hits L2 for `q8_1` inputs. |
| **GEMM Sparse Indexer (`P3`)** | **Directly transferable** if `llama.cpp` adds Qwen4's MQA block-sparse indexer (`batch > 16` prefill tiles using `cublasSgemm` instead of per-token scan). | **Directly transferable** for Qwen4-35B-A3B long-context prefill. | **Directly transferable** to `PolyStrata` (128K) / `Strata` if their QSA prefill indexer scans `pooled_k` per token. |
| **Prefix-Accumulated Cache Seeding & Deferred Tail-Slot Lifecycle (`P0`)** | Applies if using dynamic VRAM expert LRU + borrowed-slot prefill scratch. | Applies to Kindi's prompt cache + dynamic expert placement (`kindi plan`). | Applies if borrowing expert cache slots for prefill workspace. |

---

### 2. Text-to-Image (TTI) & Text-to-Video (TTV) Models (`sd.cpp`, ComfyUI, Flux / Wan / Qwen-Image / Anima / Klein)

**Here, transferability is HUGE—even bigger than for LLM decode.** Why?

In **LLM decode** (`B = 1..8`), linear layers are **bandwidth-bound GEMVs**, so DDR4/GDDR5X speed caps total gains.
In **TTI and TTV Diffusion Transformers** (`Flux`, `Klein`, `Anima`, `Qwen-Image-2.1`, `Wan 2.1/2.2`), **every denoising step processes `B = 1,024 to 65,536+` spatial/spatiotemporal tokens simultaneously!**
That flips every linear layer from **bandwidth-bound GEMV** to **compute-bound GEMM**—where Pascal's `35.5 TOPS` (`__dp4a`) vs `8.9 TFLOPS` (`FP32`) vs `0.14 TFLOPS` (`FP16`) gap gives **true 2×–10×+ multipliers**:

1. **FP8-E4M3 → Per-Row Symmetric `INT8` (`P1` Pattern) — 0 Extra VRAM, Better Visual Quality, 2×–4× Speed:**
   * Modern TTI/TTV checkpoints (`Flux FP8`, `Qwen-Image-2.1 FP8`, `Wan FP8`) ship in FP8-E4M3, which Pascal must unpack to FP32 (since `sm_61` has neither FP8 Tensor Cores nor fast FP16).
   * Converting FP8-E4M3 weights at load time (or using `INT8` / `INT8-ConvRot` GGUFs like in `sd.cpp` `--i8`) uses the **exact same 1 byte/weight**, **eliminates FP8's coarse 3-bit mantissa truncation** (better fine anatomy/textures, matching Unsloth's Qwen-Image-2.1 finding that INT8 beats FP8 on LPIPS/SSIM and your own P1 finding of `+9.5%` DFlash2 acceptance!), and runs on GP104's **35.5 TOPS `__dp4a`** pipe (`mmq` in `sd.cpp`/`ggml`) instead of 8.9 TFLOPS FP32!
   * *Note on P4's register lesson:* For `B = 1024..32768` in TTI/TTV, a register-tiled `__dp4a` GEMM **must** keep registers `<= 64/thread` (`LOCAL:0`, 50–100% occupancy) rather than P4's `110` regs—which is why `ggml`'s `MMQ` `__dp4a` (`--i8` in `sd.cpp`) already gave you huge speedups on `klein2` (23.1 s) and `anima` (25.7 s).

2. **Purge `1:64` FP16/BF16 Bounces in Custom Attention / VAE / PyTorch/ComfyUI Ops (`P5B` Pattern):**
   * Just like `vision.cpp`'s BF16 bounce (`FP32 → BF16 → cublasSgemm → BF16 → FP32`), many diffusion pipelines and VAEs cast activations or attention matrices to FP16 on CUDA even when the GPU has no Tensor Cores, silently stalling on GP104's 0.14 TFLOPS FP16 pipe.
   * Forcing **FP32 `cublasSgemmStridedBatched` + FP32 elementwise/VAE** (or **`INT8` `__dp4a` attention**, see #3) eliminates the 1:64 penalty completely.

3. **INT8 `__dp4a` FlashAttention-2 (`P5A` Pattern — Where It *Actually* Shines!):**
   * Why did P5A regress in Qwen4? Because Qwen4 QSA had `8:1` GQA (`q4` already shared KV across 4 heads) and `n_cells <= 2048` sitting in VRAM.
   * In **TTV (video generation)** and **high-res TTI** (`2K` Qwen-Image, `480p/720p` Wan video), attention is **1:1 MHA (`h_q == h_kv`)** over **`10,000–80,000` tokens** (`O(N²)` compute!).
   * Here, **2D-tiled FlashAttention-2 (`Q` tile `16–32` × `K/V` tile `32–64`) with per-block `INT8` `Q·K^T` via `__dp4a`** (`sd.cpp` has `--attn-type int8` / SageAttention-style) cuts attention FLOPs and KV traffic simultaneously—delivering genuine **2×–4× speedups** on Pascal without P5A's single-token warp-barrier penalty.

4. **Async Double-Buffered Weight Streaming & Avoiding DDR4 Contention (TTV on 8 GB VRAM):**
   * Running 14B video DiTs (`Wan 2.1/2.2`) or large TTI models on 8 GB VRAM requires layer/block streaming from system RAM (`32 GB DDR4-2666`).
   * The exact **Extensa prefill streaming lessons** apply directly:
     * **2 MiB THP pinned host memory + dedicated `copy_stream_` ping-pong staging** overlaps PCIe 3.0 x16 DMA (~11 GB/s) with GPU compute on the previous DiT block.
     * **Never run CPU offload compute concurrently with PCIe weight streaming** on a 4-core DDR4-2666 rig (they fight over the same DDR4 controller).
     * **BIOS RAM clock matters (`2133 → 2666` = +36%):** Faster DDR4 directly raises PCIe H2D streaming ceiling and prevents host-side bottlenecks during DiT block swaps.
     * **Borrow unused VRAM & `--idle-sleep`:** Auto-releasing VRAM down to `0–5 MiB` when idle lets you cleanly share the exact same 8 GB GTX 1080 between `Extensa` (LLM coding agent) and `sd.cpp` (TTI/TTV) without manual restarts.

5. **Where LLM-Only Tricks Do *Not* Transfer to TTI/TTV:**
   * Speculative decoding (`DFlash2`, `SAM`, `MTP`), `Q6_32` single-token `lm_head` argmax/top-K, and MoE LRFU expert eviction (`>90%` of diffusion models are dense or small-expert DiTs where every layer's full weights are touched per step anyway).

---

*Next step whenever you're ready: close background browsers (`load < 0.3`) and run the idle-machine benchmark on `qwen4-sm61` vs `sm61-opt-v2` (418 tok + 16K) + clean P6 (`EXTENSA_VRAM_KV_PAGES=4`) repeat + optional P5B Vision Sgemm fix!*