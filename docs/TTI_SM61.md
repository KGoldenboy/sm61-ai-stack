# TTI / TTV on `sm_61` — sd.cpp

TTI (images) uses the local `sd.cpp-sm61` branch; TTV (video) still uses the
**stock** build and therefore does **not** use the sm_61 INT8 kernels.

## TTI: `sd.cpp-sm61` (3 commits)

| Commit | Change |
|---|---|
| `80a6461` | sm_61 INT8 `__dp4a` GEMM + fused epilogue + sage-attention draft + profiler |
| `27c8f34` | BK=64 loader (+14–17 % on K≥9216), square K=4096 stays on cuBLAS |
| `fa74d2d` | opt-in Pascal CUDA graphs (no measurable gain); its `0003` submodule bump is reference only, `0004` applies to the stock `ggml` |

Measured post-x16 (512², seed 42, warm second run, i8 vs `TTI_DISABLE_I8=1`):

| Profile | Steps | i8 | raw | Gain |
|---|---:|---:|---:|---:|
| `klein2` | 4 | **4.61 s** | 6.04 s | −24 % |
| `z` | 6 | **7.50 s** | 9.96 s | −25 % |
| `anima` | 8 | **4.43 s** | 4.95 s | −10.5 % |

Kernel-level: BK=64 reaches 14.8–22.6 TOPS vs 12.1–19.8 for BK=32, 79 regs,
0 stack/0 spill, 3 CTAs/SM. In-model: turbo MLP down 41.37 → 29.85 ms; klein2
sampling 22.39 → 18.13 s, PSNR `inf`.

The first `--i8` run of a model is 4–7× slower because `w_requant` reads the
whole checkpoint from LUKS at ~150 MB/s (klein2 512²: 23.4 s cold vs 4.7 s warm).
Stage models on NVMe for short runs.

## Thermal / measurement

The card is 130 W capped and the fan is root-locked. The same 1024² workload
measured 57 s and 90 s. **Use 512² for A/B**, or per-op `SD_PROFILE_OPS=1`.
Fan unlocked: turbo 1024² 82.4/90.4 → 57.8/53.6 s; klein2 18.1 → 17.0 s.

## TTV: stock build (explicit)

`run-vid.sh` points at `sd.cpp/build-cuda`, not `sd.cpp-sm61`. The stock build
has no sm_61 INT8 GEMM. Do not compare TTV timings to TTI `--i8` timings. To
migrate, set `TTI_BIN_DIR=.../sd.cpp-sm61/build-sm61/bin` and re-bench Wan with
`--i8`; this is not done yet.

## Warm server

`run_tti.sh serve klein2 --tae` keeps the model resident; `--warm` routes to it
via `/sdapi/v1/txt2img` (the OpenAI route silently ignores `steps`). Measured
klein2 1024² warm 19.86 s vs ~23 s cold; 512² warm has no gain. Idle weight
residency is ~644 MiB, so stop the server before an LLM (`TTI_AUTOSTOP=1`).

## NVMe staging

75.8 GB of TTI/TTV models were mirrored to `models-nvme/` (71 GB on disk);
38/38 symlinks resolve there. LUKS source rate 137–190 MB/s; NVMe bursts
1.0–1.1 GB/s. Cold-load improvement was not proven because rsync populated the
page cache; drop caches/reboot to measure honestly.

## Patches

Apply `patches/sd.cpp/0001..0003` to `sd.cpp`, then `0004` inside the `ggml`
submodule. `sage_attention_sm61.cu` is a **draft** (1.66× slower than ggml
fattn-tile); do not present it as an optimization. Pascal CUDA graphs are opt-in
and measured neutral.

## Caveats

- TTI 512² is now re-benchmarked post-x16 (table above); 1024² rows still predate
  the x16 move.
- `FORCE_MMQ` A/B was dropped: recreating `build-mmq` means ~600 CUDA objects on
  4 cores, and there is no evidence it helps TTI. Default stays `OFF`.
- `fast` (TwinFlow) is retired; the default is `klein2`.
- `--force-mmq` does not exist in `run_tti.sh`; `mmq_y=96` is an ASR W3.2 idea,
  not a TTI flag.
- `base`/`turbo` symlinks were repaired to the Qwen-Image files in
  `models-nvme/`; verify them before publishing numbers.

## 2026-12-15 updates (`spectrum` cache & `sd.cpp-sm61-head`)

- **`--cache-mode spectrum` (512² A/B/B/A, ≤50 °C, fan 75 %, seed 42):**
  - `turbo` (8 steps): `14.86 s` → **`12.12 s`** (**−18.5 %**, `SSIM 0.9637`);
    1024² control `65.86 → 47.99 s` (`SSIM 0.9520`). Enabled by default in
    `run-tti.sh` (`--no-cache` opts out; `edit` stays uncached).
  - `klein` (12 steps): `easycache` `12.14 s` → **`spectrum` `10.52 s`**
    (**−13.4 %**, −38 % vs `17.07 s` uncached; `SSIM 0.9714` vs easycache,
    `0.9502` vs uncached); 1024² control `42.99 → 41.73 s` (`SSIM 0.9855`).
    Replaces `easycache` in `run-tti.sh`.
- **`sd.cpp-sm61-head` (`bb5af6a` + `sm_61` patches in `patches/sd.cpp/head-bb5af6a/`):**
  - Neutral vs `sd.cpp-sm61` (`f036d77`) on `klein2` (`6.63` vs `6.43 s`,
    PSNR `inf`) and `z-nsfw` (`16.98` vs `16.86 s`, PSNR `inf`): `sd.cpp-sm61`
    stays the general default.
  - Adopted for **`ideogram`**: unifies `ideogram` onto the `sm_61` build with
    Winograd Conv2D (`vae_decode` `2.73 → 1.19 s`, 512² `24.22 → 22.56 s` raw)
    and `--linear-type dit=i8` (**`18.58 s`** at 512², **−23.3 %**; 1024²
    control `111.85 → 85.86 s`, **−23.2 %**, `SSIM 0.9738`, `6,083 MiB` peak).
