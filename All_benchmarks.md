# All Benchmarks — Current Models

Last updated: **2026-12-09**  
Hardware: **GTX 1080 8 GB (sm_61)**, i7-6700K 4C/4T, 32 GB RAM, NVMe.  
All `run_llama.sh` profiles use `-np 1`. TTI/TTV use `sd.cpp` CUDA `sm_61`. Only models reachable from the current launchers are listed; legacy engines are excluded.

> Curated snapshot, not raw data. Engine selection: [`architectures.md`](architectures.md); Strata/PolyStrata/Kindi flags: [`strata_poly_kindi_configs.md`](strata_poly_kindi_configs.md). Raw LLM runs remain in `bench/results.jsonl`; TTI/TTV artifacts are in `TTI/outputs/`.
> LLM speeds are short-generation/smoke-test measurements unless marked otherwise. TTI/TTV are single-run wall-clock times, not statistical medians.

---

## 1. LLM

### 1.1 `llama-server` — port `8082`

| Profile | Model / quant | Context | Decode | VRAM | Notes |
|---|---|---:|---:|---:|---|
| `spark` | Spark-X2.6-4B abliterated `Q4_K_M` + DSpark | 64K | **59.5 tok/s** | 6,265 MiB | DSpark, accept ~50 % |
| `minicpm5` | MiniCPM5-2B heretic `Q6_K` + DSpark `Q8_0` | 32K | **115.9 tok/s** | 3,803 MiB | Ultra-low latency |
| `lfm25` | LFM2.5-8B-A1B MoE `Q4_K_M` | 128K | **118.3 tok/s** | 6,269 MiB | EN/FR, fully VRAM-resident |
| `nemotron-bolt` | Nemotron-3.5-Bolt-E4B Heretic `UD-Q4_K_XL` + DFlash `Q8_0` | 32K | **60.9 tok/s** | 5,521 MiB | Accept 55.0 %; Q8 drafter saves 334 MiB vs BF16 |
| `ministral3` | Ministral-3-8B Uncensored `i1-Q4_K_M` | 16K | **29.2 tok/s** | 6,081 MiB | Dense 8B, bandwidth-bound |
| `aion` | Aion-1.0-Instruct-2.3B Uncensored `AD-Q6_K` | 32K | **70.0 tok/s** | 3,217 MiB | Zero-think EN/FR |
| `ornith` | Ornith-1.5-9B uncensored `i1-IQ4_XS` + DFlash `Q4_K_M` | 16K | **55.4–69.7 tok/s** | 7,607 MiB | Coding/agents; keep for text-only low-margin use |
| `ornith-vl` | Ornith-1.5-9B `i1-IQ4_XS` + DFlash `Q4_K_M` + mmproj `Q8_0` | 16K | **55.0 tok/s** | 8,001 MiB peak | Vision 448/1024 px; `-ctkd q4_0 -ctvd q4_0` required |
| `twil` | TwIL-8B Heretic `Q4_K_M` | 16K | **28.4 tok/s** | 5,849 MiB | KV `q4_0`; cyber/RE/STEM |
| `twil-hermes` | TwIL-8B Heretic `Q4_K_M` + Harbor Hermes LoRA | 16K | **24.6 tok/s** | 6,053 MiB | KV `q4_0` |
| `voltron-1.1` | Voltron-1.1-Mini Uncensored `AD-Q6_K` | 32K | **80.1 tok/s** | 1,967 MiB | LUKS symlink |
| `lfm3-atomic` | LFM3-1.7B Uncensored `AD-Q6_K` | 32K | **95.1 tok/s** | 1,967 MiB | LUKS symlink |

Run: `./scripts/run_llama.sh <profile>` · full list: `./scripts/run_llama.sh list`

### 1.2 Kindi — port `8093`

| ID | Model | Context | Decode | VRAM | Notes |
|---|---|---:|---:|---:|---|
| `bonsai` | Ternary-Bonsai-2.5-27B `PTQ1_0` | 64K | **28 tok/s** | ~6.7 GiB | Ternary, reasoning-heavy |
| `gemma-quasar` | Gemma-4-12B `QUASAR-Q4_0` | 8K | **26 tok/s** | ~7.5 GiB | Dense 12B |
| `aurum` | Aurum-2B `Q8_0` | 16K | **98 tok/s** | ~2.2 GiB | Qwen3.5 2B |
| `aurum-uncensored-q6` | Aurum-2B Uncensored `i1-Q6_K` | 16K | **105 tok/s** | ~2.0 GiB | Faster uncensored 2B |
| `voltron` | Voltron-1 Mini abliterated `Q4_K_M` | 16K | **139 tok/s** | ~1.4 GiB | Fastest small model |
| `lfm3` | LFM3-1.7B Uncensored Peymandc `Q8_0` | 16K | **107 tok/s** | ~2.3 GiB | |
| `zero-cool-iq2m` | Zero-Cool-Mini 26B MoE `IQ2_M` | 12K | **~29 tok/s** | ~7.4 GiB | Looped MoE, GPU-full |
| `lightning` | Nemotron-3.5-Lightning-30B-A3B ternary | 16K | **105 tok/s** | 8,039 MiB peak | 16K validated; 32K also runs at 105 tok/s, 8,063 MiB peak |

Run: `./scripts/run-kindi.sh <id>` · Kindi speeds are documented/registry values; not all were re-run today.

### 1.3 Strata / PolyStrata

| Engine | Model | Context | Prefill | Decode | VRAM | Notes |
|---|---|---|---:|---:|---:|---|
| `strata` (`:8080`) | Qwen4-35B-A3B-OBLITERATED `UD-IQ4_XS` | 32K | **354.6 tok/s** @ 23,861 tok | **31.5–35.0 tok/s** | 7,849 MiB peak | 2,315 expert slots; `--vram-reserve-mib 256` |
| `strata-poly` (`:8081`) | Qwen4-35B-A3B-OBLITERATED `UD-IQ4_XS` | 128K | — | **20.9–23.1 tok/s** | 7,599 MiB | Current BasinKV `quest/int8` + DFlash2 + `--defer-rank 4`; `sphere/wht_int4` not yet adopted |

Run: `./scripts/run_qwen4.sh` · `./scripts/run_polystrata_qwen4.sh`

### 1.3b Extensa — Qwen4-35B-A3B NVFP4 (`dp4a`)

| Engine | Model | Context | Prefill | Decode | VRAM | Notes |
|---|---|---|---:|---:|---:|---|
| `extensa` (`:8084`) | Qwen4-35B-A3B **NVFP4** (RadixArk) + DFlash2 | 128K | **236.7–238.4 tok/s** @ 418 tok · **472.1** @ 16K | **68.98–74.95 tok/s** · **45.67 @ 16K ctx** | 7.56 GiB planned / 7.81 free | Fork `KGoldenboy/extensa`, tag `sm61-dp4a-v1` (PR upstream #6/#7); `__dp4a` int8 on all hot paths; accept DFlash2 68.5 %; 63/63 tests; +141 % vs the sm_61 port baseline |
| `extensa-uncensored` | benthecarman/Qwen4-35B-A3B-uncensored-NVFP4 | 128K | same kernels | ~same kernels, −10–25 % end-to-end | same | Same layout/tokenizer; DFlash2 acceptance drops 69 % → 47–64 % (drafter is base-model trained) |

Run: `PORT=8084 $HOME/apps/extensa/run_extensa.sh` · details: [`extensa/README.md`](extensa/README.md) · report: [`extensa/SM61_DP4A_REPORT.md`](extensa/SM61_DP4A_REPORT.md)
Comparaison rapide Strata vs Extensa (mêmes 35B-A3B) : **decode ×2.3** (31.5–35.0 → 68.98–74.95), prefill court ×0.67 (354.6@24K-token vs 238@418-token — mesures différentes), 128K natif vs 32K, et contexte 16K à 45.67 vs PolyStrata 20.9–23.1 (×2.1).

### 1.4 KoboldCpp — port `5001` (optional RP/UI)

| Profile | Model | Context | Decode | Notes |
|---|---|---:|---:|---|
| `gemma` | Gemma-4-12B `QUASAR-Q4_0` | 16K | **23.1 tok/s** | Kept mainly for KoboldLite WebUI |
| `aurum` | Aurum-2B `Q8_0` | 16K | **70.5 tok/s** | Kindi is faster for the same model |

---

## 2. TTI — `sd.cpp` (text-to-image)

| Profile | Model / config | Steps | Size | Total | Breakdown | Output |
|---|---|---|---:|---:|---|---|
| `fast` | TwinFlow Z-Image Turbo `Q5_0`, full VAE | 3 | 1024² | **39.97 s** | sampling 24.35 s, VAE 13.91 s | — |
| `fast --tae` | TwinFlow + `taef1` | 3 | 1024² | **36.65 s** | sampling 30.14 s, decode 0.93 s | `bench_fast_tae.png` |
| `fast --tae --i8` | TwinFlow + `taef1`, `dit=i8` (dp4a) | 3 | 1024² | **28.05 s** | sampling 23.89 s, decode 1.07 s | `bench_fast_tae_i8.png` |
| `z` | Z-Image-Turbo `Q4_K` | 8 | 1024² | **88.76 s** | sampling 73.06 s, VAE 14.09 s | — |
| `z-ctrl --tae` | Z-Image + ControlNet Union 2.1 Lite + `taef1` | 8 | 1024² | **103.92 s** | sampling 99.95 s, decode 0.95 s | `bench_z_ctrl.png` |
| `turbo` | Qwen-Image-2.1-Turbo `AD-Q4_K` | 8 | 1024² | **117.98 s** | sampling 82.99 s, VAE 26.86 s | — |
| `klein --tae` | FLUX.3 Klein `AD-Q4_K` + `taef2`, easycache | 16 | 1024² | **86.28 s** | 5/16 steps skipped, decode 0.98 s | `bench_klein_cache_tae.png` |
| `klein --pup` | FLUX.3 Klein + 9B prompt upsampler | 16 | 1024² | **160.32 s** | includes PUP | — |
| `klein2 --tae` | FLUX.2 Klein 4B `Q5_K_M` + `taef2` | 4 | 1024² | **34.90 s** | sampling 28.90 s, decode 0.96 s | `bench_klein2.png` |
| `anima --tae` | Anima Turbo v1.2b `Q8_0` + `taew2_1` | 10 | 1024² | **40.14 s** | sampling 35.42 s, decode 1.94 s | `bench_anima.png` |
| `fast --tae --pup-cpu` | TwinFlow + PUP on CPU (4 threads) | 3 | 1024² | **213.03 s** | ~164 s CPU PUP + 48.36 s sampling | `bench_pup_cpu.png` |
| `fast --upscale` | TwinFlow + RealESRGAN x4 | 3 | 512² → 2048² | **39.91 s** | upscale included | — |

Run: `./scripts/run-tti.sh <profile> "prompt"` · Not measured yet: `z-nsfw`, `edit`, `sdxl-nsfw`, `base`.

---

## 3. TTV / I2V — `sd.cpp` (video)

| Profile | Mode | Frames / size | Steps | Total | Breakdown | Output |
|---|---|---|---:|---:|---|---|
| `fast` | T2V | 33f, 640×384, 16 fps | 3 | **137.78 s** | TE 1.56 s, sampling 11.51 s, VAE 123.14 s | — |
| `i2v` | I2V | 33f, 640×384, 16 fps | 3 | **136.77 s** | TE 1.58 s, sampling 13.38 s, VAE 118.62 s | — |
| `fast-tae` | I2V | 33f, 640×384, 16 fps | 3 | **16.17 s** | TE 1.53 s, sampling 11.46 s, TAE 1.22 s | — |
| `fast-tae --smooth` | T2V | 33f → 63f, 640×384, 32 fps | 3 | **28.41 s** | sampling 16.94 s, decode 1.17 s, ffmpeg 2.97 s | `bench_fast_tae_32fps.mp4` |
| `vace-fast` | T2V | 49f, 640×384, 16 fps | 6 | **162.41 s** | sampling 129.61 s; LoRA SelfForcing; tiling required | `bench_vace_fast.webm` |
| `upscale --mp4` | RelayVSR x2 | 33f, 640×384 → 1280×768 | — | **57.21 s** | H.264 1.25 s; 0 OOM | `bench_relayvsr_x2.mp4` |

Run: `./scripts/run-vid.sh <profile> "prompt"`  
Not measured yet: `fast-tae-hd`, `hd`, `vace` (20-step quality profile), `wan13b-i2v`. `vace-fast` showed overexposure artifacts; prefer `vace` for clean renders.

---

## 4. Known gaps

- **LLM:** current `llama-server` numbers are smoke tests (short generations), not the 256-token protocol in `bench/results.jsonl`. A standardized re-run would make them directly comparable.
- **TTI:** missing `z-nsfw`, `edit`, `sdxl-nsfw`, `base`.
- **TTV/I2V:** missing `fast-tae-hd`, `hd`, `vace`, `wan13b-i2v`; raw T2V `fast-tae` without `--smooth` not recorded separately.
- **Legacy engines** (`pascallama`, `ringloop`, `prism`, old `kobold` rows) are intentionally excluded from this file; they remain in `bench/results.jsonl` as history.

## 5. Sources

- `MANIFEST.md` — smoke tests, current profile timings, TTI/TTV rows.
- `README.md`, `architecture.md` — current contexts, models, VRAM.
- `bench/results.jsonl` — raw LLM runs (182 rows; includes legacy engines).
- `kindi/docs/BENCHMARKS.md`, `SPEED.md`, `CARDS.md`, `run_kindi.sh`.
- `strata-qwen4/docs/bench-results/`, `polystrata/docs/bench-results/`, `BENCHMARK_UNIFIED_REPORT.md`.
- `/tmp/llama_*_bench.log`, `/tmp/strata-qwen4-obliteratus.log` — latest local runs.
- `$HOME/apps/TTI/outputs/bench_*` — TTI/TTV artifacts.
- TTI/TTV timings for `fast --tae`, `fast --tae --i8`, `klein --tae`, `klein2`, `anima`, `z-ctrl`, `pup-cpu`, `fast-tae --smooth`, `RelayVSR`, `vace-fast`: user-provided benchmark session, 2026-12-05.
