# Architectures — Best Model per Inference Engine

Last updated: **2026-12-10**  
Machine: **GTX 1080 8 GB (sm_61)**, i7-6700K 4C/4T, 31 GiB DDR4-2666, NVMe, PCIe **Gen3 x16**.  
Detailed numbers: [`All_benchmarks.md`](All_benchmarks.md). Engine deep-dive: [`architecture.md`](architecture.md) and [`strata_poly_kindi_configs.md`](strata_poly_kindi_configs.md).

> One heavy GPU engine at a time. All launchers use `tools/check_gpu_free.sh`; idle GPU is 3 MiB.

---

## Quick map

| Engine | Port | Role | Best current choice | Script |
|---|---:|---|---|---|
| **llama-server** | `8082` | Fast dense / MoE GGUF, vision, LoRA, FR/EN | `lfm25` 118.3 tok/s (128K) · `spark` 65.6 code / 39.0 NIAH · `nemotron-bolt` 60.9 · `ornith-vl` 55.0 vision | `./scripts/run_llama.sh <profile>` |
| **Kindi** (optional) | `8093` | Fast small models, ternary, long context | `voltron` 139 · `lfm3` 107 · `lightning` 105 @16K (unverified since 2026-12-08) | `./scripts/run-kindi.sh <id>` |
| **Strata** | `8080` | Qwen4 35B-A3B, 32K, NVMe experts | **613 prefill / 46.4–47.5 decode @4K** · 46.8 @24K | `./scripts/run_qwen4.sh` |
| **PolyStrata** | `8081` | Qwen4 35B-A3B, 128K BasinKV | **702.4 / 35.0 @4K** · 414.5 / 35.3 @64K | `./scripts/run_polystrata_qwen4.sh` |
| **Extensa** | `8084` | Qwen4 35B-A3B NVFP4, 128K, dp4a MoE | **74.95 decode / 45.67 @16K** · 238 prefill (pre-x16) | `PORT=8084 $HOME/apps/extensa/run_extensa.sh` |
| **OCR** | CLI / `8000` | PaddleOCR-VL 1.8 + PP-OCRv6 wall | **98.03 % global · 216 s comparable / 42 pages** | `docs/OCR.md` |
| **ASR** | CLI / `8000` | Fluid Speech Pro Q8_0 | **180× RT** (68 s) · **244× RT** (1,232 s, B=4) | `docs/ASR.md` |
| **TTS** | `8095` / `8000` | Reverb TTS | **42.1× RT** C4 · 35.6× C2 · 46× batch | `docs/TTS.md` |
| **KoboldCpp** | `5001` | Optional RP/story WebUI | `gemma` 23.1 · `aurum` 70.5 | `./scripts/run.sh gemma` / `./scripts/run.sh aurum` |
| **TTI (`sd.cpp`)** | CLI / `1234` | Text-to-image | `klein2 --tae` 34.9 s · `klein2 --i8` 4.61 s @512² · `ideogram` 122 s (spectrum) | `./scripts/run-tti.sh <profile> "prompt"` |
| **TTV / I2V (`sd.cpp-sm61`)** | CLI | Text/image-to-video | `fast` 53 s · `fast-tae` 14–15 s · `upscale` 27 s | `./scripts/run-vid.sh <profile> "prompt"` |

---

## Best model by need

| Need | Engine | Model / profile | Measured | Why |
|---|---|---|---:|---|
| Fastest chat / drafting | Kindi | `voltron` | **139 tok/s** | 1.7B LFM3, tiny VRAM |
| Fastest 2B uncensored | Kindi | `aurum-uncensored-q6` | **105 tok/s** | Better than KoboldCpp `aurum` 70.5 |
| Fastest 8B-class | llama-server | `lfm25` | **118.3 tok/s** | 8.3B/1.5B-active MoE, 128K |
| Lowest-latency tools | llama-server | `minicpm5` | **115.9 tok/s** | 2.5B + DSpark |
| Best FR/EN balance | llama-server | `nemotron-bolt` | **60.9 tok/s** | DFlash Q8_0, tools, brief |
| Best FR style / zero-CoT | llama-server | `ministral3` | **29.2 tok/s** | Dense 8B, idiomatic French |
| Coding / agents | llama-server | `ornith` | **55.4–69.7 tok/s** | 9B Qwen3.5 + DFlash |
| Coding / agents, 32K | llama-server | `ornith-32k` | **86.7 code @32K** | 9B Qwen3.5 + ngram-mod, no drafter, 5.4 GiB (Stage 2A, one-run) |
| Coding / agents, 64K | llama-server | `ornith-64k` | **86.8 code @64K** | 9B Qwen3.5 + ngram-mod, no drafter, 6.1 GiB (Stage 2 probe) |
| Coding / agents, 128K | llama-server | `ornith-128k` | **86.8 code @128K** | 9B Qwen3.5 + ngram-mod, no drafter, 7.5 GiB, ~683 MiB margin (Stage 2 probe) |
| Vision | llama-server | `ornith-vl` | **55.0 tok/s** | 16K + DFlash + mmproj; peak 8.0 GiB |
| Cyber / RE / STEM | llama-server | `twil` | **28.4 tok/s** | Granite 4.2 Heretic; `twil-hermes` for LoRA |
| 12B quality on 8 GB | Kindi | `gemma-quasar` | **26 tok/s** | Fits 7.5 GiB; KoboldCpp is 23.1 |
| Long reasoning, 64K | Kindi | `bonsai` | **28 tok/s** | 27B ternary, 64K |
| 30B MoE, 16K | Kindi | `lightning` | **105 tok/s** | 16K default; 32K possible but tighter |
| Qwen4 32K | Strata | `strata` | **613 / 46.4–47.5** | 2,315 experts, 7,897 MiB peak, `--pcie-frac 0` |
| Qwen4 128K | PolyStrata | `strata-poly` | **702.4 / 35.0 @4K** | `main` + MMQ + `--no-draft`/stage, 8,003 MiB peak |
| OCR (42 pages) | OCR | PaddleOCR-VL 1.8 + wall | **98.03 %** | 216 s comparable; 3,085 MiB peak |
| ASR (long file) | parakeet.cpp | Fluid Speech Pro Q8_0 | **244× RT** | B=4, 1,232 s in 5.05 s |
| TTS (batch) | reverb_sm61 | Reverb W8A8 | **42.1× RT** C4 | fast cache 500 ms |
| **Best 35B quality / native 128K** | **Extensa** | `qwen4` NVFP4 | **74.95 decode / 45.67 @16K · 238 prefill** | `__dp4a` end-to-end, DFlash2 accept 68.5 %, 63/63 tests; ×2.3 Strata decode |
| Image, fastest (512² A/B) | TTI | `klein2 --i8` | **4.61 s** | 4 steps, sm_61 INT8 GEMM (raw 6.04 s) |
| Image, quality/time | TTI | `klein2 --tae` | **34.9 s** | 4 steps, 1024² (pre-x16) |
| Image, quality/time | TTI | `klein2 --tae` | **34.90 s** | FLUX.2 Klein 4B, 4 steps |
| Image, anime/NSFW | TTI | `anima --tae` | **40.14 s** | Anima Turbo v1.2b |
| Image, text fidelity | TTI | `turbo` | **117.98 s** | Qwen-Image-2.1-Turbo |
| Image, editing | TTI | `edit` | not measured | Qwen-Image + vision |
| Image, ControlNet | TTI | `z-ctrl --tae` | **103.92 s** | Z-Image + ControlNet Lite |
| Video, fastest | TTV | `fast-tae` (I2V) | **16.17 s** | Tiny VAE |
| Video, quality | TTV | `fast` | **137.78 s** | Full VAE; most time is VAE |
| Video, VACE | TTV | `vace-fast` | **162.41 s** | 49f; overexposure artifacts, prefer `vace` for clean output |
| Video upscale | TTV | `upscale --mp4` | **57.21 s** | RelayVSR x2, 640×384 → 1280×768 |

---

## Launch cheatsheet

```bash
cd /path/to/sm61-ai-stack

# llama-server (12 profiles)
./scripts/run_llama.sh list
./scripts/run_llama.sh lfm25
./scripts/run_llama.sh nemotron-bolt
./scripts/run_llama.sh ornith-vl

# Strata / PolyStrata
./scripts/run_qwen4.sh
./scripts/run_polystrata_qwen4.sh              # 128K basinkv-dflash2
./scripts/run_polystrata_qwen4.sh basinkv     # 128K no draft
./scripts/run_polystrata_qwen4.sh 32k         # 32K vram-pool

# Kindi
./scripts/run-kindi.sh list
./scripts/run-kindi.sh lightning serve --ctx 16384
./scripts/run-kindi.sh voltron chat

# KoboldCpp (optional)
./scripts/run.sh gemma
./scripts/run.sh aurum

# TTI
./scripts/run-tti.sh profiles
./scripts/run-tti.sh fast --tae --i8 "a red fox on a mossy rock"
./scripts/run-tti.sh klein2 --tae "cinematic portrait"

# TTV / I2V
./scripts/run-vid.sh profiles
./scripts/run-vid.sh fast-tae -i image.png "gentle zoom"
./scripts/run-vid.sh fast-tae --smooth "misty pine mountains at sunrise"
```

---

## Operating rules

- **One heavy engine at a time.** Strata, PolyStrata, `llama-server`, Kindi, KoboldCpp and TTI all compete for the same 8 GB.
- **`-np 1`** is enforced in `run_llama.sh`; pass `-np 4` only when concurrent requests are actually needed.
- **Strata:** `--vram-reserve-mib 256`; 24K prompt validated at 7,849 MiB peak. `192` is too tight for ~40 extra slots.
- **PolyStrata:** 128K is near the VRAM ceiling; keep `quest/int8` until `sphere/wht_int4` is A/B-tested.
- **`ornith-vl`:** 8.0 GiB peak with 1024 px images. If larger/multi-image requests OOM, add `--no-mmproj-offload`.
- **`vace-fast`:** fastest VACE path but visible overexposure on some frames; prefer `vace` (20 steps) for clean renders.
- **Legacy engines** (`pascallama`, `ringloop`, `prism`, old `kobold` rows) are excluded from the current map; they remain in `bench/results.jsonl`.
- **HT stays off** on the i7-6700K: old microcode + MDS/L1TF mitigations; the gain is marginal and DDR4-bound.

---

## Related files

- [`All_benchmarks.md`](All_benchmarks.md) — current model/engine speed tables, TTI/TTV timings.
- [`strata_poly_kindi_configs.md`](strata_poly_kindi_configs.md) — Strata / PolyStrata / Kindi flags, benchmarks, pitfalls.
- [`architecture.md`](architecture.md) — detailed stack, storage topology, constraints.
- [`README.md`](README.md) — install/usage overview.
- [`MANIFEST.md`](MANIFEST.md) — versions, smoke tests, artifacts.
