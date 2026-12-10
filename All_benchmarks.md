# All benchmarks — current models

Last updated: **2026-12-10**  
Hardware: **GTX 1080 8 GB (sm_61)**, i7-6700K 4C/4T, 31 GiB DDR4-2666, NVMe,
**PCIe Gen3 x16** (post-fix; idle Gen1 = ASPM).  
Method: [`docs/BENCH_METHOD.md`](docs/BENCH_METHOD.md). Rejected tweaks:
[`docs/REJECTED.md`](docs/REJECTED.md).

> **Tag every number:** `x16` means measured after removing the second NVMe
> (H2D 6.3 → 12.6 GB/s). Untagged = pre-x16/unspecified. TTI/TTV are wall-clock
> single runs, not medians; 1024² is thermal-noise dominated.

---

## 1. LLM

### 1.1 `llama-server` — port `8082`

| Profile | Model / quant | Context | Decode | VRAM | Notes |
|---|---|---:|---:|---:|---|
| `spark` | Spark-X2.6-4B abliterated `Q4_K_M` + DSpark | 64K | **39.0 NIAH / 65.6 code** | 6,265 MiB | n-max 3 + p-min 0.75, accept ~50 % |
| `minicpm5` | MiniCPM5-2B heretic `Q6_K` + DSpark `Q8_0` | 32K | **115.9 tok/s** | 3,803 MiB | Ultra-low latency |
| `lfm25` | LFM2.5-8B-A1B MoE `Q4_K_M` | 128K | **118.3 tok/s** | 6,269 MiB | EN/FR, fully VRAM-resident |
| `aurum` | Aurum-2B `Q8_0` | 64K | **98 tok/s** | 2.2 GiB | KV q8_0 |
| `nemotron-bolt` | Nemotron-3.5-Bolt-E4B Heretic `UD-Q4_K_XL` + DFlash `Q8_0` | 32K | **60.9 tok/s** | 5,521 MiB | Accept 55.0 %; Q8 drafter saves 334 MiB |
| `ministral3` | Ministral-3-8B Uncensored `i1-Q4_K_M` | 16K | **29.2 tok/s** | 6,081 MiB | Dense 8B, bandwidth-bound; n-gram rejected |
| `aion` | Aion-1.0-Instruct-2.3B Uncensored `AD-Q6_K` | 32K | **70.0 tok/s** | 3,217 MiB | Zero-think EN/FR |
| `ornith` | Ornith-1.5-9B uncensored `i1-IQ4_XS` + DFlash `Q4_K_M` | 16K | **55.4–69.7 tok/s** | 7,607 MiB | Coding/agents |
| `ornith-vl` | Ornith-1.5-9B `i1-IQ4_XS` + DFlash + mmproj `Q8_0` | 16K | **55.0 tok/s** | 8,001 MiB peak | `-ctkd q4_0 -ctvd q4_0` required |
| `twil` | TwIL-8B Heretic `Q4_K_M` | 16K | **45.0–55.6 tok/s** edit/code | 5,849 MiB | KV q8_0, ngram-mod 12/8/16; NIAH 4/4 |
| `twil-hermes` | TwIL-8B + Harbor Hermes LoRA | 16K | **24.6 tok/s** | 6,053 MiB | LoRA F16 merge abandoned (see rejected) |
| `voltron-1.1` | Voltron-1.1-Mini Uncensored `AD-Q6_K` | 32K | **80.1 tok/s** | 1,967 MiB | LUKS symlink |
| `lfm3-atomic` | LFM3-1.7B Uncensored `AD-Q6_K` | 32K | **95.1 tok/s** | 1,967 MiB | LUKS symlink |

Run: `./scripts/run_llama.sh <profile>` · full list: `./scripts/run_llama.sh list`

> **Phase 1 (2026-12-09, same-day A/B):** `spark` DSpark `n-max 7→3` +
> `--spec-draft-p-min 0.75` adopted (30.5→39.0 NIAH; 62.7→65.6 code). `twil`
> KV `q4_0→q8_0` (same speed, NIAH 0/4→4/4) + ngram-mod 12/8/16 adopted
> (27.9→45.0 edit, 55.6 warm). `ministral3` n-gram rejected (0 %, 3 modes).
> `twil-hermes` LoRA merge abandoned: `llama-export-lora` forces F16 (16 GB for
> 280 tensors) — unusable on 8 GB without a separate quantize.

### 1.2 Kindi — port `8093` (optional, unverified since 2026-12-08)

| ID | Model | Context | Decode | Notes |
|---|---|---:|---:|---|
| `bonsai` | Ternary-Bonsai-2.5-27B `PTQ1_0` | 64K | 28 tok/s | local engine removed 2026-12-09 |
| `gemma-quasar` | Gemma-4-12B `QUASAR-Q4_0` | 8K | 26 tok/s | optional |
| `aurum` / `aurum-uncensored-q6` | Aurum-2B `Q8_0` / `i1-Q6_K` | 16K | 98 / 105 tok/s | optional |
| `voltron` | Voltron-1 Mini `Q4_K_M` | 16K | 139 tok/s | optional |
| `lfm3` | LFM3-1.7B `Q8_0` | 16K | 107 tok/s | optional |
| `zero-cool-iq2m` | Zero-Cool-Mini 26B `IQ2_M` | 12K | ~29 tok/s | optional |
| `lightning` | Nemotron-3.5-Lightning-30B-A3B ternary | 16K | 105 tok/s | optional |

Run: `./scripts/run-kindi.sh <id>` (requires a fresh upstream clone; see
`MANIFEST.md`).

### 1.3 Strata / PolyStrata — **x16**

| Engine | Model | Context | Prefill | Decode | VRAM | Notes |
|---|---|---|---:|---:|---:|---|
| `strata` (`:8080`) | Qwen4-35B-A3B-OBLITERATED `UD-IQ4_XS` | 32K | **613 @4K** · 584–590 @24K | **46.4–47.5 @4K** · 46.8 @24K | 7,897 MiB peak | v0.2.29, `--prefill 4096`, `--adapt-async 1`, **`--pcie-frac 0`**; NIAH 4/4 |
| `strata-poly` (`:8081`) | Qwen4-35B-A3B-OBLITERATED `UD-IQ4_XS` | 128K | **702.4 @4K** · 414.5 @64K | **35.0 @4K** · 35.3 @64K | 8,003–8,007 MiB | `main 3649b66fa` + MMQ, `--ple-direct`, `--no-draft` + stage, `--ram-experts-mib -1`; NIAH 4/4 |

**x8 → x16:** Strata 4K prefill 579.7 → 613.0 (+5.7 %); Poly 4K prefill
517.4 → 702.4 (+35.8 %); H2D probe 6.3 → 12.6 GB/s.

### 1.3b Extensa — Qwen4-35B-A3B NVFP4 (`dp4a`) — **x16**

| Engine | Model | Context | Prefill | Decode | VRAM | Notes |
|---|---|---|---:|---:|---:|---|
| `extensa` (`:8084`) | Qwen4-35B-A3B **NVFP4** + DFlash2 | 128K | **332.2–337.7 @418 tok** (x16) · 472 @16K (pre-x16) | **77.28–81.00** (x16) · 45.67 @16K (pre-x16) | 7.56 GiB planned | upstream `main ≥ f69677e`; `__dp4a`; accept 65.5–69.3 %; idle GPU |
| `extensa-uncensored` | uncensored NVFP4 | 128K | same kernels | ~same, −10–25 % e2e | same | DFlash2 acceptance 47–64 % |

**x16 gain:** prefill 236.7–238.4 → **332.2–337.7** (+40 %), decode 68.98–74.95 → **77.28–81.00**
(+5–10 %). The 16K/32K rows still predate x16.

**Upstream baseline `ec6aa0a`** (clean, x16, idle, separate worktree):
**358.8–394.4 prefill / 43.24–47.73 decode @418**, and **411.5 tok/s @16K**
(15,862 tok / 38.55 s). Local `sm61-opt-v2` trades some prefill for a much
higher decode (77–81); do not port P0–P5A without checking that prefill
regression.

### 1.4 OCR — PaddleOCR-VL 1.8 / PP-OCRv6

**Final certified 42-page run (`certif42e`, x16, idle):**

| Metric | Value |
|---|---:|
| Recall clean / light / medium | **99.1 / 98.6 / 96.4 %** |
| **Global recall** | **98.03 %** |
| Without wall | **98.83 %** |
| VL + gaps | 169.3 s |
| Wall (12 bands x2) | 46.7 s |
| **Comparable total** | **216.0 s** |
| Real wall (server + warmups) | 245 s |
| Peak VRAM | 3,085 MiB |

| Chain | Page | Time | Recall |
|---|---|---:|---:|
| Paddle 1.8 blocks Q8_0 | photo-oblique/clean | 9.5 s | 99.6 % |
| Paddle 1.8 blocks Q8_0 | cgv/medium | 14.0 s | 99.6 % |
| PP-OCRv6 bands | mur/clean | 23.7 s | 96.6 % |
| PP-OCRv6 bands | mur/medium | 23.9 s | 53.4 % |
| LightOn Q4 + 1280 px | photo / cgv | 11.6 / 22.6 s | 100 / 99.2 % |
| Baseline full-page 1.6 | 42 pages | 319.5 s | 93.8 / 92.4 / 89.7 % |

The final chain is `build-fa72` + `fattn-d72-sm61` dp4a + `800k4320` +
PP-OCRv6 wall. Details: [`docs/OCR.md`](docs/OCR.md).

### 1.5 ASR — parakeet.cpp + stt_client

| Workload | Time | RT factor | WER |
|---|---:|---:|---:|
| 68 s dictation B=1 | **0.377 s** | **180×** | 6.22 % |
| 1,232 s file B=4 | **5.05 s** | **244×** | ~12.8 % |
| 1,506 s file B=4 (post-x16) | **6.2 s** | **243.8×** | — (Auberge fixture) |
| 1,232 s file B=1 | 6.10 s | 202× | ~12.8 % |
| audio.cpp `s16` | 12.1 s | 102× | 11.14 % |
| audio.cpp `s16L6` | 13.1 s | 94× | 11.02 % |

ASR numbers are pre-x16/unspecified until the post-x16 run is tagged.

### 1.6 TTS — Reverb

| Workload | Time | RT factor | Notes |
|---|---:|---:|---|
| C4 16 sentences / 82.6 s | **2.76 s → 42.1×** | 42.1× | after SGEMM attention |
| C2 single 6.8 s take | 259 ms | 35.6× | |
| 16-sentence batch | 4.4 s | **46× gen** | sm61; server 6.7 s |
| fast-cache init | 500 ms | — | vs 7,012 ms slow |
| end-to-end VO | 7.9–10.8× RT | — | audiocpp_server |

`29.9×` was Wave-3 first light; it is superseded.

### 1.7 KoboldCpp — port `5001` (optional RP/UI)

| Profile | Model | Context | Decode |
|---|---|---:|---:|
| `gemma` | Gemma-4-12B `QUASAR-Q4_0` | 16K | 23.1 tok/s |
| `aurum` | Aurum-2B `Q8_0` | 16K | 70.5 tok/s |

---

## 2. TTI — `sd.cpp-sm61` (post-x16)

`fast` (TwinFlow) is **retired**; default is `klein2`. 512² A/B is stable;
1024² is thermal-noise dominated.

### 512² A/B — i8 vs raw (warm second run, seed 42)

| Profile | Steps | i8 | raw | Gain |
|---|---:|---:|---:|---:|
| `klein2` | 4 | **4.61 s** | 6.04 s | −24 % |
| `z` | 6 | **7.50 s** | 9.96 s | −25 % |
| `anima` | 8 | **4.43 s** | 4.95 s | −10.5 % |

### 1024² reference (pre-x16)

| Profile | Steps | Total | Notes |
|---|---:|---:|---|
| `klein2 --tae` | 4 | **34.90 s** | default |
| `z` | 8 | 88.76 s | |
| `z-ctrl --tae` | 8 | 103.92 s | ControlNet Union 2.1 Lite |
| `turbo` | 8 | 117.98 s | Qwen-Image-2.1-Turbo |
| `klein --tae` | 16 | 86.28 s | easycache, 5/16 skipped |
| `anima --tae` | 10 | 40.14 s | |

## 3. TTV / I2V — stock `sd.cpp` (no sm_61 kernels)

| Profile | Mode | Frames / size | Total |
|---|---|---|---:|
| `fast-tae` | I2V | 33f, 640×384 | **16.17 s** |
| `fast` | T2V | 33f, 640×384 | 137.78 s |
| `fast-tae --smooth` | T2V | 33f→63f | 28.41 s |
| `vace-fast` | T2V | 49f | 162.41 s |
| `upscale --mp4` | RelayVSR x2 | 640×384→1280×768 | 57.21 s |

TTV still uses `sd.cpp/build-cuda`; do not compare to TTI `--i8`.

---

## 4. Known gaps

- Extensa 16K/32K post-x16 re-bench pending.
- TTI `FORCE_MMQ` A/B dropped (600 CUDA objects; no evidence); default stays `OFF`.
- ASR WER on the 1,506 s post-x16 run not yet scored; speed is 243.8×.
- OCR final 42-page run with the recommended config pending.
- Kindi unverified (engine removed 2026-12-09).
- TTV has no sm_61 INT8 path yet.

## 5. Sources

- `MANIFEST.md` — versions/tags.
- `strata_poly_kindi_configs.md` — Strata/PolyStrata change log and rejected levers.
- `docs/HARDWARE.md`, `docs/BENCH_METHOD.md`, `docs/REJECTED.md`.
- `bench/results.metrics.jsonl` — raw LLM history (182 pre-existing rows).
- `docs/ASR.md`, `docs/TTS.md`, `docs/OCR.md`, `docs/TTI_SM61.md`.
