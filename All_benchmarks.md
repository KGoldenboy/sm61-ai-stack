# All benchmarks — current models

Last updated: **2026-12-31**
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
| `spark` | Spark-X2.6-4B abliterated `Q4_K_M` + DSpark-lite32K | 64K | **103.8 code / 58.5 prose** | 4,939 MiB | `dspark-lite32K` (209 MiB) n-max 3 + p-min 0.75; −1,114 MiB vs 1.2 GB DSpark |
| `minicpm5` | MiniCPM5-2B heretic `Q6_K` + DSpark `Q8_0` | 32K | **200.7 code / 65.3 prose** (115.9 warm) | 3,819 MiB | `DS2-d2t98k-Q4_0`: 203.5 code / 63.3 prose (1.77 s load vs 3.78 s) |
| `minico-m2` | Minico-M2-1.7B `Q8_0` | 32K | **84.0–86.0 tok/s** | 2,193 MiB | 2,996 tok/s PP, `<think>` levels |
| `nanbeige` | Nanbeige4.3-3B looped `Q4_K_M` + DFlash2 `Q4_K_M` (n-max 7) | 16K | **~55 tok/s** code | 5,163 MiB | +51 % vs 36.3 tok/s (draft accept 0.441, mean len 4.09); 700-token cap filled by `<think>` by default, `--reasoning-budget 0` gives clean content |
| `lfm25` | LFM2.5-8B-A1B MoE `Q4_K_M` | 128K | **118.3–119.7 tok/s** | 6,059 MiB | EN/FR, fully VRAM-resident (−218 MiB on `llama.cpp` `f5b4584`) |
| `aurum` | Aurum-2B `Q8_0` | 64K | **98 tok/s** | 2.2 GiB | KV q8_0 |
| `nemotron-bolt` | Nemotron-3.5-Bolt-E4B Heretic `UD-Q4_K_XL` + MTP `Q8_0` | 32K | **110.5 code / 55.6–56.9 prose** | 4,109–4,111 MiB | `nerun` MTP `Q8_0` (94 MiB), n-max 4 (n-max 3: 97.2 code / 56.9 prose); −1,430 MiB vs DFlash |
| `ministral3` | Ministral-3-8B Uncensored `i1-Q4_K_M` | 16K | **29.2 tok/s** | 6,081 MiB | Dense 8B, bandwidth-bound; n-gram rejected |
| `aion` | Aion-1.0-Instruct-2.3B Uncensored `AD-Q6_K` | 32K | **70.0 tok/s** | 3,217 MiB | Zero-think EN/FR |
| `ornith` | Ornith-1.5-9B uncensored `i1-IQ4_XS` + DFlash `Q4_K_M` | 16K | **55.4–69.7 tok/s** | 7,607 MiB | Coding/agents; `n_max=5` default |
| `ornith-vl` | Ornith-1.5-9B `i1-IQ4_XS` + DFlash + mmproj `Q8_0` | 16K | **55.0 tok/s** | 8,001 MiB peak | `-ctkd q4_0 -ctvd q4_0` required; real 256×256 PNG verified 2026-12-28 |
| `twil` | TwIL-8B Heretic `Q4_K_M` | 16K | **45.0–55.6 tok/s** edit/code | 5,849 MiB | KV q8_0, ngram-mod 12/8/16; NIAH 4/4 |
| `twil-hermes` | TwIL-8B + Harbor Hermes LoRA | 16K | **24.6 tok/s** | 6,053 MiB | LoRA F16 merge abandoned (see rejected) |
| `voltron-1.4` | Voltron-1.4-Mini `Q8_0` | 32K | **~75 tok/s** | 2,069 MiB | Replaces 1.1; 700-token cap filled by `<think>` by default, `--reasoning-budget 0` clean |
| `occ-4b` | OCC-4B `Q6_K` | 16K | **~43 tok/s** | 3,981 MiB | RAG/tools; multi-turn JSON 2/2 valid (respects `max_results`, adds language/year filters); `--reasoning-budget 0` |
| `minicpm5-15b` | MiniCPM5-15B-A2.5B MoE `Q4_K_M` + DSpark `Q4_K_M` | 16K | **39.4 tok/s** | 7,233 MiB | `--n-cpu-moe 12`, draft accept 0.913, `--chat-template-kwargs {"enable_thinking":false}`; kept (n-cpu-moe 10: 40.8 tok/s, 7,815 MiB) |
| `qwythos-9b` | Qwythos-9B-v2 MTP `Q4_K_M` | 16K | **35.2 tok/s** | 5,913 MiB | native MTP `draft-mtp` n-max 3, accept 0.452; FR clean with `--reasoning-budget 0` |
| `lfm3-atomic` | LFM3-1.7B Uncensored `AD-Q6_K` | 32K | **95.1 tok/s** | 1,967 MiB | LUKS symlink |

Run: `./scripts/run_llama.sh <profile>` · full list: `./scripts/run_llama.sh list`

**2026-12-31 8K mini-bench (ctx 8192, `--reasoning-budget 0`, temperature 0, seed 42, 120 tok max, single cold run per prompt):**

| Profile | Code tok/s | FR tok/s | JSON tok/s | VRAM | Notes |
|---|---:|---:|---:|---:|---|
| `nanbeige` + DFlash2 | **55.3** | 25.1 | 59.2 | 4,271 MiB | FR slower (draft less effective on prose) |
| `voltron-1.4` Q8_0 | **73.6** | 77.1 | 74.2 | 2,001 MiB | fastest, tiny |
| `occ-4b` Q6_K | **43.7** | 43.5 | 41.4 | 3,687 MiB | JSON clean |
| `unimerge-9b` + DFlash | 46.8 | **44.4** | 58.8 | 7,173 MiB | FR content 486 chars (gap closed with `--reasoning-budget 0`) |
| `dory2` 2 loops | 30.5 | 33.5 | 29.6 | 2,765 MiB | |
| `dory2` 4 loops | 30.6 | 33.3 | 29.6 | 2,765 MiB | throughput/VRAM identical; quality not assessed |

**2026-12-28 `llama-dflash2 80d05b1` spot checks (GTX 1080 8 GB, `temperature=0`, `seed=42`, in-window P2 `clocks.mem` 5,005 MHz, 130 W):**

| Profile | Model / quant | Context | Decode | VRAM | Notes |
|---|---|---:|---:|---:|---|
| `ministral3` | Ministral-3-8B Uncensored `i1-Q4_K_M` | 16K | **32.66 tok/s** FR prose (128 tok; PP 584.1) | 6,089 MiB | Dense 8B BW canary; **+11.8 % vs 29.2 old**; 1,683 MHz SM, 56 °C |
| `lfm25` | LFM2.5-8B-A1B MoE `Q4_K_M` | 128K | **131.06 tok/s** FR prose (128 tok; PP 197.9) | 6,043 MiB | Fully VRAM-resident; **+9.5–10.8 % vs 118.3–119.7 old**; 1,759 MHz SM, 56 °C |
| `ornith` | Ornith-1.5-9B uncensored `i1-IQ4_XS` + DFlash `Q4_K_M` | 16K | **62.65 code / 35.82 FR prose** (128 tok; 95/152 and 71/274 accepted) | 7,019 MiB | `n_max=5, n_min=0` confirmed in log; code within 55.4–69.7 old range; FR prose 35.82 (no direct old FR row); 1,582 MHz SM, 59 °C |
| `ornith-vl` | Ornith-1.5-9B `i1-IQ4_XS` + DFlash + mmproj `Q8_0` | 16K | **59.58 tok/s** (64 tok, 42/61 accepted) | **7,823 MiB peak** | Real 256×256 PNG (`BENCH 42`, blue bg, yellow square); mmproj loaded; coherent answer; `-ctkd q4_0 -ctvd q4_0`; <= 8,050 MiB |
| `spark` | Spark-X2.6-4B abliterated `Q4_K_M` + DSpark-lite32K | 64K | **70.91 code** (256 tok, 131/180 accepted, `n_max=3 p_min=0.75`) | 4,747 MiB | `reasoning low`; today lower than 103.8 old; 1,670 MHz SM, 59 °C |
| `nemotron-bolt` | Nemotron-3.5-Bolt-E4B Heretic `UD-Q4_K_XL` + MTP `Q8_0` | 32K | **83.42 code** (125 tok, 87/148 accepted) | 3,943 MiB | Today lower than 110.5 old; 1,949 MHz SM, 55 °C |
| `minicpm5` | MiniCPM5-2B heretic `Q6_K` + DSpark `Q8_0` | 32K | **191.06 code** (128 tok, 107/140 accepted, `n_max=7`) | 3,701 MiB | Within noise of 200.7 old; 1,949 MHz SM, 55 °C |

> **Context for the 2026-12-28 spot checks:** `llama-bench` ABBAAB already showed `80d05b1` matches `f5b4584` within ±1 %. Today's lower `spark` (70.91 vs 103.8) and `nemotron-bolt` (83.42 vs 110.5) come from lower draft acceptance on a different single prompt (`spark`: 72.8 % acceptance + `reasoning_content`; `nemotron-bolt`: 58.8 % acceptance vs ~100 % previously), not an engine regression. `ministral3` (`29.2 → 32.66 tok/s`, +11.8 %) and `lfm25` (`118.3–119.7 → 131.06 tok/s`, +9.5–10.8 %) directly confirm the post-repaste `+100/+984` 5,005 MHz P2 VRAM unlock; `ornith-vl` passed a real 256×256 PNG through `mmproj Q8_0` on `80d05b1` at 59.58 tok/s / 7,823 MiB.

> **Phase 1 (2026-12-09, same-day A/B):** `spark` DSpark `n-max 7→3` +
> `--spec-draft-p-min 0.75` adopted (30.5→39.0 NIAH; 62.7→65.6 code). `twil`
> KV `q4_0→q8_0` (same speed, NIAH 0/4→4/4) + ngram-mod 12/8/16 adopted
> (27.9→45.0 edit, 55.6 warm). `ministral3` n-gram rejected (0 %, 3 modes).
> `twil-hermes` LoRA merge abandoned: `llama-export-lora` forces F16 (16 GB for
> 280 tensors) — unusable on 8 GB without a separate quantize.
>
> **llama.cpp HEAD (`f5b4584`, `#31234` + `#34122`) + drafter sweep (2026-12-14):**
> - **Engine A/B (`b12974` vs `f5b4584`):** `minicpm5` nodraft +2.4 % decode (`65.16 → 66.72` code, `71.29 → 72.71` prose; 8.1K PP `1,071 → 996`). `lfm25` 128K saves **218 MiB VRAM** (`6,277 → 6,059 MiB`; decode `115.6 → 110.0`).
> - **`nemotron-bolt` (`32K`):** `nerun` MTP `Q8_0` (94 MiB) beats DFlash `Q8_0` (399 MiB) and `ngram-mod` — code **110.54** (`n-max 4`, 100 % acc) / **97.16** (`n-max 3`, 98.4 % acc) vs DFlash **87.62** vs `ngram` **103.93** vs nodraft **40.00**; prose **56.92** (`n=3`) / **55.58** (`n=4`) vs DFlash **56.40** vs nodraft **40.93**; PP **1,357** vs **811** tok/s; VRAM **4,109 vs 5,539 MiB (−1,430 MiB)**. Adopted (`n-max 4`).
> - **`spark` (`64K`, `reasoning low`):** `dspark-lite32K-Paretrix-Balanced` (209 MiB, `n-max 3, p-min 0.75`) beats original DSpark (1.2 GB) — code **103.80 vs 87.69 (+18.4 %)**, prose **58.50 vs 45.68 (+28.1 %; nodraft 51.42)**, VRAM **4,939 vs 6,053 MiB (−1,114 MiB)**, load `1.55 vs 3.52 s`. Adopted. (`n-max 5, p-min 0`: `100.06 / 52.71` — worse on prose).
> - **`minicpm5` (`32K`):** `oneiron-dev` `DS2-d2t98k-Q4_0` (`203.47` code / `63.26` prose, `3,813 MiB`, load `1.77 s`) ties original DSpark `Q8_0` (`200.73` code / `65.28` prose, `3,819 MiB`, load `3.78 s`); `DS-d2t32k-Q8_0` regressed (`140.69` code / `60.02` prose); `ngram-mod` hits `175.15 / 68.51` (`2,699 MiB`). Default kept unchanged (note: `DS2-d2t98k-Q4_0` halves cold-load time `3.78 → 1.77 s` when swapping frequently behind `llama-swap :8000`).
> - **`ornith-64k` (`64K`, `ngram-mod` A/B/B/A):** `f5b4584` beats `b12974` on decode (**76.10 vs 75.12** code, +1.3 %; **37.09 vs 36.26** prose, +2.3 %; exact same `sha256`), saves **216 MiB VRAM** (**5,885 vs 6,101 MiB**), with 696.8 vs 717.2 tok/s PP (−2.8 %).
> - **`lfm25` (`abliterated Q4_K_M`):** `LFM2.5-8B-A1B-DSpark-Q8_0` OOMs at `131K` (`-6`, 512 MiB compute buffer) and regresses prose at `64K` (`89.86` at `n=9` / `103.94` at `n=5` / `107.13` at `p-min 0.70` vs `119.66` nodraft); `128K` + `DSpark Q4_K_M` + `-ctkd/v q4_0` drops to `104.35 / 99.08` (`7,191 MiB`). Kept `nodraft`.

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

> These rows were measured on the ex-Obliteratus `UD-IQ4_XS` trunk. The
> production trunk is now `benthecarman` `IQ4_XS`; the 32K MTP/DFlash2 A/B
> below (1.3a) is the current short-context measurement. The 4K/24K/64K rows
> remain ex-Obliteratus until re-measured.

| Engine | Model | Context | Prefill | Decode | VRAM | Notes |
|---|---|---|---:|---:|---:|---|
| `strata` (`:8080`) | Qwen4-35B-A3B-OBLITERATED `UD-IQ4_XS` | 32K | **613 @4K** · 584–590 @24K | **46.4–47.5 @4K** · 46.8 @24K | 7,897 MiB peak | v0.2.29, `--prefill 4096`, `--adapt-async 1`, **`--pcie-frac 0`**; NIAH 4/4 |
| `strata-poly` (`:8081`) | Qwen4-35B-A3B-OBLITERATED `UD-IQ4_XS` | 128K | **702.4 @4K** · 414.5 @64K | **35.0 @4K** · 35.3 @64K | 8,003–8,007 MiB | `main 3649b66fa` + MMQ, `--ple-direct`, `--no-draft` + stage, `--ram-experts-mib -1`; NIAH 4/4 |

**x8 → x16:** Strata 4K prefill 579.7 → 613.0 (+5.7 %); Poly 4K prefill
517.4 → 702.4 (+35.8 %); H2D probe 6.3 → 12.6 GB/s.

### 1.3a MTP / DFlash2 A/B on benthecarman — 2026-12-10

Protocol: GTX 1080 8 GB, one engine at a time, **32K context**, **256 generated tokens**, `temperature=0`, **thinking off**. Two prompts: **count** (1→200, one per line) and **technical** (~250-word MoE explanation). Strata rows average **2 runs**; PolyStrata rows are **1 run**. The "no MTP" baseline keeps `--spec 2` with lookup only (a native pack requires `--spec >= 2`), so the delta is MTP on top of lookup.

| Engine / config | Prompt | Decode | Drafts | Acceptance | VRAM peak |
|---|---|---:|---:|---:|---:|
| Strata + `mtp-rt-q4` (4 Dec, production) | count | **52.3 tok/s** | 127/128 | **99.2%** | 7,767 MiB |
| Strata + `mtp-rt-q4` | technical | **39.5 tok/s** | 98/134 | **73.1%** | 7,767 MiB |
| Strata, no MTP (lookup only) | count | 37.6 tok/s | 0/8 | 0% | 7,765 MiB |
| Strata, no MTP | technical | 32.8 tok/s | 1/2 | 50% | 7,765 MiB |
| Strata + new 7 Dec MTP (Q4_0) | count | **55.0 tok/s** | 127/128 | **99.2%** | 8,002 MiB |
| Strata + new 7 Dec MTP | technical | **42.5 tok/s** | 105/147 | **71.4%** | 7,998 MiB |
| PolyStrata 32K + DFlash2 | count | **52.4 tok/s** | 188/228 | **82.5%** | 7,695 MiB |
| PolyStrata 32K + DFlash2 | technical | 26.1 tok/s | 95/203 | 46.8% | 7,717 MiB |
| PolyStrata 32K, `--no-draft` | count | 33.5 tok/s | 0/8 | 0% | 7,659 MiB |
| PolyStrata 32K, `--no-draft` | technical | 27.0 tok/s | 1/2 | 50% | 7,659 MiB |

**Verdict:** keep the old 4 Dec `mtp-rt-q4` in production. The new 7 Dec MTP is only **+5–8%** and costs **+235 MiB VRAM** (8,002 MiB at short context), too tight for 24K–32K on 8 GB. Keep `--no-draft` on PolyStrata 128K; DFlash2 helps structured/counting output (**+56%**) but is neutral/slower on technical prose (46.8% acceptance). The 32K DFlash2 config remains useful for counting/structured tasks only. **Production configs unchanged.**

> **2026-12-11 update:** this verdict is about Strata's MTP pack. On PolyStrata
> `v0.2.20-poly.13`, the **MTP sidecar + `--draft-screen` + `sphere/wht_int4`**
> is much faster (44.3 tok/s chat @32K, 41.9 @128K; NIAH 128K depth 50 found).
> DMTP q8 is rejected on 8 GB + DDR4-2666. See **1.3c**.

### 1.3b Extensa — Qwen4-35B-A3B NVFP4 (`dp4a`) — **x16**

| Engine | Model | Context | Prefill | Decode | VRAM | Notes |
|---|---|---|---:|---:|---:|---|
| `extensa` (`:8084`) | Qwen4-35B-A3B **NVFP4** + DFlash2 | 128K | **332.2–337.7 @418 tok** (x16) · 472 @16K (pre-x16) | **77.28–81.00** (x16) · 45.67 @16K (pre-x16) | 7.56 GiB planned | upstream `main ≥ f69677e`; `__dp4a`; accept 65.5–69.3 %; idle GPU |
| `extensa-uncensored` | uncensored NVFP4 | 128K | same kernels | ~same, −10–25 % e2e | same | DFlash2 acceptance 47–64 % |
| `extensa` + RadixArk DFlash2, 16K/32K | Qwen4-35B-A3B NVFP4 + DFlash2 | 16K / 32K | **475.9 / 463.2** | **40.94 / 37.19 @16K** · **46.08 @32K** | 3,420 / 2,930 slots | post-x16, mixed prompts; 16K cold/warm; provisional |
| `extensa` + Inco DFlash2, 16K/32K | Qwen4-35B-A3B NVFP4 + Inco long-context drafter | 16K / 32K | **470.5 / 461.4** | **46.66 @16K** · **49.03 @32K** | same | acceptance 42.2 / 43.7 %; **candidate** |
| `extensa-v081 v0.9.0` + Patch C `d9cd9bb` + `CPU_THREADS=3` + Inco DFlash2 | Qwen4-35B-A3B NVFP4 | 16K / 32K | **585.2 / 486.8** | **28.78 @16K** · **26.55 @32K** (10 / 8 tok NIAH only) · **61.77 sustained 128-tok chat decode** (79.0 % accept) | 8,043 MiB peak; 3,474/10,240 slots warm | `EXTENSA_SM61_MOE_TILED=1`, `EXTENSA_DISABLE_THP_PIN=1`, P2 5,005 MHz, 130 W; 16K `KV=INT8` accept 40.0 % (4 rounds), 32K auto `KV=INT4` accept 55.6 % (3 rounds); NIAH 16K/32K PASS (`saffron-harbor-704` / `falcon-amber-703`); 16K 1,683 MHz SM / 53 °C max / 159.4 W max; 32K 1,683 MHz SM / 70 °C max / 143.6 W max |
| `extensa ec6aa0a` | upstream Phase 8C/9C/9D | 16K / 32K | 492.8 / 488.5 · 473.7 | **42.76** pcie4 / **40.13** pcie0 @16K · **48.40** int8 / **46.54** int4 @32K | 3,414–3,417 slots | **unit test FAILED** (`run_prefill_misses` vs `run_grouped_misses`); not adoptable |

**x16 gain:** prefill 236.7–238.4 → **332.2–337.7** (+40 %), decode 68.98–74.95 → **77.28–81.00**
(+5–10 %). The 16K/32K post-x16 rows were measured on 2026-12-11 with mixed
prompts (provisional). The Inco long-context DFlash2 beats RadixArk on both
16K and 32K. The `ec6aa0a` branch is not adoptable on sm_61 until its unit-suite
parity failure is fixed; its decode numbers are recorded for reference only.

**2026-12-28 Patch C (`d9cd9bb`) + `CPU_THREADS=3`:** 16K prefill **585.2 tok/s**
(27.50 s, 16,092 tok) vs 470.5 old = **+24.4 %**; 32K **486.8 tok/s**
(64.96 s, 31,624 tok) vs 461.4 old. Both with Inco DFlash2 and warm cache
restored before/after (SHA-256 verified). VRAM peak 8,043 MiB both; 16K
`KV=INT8`, 32K auto-selected `KV=INT4` at `--ctx 36864` (pass
`--kv-mode int8` for the int8 comparison). The NIAH decode figures
(28.78 / 26.55 tok/s) are only **10 / 8 tokens** of a needle answer (3–4
rounds), not sustained decode; 128-token chat decode on the same build is
**61.77 tok/s** at 79.0 % acceptance.

**Upstream baseline `ec6aa0a`** (clean, x16, idle, separate worktree):
**358.8–394.4 prefill / 43.24–47.73 decode @418**, and **411.5 tok/s @16K**
(15,862 tok / 38.55 s). Local `sm61-opt-v2` trades some prefill for a much
higher decode (77–81); do not port P0–P5A without checking that prefill
regression.

**Extensa `v0.7.0` (`92f6e3e`) vs `sm61-opt-v2` A/B — 2026-12-14:**
`EXTENSA_CPU_THREADS=4 EXTENSA_DISABLE_THP_PIN=1`, `extensa-v0.7.0/build/extensa`.

| Workload | `sm61-opt-v2` PP / TG | `v0.7.0` (`--kv-mode int8`) PP / TG | `v0.7.0` auto (`KV=INT4`) | Notes (`v0.7.0`) |
|---|---:|---:|---:|---|
| 418 tok (`RadixArk` DFlash2) | **322.6 / 54.94** | 256.1 / 39.24 | 264.0 / 47.82 | Non-deterministic `<think>` divergence on `v0.7.0` shifts rounds (45–94 vs 40) & acceptance (56.6–89.4 %); `EXTENSA_SPEC_COST_MODEL=0 EXTENSA_SAM_SKIP_DRAFT=0`: **334.8 / 55.59** (56 r, 75.8 %); `EXTENSA_DF2_NVFP4_ALL=0`: **263.2 / 50.46** (44 r, 86.5 %); `dense` load `1.39` vs `5.21 s`; **3,456** vs 3,420 slots |
| 16K (`Inco` DFlash2) | 470.7 / 32.22 | **473.2 / 39.71 (+23.2 %)** | — | `draft 3.87` vs `4.44 ms`, `verify 89.4` vs `109.8 ms`, **3,457** slots |
| 32K (`Inco` DFlash2) | 455.0 / 41.98 | **456.0 / 48.91 (+16.5 %)** | 391.3 / 31.32 | `auto` selects `KV=INT4` at `>=32K` on `<=10 GiB` — **pass `--kv-mode int8` on `sm_61`**. `extensa-test`: 44 pass, fails at `test_qwen4_kernels.cpp:3567` (`phase14a_qsa_nvfp4`, opt-in Blackwell path OFF by default). |

### 1.3c PolyStrata poly.13 — sphere/wht, MTP sidecar, DMTP — 2026-12-11

Engine `v0.2.20-poly.13` (`7c055a7`), `strata_bench.py --runs 1`, GTX 1080,
32K unless noted, GPU 55–73 °C, `tumblerd` paused. Chat = 3 short prompts;
4K/16K prompt rows generate 24 tokens. **Provisional: one run per config.**

| Config | Chat | 4K | 16K | Experts | Notes |
|---|---:|---:|---:|---:|---|
| `sphere/wht_int4`, no-draft, 32K | **32.7** | **33.9** | **33.5** | 2817 | KV GPU 50 MiB / pinned 181 MiB |
| `quest/int8`, no-draft, 32K | 31.0 | 32.8 | 32.8 | 2808 | baseline; ~1.5 GiB pinned |
| **MTP sidecar + `--draft-screen`, 32K** | **44.3** | 35.9 | **43.4** | 2469 | **+35 % chat vs no-draft** |
| **MTP sidecar + `--draft-screen`, 128K** | **41.9** | 38.8 | **44.7** | 2458 | NIAH 128K depth 50: **FOUND** (107,805 tok, 384 s) |
| DMTP q8, no screen, 32K | 31.6 | 22.1 | 20.3 | 2055 | **rejected: −29 % vs MTP** |

**Verdict:** candidate production config for PolyStrata is
`--basinkv --basinkv-index sphere --basinkv-kv-quant wht_int4`
+ `--draft-model mtp-Qwen4-35B-A3B-uncensored-Q4_0.gguf` + `--draft-screen`.
`sphere/wht_int4` beats `quest/int8` by ~5 % chat and saves ~87 MiB GPU /
~1.3 GiB pinned KV at 32K. DMTP's 530 MiB drafter costs too many expert slots on
8 GB and is slower than MTP. See `docs/REJECTED.md` for the rejection.

### 1.3d PolyStrata `main` (`poly.14` + `#737`, `f145c0a`) & IsValorum 3-bit — 2026-12-14

Measured with `strata_bench.py --runs 1` (`sphere/wht_int4`, `ram-experts-mib -1`).

| Config / Engine | Short chat | 4K PP | 16K PP | Agent decode | VRAM / Experts | Notes |
|---|---:|---:|---:|---:|---|---|
| `benthecarman` `IQ4_XS` `mtp32k` (`poly.13`) | **42.4** | **617.8** | **621.6** | **47.6** | 7,917 MiB / 2,630→2,698 | 27.1 s load (start 37 °C) |
| `benthecarman` `IQ4_XS` `mtp32k` (`poly.14`) | 40.2 | 596.5 | 583.4 | 46.5 | **7,533 MiB** / 2,469 | **17.5 s load (−35 %)**, **−384 MiB VRAM** (start 73 °C) |
| `benthecarman` `IQ4_XS` `mtp128k` (`poly.13`) | **41.7** | **601.4** | **591.5** | **44.6** | 7,917 MiB / 2,619→2,687 | — |
| `benthecarman` `IQ4_XS` `mtp128k` (`poly.14`) | 40.0 | 595.6 | 578.4 | 41.6 | **7,533 MiB** / 2,458 | Fixes `#727` + `#737` (start 77 °C) |
| `IsValorum` 3-bit `128K` `--no-draft` (`poly.14`) | 32.5 | **619.1** | **620.2** | 38.5 | 7,917 MiB / **4,475→4,569** | 8.9 GiB pinned RAM |
| `IsValorum` 3-bit `128K` + MTP (`poly.14`) | 33.3 | 606.4 | 616.1 | **49.0** (37.8–52.3) | 7,917 MiB / **4,234→4,352** | **+4.4..+7.4 tok/s agent** vs `IQ4_XS` (9.6 GiB RAM); lower cold chat decode |

### 1.3e Neutrino-2 (`sm_61` CUDA / `ninfer-all`) — ports `8090` / `8091` — 2026-12-28

Measured on GTX 1080 8 GB (`sm_61`, driver `580.196.11`, post-repaste for Path A; pre-repaste for Path B Vision). License: Fermion Community License 1.1 (*Powered by Neutrino, Fermion Research*).

| Engine / config | Model / quant | Context | Prefill | Decode | VRAM peak | Notes |
|---|---|---:|---:|---:|---:|---|
| `neutrino2-pascal-cuda` (`:8090`), `130 W`, P2 `4513 MHz` | Neutrino-2 packed + Draft (`n-max 3, p-min 0.3`) | 32K `q8_0` | **511.3 @4K** · 457.0 @17K | **65.44 code** · 41.16 @4K · 34.99 @17K | 6,257 MiB | `69e68a62` / `llama.cpp 1579b025`, CUDA 12.8; NIAH 4K/16K PASS; `0` loops |
| `neutrino2-pascal-cuda` (`:8090`), **`130 W`, `+100 / +984`** (`5005 MHz`) | Neutrino-2 packed + Draft (`n-max 3, p-min 0.3`) | 32K `q8_0` (`64K` OK: `7,011 MiB`) | **529.5 @4K** · **470.1 @18K** | **67.95 code** · **60.6–63.5 tools** · **48.65 FR** · 43.40 @4K · 37.28 @18K | 6,257 MiB | Sweet spot (`130 W` OC beats `150 W` stock); `agent_tools` 3/3 + 2/2, NIAH 4K/16K PASS, `0` CUDA errs, `0` loops |
| `neutrino2-pascal-cuda` (`:8090`), `150 W`, `+100 / +984` (`5005 MHz`) | Neutrino-2 packed + Draft (`n-max 3, p-min 0.3`) | 32K `q8_0` | **549.7 @4K** · **488.2 @18K** | **69.86 code** · 44.40 @4K · 38.28 @18K | 6,257 MiB | Peak tested; NIAH 4K/16K PASS, `0` CUDA errs, `0` loops |
| `ninfer-all` (`:8091`), `130 W`, `--vision` | Neutrino-2 `v4.ninfer` (Vision + DSpark) | 32K | 72.8–77.3 (short) | **29.8–33.7 tok/s** (DSpark `66–77 %`) | 7,783 MiB (`353 MiB` free) | Prebuilt `2026-12-27.17` (`75efa7a`); Vision OCR + chart PASS, code/tool PASS, `0` loops; `109 s` 1st-run calibration |

> **Pascal P2 → P0 note:** Under CUDA, GeForce Pascal locks VRAM to P2 (`4,513 MHz` vs `5,005 MHz` P0). `GPUGraphicsClockOffsetAllPerformanceLevels=100` + `GPUMemoryTransferRateOffsetAllPerformanceLevels=984` restores `5,005 MHz` VRAM (+10.9 % bandwidth) and yields +5–9 % decode at the same wattage. Raw pre-repaste Path A baseline (`130 W`, no draft): `35.5–37.8 tok/s` decode, `468.8` @4K / `387.7` @30K prefill, `5,697 MiB` @32K.

### 1.3f `Ult` (`LFM3-1.7B-Q4_K_M`) — Pascal `sm_61` — 2026-12-28

Verified in a local `Ult` checkout (`Ult-main`, `3da0e29`, results from PR A `f784a5d`) vs `llama-dflash2` `80d05b1`, same `LFM3-1.7B-Q4_K_M.gguf`, GTX 1080 8 GB, CUDA 12.8, 130 W.

| Engine / harness | `pp512` | `pp2048` | `pp4096` | Decode B=1 / `tg128` | Pulse / speculative | VRAM | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `Ult` (`ult_run`, q8_0 KV) | 2,835.6 tok/s (f16 2,929.6) | 2,623.2 | 2,382.3 | **195.26–195.66 tok/s** (f16 195.66, q8_0 195.26) | **338.6–839.8 tok/s** (`q8_0` min 338.6, `f16` min 349.1) | — | `PARITY EXACT 128/128`, 3-pair ABBA medians, `STACK:0 LOCAL:0` |
| `llama-dflash2 80d05b1` (`llama-bench`, q8_0 KV) | **3,017.76 ± 4.03** | — | — | 124.78 ± 0.13 tok/s | — | 1,439 MiB | `llama-bench -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -t 4 -p 512 -n 128 -r 3`; in-window P2 5,005 MHz, 1,822 MHz SM, 36 °C, 129.6 W |

**Verdict:** `Ult` `B=1` decode is **1.57× faster** (`195.3–195.7` vs `124.8 tok/s`) with Pulse spanning **338.6–839.8 tok/s**; `llama-dflash2 80d05b1` `pp512` is **3,017.8 tok/s** vs `Ult` `pp512` **2,835.6 (q8_0) / 2,929.6 (f16)** — same prefill class, while `Ult` leads decode.

### 1.3g New models — 2026-12-28

Measured on GTX 1080 8 GB (`sm_61`), one engine at a time, idle GPU before each run (3 MiB), `llama-dflash2 80d05b1` unless noted. Peak temperature is under load; pre-run check was ≤55 °C.

| Profile / model | Quant / size | Context | Prefill | Decode | Peak VRAM | Notes |
|---|---|---:|---:|---:|---:|---|
| `minico-m2.1` — Minico-M2.1-1.7B | `Q6_K`, 1.43 GB | 32K | 582 | **100 tok/s** | 1,961 MiB | Exact `OK`; coherent CoT; 37 °C |
| `unimerge-0.8b` — Uni-Merge-Qwen3.5-0.8B + mmproj | `Q8_0` + `mmproj-F16` | 16K | 894 | **170 tok/s** | 1,601 MiB | Read `BENCH 42` from a 256×256 PNG; 38 °C |
| `unimerge-9b` — Uni-Merge-Qwen3.5-9B | `i1-IQ4_XS`, 6.21 GB | 16K, KV `q8_0` | 236 / 196 | **38.4 code / 38.3 FR** | 5,323 MiB | Coherent reasoning; 128-token cap filled by `<think>` (empty `content`); 60 °C |
| `unimerge-9b` + Ornith DFlash `Q4_K_M` | `n-max=3` | 16K, KV `q8_0` | 125 / 184 | **60.7 code / 56.2 FR** | 7,343 MiB | Acceptance 0.70 code / 0.63 FR; 60 °C. FR run was English `<think>` reasoning, not final French output — re-test with `max_tokens=512` or `/no_think` before treating the +57 % vs `ornith` as final |
| `dory2` — Dory2.0-4B, `num_loops=2` | `Q4_K_M`, 2.69 GB | 32K, `last_loop` KV | 199 | **36.9 tok/s** | 3,453 MiB | Coherent plan; 256-token cap filled by reasoning; 55 °C |
| `dory2` — Dory2.0-4B, `num_loops=4` | `Q4_K_M`, 2.69 GB | 32K, `last_loop` KV | 118 | **22.9 tok/s** | 3,479 MiB | Coherent; ~38 % slower than 2 loops; 60 °C |

**Dory2 loop A/B — hard EN coding/math prompt (train meeting + Python function, `max_tokens=1024`, `temperature=1.0`, `seed=42`):**

| Loops | Decode | Tokens | Peak VRAM | Result |
|---|---:|---:|---:|---|
| 2 | **36.8 tok/s** | 1024 (cap) | 3,455 MiB | Reasoning derived the correct answer (`17/7 h` after 9:00 = ~11:25:43, `1020/7 km` ≈ 145.7 km) before hitting the cap; `content` empty |
| 4 | 22.7 tok/s | 1024 (cap) | 3,481 MiB | Still setting up the solution at the cap; `content` empty; slower and more verbose |

Both 2- and 4-loop modes consume the whole token budget in `<think>` reasoning on this prompt. At `max_tokens=2048`, 2 loops reached 36.2 tok/s and had already derived the answer plus started the Python function in reasoning; 4 loops reached 22.4 tok/s and was still designing the function interface; both still left `content` empty. Keep `num_loops=2` as default; 4 loops did not show a quality win in this test. The `dory2` launcher profile passes KV `q8_0` and passed a startup health check at 3,125 MiB; the benchmark rows above used the default f16 KV.

**Step 4 — Peel Listen 1 (`71mb`, CPU ONNX via `sherpa-onnx`, 0 GPU):** transcribed the noisy EN sample exactly (`How many liters are there in 53 tablespoons?`) in ~3 s cold wall. Kept as always-ready CPU English voice-command ASR.

### 1.3h `Ult-pr` (PR #4 Pascal port) — LFM3 / quants — 2026-12-31

`Ult-pr` checkout `3ce70d1` (`build/bin/ult_run`, Linux + sm_61 port) vs `Ult-main` (archived binary), same `LFM3-1.7B-Q4_K_M.gguf`, GTX 1080 8 GB, idle GPU 3 MiB, `ult_run` default CUDA Graph. `Ult-pr` is **CLI-only** (dashboard/`ult_serve` not exercised).

| Model / run | Engine | Result | Verdict |
|---|---|---:|---|
| `LFM3-1.7B-Q4_K_M` 128 tok q8_0 | `Ult-pr` | 177.3 tok/s, `PARITY EXACT 128/128` | decode OK (no regression vs `Ult-main` 177.0) |
| `LFM3-1.7B-Q4_K_M` 512 tok q8_0 | `Ult-pr` | **176.1 tok/s**, `PARITY EXACT 512/512` | no UB observed on 512-token generation |
| `LFM3-1.7B-Q4_K_M` 512 tok f16 | `Ult-pr` | 176.0 tok/s | same as q8_0 |
| `LFM3-1.7B-Q4_K_M` `--bench-prefill --ctx-fill 512` | `Ult-pr` | **690–696 tok/s** TC-Chunk512 (M=4 618) | **regression vs `Ult-main` 2,846.8 tok/s TC-Chunk512 (4.1× slower)** |
| `Minico-M2.1-1.7B-Q6_K` 512 tok q8_0 | `Ult-pr` | **128.2 tok/s** (306 tok to EOS), `PARITY EXACT 512/512`, 1,452 MiB | Q6_K supported, faster than llama-server 100 tok/s |
| `voltron-1.4-mini-Q6_K` 512 tok q8_0 | `Ult-main` | **134.2–135.4 tok/s**, `PARITY EXACT 512/512`, 1,421 MiB | Q6_K supported (Q8_0 failed); ~1.8× llama-server (~75 tok/s) |
| `voltron-1.4-mini-Q6_K` `--bench-prefill --ctx-fill 512` | `Ult-main` | **2,939.8 tok/s** TC-Chunk512 (`cos_tc=0.9989`, `match=EXACT`) | prefill OK on Ult-main |
| `voltron-1.4-mini-Q8_0` | `Ult-pr` | load fail: `output.weight type=8` (Q8_0) | unsupported (loader only F32/F16/Q4_K/Q5_K/Q6_K) |
| `LFM3-1.7B-QAD-Q4_0` | `Ult-pr` | load fail: `ffn_down type=2` (Q4_0) | unsupported |
| `LFM3-1.7B-Uncensored-AD-Q6_K` | `Ult-pr` | load fail: `token_embd type=8` (Q8_0) | unsupported (token_embd must be Q6_K) |
| `LFM3-1.7B-Uncensored-Peymandc-V2.Q8_0` | `Ult-pr` | load fail: `token_embd type=8` (Q8_0) | unsupported |
| `Nanbeige4.3-3B-Q4_K_M` | `Ult-pr` | load fail: `blk.1.ffn_down type=8` | unsupported by C++ runner (LFM2/LFM3 only); Python `nanbeige_engine` not tested (NVRTC/Windows paths) |

**PR #4 prefill diagnosis (Ult-pr vs Ult-main):** the TC-Chunk512 slowdown is **not a dispatch regression in `lfm_runner.cpp`**. Both trees call `ult_prefill_tc_q4k()` when `!has_ampere_tc()`; the only `lfm_runner.cpp` hunk between `3ce70d1` and `3da0e29` is `record_tree_verify_ops` line 1713 (`can_fuse_qkv && (M <= 8 || has_ampere_tc_ || ((H & 255) == 0))`), which is the M=4/8/16 Pulse verify graph, not prefill. The 4.1× gap comes from the Ult-main commits missing in Ult-pr: `476701a` + `283a39a` (replace the old BM=16/BN=32 `prefill_dp4a_q4k_kernel`/`dp4a_q4k_block_smem` in `prefill_tc_kquants.cu` with register-blocked 64×64 DP4A tiles + swizzled SMEM) and `ce3e13c` (quad-head SIMT FlashAttention HD=128). Minimal fix: cherry-pick `476701a 283a39a ce3e13c` (or merge the Ult-main port branch) into PR #4; no refactor needed.

**Update 2026-12-31 — PR #4 refreshed:** cherry-picked `476701a 283a39a ce3e13c` onto `Ult-pr` `feat/linux-sm61-port` (local commits `8b40937 7a07c2f c2e6750`, conflicts resolved with the Ult-main versions of `prefill_tc_kquants.cu` / `lfm_ops_prefill.cu` / `test_runtime_ops.cu`), rebuilt `ult_run` + `ult_runtime_tests`. Results: `LFM3-1.7B-Q4_K_M` prefill TC-Chunk512 **2,912.1 tok/s** (was 690; 4.2× recovered, `cos_tc=0.999781`, `match=EXACT`), decode **176.0 tok/s** `PARITY EXACT 512/512`; `voltron-1.4-mini-Q6_K` **134.7 tok/s** `PARITY EXACT 512/512`, prefill **2,928.9 tok/s**; `ult_runtime_tests` **124 PASSED / 0 FAILED**; `cuobjdump`: **94/94 kernels `STACK:0, LOCAL:0`**; sm_86 guards intact (`ULT_HAS_AMPERE_MMA` / `!ULT_HAS_AMPERE_MMA` + `max_smem_per_block_optin <= 49152` guard). `Ult-pr` can now replace `Ult-main` for LFM3 on sm_61.

**Verdict:** `Ult-pr` PR #4 gives exact decode parity on `Q4_K`/`Q6_K` LFM3 at ~177 tok/s (LFM3) and ~128 tok/s (Minico M2.1 Q6_K), but **does not add Q8_0/Q4_0/Nanbeige/Qwen4 on sm_61** (Qwen4 8 GB budgeting + NVRTC BF16 intrinsics explicitly deferred), and its **prefill TC path is 4.1× slower than `Ult-main`** — keep `Ult-main` for LFM3 prefill, the prefill regression is fixed by the 2026-12-31 cherry-picks above. `voltron-1.4-mini-Q6_K` now works in `Ult-main` at ~135 tok/s (2,940 tok/s prefill); Q8_0 stays on `llama-server`.

### 1.3i AmaFloat (`sm_60` PTX) — LFM3-1.7B lossless BF16 — 2026-12-31

First run of the AmaFloat Pascal build (`AmaLS367/AmaFloat` `e0a1452`,
`AMAF_PTX_ARCH=60`, CUDA 12.8, GTX 1080 8 GB, 130 W, idle 3 MiB). Model
`AmaLS367/LFM3-1.7B-AmaFloat` (`2.325 GB` `.amaf`, 67.23 % of `3.458 GB`
BF16); prompt 271 tok, 99 decoded, `--ctx 1024`, greedy, A/B/B/A. Full recipe:
[`docs/AMAFLOAT.md`](docs/AMAFLOAT.md).

| Variant | Load | Prefill | Decode | Peak VRAM | Output |
|---|---:|---:|---:|---:|---|
| BF16 baseline | 2.63–2.71 s | 960.9–963.5 tok/s | **62.50–62.51 tok/s** | 3,542 MiB | reference |
| `--hz` lossless (HZ2 default) | 5.26–5.38 s | 639.0–639.3 tok/s | 60.96–60.99 tok/s | **2,646 MiB** | identical (sha256) |
| `--hz` + `AMAF_HZ2=0` (HZ v1) | 12.69 s | 628.1–628.5 tok/s | **69.68–69.79 tok/s** | 2,678 MiB | identical (sha256) |
| `--hz --kvz` | 17.06 s | 637.2 tok/s | 57.72 tok/s | 2,648 MiB | identical |
| `--hz` `AMAF_PREFILL=0` | 5.31 s | 71.5 tok/s | 61.01 tok/s | 2,412 MiB | identical |
| `--hz --spec` | 5.43 s | 644.1 tok/s | 61.07 tok/s | 2,646 MiB | unsupported for LFM3 (fallback) |

Codec: `amafloat verify` 286 tensors bit-identical (1.81 s, 1.91 GB/s);
fresh compress 3.39 s (1.02 GB/s), 67.23 %, verify OK. Batched prefill works
on Pascal. `ptxas` diagnostic: 128 regs / 2 blocks per SM, 0 FP16 ops, weights
on `ld.global.nc`, 32-bit Huffman buffer; HZ v1 beats HZ2 by 14 % on Pascal
(`AMAF_HZ2=0`). Cross-check: Qwen3-0.6B BF16 143.2 → `--hz --spec`
**267.5 tok/s** (HZ1 273.9), bit-exact, `--spec` works; Qwen3.5-0.8B BF16
129.0 → HZ1 **131.4** vs HZ2 124.5; `--no-mega --hz` rejected.
400-token confirmation: HZ2 `60.98` vs HZ1 `69.54 tok/s`, identical sha256;
`AMAF_HZ2_ANCHORS=1` no-op (`60.92` / `69.53`). `sm_61` SASS (`mega_step`)
is nearly identical (HZ1/HZ2: 513/513 `LDS`, 556/556 `SHF`, 243/243 `PRMT`,
1,502/1,502 `FFMA`, 385/345 `LDG.E.CI`, 505/514 `BRA`), so HZ2's loss is
dynamic memory behaviour, not instruction count. Non-repetitive prompt
(binary search + Python, ctx 4096, 256 tok): BF16 = HZ2 = HZ1 = HZ1 repeat =
`--kvz` = `--spec` sha256 on Qwen3-0.6B and LFM3-1.7B (`AMAF_PREFILL=0`
differs as expected). `--profile` (LFM3 HZ1 14.37 ms): `mlp.gate_up` 5.72 ms
(HZ2 6.90, BF16 6.51), `mlp.down` 3.04, `lm_head` 1.95, `conv.in_proj` 1.29.
`AMAF_HZ_GPS=4` (no rebuild): LFM3 HZ1 **71.4–71.5 tok/s** (+2.8 %), HZ2 65.2
(+7 %); mixed on Qwen3.5-0.8B HZ1 (128.1 vs 130.3). LFM3 HZ1 GPS sweep
plateaus at 4 (1 = 69.93, 2 = 70.81, 4 = 71.43, 16 = 69.47 tok/s).
`AMAF_HZ_SPLIT` is a no-op here (`split_ops=0`: split-K only when row groups
< warps). Micro-pass via `AMAF_MEGA_PTX` (all bit-exact): shared `u32`
`hz1_lut[256]` cuts static smem 3,888→1,328 B but decode is flat
(69.4–69.5 vs 69.6 tok/s, profile identical); prescaled `t.wi` flat
(69.47); `__ldg` on `w1`/`w2`/`inv_freq` slightly worse (68.93). `hz_half`
has no local memory; the `st.local.f32` block is the unused split-K branch.
`amafloat-serve --parallel 2 --hz` with HZ1 works (falls back from missing
`mega_hz*_spec2` to the 4-token spec build). `--spec` is prompt-lookup
drafting, hence its win is on repetitive prompts only. **Verdict:** working
and bit-exact, but 10.76 bpw vs ~4–5 bpw for `dp4a` 4-bit: keep only as BF16
reference/archive or an upstream Pascal report, not a daily engine. Note:
`LiquidAI/LFM3-1.7B` current config uses `rope_type: proportional` (same
numbers as the AmaFloat config; `lfm3()` already implements the formula, so
it is a one-word upstream accept fix); use the AmaFloat config with
`--weights` for the BF16 baseline. Local PR #1 branch
`feat/pascal-hz1-lfm3-rope` (`6501dc4`, not pushed): defaults `--hz` to HZ1
on `cap < 70`, accepts LFM3 `proportional`, shares `hz1_lut` (static smem
3,888→816 B). Direct `models/lfm3-1.7b-bf16 --hz` loads with its real
config at 70.06 tok/s (non-repetitive sha `59de3986…`), `AMAF_HZ2=1` gives
61.02 tok/s same sha, `--parallel 2 --hz` OK; unit tests pass except
unrelated `grammar::tests::json_schema`.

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

**2026-12-15 3-page check (`cgv/medium`, `devis/clean`, `photo-oblique/medium`):**
`build-fa72` **22.3 s** (`99.6 / 99.3 / 98.5 %`, `2,823 MiB`) beats `llama.cpp-stock f5b4584` (`25.8 s`, +15.7 % slower, `2,833 MiB`) and `GLM-OCR-Q8_0` (`25.50 s`, `88.5 / 92.5 / 85.3 %`, `2,853 MiB`). Both rejected in `docs/REJECTED.md`.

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

**2026-12-15 A/B (`parakeet.cpp-cand` + `chunk_pcm`, 240 s 48 kHz Auberge slice):**
- Kernel warm (`B=4` / `B=1`): `prod` `942.0 ms` (`254.8× RT`) / `296.9 ms` → `cand_glue` `893.2 ms` (`268.7× RT`) / `285.7 ms` → `cand_all` (SGEMM attn + fused glue + `8a27154` `mel.cpp`) **`853.5 ms` (`281.2× RT`, −9.4 %)** / **`274.1 ms` (`218.9× RT`)**, parity `99.9886 %` char / `729=729` words (`0 stack / 0 spill`).
- End-to-end `transcribe_q8.py`: `3.457 s` (`B=1`, double read + temp WAVs, `196.4×` decode) → **`2.934 s` (−15.1 % wall, `271.4×` decode)** via single-read `chunk_pcm()` + `FLUID_BATCH=4` default.

### 1.6 TTS — Reverb & Phonon

| Workload | Time | RT factor | Notes |
|---|---:|---:|---|
| C4 16 sentences / 80.1 s (`reverb_sm61`) | **1.690 s** (vs `1.874 s`) | **47.4×** | 2026-12-15: fused `_Snake1d` (`61.4 → 46.2 ms`), FP32 sampler, `0/6464` code diff |
| C2 single 6.8 s take | **164.2 ms** (vs `180.8 ms`) | — | Higgs decode **−24.8 %** (`max_abs_diff = 2.55e-6`) |
| Single long doc (`Neville-EN.md`, 339 s) | **8.56 s** warm / **9.50 s** cold | **39.7×** / **35.7×** | `sm61` `B=4` vs `19.38 s` (`17.5×`) `audiocpp_server` (**−55.8 %**) |
| fast-cache init | ~480–500 ms | — | vs 7,012 ms slow (`bytearray` + `frombuffer`) |
| Phonon FR CUDA (`40m-fr`, 12.08 s) | **0.792 s** (vs `1.133 s`) | **15.2×** | `--mode offline` vs `streaming` (**−30.1 %**); `use_full_mimi` neutral (`0.801 s`) |

`29.9×` was Wave-3 first light; it is superseded.

**2026-12-22 NeuTTS Mini 1 A/B (`reverb_sm61` GPU vs NeuTTS Mini 1 CPU, cloned `nico_*_7s`, seed 42):**

| Workload | Reverb `sm61` | NeuTTS Mini 1 (CPU) | Winner |
|---|---:|---:|---|
| Single EN (`test.txt`, 6.8 s) | **187 ms** (`36.3× RT`) | 776 ms med (`8.7×`, 632–1,102 ms) | Reverb **4.2×** |
| Single FR (`test_fr.txt`, 7.4 s) | **182 ms** (`36.3× RT`) | 842 ms med (`8.8×`, 771–1,333 ms) | Reverb **4.6×** |
| C4 16 sentences (73–83 s) | **1.959 s** (`42.2× RT`) | 8.03 s med (`9.1× RT`) | Reverb **4.1×** |
| `Neville-EN.md` long doc (329–347 s) | **7.33 s** (`47.4× RT`) | 43.2–80.7 s, ~54.5 s med (`6.0×`) | Reverb **~6.5×** |
| Streaming TTFA (EN single) | not measured | **64 ms** med | NeuTTS only |
| Peak memory | 658 MiB GPU alloc / 890 MiB reserved | **446 MiB RSS, 0 VRAM** | NeuTTS |

NeuTTS Mini 1 is CPU-only (`libneutts.so` / ggml, no PyTorch or CUDA), so CUDA 12.8
compatibility is moot and it cannot use the GTX 1080. CPU timings were taken with
desktop load average 5–7 on the 4C/4T i7-6700K; expect ±30–50 % run-to-run noise.
Both engines passed short EN/FR ASR content checks; sample outputs were compared in local benchmark directories.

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
| `ideogram` | 12 | **122 s** spectrum / 174 s exact | 5,933 MiB |

### 2026-12-15 TTI thermal A/B/B/A (`512²`, `<=50 °C`, fan 75 %, seed 42) + `1024²` control

| Profile | Change | 512² A → B | 1024² control | SSIM | Decision |
|---|---|---:|---:|---:|---|
| `klein2` | `sd.cpp-sm61-head` (`bb5af6a`) vs `sd.cpp-sm61` | 6.43 → 6.63 s (+3.1 %) | — | 1.000 (`inf`) | Neutral (`sm61` kept) |
| `z-nsfw` | `sd.cpp-sm61-head` vs `sd.cpp-sm61` | 16.86 → 16.98 s (+0.7 %) | — | 1.000 (`inf`) | Neutral (`sm61` kept) |
| `turbo` | `--cache-mode spectrum` vs uncached | 14.86 → **12.12 s (−18.5 %)** | 65.86 → **47.99 s** | 0.964 / 0.952 | **Adopted** (`run-tti.sh`) |
| `klein` (12 steps) | `--cache-mode spectrum` vs `easycache` | 12.14 → **10.52 s (−13.4 %)** | 42.99 → **41.73 s** | 0.971 / 0.985 | **Adopted** (`run-tti.sh`) |
| `ideogram` | `sd.cpp-sm61-head` `--i8` vs `sd.cpp-ideogram46` | 24.22 → **18.58 s (−23.3 %)** (`22.56` raw) | 111.85 → **85.86 s** | 0.974 (1024²) | **Adopted** (`run-tti.sh`) |

> **2026-12-28 post-repaste + `+100/+984` OC canary (single cold runs, `TTI_FAN_HELPER=/nonexistent` so no fan ramp; in-window P2 `clocks.mem` 5,005 MHz, 130 W, GPU idle before each run, seed 42):** TTI `klein2 --i8` 512², 1 run: sampling **5.64 s**, VAE 0.52 s, wall **8.99 s** (VRAM peak 3,565 MiB, SM med 1,632 MHz, 57–59 °C, 80.4 W med / 130.3 W max) vs 4.61 s warm second run above — not directly comparable (cold process load, no fan ramp); do not replace the warm rows. Process `Swaps: 0`.

### 2026-12-31 TTI smoke tests (single cold runs, seed 42, `sd.cpp-sm61-head` unless noted)

| Profile / setup | Res | Steps | Wall | Result |
|---|---|---:|---:|---|
| `ideogram` + TurboTime v1 + TE abliterated v2 | 512² | 4 | **13.84 s** (TE GPU + `--flash-attn on`: encode_prompt 1.67 s vs 8.58 s on CPU) | 408/408 LoRA tensors; clean (single fox); `--flash-attn te=on` on CPU is slower (11.43 s) |
| `ideogram` + TurboTime v1 + TE abliterated v2 | 1024² | 4 | **50.58 s** (TE CPU) / **62.66 s** (TE GPU + FA, seed 123) | vs 85.86 s (12 steps) = −41 %; seed 42 gives 2 merged foxes, seed 123 gives 1 clean fox; 6 steps still 2 foxes (seed-specific, not step count); TE GPU helps at 512² (13.84 s) but is neutral/slower at 1024² (encode_prompt 9.89 s, no OOM) |
| `turbo` + `taeqi2_1` + spectrum | 512² | 8 | 18.30 s | clean typography (`CAFE PARIS`) |
| `omni` + DMD2 v1_5 (`--sigmas 1.0,0.5,0.0`) + TAE | 512² | 2 | 15.28 s via `run-tti.sh omni --tae` (`sd.cpp-sm61`) | clean scene + sign; 256/256 LoRA; without fixed sigmas output is blurry/unusable |
| `omni` + DMD2 v1_5 (`--sigmas 1.0,0.5,0.0`) + TAE | 1024² | 2 | **18.61 s** | vs 47.99 s (8 steps) = −61 %; minor duplicate secondary text on cabinet |
| `fibo-edit` (Fibo 2.0 Edit-Turbo Q4_0 + Qwen3-VL-4B-Instruct-Uncensored AD-Q4_K + mmproj F16 + flux2-vae, `sd.cpp-sm61-head`) | 512² | 4 | 29.87 s direct / 38.28 s via `run-tti.sh fibo-edit` | edit applied (deep forest green, text preserved) |
| `run-tti.sh sr -i img.png` (Kandinsky ImageSR DGL 2×, x1-Q8_0 + `flux1_ae.safetensors`) | 512²→1024² | 1 step | 13.54 s direct / 13.93 s via `sr` | architecture supported on `sd.cpp-sm61-head`; clean upscale; `--4x` untested |
| `omni -r img.png` (edit mode, mmproj Qwen-Image-2.1) | 512² | 2 | 24.3 s | foreground chalkboard edited (BONJOUR…), main sign unchanged; secondary text garbled |
| Ming-Image-0.2-Design (DiT Q4_K_M + Ling-Mini-2.0 Q3_K_M + Ming VAE + tokenizer, TE CPU) | 512² | 12 | 49.23 s | `sd.cpp-sm61-head` supports 0.2 (`ming_image_flow`); RGBA cat sticker clean |
| `serve omni --tae` + `omni --warm` | 512² | 2 | **6.09 s** warm (server load excluded) | warm path OK |

> Ideogram DMD2-2steps (`linoyts/Ideogram-4.6-dev-DMD2-2steps`) rejected: `LoRA has no matching model weights` (Diffusers `to_q/to_k/to_v` keys); removed. Qwen-Image-2.1 DMD2 v1_5 works (256/256).
> `fibo-edit` requires `mmproj-F16.gguf` from `unsloth/Qwen3-VL-4B-Instruct-GGUF` (hidden 2560; the Klein mmproj is hidden 4096 and fails). Fibo licence: CC BY-NC 4.0.


## 3. TTV / I2V — `sd.cpp` (video)

Binary: `sd.cpp-sm61/build-sm61/bin/sd-cli` (défaut depuis 2026-12-10 ; rollback `TTV_BIN_DIR=$HOME/apps/TTI/sd.cpp/build-cuda/bin`). GPU idle, fan 75 %, seed 42. Le sampling de `fast` a varié de 11 à 23 s : le run à 23 s avait un step 1 à 16,3 s/it (page faults `--mmap` après éviction du page cache par RelayVSR/VACE), pas un throttling — le VAE juste après était à 71,4 s.

| Profile | Mode | Frames / size | Steps | Total | Breakdown | Output |
|---|---|---|---|---:|---:|---|
| `fast` | T2V | 33f, 640×384, 16 fps | 3 | **53 s** (Winograd) ; 84–97 s avant | sampling 11,0 s, VAE 38,7 s (Winograd) ; avant VAE 70,8–72,1 s | — |
| `i2v` | I2V | 33f, 640×384, 16 fps | 3 | **~55 s estimé** | même VAE Winograd que `fast` ; non re-mesuré | — |
| `fast-tae` | I2V | 33f, 640×384, 16 fps | 3 | **14–15 s** raw / **12 s** `--i8` | sampling 11.1 s raw / 8.0 s i8 ; TAE ~0.8 s | — |
| `fast-tae --smooth` | T2V | 33f → 63f, 640×384, 32 fps | 3 | **28.41 s** (ancienne mesure) | chaîne RIFE/ffmpeg validée sur 17f ; `-j 2:2:4`, JPEG intermédiaire | `bench_fast_tae_32fps.mp4` |
| `hd` (probe 17f) | T2V | 17f, 832×480 | 1 (VAE) | **36,7 s** tuile 448×256/0.25 + Winograd ; 63 s avant | VAE 30,3 s vs 56,4 s | — |
| `vace` (probe 17f) | T2V | 17f, 640×384 | 20 | **205 s** raw / **178 s** `--i8` | sampling 197.0 s / 167.4 s | — |
| `vace-fast` (probe 17f) | T2V | 17f, 640×384 | 4 | **30 s** | sampling 21.9 s ; `lcm` + sigmas Self-Forcing ; clip≥250 0.39 % | — |
| `upscale` | RelayVSR x2 | 33f, 640×384 → 1280×768 | — | **27 s** sm61/w17 | 2 fenêtres, 0 PNG extrait ; avant : 57.21 s base/w16 (3 fenêtres) | — |
| `wan13b-i2v-fast` (2026-12-15) | I2V | 25f, 640×384, 16 fps | 4 | **26.51 s** | sampling 18.70 s, SelfForcing DMD LoRA + `taew2_1`, peak `3,697 MiB`, 0.000 % clip | — |

2026-12-15 `fast-tae` 25f A/B/B/A (`sd.cpp-sm61` vs `sd.cpp-sm61-head`): **10.70 s vs 10.70 s** (+0.1 %, `4,465 MiB`) — neutral, `sd.cpp-sm61` stays TTV default.

> **2026-12-28 post-repaste + `+100/+984` OC canary (single cold run, `TTI_FAN_HELPER=/nonexistent` so no fan ramp; in-window P2 `clocks.mem` 5,005 MHz, 130 W, GPU idle before run, seed 42):** TTV `fast-tae --i8`, 1 run: sampling **8.28 s**, VAE 0.51 s, condition 4.39 s, wall **14.86 s** (VRAM peak 4,531 MiB, SM med 1,607 MHz, 58–61 °C, 95.4 W med / 145.7 W max) vs 12 s warm `--i8` row above — sampling 8.28 s is close to the old 8.0 s, while wall includes the 4.39 s conditioner and cold load; do not replace the warm rows. Process `Swaps: 0`.

Notes (2026-12-10) :
- **VAE Wan 2.2** : `--vae-tile-size 384x384 --vae-tile-overlap 0.25` à 640×384, `448x256/0.25` à 832×480. Le VAE 33f passe de 123.1 s à 72.1 s (**1.71×**). `--conv-direct auto,vae=off` testé : **plus lent** (96.7 s vs 61.1 s à 17f) — la conv 3D directe reste active.
- **Winograd Conv3D (sm61)** : `F(2×2,3×3)` + `cublasSgemmStridedBatched` FP32 + pointwise `1×1×1` cuBLAS, gate `KW=KH=3`, stride/dilation 1, `IC/OC≥64`, `OW/OH≥4`, `!use_mma`. Wan 2.2 17f : VAE **35,9 → 19,6 s** (1,83×), `conv3d` **24,4 → 8,2 s** (2,97×), wall **40,9 → 24,5 s**, PSNR **62,09 dB** / SSIM **0,99943**. 33f : VAE **70,8 → 38,7 s** (1,83×), `conv3d` **48,3 → 16,1 s** (3,00×), wall **84 → 53 s**, PSNR **56,17 dB** / SSIM **0,99950**. 832×480 17f : VAE **56,4 → 30,3 s** (1,86×), `conv3d` **39,2 → 13,2 s** (2,98×), wall **62,7 → 36,7 s**, PSNR **64,47 dB** / SSIM **0,99964**. Wan 2.1 9f : VAE **21,0 → 13,4 s** (1,57×), `conv3d` **30,1 → 13,8 s** (2,19×), wall **49,3 → 32,8 s** (1,50×), PSNR **45,9 dB** / SSIM **0,9851** vs l’ancien F16. Les 45,9 dB ne sont pas un défaut du décode : le VACE encode **2 passes de 8 étapes** avant le sampling 1-step (encode ~22 → 13 s) et l’écart se concentre sur Y (44,3 dB / SSIM 0,978) ; U/V restent à **62,6–63,2 dB / SSIM 0,9996–0,9997**. Défaut gate `IC/OC≥64` ; `SD_SM61_WINOGRAD_MIN_CH=512` désactive le Winograd 3×3 sur Wan 2.1 (le pointwise 1×1×1 reste FP32 ; rollback total via `SD_DISABLE_SM61_WINOGRAD=1`). Le kernel SIMT précédent (11 %) est abandonné.
- **Winograd Conv2D (sm61)** : `F(2×2,3×3)` + `cublasSgemmStridedBatched` FP32 + pointwise `1×1` cuBLAS + fallback `conv2d_implicit_gemm_f16<false>` (SIMT), gate `KW=KH=3`, stride/dilation 1, `IC/OC≥64`, `OW/OH≥4`, `!use_mma` ; direct 2D activé sur `sm_61` uniquement pour ces couches (les petites convs `IC=3` restent en `im2col+mul_mat`). TTI `turbo` 1024², 1 step, tuiles 512² : VAE **22,63 → 10,42 s (×2,17)**, wall **32,7 → 20,4 s**, PSNR **66,22 dB** / SSIM **0,99985** vs im2col. Wan 2.2 17f : VAE **17,72 → 15,30 s** (A/B avec `SD_DISABLE_SM61_WINOGRAD2D=1`), wall **22,8 → 20,3 s**, PSNR **65,53 dB** / SSIM **0,99974** ; cumulé au Winograd 3D, le VAE 17f passe de 35,9 s (origine) à **15,3 s**. Rollback : `SD_DISABLE_SM61_WINOGRAD2D=1` (le chemin `im2col+mul_mat` revient) ; seuil `SD_SM61_WINOGRAD2D_MIN_CH` défaut 64. `vace-fast --i8` 49f : profil par défaut désormais exécutable (Pack 0) ; wall **101,5 → 83,8 s**, VAE **13,9 → 4,4 s** ; PSNR **29,1 dB** / SSIM **0,956** vs l’ancien chemin 2D, mais comparatif visuel côte à côte **équivalent** (micro-textures papier/eau, aucune dégradation). L’écart vient du TAE 2D + sampling 1-step, pas du Winograd seul (`SD_DISABLE_SM61_WINOGRAD2D=1` donne 28,7 dB).
- **FA2 Pascal INT8 `__dp4a` (2026-12-11)** : **retenu**. Kernel `fattn-sm61-i8.cuh`, Bq=32/Bk=64, QK INT8 `__dp4a` avec K-mean smoothing (SageAttention), P quantifié 7 bits par tuile de 64 clés, V INT8 par tuile 64 × canal `d`, accumulation FP32. D=128 : **121 regs / 0 spill** (2 CTAs/SM) ; D=64 : 80 regs. `vace-fast --i8` 49f : `flash_attn` **53,06 → 25,32 s (×2,10, −52 %)**, wall **89,8 → 63,5 s (−29 %)** ; 33f `fast-tae --i8` : `flash_attn` **2222 → 888 ms (×2,50)** ; TTI `turbo` 1024² 1-step : **47,37 dB / SSIM 0,9967** vs l’ancien kernel, `flash_attn` 2,72→2,17 s (×1,25). Les PSNR de 16–29 dB sur 33f/49f 4-step LCM ne mesurent **pas** le kernel : le kernel exact FP32 donnait aussi 16,4 dB (RMS 3e-7 sur l’appel #1), et les comparatifs visuels 0/16/32 et 0/24/48 sont propres — le sampler 3–4 steps amplifie toute différence. **Activation** : opt-in `SD_SM61_FA2=1`, déjà exporté par `run_vid.sh` (TTV). `run_tti.sh` laisse le kernel stock : sur `turbo` 8 steps l’INT8 donne 29,7 dB / 0,967 et fait disparaître deux petits insectes du ciel (accumulation sur 8 steps), alors qu’en 1 step il donne 47,4 dB / 0,9967. Rollback : `SD_DISABLE_SM61_FA2=1` ; debug : `SD_SM61_FA2_DEBUG=1`.
- **`vace-fast` 49f** : `run_vid.sh` ajoute désormais `--vae-tiling --temporal-tiling` par défaut pour tout Wan 2.1 avec TAE (le profil 49f demandait 8,1 Go et OOM dans l’encode). Opt-out : `--no-vae-tiling`.
- **`fast`/`fast-tae` + i8** : gain ~20 % wall (14–15 s → 12 s), mais SSIM 0.66 vs raw, rendu plus sombre ; **opt-in** (`--i8`), pas défaut.
- **`vace` + i8** : gain ~13–15 % wall, SSIM 0.80, luma identique ; **défaut ON** (`--no-i8` pour revenir).
- **`vace-fast`** : surexposition réduite par `lcm` + `--sigmas 1.0,0.9375,0.8333,0.625,0.0` (clip≥250 : 1.10 % → 0.39 % à 17f ; 0.76 % → 0.005 % à 9f).
- **RelayVSR** : `window_size=17` (33f : 3→2 fenêtres ; 49f : 4→3), sm61 + `conv_direct_mode="off"` sur le DiT et le VAE. 33f : **27 s** vs 57.21 s (base/w16) ; probe 17f à chaud : **14,69–14,75 s**. `flash` en `auto` testé : aucun gain (17f 14,96 s vs 14,69–14,75 s `off`, sortie identique ; 33f 27,1 s) → `off` conservé.
- **RIFE** : `-g 0` pointait sur l’iGPU Intel HD 530 ; `-g 1` (GTX 1080) passe 17 frames 1280×768 de **10,06 s à 2,56 s** (SSIM 0,998 / PSNR 55,8 dB). `detect_rife_gpu()` + `TTV_RIFE_GPU` ajoutés ; entrée JPG `-q:v 1`.
- **`.mp4` direct RelayVSR** : corrigé dans `sd.cpp-sm61` (`-vsync` → `-fps_mode cfr`, compatible FFmpeg n9.1). `upscale -i test9f.mp4` : **12 s**, 9→9 frames 1280×768, luma 102,6, **plus d’extraction PNG**. `*.mp4|*.mkv|*.mov` ajoutés au case direct.
- **Wan 2.1 VAE** (`vace`/`wan13b-i2v`) : `384x384/0.25` fait **20,38 s → 11,81 s** (1,73×) à 9f/1 step, 0 OOM, mais SSIM 0,982 (1 step) et 0,885 (4 steps) vs base 256/0.5 ; **non adopté** (seuil SSIM ≥ 0,99). À 5f, le décodage sans tuilage OOM et retombe sur 320×192 ; `tile384` 6,67 s vs base256 11,56 s, mais pas de référence non tuilée propre.
- **Cache 20 steps** (`vace`, 9f, i8, TAE) : `easycache` 79,5 s → **40,8 s** (×1,95), `spectrum` 45,3 s, mais SSIM 0,85/0,86 et PSNR 25,6/27,2 dB. Réglages plus doux : `easycache threshold=0.10` 46,4 s (×1,71), SSIM 0,877 ; `spectrum warmup=6,stop=0.85` 55,0 s (×1,44), SSIM 0,906. Toujours sous SSIM 0,92 → **non activé par défaut**. Comparatifs : `vace_cache_compare_9f.mp4`, `vace_cache_soft_9f.mp4`.
- **`--no-mmap`** : 33f `fast-tae` à froid simulé : **21,74 s vs 18,33 s** avec `--mmap` (chargement 3,3 s mais step 1 à 8,02 s/it vs 6,30) → `--mmap` conservé, pas d’option wrapper.
- **Profil `conv3d`** : bucket `SD_PROFILE_OPS` désormais séparé (`SD_PROFILE_CONV3D=1` pour les shapes). Wan 2.2 17f/1 step : **24,95 s / 36,75 s de VAE (68 %)**. Kernel `conv3d_simt_sm61` (smem float, `float4`, zéro F2F) testé A/B-B-A : exact (PSNR inf) mais VAE 36,1 → **32,1 s (11 %)** → abandonné au profit de Winograd.
- Non mesuré : `fast-tae-hd`, `hd` 33f, `vace` 49f, `wan13b-i2v`, `--smooth` 33f complet.

Run: `$HOME/apps/TTI/run_vid.sh <profile> "prompt"`  

---

## 4. DS4 gem port checks (2026-12-18)

Live checks on the merged ports. Extensa was compiled and A/B tested with CUDA
12.8 `sm_61`; no other GPU engine benchmark or live steering vector run was
performed.

### 4.1 PLE page-cache residency (`scripts/ple-pagecache-audit.py`)

`qwen4-engram-ple-iq4.gguf` (`10,986.57 MiB` total), probed with `mmap` +
`mincore` without reading mapped bytes: **resident 0.0 MiB (0.0 %)**,
`MemAvailable 23,524.14 MiB`, `Cached 17,549.00 MiB`, `warn=false`.

### 4.2 Expert profile Pareto coverage (`scripts/expert-hotlist-tool.py`)

| Profile | Format | 2,315 slots | 3,233 slots | Coverage basis |
|---|---|---:|---:|---|
| `obliteratus/expert-profile.bin` | `strata` STRP | 22.61 % (0.226074) | 31.57 % (0.315723) | rank-only `K/n_ranked` (no routing counts) |
| `obliteratus/poly-expert-profile.bin` | `polystrata` text | 67.30 % (0.673049) | 75.96 % (0.759579) | sum top-K counts / total counts (10,465 entries, layer 40 included) |
| `extensa/qwen4-35b-a3b-nvfp4/.extensa-warm-cache.bin` | `extensa` EXWP0001 | 66.64 % (0.666363) | 77.04 % (0.770434) | sum top-K scores / positive scores (10,222 nonzero entries, `total_samples=281851200`) |

### 4.3 KV trace proxy live smoke (`:8009`)

3 sequential turns through a local mock upstream (`cold_session=1`, `hit=1`,
`system_mutated=1`), streaming turns 1-2 and non-stream turn 3:
hit rate 33.33 %, mean `prefix_hit_ratio` 0.3333, proxy `latency_ms`
41.30 / 42.28 / 2.68 ms (SSE mock includes 40 ms of sleeps), extracted
`cached_tokens` 6 / 6 / 0, `prompt_ms` 12.5 / 12.5 / 10.0,
`predicted_per_second` 42.0 / 42.0 / 40.0.

### 4.4 Steering and CUDA PR checks

- `run-steering-vector.sh --dry-run` validated on `Aurum-2B-Q8_0.gguf`; no
  `llama-cvector-generator` binary is built and qwen4exp extraction is
  unsupported (no `l_out`), so no live vector steering was measured.
- `check-sm61-ptx.sh` on PR #1421: `ds4_cuda.cu` 7 unguarded hits
  (`14525 mma.sync`, `14539/14544/14548 cp.async`,
  `29800/29907/29908 __nv_bfloat16`); `ds4_mistral5_cuda.cuh`,
  `cuda/mmq/ds4_mmq.cu`, `ds4_rocm.cu` 0 hits. PR #1411 worktree
  `ds4_cuda.cu` 7 hits (shifted lines), `ds4_qwen4_cuda.cuh` 1 hit (line 364);
  PR #1411 changes only `ds4.c`.
- Extensa opt-in patch: compiled with CUDA 12.8 `nvcc`
  (V12.8.61, `sm_61`); `extensa-test` 82 PASS / 3 SKIP. See 4.5 for A/B.

### 4.5 Extensa MTP verify GDN graph A/B (`EXTENSA_MTP_GDN_GRAPH=0` vs `1`)

Built a local `extensa` checkout (`6e01452`) with the patch, CUDA 12.8 `sm_61`.
Model `qwen4-35b-a3b-nvfp4` + DFlash2, `EXTENSA_CPU_THREADS=4
EXTENSA_DISABLE_THP_PIN=1`, `--temp 0 --seed 42 --max-tokens 256`, fresh warm
profile copy per run. Prompts: 3,751 tok (`--ctx 4096`) and 32,237 tok
(`--ctx 32768`). ABBA order; host load average was ~2.5-3.8 during the runs.

| Context | Arm | Prefill tok/s (run1 / run2) | Decode tok/s (run1 / run2) | Peak VRAM | Slots (warm) | Prefill hit | Decode hit |
|---|---|---:|---:|---:|---|---:|---:|
| 4K | env=0 | 475.4 / 470.0 | 38.15 / 35.96 | 8,047 MiB | 3,420/10,240 (3,420) | 74.5 % | 79.0 / 80.5 % |
| 4K | env=1 | 472.0 / 472.8 | 32.66 / 47.04 | 8,085 MiB | 3,420/10,240 (3,420) | 74.5 % | 78.4 / 77.2 % |
| 32K | env=0 | 455.3 / 453.2 | 23.86 / 35.56 | 8,047 MiB | 3,420/10,240 (3,420) | 70.5 % | 84.5 / 84.6 % |
| 32K | env=1 | 452.6 / 452.8 | 26.37 / 29.66 | 8,087 MiB | 3,420/10,240 (3,420) | 70.5 % | 84.2 / 84.4 % |

- Graph cache: entries 210-270, captures 210-240, replays 1,290-1,650,
  **fallbacks 0**. Same-process graph-vs-eager GDN sub-block parity:
  **240/240** checks at 4K and **210/210** at 32K, **0 mismatches**.
- End-to-end greedy token hashes differ across separate runs even
  baseline-vs-baseline (pre-existing MoE `atomicAdd` order variance); strict
  cross-run bit-exact token parity is not achievable without a deterministic
  MoE accumulation change.
- Decode means: 4K 37.06 -> 39.85 tok/s (+7.5 %, inside noise); 32K
  29.71 -> 28.02 tok/s (-5.7 %, inside noise). Prefill -0.1 % / -0.3 %.
  Peak VRAM +38-40 MiB; slots and prefill cache hit unchanged, no slot loss
  or eviction signal. No clear speedup: keep `EXTENSA_MTP_GDN_GRAPH` off.

## 5. Known gaps

- Extensa 16K/32K post-x16 measured 2026-12-11 (provisional). Inco DFlash2 is
  the candidate drafter; `ec6aa0a` is not adoptable until its
  `run_prefill_misses` vs `run_grouped_misses` parity failure is fixed.
- Poly13 MTP sidecar + `--draft-screen` + `sphere/wht_int4` is the candidate;
  DMTP q8 is rejected. 128K NIAH is 1/1 at depth 50, not a full 4/4 sweep.
- IsValorum 3-bit is covered in §1.3d; Strata 3-bit trunk not downloaded/tested yet.
- TTI `FORCE_MMQ` A/B dropped (600 CUDA objects; no evidence); default stays `OFF`.
- ASR WER on the 1,506 s post-x16 run not yet scored; speed is 243.8×.
- OCR final 42-page run with the recommended config pending.
- Kindi unverified (engine removed 2026-12-09).
- Uni-Merge-9B FR: closed 2026-12-31 with `--reasoning-budget 0` (44.4 tok/s, 486-char French answer).
- Dory2 4-loop vs 2-loop: **UNVERIFIED** — the 2026-12-31 runs emitted identical outputs (184/525/62 chars) and speed (~30.5 tok/s) with a `DEPRECATED: --override-kv specified multiple times` warning, so the 4-loop override likely did not apply (both k=2). Keep default k=2; re-test with a single `--override-kv` to establish 2 vs 4 loops.
- TTV has no sm_61 INT8 path yet.

## 6. Sources

- `MANIFEST.md` — versions/tags.
- `strata_poly_kindi_configs.md` — Strata/PolyStrata change log and rejected levers.
- `docs/HARDWARE.md`, `docs/BENCH_METHOD.md`, `docs/REJECTED.md`.
- `bench/results.metrics.jsonl` — raw LLM history (182 pre-existing rows).
- `docs/ASR.md`, `docs/TTS.md`, `docs/OCR.md`, `docs/TTI_SM61.md`.
