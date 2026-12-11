# Strata / PolyStrata / Kindi — Configuration & Benchmarks

Last updated: **2026-12-05**  
Machine: **GTX 1080 8 GB (sm_61)**, i7-6700K 4C/4T, 32 GB RAM, NVMe.  
Scope: the three large-context / MoE engines. For `llama-server`, `sd.cpp` and the global model map, see [`architectures.md`](architectures.md) and [`All_benchmarks.md`](All_benchmarks.md).

> One heavy GPU engine at a time. All launchers call `tools/check_gpu_free.sh` (500 MiB threshold for LLMs, 6,500 MiB for TTI). Idle GPU is 3 MiB.

---

## 1. Strata — port `8080`

### Files

| Item | Path |
|---|---|
| Engine | `$HOME/apps/strata-qwen4-0177/build-q4lite/strata` — engine **0.1.77** (upstream v0.2.29) |
| Source | worktree `strata-qwen4-0177`, tag `v0.2.29`, `3f72fa2` (gcc 14.4 conda `sdbuild`, `STRATA_EXPERIMENTAL_SM60`) |
| Wrapper | `$HOME/apps/strata-qwen4-0177/terminal/serve/server.py` |
| Launcher | [`run_qwen4.sh`](run_qwen4.sh) |
| Config | [`configs/strata-qwen4-obliteratus.json`](configs/strata-qwen4-obliteratus.json) |
| Pack | `$QWEN4_ROOT/obliteratus/pack-trunk40` (~750 MB) |
| Native GGUF | `$QWEN4_ROOT/obliteratus/qwen4-obliteratus-trunk40.gguf` (19,13 GiB) |
| PLE | `$QWEN4_ROOT/qwen4-engram-ple-iq4.gguf` (10,73 GiB) |
| Expert profile | `$QWEN4_ROOT/obliteratus/expert-profile.bin` (81 KB) |
| MTP draft | `$QWEN4_ROOT/mtp-rt-q4` (~497 MB) |

### Current config

| Flag | Value |
|---|---|
| `--max-context` | `32768` |
| `--kv` | `int8` |
| `--kv-grow` | on |
| `--prefill` | **`4096`** (was 512; +87 % prefill at 24K, +48 MiB VRAM) |
| `--vram-reserve-mib` | **`256`** (was 448) |
| `--expert-cache` | `auto` |
| `--expert-profile` / `--expert-profile-save` | `obliteratus/expert-profile.bin` |
| `--prompt-cache` | `3` |
| `--conversation-cache-slots` | `1` |
| `--conversation-cache-mib` | `1024` |
| `--mtp` / `--mtp-q4` / `--mtp-hnorm` | `mtp-rt-q4` / `all` / `stream` |
| `--spec` / `--spec-min-p` | `2` / `0.35` |
| `--adapt-async` | **`1`** (0.1.77: expert cache adapts on a helper thread; +3–5 % decode) |
| `--pcie-frac` | **`0`** (9 déc soir : bras CPU-miss sans staging PCIe ni spins flagA/flagB ; 4K 47.6, **24K 46.8 vs 35.3 = +32,6 %**) |
| Env | `STRATA_NO_ARENA_THP=1`, `STRATA_I8_PASCAL_GRID=0`, `STRATA_ROUTE_TAIL_SKIP=0` (**retiré** le 9 déc soir — la paire tailskip+pcie0 s'annule : 36.3 @4K / 39.2 @24K) |

### Benchmark — 24K prompt (2026-12-08, engine 0.1.77)

| Config | Prefill | Decode | TTFT | Peak VRAM |
|---|---:|---:|---:|---:|
| old 0.1.73, prefill 512 (rollback build) | 311.3 tok/s | 33.7 tok/s | 77.8 s | 7,851 MiB |
| 0.1.77, prefill 512 | 329.8 tok/s | 34.4 tok/s | 73.4 s | 7,841 MiB |
| **0.1.77 + `--prefill 4096` + `--adapt-async 1` (current)** | **582.1 tok/s** | **42.3 tok/s** | **41.0 s** | **7,897 MiB** |

Chat 4K : decode 37.3 tok/s (vs 39.1 old — within-day A/B), acceptance draft 70–88 %. NIAH 4/4 partout, `cache_n=0`.

### Quick wins — 2026-12-09 (baseline combo 42.9 tok/s @ 4K chat, same day)

| Levier | TG @4K | Acceptance | Verdict |
|---|---:|---:|---|
| `STRATA_ROUTE_TAIL_SKIP=7` | 47.8 (+11.4 %) | 86.2 % | **retiré le 9 déc soir** : remplacé par `--pcie-frac 0` (parité 4K, +32,6 % à 24K) ; la paire des deux s'annule (36.3 @4K, 39.2 @24K) |
| **`--pcie-frac 0`** | **47.6 (+11.0 %)** | 81.7 % | **adopté** (config) — **24K : 46.8 vs 35.3 (+32,6 %)**, PP 588 vs 583, NIAH 4/4, VRAM 7 897 idem |
| `STRATA_I8_PASCAL_GRID=1` | 44.9 | — | rejeté : annule le gain tailskip en composition (43.7 à deux) |
| `--kv q4_0` | 44.7 | — | rejeté : idem (46.9 à deux, NIAH 4/4 mais non cumulatif) |
| triple tailskip+pgrid+kvq4 | 39.5 | 72.0 % | rejeté |
| Nouveau draft MTP Qwen (7 déc, révision `e45bb9529f2e`) | 39.0 | 78.6 % | rejeté : drafter entraîné sur la base, coût sur cible ablitérée (cf. `extensa/SM61_DP4A_REPORT.md`) |
| `--mtp-draft-vocab` FR/EN | non testé | — | différé : format trivial (uint32) mais subset pertinent à construire via `tools/mtp_rt.py` |

**Do not re-add `--lookup-chain 2`**: measured 28.8 vs 34.9 tok/s on code and 26.5 vs 35.3 tok/s on prose. It is slower with this MTP setup.

### Étape 0 — où va un round de decode (2026-12-09, instrumentation native)

Fenêtre decode **39,3 ms** (141 fenêtres, production 4K serve 45,7 tok/s), mesuré **sans profiler** :
`STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1` en serve (tableau natif « decode GPU stages (ms/window) »)
+ `STRATA_DISPATCH_REPORT=<path>` (census JSON des chemins pris/refusés) + `cuobjdump` **CUDA 12.8** pour
le PTX/SASS (les outils 13.x refusent Pascal).

| Bloc | ms/fenêtre | Part | État mesuré |
|---|---:|---:|---|
| Stalls pool CPU (waitB 7,65 + waitCPU 2,85 + PCIe grp 0,74) | ~11,2 | 29 % | pool 12,56 ms/round à 15 GB/s pour ~2,7 experts manquants/couche (hit 79,6 % à 2 315 slots) |
| Dense + hc + head + router | ~18,3 | 47 % | Q8_0/Q6_K, `__dp4a`, multi-colonnes, **0 spill** (PTX vérifié) — au plafond Pascal |
| Experts résidents (hits VRAM) | 4,46 | 11 % | `__dp4a`, 0 spill |
| Plan/bell/copies/divers | ~4,5 | 11 % | — |
| Draft MTP | 1,46 | 3,7 % | acceptance 86,2 % |
| Attention QSA | 0,80 | **2 %** | **non-cible à 4K** |

Verdicts : réécrire `qsa_decode_attn.cu` n'aurait rien donné à 4K ; DFlash2 sur cible ablitérée est mort par
le coût (draft entier 3,7 % du round) ET l'acceptance (47–58 %, drafter entraîné sur base) ; le levier n°1 est
le **bras CPU-miss** → `--pcie-frac 0` (**adopté**, +32,6 % @ 24K). Le repack 3-bit qui suivait a été **mesuré
puis rejeté** (Q3_K : dot CPU 5,2 GB/s — cf. change log) ; la voie de reprise = IQ3_S/IQ3_XXS (kernels IQ
rapides du moteur) + toolchain imatrix.

**Profiling Pascal — la méthode** : nsys/CUPTI 13.x est **mort pour sm_61 par design**
(`CUPTI_ERROR_INVALID_DEVICE` même en root — `RmProfilingAdminOnly: 1` n'était pas le vrai blocage) ;
l'instrumentation native ci-dessus remplace et donne plus.

### Run

```bash
cd $HOME/apps/koboldcpp
./run_qwen4.sh strata-obliteratus          # port 8080
./run_qwen4.sh strata-obliteratus --port 8080 --ctx 32768
```

### Pitfalls

- Engine **0.1.77** in the worktree `strata-qwen4-0177`. The old 0.1.73 build stays intact (`strata-qwen4/build-q4lite`) for rollback; any newer build goes in its own worktree again.
- The 0.1.74 prefill bug reports (#7917/#8062) are **not reproduced** on 0.1.77: NIAH 4/4 on 4K and 24K prompts with `cache_n=0` (2026-12-08).
- `--expert-profile-save` rewrites `expert-profile.bin` on clean exit; that is expected.
- 32K is still the hard context (`--kv q4_0` + 64K not yet tested); beyond that use PolyStrata.

---

## 2. PolyStrata — port `8081`

### Files

| Item | Path |
|---|---|
| Engine | `$HOME/apps/polystrata-main/build-sm61-mmq/strata-poly` — upstream **`main`** `3649b66fa` + **`-DSTRATA_POLY_MMQ=ON`** |
| Source | worktree `polystrata-main`, `origin/main` `3649b66fa` (**73 commits** après poly.12), `--ple-gguf` **natif**, ggml-cuda vendu (`engine/third_party/strata-llama`) |
| Wrapper | `$HOME/apps/polystrata-main/terminal/serve/server.py` |
| Launcher | [`run_polystrata_qwen4.sh`](run_polystrata_qwen4.sh) |
| Default config | [`configs/polystrata-qwen4-obliteratus.json`](configs/polystrata-qwen4-obliteratus.json) |
| No-draft config | [`configs/polystrata-qwen4-obliteratus-basinkv-nodraft.json`](configs/polystrata-qwen4-obliteratus-basinkv-nodraft.json) |
| 32K config | [`configs/polystrata-qwen4-obliteratus-32k.json`](configs/polystrata-qwen4-obliteratus-32k.json) |
| Expert profile | `$QWEN4_ROOT/obliteratus/poly-expert-profile.bin` (108 KB) |
| DFlash2 draft | `$QWEN4_ROOT/dflash2-qwen4` |

### Current config (`basinkv`, 128K)

> Le nom de mode `basinkv-dflash2` est conservé pour compatibilité, mais il tourne désormais **sans DFlash2** (`--no-draft`) : c'est le meilleur débit mesuré sur cette machine.

| Flag | Value |
|---|---|
| `--max-context` | `131072` |
| `--basinkv` | on (`quest` / `int8`, defaults) |
| `--ple-direct` | **on** (natif `main`) |
| `--no-draft` | **on** (DFlash2 retiré : 33,4 vs 29,3 tok/s ; suffix drafts restent actifs) |
| `--stage-ring` / `--stage-next` | **`1` / `1`** (staging double-buffer, testé 64K) |
| `--prompt-batch` | **`2048`** (4K PP 508,5 → 580,8 ; 64K 383,6 → 400,2) |
| `--defer-rank` | `4` |
| `--ram-experts-mib` | **`-1`** (tous les experts hors VRAM en RAM ; +6,7 % TG / +35,8 % PP sur la config finale x16) |
| `--prompt-cache` | `3` |
| Env | `LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64`, `STRATA_NO_ARENA_THP=1` ; `STRATA_POLY_DF2_QUANT=q4_0` ne sert plus qu'au mode `32k` |
| PCIe | **x16 Gen3** (probe 12,6 GB/s ; Gen1 au repos = ASPM) |

BasinKV currently uses **`quest` / `int8`** (the defaults).

### Benchmark — 128K (2026-12-10, `main` + MMQ, PCIe x16)

| Metric | Value |
|---|---:|
| Decode (4K chat) | **35.0 tok/s** (poly.12 : 19.2 ; `main` seul : 29.3) |
| Prefill (4K chat) | **702.4 tok/s** (poly.12 : 269.2 ; `main` seul : 508.5) |
| Decode (64K) | **35.3 tok/s** (poly.12 : 17.5) |
| Prefill (64K) | **414.5 tok/s** (poly.12 : 235.6) |
| TTFT | 5.9 s @4K ; 145.2 s @64K (prefill 60K) |
| VRAM peak | 8,003 MiB @4K ; 8,007 MiB @64K |
| RSS engine | 17.2 GiB @4K ; 18.9 GiB @64K |
| Context | 131,072 |
| Quality | NIAH 4/4 (4K et 64K), answers cohérentes |

Leviers rejetés par la mesure : `--vram-pool` (−11,6 % TG, −20,8 % PP), `--pin-workers auto --lock-experts` (−7,8 % TG), `--cold-lut` (−42 % TG), `--cold-q2-lut` seul (+13,7 % TG mais load 110 s, RAM +4 GiB ; compositions instables −45 % PP), `STRATA_POLY_DF2_QUANT=q8_0` (+8,5 % TG mais dominé par `--no-draft`), `--defer-rank 0` (+4,1 % seul, ne compose pas), `STRATA_POLY_CPU_IQ8/MOE_FUSED/GR_FUSED` (neutre ou négatif).

`--draft-head-q4` testé et rejeté (18.2 tok/s ; et il exclut `--draft-vocab`).

### Pending experiment — `sphere` + `wht_int4`

Upstream `docs/BASINKV.md` reports at 128K:

- GPU KV: ~137 MiB (`quest/int8`) → **~69 MiB** (`sphere/wht_int4`)
- Pinned host RAM: ~1,475 MiB → **~749 MiB**
- NIAH: PASS in both modes

**2026-12-11 result (poly.13, 32K):** `sphere/wht_int4` beats `quest/int8`
on all three probes: **32.7 / 33.9 / 33.5** vs **31.0 / 32.8 / 32.8** tok/s
(chat / 4K / 16K). KV GPU **45.7 vs 60.7 MiB**, pinned **165 vs 325 MiB**.
The 128K NIAH depth-50 check found the needle (107,805 prompt tokens, 384 s).

The candidate production config adds the MTP sidecar and `--draft-screen`:

- 32K: **44.3 chat / 35.9 4K / 43.4 16K**, 2469 experts.
- 128K: **41.9 chat / 38.8 4K / 44.7 16K**, 2458 experts.
- DMTP q8: 31.6 / 22.1 / 20.3, 2055 experts → rejected.

Use `$HOME/apps/sm61-ai-stack/configs/polystrata/polystrata-qwen4-poly13-mtp-128k.json`
(or the `32k` variant) and `scripts/run_polystrata_poly13.sh mtp128k`.
Do not duplicate `--basinkv` if it is already in `"args"`. These are one-run
provisional numbers; keep the production config unchanged until you adopt.

### Run

```bash
cd $HOME/apps/koboldcpp
./run_polystrata_qwen4.sh                       # basinkv-dflash2, 128K
./run_polystrata_qwen4.sh basinkv                # 128K, no draft
./run_polystrata_qwen4.sh 32k                    # 32K, --vram-pool
```

### Pitfalls

- 8 GB card: VRAM pressure guard may shrink the expert cache if another process uses the GPU.
- 3 CPU expert threads + host thread; the i7-6700K is already saturated. Do not add `--pool-workers` blindly.
- Keep `LD_LIBRARY_PATH` for `libcublas.so.12`.
- `--ple-direct` lit les lignes PLE depuis le disque (cache ~100 Mo) : garder `qwen4-engram-ple-iq4.gguf` sur le NVMe, pas sur le LUKS.
- `sphere/wht_int4` is memory tuning, not a guaranteed decode win; measure before adopting.
- Rollback : `polystrata-poly12/build-sm61` (poly.12) et `polystrata/build-sm61` (poly.10) restent intacts. Les modes `nodraft`/`32k` pointent sur le binaire `main` sans re-bench dédié (mêmes flags, seul l'exe change ; `32k` garde `--vram-pool`, non certifié sur `main`).

---

## 3. Kindi — port `8093`

### Files

| Item | Path |
|---|---|
| Code / venv | `$HOME/apps/kindi/`, `.venv/bin/python` |
| Launcher | [`run_kindi.sh`]($HOME/apps/kindi/run_kindi.sh) |
| Global config | `$HOME/.kindi/kindi.conf` (`ctx = 65536`, `repeat_stop = 1`, `head = exact`, `reasoning_effort = medium`) |
| Packs | `$HOME/.kindi/packs/`, GGUF under `$HOME/apps/koboldcpp/models/` |
| LUKS guard | symlinks to `$LUKS_MOUNT` are checked |

### Registry (current)

| ID | Model | Context | Decode | VRAM | Notes |
|---|---|---:|---:|---:|---|
| `bonsai` | Ternary-Bonsai-2.5-27B `PTQ1_0` | 64K | **28 tok/s** | ~6.7 GiB | Ternary, reasoning-heavy |
| `gemma-quasar` | Gemma-4-12B `QUASAR-Q4_0` | 8K | **26 tok/s** | ~7.5 GiB | Dense 12B |
| `aurum` | Aurum-2B `Q8_0` | 16K | **98 tok/s** | ~2.2 GiB | Qwen3.5 2B |
| `aurum-uncensored-q6` | Aurum-2B Uncensored `i1-Q6_K` | 16K | **105 tok/s** | ~2.0 GiB | Faster uncensored 2B |
| `voltron` | Voltron-1 Mini abliterated `Q4_K_M` | 16K | **139 tok/s** | ~1.4 GiB | Fastest small model |
| `lfm3` | LFM3-1.7B Uncensored Peymandc `Q8_0` | 16K | **107 tok/s** | ~2.3 GiB | |
| `zero-cool-iq2m` | Zero-Cool-Mini 26B MoE `IQ2_M` | 12K | **~29 tok/s** | ~7.4 GiB | Looped MoE, GPU-full |
| `lightning` | Nemotron-3.5-Lightning-30B-A3B ternary | **16K** | **105 tok/s** | 8,039 MiB peak | Was 8K; 32K also runs at 105 tok/s, 8,063 MiB peak |

### Change: `lightning` 8K → 16K

- 16K: 105.0 tok/s, peak 8,039 MiB
- 32K: 105.2 tok/s, peak 8,063 MiB

Kept **16K** as default: 32K adds only ~24 MiB peak in the bench but leaves less headroom for long-context generation. Override per run with `--ctx 32768` if needed.

### Run

```bash
cd $HOME/apps/kindi
./run_kindi.sh list
./run_kindi.sh lightning serve --ctx 16384
./run_kindi.sh aurum chat
./run_kindi.sh voltron bench
```

### Pitfalls

- `run_kindi.sh` sets `PYTHONPATH`; do not call `python -m kindi` from another cwd.
- Zero-Cool sets `KINDI_INKLING_SPEC=0` automatically.
- The 5-trit cache requires both `g5_<key>.bin` and `g5n_<key>.bin`; deleting one forces regeneration.
- `lightning` uses host experts; the pack is ~8.9 GB and the GPU cache is already near 8 GiB.

---

## 4. Common GPU rules

- Idle GTX 1080: **3 MiB**. If it is not, find the leftover server before launching another engine.
- One heavy engine at a time: Strata, PolyStrata, `run_llama.sh`, Kindi, KoboldCpp or TTI `sd.cpp`.
- `tools/check_gpu_free.sh`: 500 MiB threshold for LLMs, 6,500 MiB for TTI; blocks if `sd-server` is active.
- After a run, confirm `nvidia-smi` returns to ~3 MiB.
- Raw LLM data: `bench/results.jsonl`; curated current speeds: `All_benchmarks.md`.

## 5. Change log — 2026-12-09

- **PCIe x16 + `--ram-experts-mib -1` (2026-12-10) : adopté.** Disque déplacé, GPU en **x16 Gen3** (probe Strata **6,3 → 12,6 GB/s**, 40/40 échantillons x16 sous charge ; Gen1 au repos = ASPM). Strata 4K : PP **613,0 (+5,7 %)** vs 579,7 à x8, TG 46,4 (bruit) ; 24K non re-mesuré. Poly, config finale x16 + `--ram-experts-mib -1` : 4K **35,0 TG / 702,4 PP** (+6,7 % / +35,8 % vs anchor x16 32,8 / 517,4), 64K **35,3 / 414,5**, NIAH 4/4, VRAM **8 003 / 8 007**, RSS 17,2 / 18,9 GiB, swap 14 / 3 MiB. Le `p3-ram-all` de la veille était sur la config `main` de base (DFlash2, sans stage) : neutre ; sur la config finale, le gain est net. Adopté dans `configs/polystrata-qwen4-obliteratus.json`.

- **Phase C (PolyStrata `main` + MMQ, tuning runtime) : `--no-draft` + stage adopté.** Candidat final = `main` + `--no-draft` + `--stage-ring 1 --stage-next 1 --prompt-batch 2048` (4K : **32,6 TG / 580,8 PP**, TTFT 7,1 s, VRAM 8 039, NIAH 4/4 ; 64K : **31,4 / 400,2**, VRAM 7 999). A/B : poly.12 19,2 / 269,2 → `main` seul 29,3 / 508,5 → `--no-draft` 33,4 / 518,4 (+14,0 % TG) → package final. Rejetés par la mesure : `--vram-pool` (25,9 / 402,6), `--pin-workers auto --lock-experts` (27,0 / 454,3), `--cold-lut` (16,9 / 265,9), `--cold-q2-lut` seul (33,3 / 505,4 mais load 110 s, RSS 20,1 GiB ; composition `no-draft` instable 37,9 puis 30,5 TG avec PP 282/374), `STRATA_POLY_DF2_QUANT=q8_0` (31,8 / 509,1, dominé), `--defer-rank 0` (30,5 / 509,0, ne compose pas), `STRATA_POLY_CPU_IQ8` (29,4, neutre), `STRATA_POLY_MOE_FUSED` (24,6), `STRATA_POLY_GR_FUSED` (21,4). 64K : stage +4,3 % PP / +11,3 % TG vs base, VRAM plus basse. Configs + launcher passés sur `polystrata-main` ; smoke `:8081` OK (health 131 072, réponse « OK », 3 MiB après arrêt).
- **Phase B (PolyStrata `main` + `-DSTRATA_POLY_MMQ=ON`) : adopté, gain majeur.** Worktree `$HOME/apps/polystrata-main` sur `origin/main` (`3649b66fa`, **73 commits** depuis poly.12), `--ple-gguf` désormais **natif** (plus de patch), ggml-cuda vendu (`engine/third_party/strata-llama`), build sm_61 GCC 14.4 + CUDA 12.8. A/B même prompt/config vs poly.12 : **TG 29,3 vs 19,2 (+52,6 %)**, **PP 508,5 vs 269,2 (+88,9 %)**, load **11,0 vs 20,6 s**, NIAH 4/4, acc 52,1 % vs 53,4 %, VRAM 8 055 vs 7 943 MiB, RSS 15,94 GiB. `#591` (index BasinKV) incluse ; **PR #586 non mergée** (branche sur base ancienne, à merger isolément si besoin).
- **Phase A (PCIe + prefill Strata) : rien adopté, mais diagnostic matériel majeur.** Le probe H2D **6,3 Go/s** est confirmé par le lien : GPU `current_link_width 8` / max 16, port parent `00:01.0` lui-même **x8 max**, et **Gen3 x8 sous charge** (échantillonné pendant le prefill). C'est une limite slot/BIOS, pas logicielle — gain potentiel ~1,5–2× prefill pour Strata, PolyStrata et Extensa si le GPU repasse en x16. Côté flags : `--prefill 8192` **603,9 PP (+4,2 %)** @4K / **588,4 (+2,3 %)** @24K, TG 48,8 / 48,5, NIAH 4/4, VRAM 7 899–7 907 ; mais `--prefill auto` (même chunk 8192 + ring 384, mêmes 1794 slots empruntés) sort **569,2 PP** @24K, soit **±3,3 % de variance entre runs identiques** → gain non démontré, rejeté. `STRATA_PREFILL_CPU_SHARE=auto` : **556,7 PP** @4K (−4,0 %), rejeté. `STRATA_ADAPT_OVERLAP` non testé (off avec `--adapt-async`), `STRATA_PREFILL_CPU_SHARE_MAX` inexistant en 0.1.77. Mécanisme : les slots empruntés persistent entre chunks (refill après le prefill), donc réduire les chunks ne divise pas le DMA comme supposé.
- **V3 Strata (plan §Step 1, zero-build) : aucun levier retenu.** Anchors propres du soir : **47,5 tok/s @4K** (PP 579,7) / **45,5 @24K** (PP 575,0), NIAH 4/4, VRAM 7 897. Mesures vs anchor :
  - `--spec 3` : **46,9 (-1,3 %)** ; `--spec 3 --spec-min-p 0.20` : **47,4 (-0,2 %)** ; `--spec 4` non lancé (condition « spec3 ≥ +5 % » non atteinte). L'acceptance par proposition baisse (74,0 % vs 80,6 %) : la vérification à 3 rows coûte exactement le token gagné.
  - `STRATA_HC_SPLIT=0` : **32,2 (-32 %)** ; `=1` : **43,7 (-8 %)** — le défaut `staged` (self-test bit-à-bit) reste le bon sur sm_61 + MTP 2-3 tokens.
  - `STRATA_DENSE_F32=1` : **no-op structurel** sur ce pack. Le chemin SGEMM FP32 est dans `Gemm::f16()` (`gemm.cu:1331`) ; `--compat-bf16` route les denses par `Gemm::bf16()`, qui sur Pascal fait **déjà** `cublasSgemm` sur copies FP32 (`bf16_path()==2`). Mesuré 564 PP / 42,8 TG @24K (bruit) — le gain est déjà dans la baseline 588 PP.
  - `STRATA_EXPERT_NIBBLE` / `NIB_GU_PROTO` : non lancés, no-op documenté (`docs/OLDER_GPUS.md` : GP100 cc 6.0, formats IQ2_S/IQ3_XXS/IQ3_S ; ici IQ4_XS/sm_61).
  - Premier anchor 4K (18,7 tok/s, load 39,7 s) **invalidé** : chevauchement avec un bench utilisateur (`bench_bk64p`) ; re-run propre 47,5. Rows `s1-*` + configs `*-pcie0-spec3*.json` conservés (`bench/longctx.py`, `configs/bench/`).
- **`STRATA_ROUTE_TAIL_SKIP=7` adopté** dans `run_qwen4.sh` : decode 4K **42.9 → 47.8 tok/s (+11.4 %)**, acceptance inchangée (86.2 %), neutre à 24K, NIAH 4/4. Un env, réversible.
- Rejetés après A/B intra-jour (`bench/results.jsonl`, phase `v2-quickwin`) : `STRATA_I8_PASCAL_GRID=1`, `--kv q4_0` (non cumulatifs avec tailskip), **nouveau draft MTP Qwen du 7 déc** (39.0 tok/s / acc 78.6 % — drafter base sur cible ablitérée), `--tail-skip` sur poly (acc 52.1 %).
- Artefacts du nouveau MTP supprimés (~3 Go : sidecar `.strata`, `mtp-bf16/`, `mtp-rt-q4-new/`) — re-téléchargeables via `terminal/tools/mtp_fetch.py` + `mtp_pack.py` + `mtp_rt.py` (révision épinglée `e45bb9529f2e`).
- Audit ptxas du binaire 0.1.77 : GEMV experts decode **0 spill** ; cibles futures = kernels attention chunk decode (256–272 B stack, zéro dp4a — même signature que le gain QSA ×3 d'Extensa) et GEMM prefill mmvq (jusqu'à 1 408 B).
- `bench/longctx.py` : support `env` par run ; 10 lignes v2 + configs bench associées dans `configs/bench/`.
- **Étape 0 (profilage natif)** : découpage d'un round de decode livré (table §1) — stalls CPU 29 %, dense 47 % dp4a 0-spill, QSA 2 %, MTP 3,7 %. nsys/CUPTI 13.x mort sur Pascal (`CUPTI_ERROR_INVALID_DEVICE` même en root) ; méthode = `STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1` + `STRATA_DISPATCH_REPORT` + `cuobjdump` CUDA 12.8.
- **`--pcie-frac 0` adopté, `STRATA_ROUTE_TAIL_SKIP` retiré (=0)** : pcie0 seul = 4K 47.6 / **24K 46.8 vs 35.3 (+32,6 %)**, PP 588 vs 583, NIAH 4/4, VRAM 7 897 idem. La composition tailskip+pcie0 **s'annule** (36.3 @4K, 39.2 @24K) — même pathologie que tailskip+pgrid/kvq4. Config + launcher à jour ; rollback = retirer le flag / remettre `TAIL_SKIP=7`.
- **Chantier repack 3-bit lancé** (levier n°1 de l'Étape 0) : `terminal/tools/repack_experts_type.py` (worktree 0.1.77) — requant Q3_K de gate/up des experts **en place** (blocs 110 B < 136 B IQ4_XS : offsets inchangés, patch du type u32 seul), encodeur inverse de `strata_quants._q3_k` vérifié bit-à-bit contre les deux déquants in-tree. GGUF `…-trunk40-gu3k.gguf` + pack régénéré via `iq_pack.py --compat-bf16`.
- **Repack Q3_K gate/up : REJETÉ par la mesure** (`strata-qwen4-gu3k`, A/B même jour) : TG **20.0 vs 47.6** @4K, **19.7 vs 46.8** @24K, PP 462 vs 588 — mais **NIAH 4/4, acceptance 82.6 % @4K / 77.5 % @24K, VRAM 7 885** : la qualité tient, c'est la vitesse. Cause racine : le `vec_dot` CPU générique de Q3_K tourne à **5,2 GB/s** contre **15,0** sur le chemin IQ4_XS du pool (les kernels IQ du moteur — `iq_avx2.cpp`, ~25 GB/s — ne couvrent pas Q3_K) → chaque miss ~3× plus chère engloutit les +334 slots (2 649 vs 2 315, blob 1,70 → 1,42 Mo, « slot 0 verified » OK, fenêtres capturées sans erreur). Artefacts supprimés ; ré-générables en ~35 min (`tools/repack_experts_type.py --roles gate,up --type Q3_K` puis `iq_pack.py --gguf <out> --out <pack> --compat-bf16`). **Levier slots = uniquement avec un format à chemin CPU rapide du moteur — IQ3_S/IQ3_XXS (précédent ISTA IQ3_S, kernels `iq256/iq512`)** → exige la toolchain llama.cpp + imatrix : chantier séparé. L'outil `repack_experts_type.py` reste valable (tout type de destination plus court que la source, ex. un futur IQ3_XXS 98 B).

## 6. Change log — 2026-12-08

- **Strata 0.1.73 → 0.1.77** (worktree `strata-qwen4-0177`, v0.2.29) : bug prefill #7917/#8062 non reproduit (NIAH 4/4, cache 0). `--prefill` **512 → 4096** et `--adapt-async 1` ajoutés : prefill 24K **311 → 582 tok/s (+87 %)**, TTFT 24K 77.8 → 41.0 s, decode 24K **42.3 tok/s (+8 % vs 0.1.73)**. VRAM peak 7,897 MiB (+48).
- **PolyStrata poly.10 → poly.12** (worktree `polystrata-poly12`, patch `--ple-gguf` ré-appliqué) + **`--ple-direct`** : decode 4K **19.2 → 20.9 tok/s**, acceptance draft 47.0 → 58.3 %, TTFT 29.0 → 14.8 s, RSS −6.4 GiB. `--draft-head-q4` testé/rejeté (18.2 tok/s, exclut `--draft-vocab`).
- Launchers `run_qwen4.sh` / `run_polystrata_qwen4.sh` : server.py + PYTHONPATH pointent sur les worktrees (ce qui a été benché).
- Non testé (runs longs évités) : `--kv q4_0` + 64K sur strata, `--stage-next` (nécessite un prompt 60K), re-test `sphere/wht_int4`, nouveau MTP Qwen du 7 déc (repack requis).
- Les TG du 5 déc n'étaient pas reproductibles à l'identique (état machine) ; les adoptions ci-dessus reposent sur des A/B dos à dos du 8 déc (`bench/results.jsonl`, phases `p1-engine`/`p2-flags`/`p3-autotune`).

## 7. Change log — 2026-12-05

- Strata `--vram-reserve-mib` **448 → 256**; 24K test passed (2,315 slots, 354.6/31.5, 7,849 MiB peak).
- Strata `--lookup-chain 2` tested and rejected (code 28.8 vs 34.9 tok/s; prose 26.5 vs 35.3 tok/s).
- Kindi `lightning` default **8K → 16K** (105 tok/s; 32K loads but keeps 16K for margin).
- PolyStrata unchanged; `sphere/wht_int4` queued as the next A/B.
- `llama-server` changes (Nemotron DFlash Q8_0, `ornith-vl` DFlash, `ministral3` 16K) are documented in `All_benchmarks.md` and `README.md`, not here.
- HT remains **off** on the i7-6700K (old microcode; MDS/L1TF mitigation).
