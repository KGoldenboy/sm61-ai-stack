# Extensa — Qwen4-35B-A3B NVFP4 on the GTX 1080 (`sm_61`)

Engine: **[dialectmaterial/extensa](https://github.com/dialectmaterial/extensa)** `main`
≥ `f69677e` — the sm_61 dp4a backend is **upstream**. PR
[#6](https://github.com/dialectmaterial/extensa/pull/6) (dflash2 OOB fix) is **merged**;
PR [#7](https://github.com/dialectmaterial/extensa/pull/7) (the full port) was **closed as
integrated** into `18cdfbf` + `f69677e`. The old
[KGoldenboy/extensa](https://github.com/KGoldenboy/extensa) tag `sm61-dp4a-v1` (`4fd5ecf`)
is kept only to reproduce the PR #7 numbers.

Rapport d'optimisation complet (baseline → chaque étape, expériences mesurées et rejetées,
notes de portabilité) : [`SM61_DP4A_REPORT.md`](SM61_DP4A_REPORT.md). Travaux au-delà de
PR #7 (P0–P5A) : [`SM61_OPT_V2.md`](SM61_OPT_V2.md).

## Ce que c'est

Moteur C++20 + CUDA (`zéro Python` au runtime) qui fait tourner **Qwen4-35B-A3B (36 Go de poids)
sur les 8 Go de la GTX 1080** : experts MoE en NVFP4 sur RAM épinglée + NVMe, projections denses
en Q6_32, table PLE N-gram (19 GiB) via `io_uring` O_DIRECT, draft **DFlash2** spéculatif sur GPU.
Le port `sm_61` utilise `__dp4a` (int8) sur tous les chemins chauds : decode dense Q6, MoE groupé
NVFP4, attention QSA INT8 et les 5 couches du drafter.

## Chiffres (i7-6700K, DDR4-2667 dual-channel, prompt fixe 418 tok, temp 0) — **pre-x16**

| Mesure | Valeur |
|---|---|
| Decode court-contexte (quiet) | **68,98–74,95 tok/s** (accept DFlash2 68,5 %) |
| Decode @ 16K ctx | **45,67 tok/s** |
| Prefill 418 tok | **236,7–238,4 tok/s** |
| Prefill 16K (4 chunks, restores différés) | **472,1 tok/s** |
| VRAM planifiée | 7,56 GiB / 8 Go (0 octet d'extra vs le port de base) |
| Tests | 63/63 PASS (dont top-64 lm_head bit-exact sur 248 320 tokens) |

La variante **uncensored** (`benthecarman/Qwen4-35B-A3B-uncensored-NVFP4`, même layout NVFP4,
tokenizer identique) tourne à la même vitesse kernel, mais l'acceptance DFlash2 tombe
(69 % → 47–64 %) car le drafter est entraîné sur le modèle de base.

## Lancer

```bash
# upstream main >= f69677e, built with: python3 configure.py --cuda-arch=61
# fork reproduction: branch qwen4-sm61, tag sm61-dp4a-v1
PORT=8084 $HOME/apps/extensa/run_extensa.sh        # serveur OpenAI-compatible :8084
```

Post-PCIe-x16 re-bench is pending; the numbers above predate the x8 → x16 move.

Knobs pertinents (défauts mesurés optimum sur cette machine) :

| Variable | Défaut retenu | Remarque |
|---|---|---|
| `EXTENSA_CPU_THREADS` | `4` | pool AVX2 du MoE CPU |
| `EXTENSA_DISABLE_THP_PIN` | `1` | mesuré sans effet ici ; `0` pour activer THP 2 MiB |
| `EXTENSA_DRAFT_VOCAB` | *(auto)* | ne pas forcer 32768 : mesuré −18 % (acceptance 68,5→46,9 %) |
| `EXTENSA_SPEC_CUM_CUT` / `_PR_CUT` | `0.015` / `0.14` | 0,08/0,25 mesuré −27 % ; knobs laissés dispo |
| `--idle-sleep` | `300` | libère tout le VRAM au repos (cycle veille/réveil vérifié) |

## Artefacts modèle (`$HOME/apps/qwen4-nvme/extensa/`)

| Dossier | Taille | Contenu |
|---|---:|---|
| `qwen4-35b-a3b-nvfp4/` | 44 Go | RadixArk/Qwen4-35B-A3B-NVFP4 (safetensors HF directs, 11 shards) |
| `qwen4-35b-a3b-dflash2/` | ~750 Mo | drafter DFlash2 (5 couches, fc 10240) |
| `qwen4-35b-a3b-uncensored-nvfp4/` | 44 Go | variante abliterated (optionnelle) |

## Reproduire le bench

```bash
LD_LIBRARY_PATH=${CUDA_HOME:-$HOME/cuda-12.8}/lib64 \
EXTENSA_DISABLE_THP_PIN=1 EXTENSA_CPU_THREADS=4 \
  build/extensa generate <model_dir> --dflash <dflash_dir> \
  --prompt-file extensa/benchmark_prompt.txt --ctx 131072 \
  --max-tokens 224 --temp 0 --profile
```

Prompt fixe : [`benchmark_prompt.txt`](benchmark_prompt.txt) (418 tokens, encodage vérifié).
Sweep : [`bench_extensa.sh`](bench_extensa.sh). Comparer les colonnes de phases
(`[verify ms/round]`, `[joins ms/round]`) plutôt que les tok/s seuls : le bras CPU (DDR4)
porte une bande de bruit ±30 % selon la charge machine.
