# Architecture — Stack IA Locale (`sm_61`)

Documentation technique de la machine locale : moteurs d'inférence, répartition stockage NVMe / LUKS externe et contraintes matérielles Pascal (`GTX 1080`, 8 Go VRAM).

> Versions, commits, tags et tailles : [MANIFEST.md](MANIFEST.md).
> Guide de choix rapide (moteur → meilleur modèle → script) : [architectures.md](architectures.md). Benchmarks : [All_benchmarks.md](All_benchmarks.md).

---

## Vue d'ensemble

```mermaid
flowchart LR
    Client["Clients / CLI / UI"] -->|":8080"| Strata["Strata (strata-qwen4)<br/>Qwen4 35B-A3B 32K"]
    Client -->|":8081"| Poly["PolyStrata (strata-poly)<br/>Qwen4 35B-A3B 128K BasinKV"]
    Client -->|":8084"| Ext["Extensa (dp4a)<br/>Qwen4 35B-A3B NVFP4 128K<br/>75 tok/s · 46 @16K"]
    Client -->|":8082"| LlamaSrv["llama-server 80d05b1 sm_61<br/>22 profils (Spark, MiniCPM5, Minico, Uni-Merge, Dory2, LFM2.5, Bolt, Ministral, Aion, Ornith, TwIL)"]
    Client -->|":8093"| Kindi["Kindi 0.9 (optional)<br/>Bonsai 64K / Zero-Cool 12K / etc."]
    Client -->|":5001"| Kobold["KoboldCpp<br/>Gemma 4 / Aurum / Vision"]
    Client -->|":1234 / CLI"| TTI["TTI (sd.cpp f036d77)<br/>TwinFlow / Z-Image / Qwen-2.1-Turbo / FLUX.3 Klein"]
    Client -->|"CLI"| Tools["Outils dédiés<br/>parakeet.cpp / trellis.cpp / llama-qwen4"]

    Strata --> NVMeQwen["NVMe: $QWEN4_ROOT (32 Go)"]
    Poly --> NVMeQwen
    Ext --> NVMeQwen
    LlamaSrv --> NVMeModels["NVMe: koboldcpp/models (60 Go)"]
    Kindi --> NVMeKindi["Optional: ~/.kindi removed 2026-12-09"]
    Kobold --> NVMeModels
    Kobold -.->|"symlinks optionnels"| LUKS["LUKS externe: backups/models (129 Go)"]
    TTI --> NVMeTTI["NVMe: $HOME/apps/TTI (44 Go)"]
```

---

## Détail des moteurs et outils

### 1. Strata — Port `8080`
- **Binaire** : `$HOME/apps/strata-qwen4-0177/build-q4lite/strata` via `$HOME/apps/strata-qwen4-0177/terminal/serve/server.py`
- **Lanceur** : [run_qwen4.sh](scripts/run_qwen4.sh)
- **Configuration** : [strata-qwen4-obliteratus.json](configs/strata/strata-qwen4-obliteratus.json.in)
- **Modèle & artefacts** (`PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS`) :
  - Pack & GGUF trunk40 : `$QWEN4_ROOT/obliteratus/` (`~20 Go` au total : `qwen4-obliteratus-trunk40.gguf` `19,13 Go`, `pack-trunk40/` `750 Mo`)
  - Engram PLE : `$QWEN4_ROOT/qwen4-engram-ple-iq4.gguf` (`10,73 GiB`, vérifié identique au GGUF benthecarman)
  - Profil experts : `$QWEN4_ROOT/obliteratus/expert-profile.bin` (`81 Ko`, warm start)
  - Draft MTP : `$QWEN4_ROOT/mtp-rt-q4` (`497 Mo`)
- **Paramètres clés** : `--max-context 32768`, `--kv int8`, `--kv-grow`, `--ple-io direct`, `--vram-reserve-mib 256`, `--spec 2 --spec-min-p 0.35`, `STRATA_NO_ARENA_THP=1`
- **Cache / profil** : `--expert-profile` + `--expert-profile-save` sur `obliteratus/expert-profile.bin`, `--prompt-cache 3`, `--conversation-cache-slots 1`, `--conversation-cache-mib 1024`
- **Performances mesurées (x16, engine 0.1.77)** : 613 tok/s prefill @4K, 46,4–47,5 decode ; 584–590 prefill / 46,8 decode @24K ; 2 315 slots, 7 897 MiB peak, `--pcie-frac 0`.

### 2. PolyStrata — Port `8081`
- **Binaire** : `$HOME/apps/polystrata-main/build-sm61-mmq/strata-poly` via `$HOME/apps/polystrata-main/terminal/serve/server.py`
- **Version / tag** : upstream `main` `3649b66fa` + `-DSTRATA_POLY_MMQ=ON` ; `--ple-gguf` natif (PR #496).
- **Patch local** : `polystrata/patches/polystrata-ple-gguf.patch` (`--ple-gguf` + shard PLE Qwen4).
- **Dépendance** : `libcublas.so.12` via `LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64` (le binaire n'a pas de `--version`).
- **Lanceur** : [run_polystrata_qwen4.sh](scripts/run_polystrata_qwen4.sh)
- **Configurations** :
  - Défaut (`basinkv-dflash2`) : [polystrata-qwen4-obliteratus.json](configs/polystrata/polystrata-qwen4-obliteratus.json.in) (`128K`, `--basinkv`, `--dflash2 $QWEN4_ROOT/dflash2-qwen4`, `--draft-vocab 65536`, `--defer-rank 4`, `STRATA_POLY_DF2_QUANT=q4_0`)
  - Sans draft (`basinkv`) : [polystrata-qwen4-obliteratus-basinkv-nodraft.json](configs/polystrata/polystrata-qwen4-obliteratus-basinkv-nodraft.json.in)
  - 32K KV q8_0 (`32k`) : [polystrata-qwen4-obliteratus-32k.json](configs/polystrata/polystrata-qwen4-obliteratus-32k.json.in)
- **Profil / cache** : `--expert-profile $QWEN4_ROOT/obliteratus/poly-expert-profile.bin` (`92 Ko`) sur les 3 configs ; `--ram-experts-mib 13312` + `--prompt-cache 3` sur les profils `128K` ; `--vram-pool` sur `32k`.
- **Performances mesurées** : ~17,8–23,1 tok/s en 128K, 2 228 → 2 202 slots VRAM (`3,50 GiB`), ~524–552 MiB VRAM libres (100 % NVMe).

### 2c. Extensa — Port `8084` (recommandé pour Qwen4 128K)
- **Binaire** : `$HOME/apps/extensa/build/extensa` (moteur C++20 + CUDA, zéro Python au runtime, serveur OpenAI-compatible).
- **Version / tag** : fork [KGoldenboy/extensa](https://github.com/KGoldenboy/extensa), branche `qwen4-sm61`, tag **`sm61-dp4a-v1`** ; PR amont [#6](https://github.com/dialectmaterial/extensa/pull/6) (fix dflash2) + [#7](https://github.com/dialectmaterial/extensa/pull/7) (port dp4a complet).
- **Lanceur** : `PORT=8084 $HOME/apps/extensa/run_extensa.sh` (détails : [extensa/README.md](extensa/README.md)).
- **Modèle & artefacts** (`RadixArk/Qwen4-35B-A3B-NVFP4`) : safetensors HF chargés directement (aucune reconversion) —
  - `$QWEN4_ROOT/extensa/qwen4-35b-a3b-nvfp4/` (`44 Go`, 11 shards NVFP4 modelopt)
  - Drafter DFlash2 : `$QWEN4_ROOT/extensa/qwen4-35b-a3b-dflash2/` (`~750 Mo`)
  - Variante uncensored (optionnelle) : `qwen4-35b-a3b-uncensored-nvfp4/` (`44 Go`, benthecarman)
- **Paramètres clés** : `--ctx 131072`, `--idle-sleep 300` (libère tout le VRAM au repos), `EXTENSA_CPU_THREADS=4`, `EXTENSA_DISABLE_THP_PIN=1` ; knobs spec laissés aux défauts mesurés (`0.015/0.14`).
- **Technique** : experts MoE NVFP4 épinglés en RAM + dual-bus PCIe/CPU, projections denses Q6_32, PLE N-gram (`19 GiB`) via `io_uring` O_DIRECT, draft DFlash2 ; **`__dp4a` int8** sur le decode Q6 dense, le MoE groupé NVFP4, l'attention QSA INT8 et les 5 couches du drafter ; préfill dense FP32 `cublasSgemm` (Pascal n'a pas de tensor cores BF16).
- **Performances mesurées** (prompt 418 tok, temp 0, machine idle) : decode **68,98–74,95 tok/s** (accept DFlash2 68,5 %, 4,44 tok/round), **45,67 tok/s @ 16K ctx** ; prefill **236,7–238,4 tok/s**, **472,1 tok/s @ 16K** (restores inter-chunks différés : 3×16 ms + 1×154 ms) ; VRAM planifiée 7,56 GiB, 0 octet d'extra vs le port de base ; GPU série/round **87,7 → 30,5 ms**.
- **Qualité / tests** : 63/63 PASS (top-64 lm_head bit-exact sur 248 320 tokens, IDs greedy exacts, LUT E2M1 exacte sur les 16 codes) ; rapport complet : [extensa/SM61_DP4A_REPORT.md](extensa/SM61_DP4A_REPORT.md).

### 2b. `llama-server` `sm_61` (`run_llama.sh`) — Port `8082`
- **Binaire** : `$HOME/apps/llama-dflash2/build/bin/llama-server` (`80d05b1`, clean upstream, CUDA `sm_61`, `FORCE_MMQ=ON`, `FA_ALL_QUANTS=ON`, `--jinja -np 1 -ngl 999 -fa on -t 4`)
- **Lanceur** : [run_llama.sh](scripts/run_llama.sh) (inclut la vérification LUKS et `check_gpu_free`)
- **22 profils actifs** :
  - `spark` (`64K`, `--reasoning-effort low`) : `Spark-X2.6-4B-abliterated-Q4_K_M.gguf` + `Spark-X2.6-4B-DSpark.gguf` (`--spec-type draft-dspark --spec-draft-n-max 7`, `6 265 MiB`, `59,5 tok/s`).
  - `minicpm5` (`32K`) : `MiniCPM5-2B-heretic-abliterated-Q6_K.gguf` + `MiniCPM5-2B-DSpark-Q8_0.gguf` (`--spec-type draft-dspark --spec-draft-n-max 7`, `3 803 MiB`, `115,9 tok/s`).
  - `minico-m2.1` (`32K`) : `Minico-M2.1-1.7B-Q6_K.gguf` (`--no-reasoning-preserve`, `1 961 MiB`, `100 tok/s`).
  - `unimerge-0.8b` (`16K`) : `Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1-Q8_0.gguf` + `mmproj-F16.gguf` (`1 601 MiB`, `170 tok/s`, vision).
  - `unimerge-9b` (`16K`) : `Uni-Merge-Qwen3.5-9B-DomainMix-16in1.i1-IQ4_XS.gguf` + `Ornith-1.5-9B-DFlash-Q4_K_M.gguf` (`--spec-type draft-dflash --spec-draft-n-max 3`, `7 343 MiB`, `60,7 code / 56,2 FR tok/s`).
  - `dory2` (`32K`) : `Dory2.0-4B-Q4_K_M.gguf` with Dory2 fork (`dory2.num_loops=2`, `last_loop` KV, `3 453 MiB`, `36,9 tok/s`, EN-only).
  - `lfm25` (`128K`) : `lfm25-8b-abliterated-Q4_K_M.gguf` (`6 269 MiB`, `118,3 tok/s`).
  - `nemotron-bolt` (`32K`, `conversational_mode: true`) : `Nemotron-3.5-Bolt-E4B-Heretic-UD-Q4_K_XL.gguf` + `Nemotron-3.5-Bolt-E4B-DFlash-Q8_0.gguf` (`--spec-type draft-dflash --spec-draft-n-max 3`, `5 521 MiB`, `60,9 tok/s`, accept. `55,0 %`).
  - `ministral3` (`16K`) : `Ministral-3-8B-Uncensored.i1-Q4_K_M.gguf` (`6 081 MiB`, `29,2 tok/s`).
  - `aion` (`32K`) : symlink LUKS `Aion-1.0-Instruct-2.3B-Uncensored-AD-Q6_K.gguf` (`3 217 MiB`, `70,0 tok/s`).
  - `ornith` (`16K`) : `Ornith-1.5-9B-uncensored.i1-IQ4_XS.gguf` + `Ornith-1.5-9B-DFlash-Q4_K_M.gguf` (`--spec-type draft-dflash`, `7 607 MiB`, `55,4–69,7 tok/s`).
  - `ornith-vl` (`16K`) : `Ornith-1.5-9B-uncensored.i1-IQ4_XS.gguf` + `Ornith-1.5-9B-DFlash-Q4_K_M.gguf` + `Ornith-1.5-9B-uncensored.mmproj-Q8_0.gguf` (`-ctkd q4_0 -ctvd q4_0`, `8 001 MiB`, `55,0 tok/s`, accept. `63,2 %`).
  - `twil` (`16K`, `-ctk q4_0 -ctv q4_0`) : `TwIL-8B-Q4_K_M-verbose-heretic.gguf` (`5 849 MiB`, `28,4 tok/s`).
  - `twil-hermes` (`16K`, `-ctk q4_0 -ctv q4_0`) : idem + `TwIL-8B-harbor-hermes-lora-F16.gguf` (`6 053 MiB`, `24,6 tok/s`).
  - `voltron-1.1` (`32K`) : symlink LUKS `Voltron-1.1-Mini-Uncensored-AD-Q6_K.gguf` (`1 967 MiB`, `80,1 tok/s`).
  - `lfm3-atomic` (`32K`) : symlink LUKS `LFM3-1.7B-Uncensored-AD-Q6_K.gguf` (`1 967 MiB`, `95,1 tok/s`).

### 3. Kindi 0.9 — Port `8093` (optionnel, non re-testé depuis le 2026-12-08)
- **Code & venv** : `$HOME/apps/kindi/` (`.venv/bin/python -m kindi`)
- **Lanceur** : [run_kindi.sh](scripts/run-kindi.sh)
- **Configuration globale** : `$HOME/.kindi/kindi.conf` (`ctx = 65536`, `repeat_stop = 1`, `head = exact`, `reasoning_effort = medium`)
- **Modèles enregistrés (8 actifs)** :
  - `bonsai` (`64K`, pack `$HOME/.kindi/pack`, ~28,5 tok/s)
  - `zero-cool-iq2m` (`12K`, pack `$HOME/.kindi/packs/zero-cool-iq2m`, `7,40 GiB`, ~28,5 tok/s, `KINDI_INKLING_SPEC=0`)
  - `lightning` (`16K`, pack `$HOME/.kindi/packs/lightning-30b`, `8,9 Go`, `~105 tok/s`)
  - `gemma-quasar` (`8K`), `aurum` (`16K`), `aurum-uncensored-q6` (`16K`), `voltron` (`16K`), `lfm3` (`16K`)

### 4. KoboldCpp — Port `5001`
- **Binaire** : `$HOME/apps/koboldcpp/koboldcpp-linux-x64`
- **Lanceur** : [run.sh](scripts/run.sh) (inclut la vérification de montage du disque LUKS externe)
- **Configs** :
  - [gemma-4-12b.txt](configs/kobold/gemma-4-12b.txt) (`gemma-4-12B-it-QUASAR-Q4_0.gguf`, `16K`, `--flashattention --quantkv q4_0`)
  - [aurum-2b.txt](configs/kobold/aurum-2b.txt) (`Aurum-2B-Q8_0.gguf`, `16K`, `--flashattention --quantkv q8_0`, vision possible via `--mmproj models/mmproj-Aurum-2B-F16.gguf`)

### 5. Text-to-Image (`TTI/sd.cpp`) & Outils dédiés
- **TTI (`sd.cpp` `f036d77`, `sm_61` CUDA 12.8)** : `$HOME/apps/TTI/run_tti.sh` -> `$HOME/apps/TTI/sd.cpp/build-cuda/bin/{sd-cli,sd-server}` avec flags optimisés Pascal (`--flash-attn off,diffusion=on --mmap --vae-tiling -t 4 --offload-to-cpu`, `--conv-direct auto` conservé car `vae=on` est 17× plus lent sur `sm_61`).
  - `fast` (défaut) : `TwinFlow_Z_Image_Turbo_exp-Q5_0.gguf` + `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` + `flux1_ae.safetensors` (`3 steps`, `~40 s` en `1024²`).
  - `z` / `z-nsfw` : `z_image_turbo-Q4_K.gguf` (`8 steps`, `~89 s` en `1024²`, + `ZITnsfwLoRA.safetensors`).
  - `turbo` / `edit` : `Qwen-Image-2.1-Turbo-AD-Q4_K.gguf` + `Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf` (+ `mmproj` sur `edit`/`-r`) + `qwen_image_2.1_vae_bf16.safetensors` (`8 steps`, `--sigmas qwen-image-2.1-turbo`, `~118 s` en `1024²`).
  - `klein` : `FLUX-3-Image-Klein-AD-Q4_K.gguf` + `Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf` + `flux3_ae.safetensors` (`16 steps`, `~160 s` avec `--pup`).
  - Options wrapper : `--pup` (Prompt Upsampler one-shot `FLUX-3-Image-Klein-pup-Uncensored-AD-IQ4_XS.gguf` via `llama-server` sur `:18991` avant libération VRAM), `--upscale` (`RealESRGAN_x4plus.pth`), `serve`/`stop`.
- **ASR** : `$HOME/apps/ASR/parakeet.cpp/build/examples/cli`
- **3D** : `$HOME/apps/trellis.cpp/trellis` (`--res 512 --no-fa`)
- **Boîte à outils `llama.cpp` `sm_61`** : `$HOME/apps/llama-qwen4/build/bin/` (`llama-server`, `llama-bench`, etc.)

---

## Topologie du stockage

| Emplacement | Support | Rôle | Taille approx. |
| --- | --- | --- | --- |
| `$QWEN4_ROOT` | NVMe | Modèle Qwen4 uncensored trunk40 benthecarman (`IQ4_XS`), PLE, profils experts, drafts (`mtp-rt-q4`, `dflash2-qwen4`) | 32 Go |
| `$HOME/apps/koboldcpp/models` | NVMe | GGUF locaux actifs + symlinks vers le disque LUKS externe | ~60 Go |
| `$HOME/.kindi` | NVMe | Packs Kindi (`pack/`, `packs/`), modèle `lightning`, état | **supprimé le 2026-12-09** pour libérer le NVMe |
| `$HOME/apps/TTI` | NVMe | `sd.cpp` (`f036d77`, `sm_61`) + quatuor TTI (`models/{diffusion,llm,vae,lora,upscale,prompts}`) + base Qwen 2.1 | ~44 Go |
| `$LUKS_MOUNT/backups/models` | Disque LUKS | Archive froide + modèles ponctuels (`Unlimited-SVG`, `Qwen3VL`, `morgana`, `models/image/*`) | ~129 Go |

---

## Contraintes matérielles et pièges connus

1. **Pascal `sm_61` (GTX 1080, 8 Go VRAM)** :
   - Strata `--vram-reserve-mib 256` validé à 24K (23 861 tokens) : 2 315 slots, 7 897 MiB peak, préfill 584–590 tok/s, décodage 46,8 tok/s, sans OOM. `--pcie-frac 0` est le levier x16 (+32,6 % @24K).
   - Sur `trellis.cpp`, `--no-fa` est requis (pas de FlashAttention hardware Pascal pour ce pipeline).
   - Un seul serveur GPU lourd actif à la fois ; les lanceurs appellent `tools/check_gpu_free.sh` (seuil **500 MiB** pour LLM, **6 500 MiB** pour `run_tti.sh`) et bloquent si `sd-server` tourne (`run_tti.sh stop`).
2. **Mémoire hôte (31 GiB RAM) & swap** :
   - `Strata` (`~16+ GiB`) et `PolyStrata 128K` (`~14,6 GiB`) épinglent massivement la RAM (`STRATA_NO_ARENA_THP=1` actif dans les deux lanceurs).
   - **État mesuré : swapfile actif** (`/swapfile 16G`, ~3,7 GiB utilisés, ~12 GiB libres).
   - Le script [setup_swap_16g.sh](scripts/swap-16g.sh) a déjà été appliqué ; il peut recréer `/swapfile` (`16 Go`) avec `vm.swappiness=10` si nécessaire.
3. **Cache Kindi 5-trit (`~/.kindi/pack`)** :
   - Le fichier `g5_<key>.bin` (`5,3 Go`, row-layout) et `g5n_<key>.bin` (`5,3 Go`, 16-row lane-layout) sont **tous les deux** requis par `kindi/tp.py` (`load` / `load_stream`). Supprimer l'un provoque sa régénération au démarrage suivant.
4. **Dépendance au montage LUKS externe** :
   - Les lanceurs `run.sh` et `run_kindi.sh` détectent les symlinks cassés pointant vers `$LUKS_MOUNT` et signalent explicitement que le disque externe doit être monté.
