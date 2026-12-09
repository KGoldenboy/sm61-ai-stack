# MANIFEST — Stack IA locale

**Date :** 9 décembre 2026  
**Machine :** Intel i7-6700K, 31 GiB RAM, NVIDIA GTX 1080 8 Go (`sm_61`), NVMe 1,8 To + LUKS externe 3,6 To.  
**Règle :** un seul moteur GPU lourd à la fois.

## Versions, commits et tags

| Composant | Version | Commit / tag | Chemin |
|---|---|---|---|
| Strata Qwen4 | 0.1.73 | branche `qwen4-sm61`, `65e47aa` | `$HOME/apps/strata-qwen4` |
| PolyStrata | 0.2.20-poly.10 | branche + tag `qwen4-sm61-poly10`, `1cc0767` | `$HOME/apps/polystrata` |
| Extensa | fork `KGoldenboy/extensa` | branche `qwen4-sm61`, tag **`sm61-dp4a-v1`** (`e0c9f80`), PR amont #6/#7 | `$HOME/apps/extensa` |
| Kindi | 0.9.0 | branche `feat/pascal-v0.9`, `b088ff2` | `$HOME/apps/kindi` |
| KoboldCpp | 1.125.1 | binaire | `$HOME/apps/koboldcpp` |
| stable-diffusion.cpp | master (`f036d77`, 2026-12-05) | `f036d77` | `$HOME/apps/TTI/sd.cpp` |

## Qwen4 — artefacts (`PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS`)

| Fichier | Taille |
|---|---:|
| `qwen4-nvme/obliteratus/qwen4-obliteratus-trunk40.gguf` | 19 Go (`19 000 MiB`) |
| `qwen4-nvme/qwen4-engram-ple-iq4.gguf` | 11 Go |
| `qwen4-nvme/mtp-rt-q4/` | 497 Mo |
| `qwen4-nvme/dflash2-qwen4/` | 754 Mo |
| `qwen4-nvme/obliteratus/expert-profile.bin` | 81 Ko — profil Strata, réécrit par `--expert-profile-save` |
| `qwen4-nvme/obliteratus/poly-expert-profile.bin` | 92 Ko — profil PolyStrata |
| `qwen4-nvme/obliteratus/pack-trunk40/` | 773 Mo dense + index |

## Qwen4 NVFP4 — artefacts Extensa (`RadixArk/Qwen4-35B-A3B-NVFP4` + drafter DFlash2)

| Fichier | Taille |
|---|---:|
| `qwen4-nvme/extensa/qwen4-35b-a3b-nvfp4/` | 44 Go — 11 shards safetensors NVFP4 (chargés directs, zéro reconversion) |
| `qwen4-nvme/extensa/qwen4-35b-a3b-dflash2/` | ~750 Mo — drafter DFlash2 (5 couches + fc 10240) |
| `qwen4-nvme/extensa/qwen4-35b-a3b-uncensored-nvfp4/` | 44 Go — variante abliterated (benthecarman, optionnelle) |

**PolyStrata patch :** `polystrata/patches/polystrata-ple-gguf.patch` — `--ple-gguf` + shard PLE pour Qwen4.

## Configs actives

| Config | Moteur | Contexte |
|---|---|---:|
| `koboldcpp/configs/strata-qwen4-obliteratus.json` | Strata | 32K, KV int8, `--kv-grow`, profil sauvegardé, cache 3/1/1024 |
| `koboldcpp/configs/polystrata-qwen4-obliteratus.json` | PolyStrata | 128K, `--basinkv`, DFlash2 Q4_0, `--defer-rank 4`, profil + `--ram-experts-mib 13312`, `--prompt-cache 3` |
| `koboldcpp/configs/polystrata-qwen4-obliteratus-basinkv-nodraft.json` | PolyStrata | 128K sans draft, profil experts, `--ram-experts-mib 13312`, `--prompt-cache 3` |
| `koboldcpp/configs/polystrata-qwen4-obliteratus-32k.json` | PolyStrata | 32K, KV q8_0, profil experts, `--vram-pool` |
| `~/.kindi/packs/zero-cool-iq2m/kindi_pack.json` | Kindi | 12K, IQ2_M |

## Stockage

| Emplacement | Taille |
|---|---:|
| `$HOME/apps/qwen4-nvme` | 32 Go |
| `$HOME/apps/koboldcpp/models` | 60 Go (incl. symlinks LUKS) |
| `$HOME/.kindi` | 27 Go |
| `$HOME/apps/TTI` | 53 Go |
| LUKS externe `backups/models` | 129 Go |

## Ports

| Port | Service |
|---:|---|
| 8080 | Strata Qwen4 32K |
| 8081 | PolyStrata Qwen4 128K |
| 8082 | `llama-server` `sm_61` (`run_llama.sh`, 12 profils ; `llama-qwen4` `feat/spark-dspark-aion` `bce709a`) |
| 8093 | Kindi |
| 5001 | KoboldCpp |
| 1234 | TTI `sd-server` (optionnel) |

## État système

- **Swap :** `/swapfile` 16 Go actif, ~3,7 GiB utilisés, ~12 GiB libres (`swapon --show`).
- **LUKS externe :** requis pour les symlinks de `koboldcpp/models` et `models/image`.
- **PolyStrata :** binaire `build-sm61/strata-poly`, dépend de `libcublas.so.12` via `LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64`.
- **Kindi :** 8 modèles actifs ; `run_kindi.sh list` n'affiche plus d'entrées absentes.
- **Garde-fou GPU :** `tools/check_gpu_free.sh`, seuil paramétrable (`500 MiB` par défaut pour les LLM, `6500 MiB` pour `run_tti.sh`) + blocage si `sd-server` tourne en arrière-plan, appelé par `run.sh`, `run_qwen4.sh`, `run_polystrata_qwen4.sh`, `run_llama.sh`, `run_kindi.sh`, `TTI/run_tti.sh`.
- **Nouveaux GGUF (`koboldcpp/models/`, 5 décembre 2026) :** `Spark-X2.6-4B-abliterated-Q4_K_M.gguf` + `Spark-X2.6-4B-DSpark.gguf`, `MiniCPM5-2B-heretic-abliterated-Q6_K.gguf` + `MiniCPM5-2B-DSpark-Q8_0.gguf`, `lfm25-8b-abliterated-Q4_K_M.gguf`, `Nemotron-3.5-Bolt-E4B-Heretic-UD-Q4_K_XL.gguf` + `Nemotron-3.5-Bolt-E4B-DFlash-Q8_0.gguf`, `Ministral-3-8B-Uncensored.i1-Q4_K_M.gguf`, `Ornith-1.5-9B-uncensored.i1-IQ4_XS.gguf` (+ `DFlash-Q4_K_M` + `mmproj-Q8_0`), `TwIL-8B-Q4_K_M-verbose-heretic.gguf` (+ `harbor-hermes-lora-F16`), plus symlinks LUKS `LFM3-1.7B-Uncensored-AD-Q6_K.gguf` et `Aion-1.0-Instruct-2.3B-Uncensored-AD-Q6_K.gguf`.
- **Nettoyage :** `ringloop-llamacpp` supprimé et références retirées de `bench/bench.py` ; `qwen4-nvme/uncensored/`, `qwen4-nvme/obliteratus-src/` et anciens profils/configs `uncensored` supprimés (bascule sur `PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS`) ; Ornith purgé (réinstallé en version `Ornith-1.5-9B-uncensored` + DFlash/mmproj).

## Smoke tests (5 décembre 2026 — bascule Obliteratus UD-IQ4_XS)

| Stack | Port | Démarrage | VRAM | Résultat |
|---|---:|---:|---:|---|
| Strata 32K (`run_qwen4.sh`, réserve `256`) | 8080 | 25,1 s | 7 849 MiB | `/health` 200, prompt 23 861 tok à **354,6 tok/s**, décodage **31,5 tok/s**, VRAM retour `3 MiB` |
| PolyStrata 128K (`run_polystrata_qwen4.sh`) | 8081 | 20,0 s | 7 599 MiB | `/health` 200, chat 200 (`PolyStrata OK.`), VRAM retour `3 MiB` |
| `run_llama.sh spark` (`64K` + DSpark) | 8082 | 4 s | 6 265 MiB | **59,5 tok/s** (accept. `50,0 %`, len `4,50`), chat 200, VRAM retour `3 MiB` |
| `run_llama.sh minicpm5` (`32K` + DSpark) | 8082 | 5 s | 3 803 MiB | **115,9 tok/s** (accept. `42,9 %`, len `4,00`), chat 200, VRAM retour `3 MiB` |
| `run_llama.sh lfm25` (`128K`) | 8082 | 11 s | 6 269 MiB | **118,3 tok/s**, `/health` + chat 200, VRAM retour `3 MiB` |
| `run_llama.sh nemotron-bolt` (`32K` + DFlash Q8_0) | 8082 | 12 s | 5 521 MiB | **60,9 tok/s** (accept. `55,0 %`), FR chat 200, VRAM retour `3 MiB` |
| `run_llama.sh ministral3` (`16K`) | 8082 | 12 s | 6 081 MiB | **29,2 tok/s**, FR chat 200, VRAM retour `3 MiB` |
| `run_llama.sh aion` (`32K`) | 8082 | 16 s | 3 217 MiB | **70,0 tok/s**, FR chat 200, VRAM retour `3 MiB` |
| `run_llama.sh ornith` (`16K` + DFlash) | 8082 | 4 s | 7 607 MiB | **55,4–69,7 tok/s** (accept. `64,3–93,3 %`), `/health` + chat 200, VRAM retour `3 MiB` |
| `run_llama.sh ornith-vl` (`16K` + DFlash + mmproj) | 8082 | 5 s | 8 001 MiB | **55,0 tok/s** (accept. `63,2 %`), image 448 px + 1024 px, VRAM retour `3 MiB` |
| `run_llama.sh twil` (`16K` KV `q4_0`) | 8082 | 2 s | 5 849 MiB | **28,4 tok/s**, `/health` + chat 200, VRAM retour `3 MiB` |
| `run_llama.sh twil-hermes` (`16K` + LoRA) | 8082 | 2 s | 6 053 MiB | **24,6 tok/s**, `/health` + chat 200, VRAM retour `3 MiB` |
| `run_llama.sh voltron-1.1` (`32K`) | 8082 | 13 s | 1 967 MiB | **80,1 tok/s**, `/health` + chat 200, VRAM retour `3 MiB` |
| `run_llama.sh lfm3-atomic` (`32K`) | 8082 | 11 s | 1 967 MiB | **95,1 tok/s**, `/health` + chat 200, VRAM retour `3 MiB` |

## Smoke tests (4 décembre 2026)

| Stack | Port | Démarrage | VRAM | Résultat |
|---|---:|---:|---:|---|
| Strata 32K (nouveaux flags) | 8080 | 20 s | 7 583 MiB | `/health` 200, chat 200 |
| PolyStrata 128K + profil | 8081 | 23 s | 7 599 MiB | `/health` 200, chat 200, contexte 131072 |
| PolyStrata 32K + `--vram-pool` | 8081 | 27 s | 7 621 MiB | `/health` 200, chat 200, contexte 32768 |
| Kindi Zero-Cool | 8093 | 26 s | 8 071 MiB | `/health` 200, chat 200, modèle `inkling-2-mini` |
| KoboldCpp Aurum | 5001 | 13 s | 2 225 MiB | modèle chargé, génération 200 |
| TTI `fast` (`TwinFlow Q5_0`, 3 steps) | CLI | — | — | `1024×1024` en **39,97 s** (sampling 24,35 s, VAE 13,91 s) |
| TTI `z` (`Z-Image-Turbo Q4_K`, 8 steps) | CLI | — | — | `1024×1024` en **88,76 s** (sampling 73,06 s, VAE 14,09 s) |
| TTI `turbo` (`Qwen-Image-2.1-Turbo`, 8 steps) | CLI | — | — | `1024×1024` en **117,98 s** (sampling 82,99 s, VAE 26,86 s) |
| TTI `klein --pup` (`FLUX.3 Klein`, 16 steps) | CLI | — | — | `1024×1024` en **160,32 s** (incl. prompt upsampling `Qwen3.5-9B`) |
| TTI `fast --upscale` (`512² -> 2048²`) | CLI | — | — | `2048×2048` en **39,91 s** (`RealESRGAN_x4plus`) |
| TTI `serve fast` + `stop` | 1234 | — | 3 MiB après arrêt | `/v1/models` OK, VRAM libérée après `stop` |
| TTI Vidéo I2V `fast` (`FastWan2.2 5B Q6_K`, 3 steps) | CLI | — | — | `640×384`, 33f @ 16 fps (`.webm`) en **136,77 s** (TE 1,58 s, sampling 13,38 s, VAE 118,62 s) |
| TTI Vidéo T2V `fast` (`FastWan2.2 5B` + `NSFW-UMT5 Q4_K`) | CLI | — | — | `640×384`, 33f @ 16 fps (`.webm`) en **137,78 s** (TE 1,56 s, sampling 11,51 s, VAE 123,14 s) |
| TTI Vidéo I2V `fast-tae` (`FastWan2.2 5B` + `taew2_2`) | CLI | — | — | `640×384`, 33f @ 16 fps (`.webm`) en **16,17 s** (TE 1,53 s, sampling 11,46 s, TAE 1,22 s) |

Tous les serveurs ont été arrêtés après test ; VRAM revenue à **3 MiB**. Profils écrits : `expert-profile.bin` (81 Ko), `poly-expert-profile.bin` (29 Ko).
