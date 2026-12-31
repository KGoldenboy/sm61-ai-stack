# MANIFEST — Stack IA locale

**Date :** 15 décembre 2026
**Machine :** Intel i7-6700K, 31 GiB RAM, NVIDIA GTX 1080 8 Go (`sm_61`), NVMe 1,8 To + LUKS externe 3,6 To.  
**Règle :** un seul moteur GPU lourd à la fois.

## Versions, commits et tags

| Composant | Version | Commit / tag | Chemin |
|---|---|---|---|
| `llama-server` (`sm_61`) | upstream `master` | `80d05b1` (clean upstream, `FORCE_MMQ=ON`, `FA_ALL_QUANTS=ON`; Aion upstream) | `$HOME/apps/llama-dflash2` |
| Dory2 fork (`sm_61`) | `shan18/llama.cpp` branch `nemotron-academia` | `c7a2009584dce855eb7dece379010e89f1ceb521` (looped GDP, CUDA 12.8, GCC 14) | — |
| Strata Qwen4 | 0.1.77 (upstream v0.2.29) | tag `v0.2.29`, `3f72fa2`; no patch | `$HOME/apps/strata-qwen4` |
| PolyStrata | upstream `main` (`3649b66fa`, prod) + `poly.14` (`f145c0a`, tested) | `-DSTRATA_POLY_MMQ=ON`; native `--ple-gguf` (PR #496) | `$HOME/apps/polystrata` / `$HOME/apps/polystrata-poly14` |
| Extensa | upstream `main` ≥ `f69677e` (`sm61-opt-v2`) + `v0.7.0` (`92f6e3e`, tested) | sm_61 dp4a backend upstream; `v0.7.0` requires `--kv-mode int8` on `sm_61` at `>=32K` | `$HOME/apps/extensa` / `$HOME/apps/extensa-v0.7.0` |
| Kindi | **optional / unverified** | local engine removed 2026-12-09 to free NVMe; patches/config kept | — |
| KoboldCpp | 1.125.1 | binaire | `$HOME/apps/koboldcpp` |
| stable-diffusion.cpp | `f036d77` + 4 sm_61 patches ; `bb5af6a` + `sm_61` (`ideogram`) | `sd.cpp-sm61` (TTI/TTV) ; `sd.cpp-sm61-head` (`ideogram` + `--i8`) ; stock `f036d77` | `$HOME/apps/TTI/sd.cpp-sm61` / `sd.cpp-sm61-head` |
| parakeet.cpp | `2eac2e7` + W3/Wave-2/W3.5-W3.6 patches (`8a27154` `mel.cpp`) | 5 patches in `patches/parakeet/` | `$HOME/apps/ASR/parakeet.cpp` (cand: `parakeet.cpp-cand`) |
| audio.cpp | `d96163e` (local) | Wave-2 patch in `patches/audio.cpp/` | `$HOME/apps/TTS/newModels/tts/audio.cpp` |
| OCR | no upstream pin | PaddleOCR-VL 1.8 Q8_0 + `800k4320`, llama.cpp `bce709a` + `fattn-d72-sm61`, `build-fa72` | `$HOME/apps/OCR` |
| DUNNO proxy (add-on) | upstream `main` (`v1.0.2` + PRs `#7`/`#9`) | pin `2f7bcb8` (Apache-2.0), vendorisé localement, non redistribué | `addons/dunno-proxy/` |
| AmaFloat (optional, BF16 référence) | 0.3.0 | `e0a1452`, build Pascal `AMAF_PTX_ARCH=60` CUDA 12.8 | `$HOME/apps/amafloat` |

## Qwen4 — artefacts (`benthecarman/Qwen4-35B-A3B-uncensored-GGUF` → trunk40)

| Fichier | Taille |
|---|---:|
| `$QWEN4_ROOT/obliteratus/qwen4-obliteratus-trunk40.gguf` | 19,13 GiB (`20 537 335 648` octets) |
| `$QWEN4_ROOT/qwen4-engram-ple-iq4.gguf` | 10,73 GiB — PLE IQ4_NL, vérifié identique au GGUF benthecarman |
| `$QWEN4_ROOT/mtp-rt-q4/` | 497 Mo |
| `$QWEN4_ROOT/dflash2-qwen4/` | 754 Mo |
| `$QWEN4_ROOT/obliteratus/expert-profile.bin` | 81 Ko — warm start 40x256, réécrit par `--expert-profile-save` |
| `$QWEN4_ROOT/obliteratus/poly-expert-profile.bin` | 108 Ko — warm start, réécrit par PolyStrata |
| `$QWEN4_ROOT/obliteratus/pack-trunk40/` | ~0,8 Go dense + index (régénéré avec `--compat-bf16`) |

## Qwen4 NVFP4 — artefacts Extensa (`RadixArk/Qwen4-35B-A3B-NVFP4` + drafter DFlash2)

| Fichier | Taille |
|---|---:|
| `qwen4-nvme/extensa/qwen4-35b-a3b-nvfp4/` | 44 Go — 11 shards safetensors NVFP4 (chargés directs, zéro reconversion) |
| `qwen4-nvme/extensa/qwen4-35b-a3b-dflash2/` | ~750 Mo — drafter DFlash2 (5 couches + fc 10240) |
| `qwen4-nvme/extensa/qwen4-35b-a3b-uncensored-nvfp4/` | 44 Go — variante abliterated (benthecarman, optionnelle) |

**PolyStrata :** `--ple-gguf` est natif sur `main` (PR #496) ; le patch local est historique (rollback poly.10).

## Configs actives

| Config | Moteur | Contexte |
|---|---|---:|
| `configs/strata/strata-qwen4-obliteratus.json` | Strata | 32K, KV int8, `--kv-grow`, `--prefill 4096`, `--adapt-async 1`, **`--pcie-frac 0`** |
| `configs/polystrata/polystrata-qwen4-obliteratus.json` | PolyStrata | 128K, `--basinkv`, `--ple-direct`, **`--no-draft` + stage**, `--ram-experts-mib -1` |
| `configs/polystrata/polystrata-qwen4-obliteratus-basinkv-nodraft.json` | PolyStrata | 128K sans draft, profil experts |
| `configs/polystrata/polystrata-qwen4-obliteratus-32k.json` | PolyStrata | 32K, KV q8_0, `--vram-pool` |
| `configs/llama-swap.yaml` (rendered) | Router | 30+ models, `:8000`, 300 s TTL |

## Stockage

| Emplacement | Taille |
|---|---:|
| `$QWEN4_ROOT` | **120 Go** (Extensa 89 Go, obliteratus 20 Go, PLE 11 Go) |
| `$HOME/apps/koboldcpp/models` | **23 Go** + optional LUKS symlinks |
| `$HOME/apps/TTI/models-nvme` | **71 Go** staged |
| `$HOME/apps/OCR` | 5.9 Go (models + build) |
| `$HOME/apps/ASR` | ~1 Go models + builds |
| `$HOME/apps/TTS` | 8.8 Go (venv + models) |
| LUKS externe `backups/models` | **200 Go** |

## Ports

| Port | Service |
|---:|---|
| 8000 | Router `llama-swap` (OpenAI) |
| 8080 | Strata Qwen4 32K |
| 8081 | PolyStrata Qwen4 128K |
| 8082 | `llama-server` `sm_61` (`run_llama.sh`, 22 profils ; `llama.cpp` `80d05b1`, `llama-dflash2`; `dory2` uses its own fork binary) |
| 8084 | Extensa Qwen4 128K |
| 8093 | Kindi (optionnel) |
| 8095 | Reverb TTS `audiocpp_server` |
| 18891 | DUNNO proxy minimal (optionnel, devant `llama-server`/`llama-swap`) |
| 18892 | DUNNO proxy consensus (optionnel, 1 slot série) |
| 18895 | DUNNO proxy long-context preset (optionnel, 64K/128K) |
| 5001 | KoboldCpp |
| 1234 | TTI `sd-server` (optionnel) |

## État système

- **Swap :** `/swapfile` 16 Go actif, ~3,7 GiB utilisés, ~12 GiB libres (`swapon --show`).
- **LUKS externe :** requis pour les symlinks de `koboldcpp/models` et `models/image`.
- **PolyStrata :** binaire `build-sm61-mmq/strata-poly` (`main 3649b66fa` + MMQ), dépend de `libcublas.so.12` via `LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64`.
- **Kindi :** optionnel/non vérifié ; moteur local supprimé le 2026-12-09 pour libérer le NVMe, patchs/config conservés.
- **Garde-fou GPU :** `scripts/check_gpu_free.sh`, seuil paramétrable (`500 MiB` par défaut pour les LLM, `6500 MiB` pour `run-tti.sh`) + blocage si `sd-server` tourne en arrière-plan, appelé par `run.sh`, `run_qwen4.sh`, `run_polystrata_qwen4.sh`, `run_llama.sh`, `run-kindi.sh`, `run-tti.sh`.
- **DUNNO proxy (optionnel) :** CPU uniquement, aucun VRAM ; clone upstream épinglé dans `addons/dunno-proxy/vendor/` (ignoré), ne modifie aucun moteur. Défaut minimal `:18891` ; consensus `:18892` ; loop guard minimal patché seulement si `SM61_LOOP_GUARD=1`. Presets : `router16k`/`router32k` sur `:18891`, `long64k`/`long128k` sur `:18895`.
- **Façade CLI `./sm61` :** point d'entrée unique (`setup --lite`, `doctor`, `pull`, `serve`, `status`, `models`, `chat`, `unload`) ; les profils agents `ornith-32k-dunno`, `ornith-64k-dunno`, `strata-dunno` et `extensa-dunno` sont intégrés au routeur `:8000` avec compaction par modèle et `SM61_LOOP_GUARD=1`.
- **Nouveaux GGUF (`koboldcpp/models/`, 5 décembre 2026) :** `Spark-X2.6-4B-abliterated-Q4_K_M.gguf` + `Spark-X2.6-4B-DSpark.gguf`, `MiniCPM5-2B-heretic-abliterated-Q6_K.gguf` + `MiniCPM5-2B-DSpark-Q8_0.gguf`, `lfm25-8b-abliterated-Q4_K_M.gguf`, `Nemotron-3.5-Bolt-E4B-Heretic-UD-Q4_K_XL.gguf` + `Nemotron-3.5-Bolt-E4B-DFlash-Q8_0.gguf`, `Ministral-3-8B-Uncensored.i1-Q4_K_M.gguf`, `Ornith-1.5-9B-uncensored.i1-IQ4_XS.gguf` (+ `DFlash-Q4_K_M` + `mmproj-Q8_0`), `TwIL-8B-Q4_K_M-verbose-heretic.gguf` (+ `harbor-hermes-lora-F16`), plus symlinks LUKS `LFM3-1.7B-Uncensored-AD-Q6_K.gguf` et `Aion-1.0-Instruct-2.3B-Uncensored-AD-Q6_K.gguf`.
- **Nettoyage :** `ringloop-llamacpp` supprimé et références retirées de `bench/bench.py` ; `qwen4-nvme/uncensored/`, `qwen4-nvme/obliteratus-src/` et anciens profils/configs `uncensored` supprimés (bascule sur `benthecarman/Qwen4-35B-A3B-uncensored-GGUF`) ; Ornith purgé (réinstallé en version `Ornith-1.5-9B-uncensored` + DFlash/mmproj).

## Historical smoke tests

Les smoke tests du 4–5 décembre (Strata 0.1.73/poly.10, TTI `fast`) sont
historiques et pré-x16. Les chiffres courants sont dans `All_benchmarks.md`.

## Validation 11–15 décembre 2026 — routage TTS/ASR

- **Phonon FR** : `scripts/tts-phonon.sh` route `gradium_phonon` 40m-fr en CUDA `--mode offline`
  si ≥250 MiB VRAM libres (**0,792 s** / 12,08 s audio = **15,2× RT**, −30,1 % vs streaming `1,133 s`),
  sinon CPU streaming `--threads 4` (`1,55 s` / 3,6 s ; 0 VRAM). Préfixe `$CUDA_HOME/lib64` dans `LD_LIBRARY_PATH`.
- **Reverb `reverb_sm61` & `tts_batch.py` (15 déc. 2026) :** `_Snake1d` CUDA fusionné (`__sinf` `0/0`, Higgs −24,8 %, `C4` **42,7× → 47,4× RT**, `0/6464` écarts de codes), `SM61Adapter` `B=4` + routage `ENGINE=auto` sur docs `>= 600` car. (`Neville-EN.md` 339 s : `19,38 s` serveur → **`8,56 s` warm / `9,50 s` cold**, −55,8 %).
- **Fluid Speech Pro ASR (15 déc. 2026) :** `asr/stt_client/` passe à `chunk_pcm()` en mémoire `float32` + `FLUID_BATCH=4` défaut (`240 s` E2E `3,457 → 2,934 s`, −15,1 %) ; `patches/parakeet/` ajoute glue Conformer fusionnée + attention RelPos `cublasSgemmStridedBatched` + fix `8a27154` (`942 → 853,5 ms`, `281,2× RT`, parité `99,9886 %`). Build candidat dans `$HOME/apps/ASR/parakeet.cpp-cand/build/libparakeet.so`.
- **Cohere ASR** : `scripts/asr-cohere.sh` (Nano Q8_0 par défaut, `COHERE_MODEL=2b`
  pour le full) : Nano 293 ms, 2B 769 ms, alignement 500 ms.
- **Nanbeige** : profil `run_llama.sh nanbeige` (16K, `-np 1`, KV q8_0). DFlash2
  testé à 33,3 tok/s / 24 % d'acceptation, sans gain : drafter retiré.
- **Ideogram 4.6** : profil `run_tti.sh ideogram` unifié sur `sd.cpp-sm61-head` (`bb5af6a` + patchs `sm_61` dans `patches/sd.cpp/head-bb5af6a/`) avec `--linear-type dit=i8` par défaut (`--cache-mode spectrum` : 512² `24,22 → 18,58 s`, 1024² `111,85 → 85,86 s`, SSIM `0,974`, pic `6 083 MiB` ; fallback sur `sd.cpp-ideogram46`).
- **TTI / TTV (15 déc. 2026) :** `turbo` et `klein` passent à `--cache-mode spectrum` par défaut (`--no-cache` opt-out) ; `run-vid.sh` ajoute `wan13b-i2v-fast` (SelfForcing DMD LoRA 4 steps + `taew2_1`, 25f en `26,51 s`).
- **OCR (15 déc. 2026) :** `OCR/build-fa72` (`bce709a` + `fattn-d72-sm61`) confirmé supérieur sur le mini-jeu 3 pages (`22,3 s`, rappel `99,6 / 99,3 / 98,5 %`) face à `llama.cpp-stock f5b4584` (`25,8 s`) et `GLM-OCR-Q8_0` (`25,5 s`, rappel `88,5 / 92,5 / 85,3 %`).
- **Majorana-1** : `DROPPED_SM61` (CUDA sm_70+ requis ; Vulkan sature 8 Go).
