# Models — current setup

No model weights are stored in this repository. Links point to upstream
Hugging Face repositories; the exact quant may be a local conversion.

Legend:

- **direct** — exact upstream file is known/used.
- **verify** — repo is known; confirm the exact file name before downloading.
- **derived** — produced locally from a base model with the command shown.
- **search** — public source not yet pinned; use the HF search link.

> **NSFW / 18+:** several models below are uncensored/NSFW. They are listed
> as links only; no weights are stored here. Keep this in mind before sharing
> the model list.

## LLM — `llama-server` profiles

| Profile | Local file | Source | Status |
|---|---|---|---|
| `spark` | `Spark-X2.6-4B-abliterated-Q4_K_M.gguf` | [FrostWolfAI/Spark-X2.6-4B-abliterated-GGUF](https://huggingface.co/FrostWolfAI/Spark-X2.6-4B-abliterated-GGUF) | verify |
| `spark` drafter | `dspark-lite32K-Paretrix-Balanced.gguf` | [Soulfate24/Spark-X2.6-4B-DSpark-Paretrix-GGUF](https://huggingface.co/Soulfate24/Spark-X2.6-4B-DSpark-Paretrix-GGUF) | direct |
| `minicpm5` | `MiniCPM5-2B-heretic-abliterated-Q6_K.gguf` | [mradermacher/MiniCPM5-2B-heretic-abliterated-GGUF](https://huggingface.co/mradermacher/MiniCPM5-2B-heretic-abliterated-GGUF) | verify |
| `minicpm5` drafter | `MiniCPM5-2B-DSpark-Q8_0.gguf` | [aj9o9/MiniCPM5-2B-DSpark-GGUF](https://huggingface.co/aj9o9/MiniCPM5-2B-DSpark-GGUF) | verify |
| `minico-m2` | `Minico-M2-1.7B-Q8_0.gguf` | [Mincofficial/Minico-M2-1.7B-GGUF](https://huggingface.co/Mincofficial/Minico-M2-1.7B-GGUF) | direct |
| `minico-m2.1` | `Minico-M2.1-1.7B-Q6_K.gguf` | [Mincofficial/Minico-M2.1-1.7B-GGUF](https://huggingface.co/Mincofficial/Minico-M2.1-1.7B-GGUF) | direct |
| `unimerge-0.8b` | `unimerge-0.8b/gguf/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1-Q8_0.gguf` | [inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1) (`gguf/`) | direct |
| `unimerge-0.8b` mmproj | `unimerge-0.8b/gguf/mmproj-F16.gguf` | same repo (`gguf/`) | direct |
| `unimerge-9b` | `Uni-Merge-Qwen3.5-9B-DomainMix-16in1.i1-IQ4_XS.gguf` | [ggufvault/Uni-Merge-Qwen3.5-9B-DomainMix-16in1-i1-GGUF](https://huggingface.co/ggufvault/Uni-Merge-Qwen3.5-9B-DomainMix-16in1-i1-GGUF) | verify |
| `dory2` | `dory2/Dory2.0-4B-Q4_K_M.gguf` | [niruai/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF](https://huggingface.co/niruai/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) | verify (needs Dory2 fork binary, branch `nemotron-academia` @ `c7a200958`) |
| `nanbeige` | `nanbeige4.3-3b/Nanbeige4.3-3B-Q4_K_M.gguf` | [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) | direct |
| `lfm25` | `lfm25-8b-abliterated-Q4_K_M.gguf` | [DuoNeural/LFM2.5-8B-A1B-Abliterated-GGUF](https://huggingface.co/DuoNeural/LFM2.5-8B-A1B-Abliterated-GGUF) | verify |
| `nemotron-bolt` | `Nemotron-3.5-Bolt-E4B-Heretic-UD-Q4_K_XL.gguf` | [grumd0/Nemotron-3.5-Bolt-E4B-Heretic-GGUF](https://huggingface.co/grumd0/Nemotron-3.5-Bolt-E4B-Heretic-GGUF) | verify |
| `nemotron-bolt` drafter | `Nemotron-3.5-Bolt-E4B-MTP-Q8_0.gguf` | [nerun/Nemotron-3.5-Bolt-E4B-MTP-Drafter-GGUF](https://huggingface.co/nerun/Nemotron-3.5-Bolt-E4B-MTP-Drafter-GGUF) | direct |
| `ministral3` | `Ministral-3-8B-Uncensored.i1-Q4_K_M.gguf` | [mradermacher/Ministral-3-8B-Uncensored-i1-GGUF](https://huggingface.co/mradermacher/Ministral-3-8B-Uncensored-i1-GGUF) | verify |
| `aion` | `Aion-1.0-Instruct-2.3B-Uncensored-AD-Q6_K.gguf` | [AtomicChat/Aion-1.0-Instruct-2.3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Aion-1.0-Instruct-2.3B-Uncensored-GGUF) | verify |
| `ornith` / `ornith-vl` | `Ornith-1.5-9B-uncensored.i1-IQ4_XS.gguf` | [mradermacher/Ornith-1.5-9B-uncensored-GGUF](https://huggingface.co/mradermacher/Ornith-1.5-9B-uncensored-GGUF) | verify |
| `ornith` / `ornith-vl` drafter | `Ornith-1.5-9B-DFlash-Q4_K_M.gguf` | [aminya/Ornith-1.5-9B-DFlash-GGUF](https://huggingface.co/aminya/Ornith-1.5-9B-DFlash-GGUF) → Q4_K_M | derived |
| `ornith-vl` mmproj | `Ornith-1.5-9B-uncensored.mmproj-Q8_0.gguf` | same Ornith repo as the main model | verify |
| `twil` / `twil-hermes` | `TwIL-8B-Q4_K_M-verbose-heretic.gguf` | [Neppkun/TwIL-8B-GGUF-Heretic](https://huggingface.co/Neppkun/TwIL-8B-GGUF-Heretic) | verify |
| `twil-hermes` LoRA | `TwIL-8B-harbor-hermes-lora-F16.gguf` | [HF search](https://huggingface.co/models?search=TwIL-8B-harbor-hermes-lora) | verify |
| `voltron-1.1` | `Voltron-1.1-Mini-Uncensored-AD-Q6_K.gguf` | [AtomicChat/Voltron-1.1-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Voltron-1.1-Mini-Uncensored-GGUF) | verify |
| `lfm3-atomic` | `LFM3-1.7B-Uncensored-AD-Q6_K.gguf` | [AtomicChat/LFM3-1.7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/LFM3-1.7B-Uncensored-GGUF) | verify |

## LLM — Kindi

Kindi models are converted to packs with:

```bash
python -m kindi convert <model.gguf> --out ~/.kindi/packs/<id>
```

| ID | Local file | Source | Status |
|---|---|---|---|
| `bonsai` | `Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf` | [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) | verify (uncensored variant) |
| `gemma-quasar` | `gemma-4-12B-it-QUASAR-Q4_0.gguf` | [QUASAR-QAT/gemma-4-12B-it-QUASAR-Q4_0-GGUF](https://huggingface.co/QUASAR-QAT/gemma-4-12B-it-QUASAR-Q4_0-GGUF) | verify |
| `aurum` | `Aurum-2B-Q8_0.gguf` | [HF search](https://huggingface.co/models?search=Aurum-2B-GGUF) | verify |
| `aurum-uncensored-q6` | `Aurum-2B-Uncensored.i1-Q6_K.gguf` | [HF search](https://huggingface.co/models?search=Aurum-2B-Uncensored-i1-GGUF) | verify |
| `voltron` | `voltron-1-mini-abliterated.Q4_K_M.gguf` | [mradermacher/voltron-1-mini-abliterated-GGUF](https://huggingface.co/mradermacher/voltron-1-mini-abliterated-GGUF) | verify |
| `lfm3` | `LFM3-1.7B-Uncensored-Peymandc-V2.Q8_0.gguf` | [Peymandc/LFM3-1.7B-Uncensored-Peymandc-V2-GGUF](https://huggingface.co/Peymandc/LFM3-1.7B-Uncensored-Peymandc-V2-GGUF) | verify |
| `zero-cool-iq2m` | `Zero-Cool-Mini-IQ2_M.gguf` | [freakyskittle/Zero-Cool-Mini-GGUF](https://huggingface.co/freakyskittle/Zero-Cool-Mini-GGUF) | verify |
| `lightning` | `Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf` | [boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF](https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF) | direct |

## Qwen4 — Strata / PolyStrata

| Artifact | Local path | Source | Status |
|---|---|---|---|
| Main GGUF | `$QWEN4_ROOT/obliteratus/qwen4-obliteratus-trunk40.gguf` | [benthecarman/Qwen4-35B-A3B-uncensored-GGUF](https://huggingface.co/benthecarman/Qwen4-35B-A3B-uncensored-GGUF) → `qwen4_split_gguf.py` | derived |
| PLE | `$QWEN4_ROOT/qwen4-engram-ple-iq4.gguf` | extracted from the same GGUF; existing file verified byte-identical | derived |
| Pack | `$QWEN4_ROOT/obliteratus/pack-trunk40/` | derived: `terminal/tools/iq_pack.py --compat-bf16` | derived |
| Expert profile | `$QWEN4_ROOT/obliteratus/expert-profile.bin` | warm start from the previous 40x256 profile; engine rewrites it | derived |
| Poly profile | `$QWEN4_ROOT/obliteratus/poly-expert-profile.bin` | warm start; rewritten by the PolyStrata run | derived |
| MTP | `$QWEN4_ROOT/mtp-rt-q4/` | `terminal/tools/mtp_qwen4_rt.py` (2026-12-07 MTP optional) | derived |
| DFlash2 | `$QWEN4_ROOT/dflash2-qwen4/` | `terminal/tools/dflash2_pack.py` | derived |
| IsValorum 3-bit trunk | `$QWEN4_ROOT/isvalorum/isvalorum-trunk.gguf` | [IsValorum/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3-Abliterated-GGUF](https://huggingface.co/IsValorum/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3-Abliterated-GGUF) → `scripts/download-isvalorum-qwen4.sh` | derived |

The old `dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF` release is no longer the production source; the local `obliteratus/` directory name is kept for path stability. The exact old trunk is not re-downloadable, so a backup lives on the LUKS disk at `$LUKS_MOUNT/backups/models/obliteratus-2026-12-10`.

## TTI — `sd.cpp`

| Role | Local file | Source | Status |
|---|---|---|---|
| TwinFlow | `diffusion/TwinFlow_Z_Image_Turbo_exp-Q5_0.gguf` | [inclusionAI/TwinFlow-Z-Image-Turbo](https://huggingface.co/inclusionAI/TwinFlow-Z-Image-Turbo) | verify |
| Z-Image Turbo | `diffusion/z_image_turbo-Q4_K.gguf` | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) · [unsloth GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) | verify |
| Qwen-Image 2.1 Turbo | `diffusion/Qwen-Image-2.1-Turbo-AD-Q4_K.gguf` | [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) · [leejet GGUF](https://huggingface.co/leejet/Qwen-Image-2.1-GGUF) | verify |
| Qwen-Image 2.1 base | `qwen-image-2.1-Q4_K_M.gguf` | [leejet/Qwen-Image-2.1-GGUF](https://huggingface.co/leejet/Qwen-Image-2.1-GGUF) | verify |
| FLUX.3 Klein | `diffusion/FLUX-3-Image-Klein-AD-Q4_K.gguf` | [black-forest-labs/flux-3-image-klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) · [leejet GGUF](https://huggingface.co/leejet/flux-3-image-klein-GGUF) | verify |
| FLUX.2 Klein 4B | `diffusion/flux-2-klein-4b-Q5_K_M.gguf` | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) · [GGUF search](https://huggingface.co/models?search=FLUX.2-klein-4B-GGUF) | verify |
| Anima Turbo v1.2b | `diffusion/anima-turbo-v1.2b-Q8_0.gguf` | [EternalDragon/Anima-Turbo-V1.2b-GGUF](https://huggingface.co/EternalDragon/Anima-Turbo-V1.2b-GGUF) | verify |
| SDXL BigASP v2.5 | `checkpoints/bigaspv25-20250716.safetensors` | [HF search](https://huggingface.co/models?search=bigaspv25) | verify |
| Z-Image ControlNet | `controlnet/Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors` | [alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1](https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1) | verify |
| Qwen3-4B TE | `llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | verify |
| Qwen3-VL-4B TE | `llm/Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf` | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | verify |
| Qwen3-0.6B TE | `llm/Qwen3-0.6B-Base.Q8_0.gguf` | [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | verify |
| Qwen-Image TE (uncensored) | `llm/Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf` | [HF search](https://huggingface.co/models?search=Qwen-Image-2.1-Turbo-Uncensored-GGUF) | search |
| Qwen-Image mmproj | `llm/mmproj-Qwen-Image-2.1-Turbo-Uncensored-BF16.gguf` | [HF search](https://huggingface.co/models?search=Qwen-Image-2.1-Turbo-Uncensored-mmproj) | search |
| FLUX.2 TE (uncensored) | `llm/flux2-klein-4b-uncensored-q4_k_m.gguf` | [HF search](https://huggingface.co/models?search=flux2-klein-4b-uncensored) | search |
| PUP model | `llm/FLUX-3-Image-Klein-pup-Uncensored-AD-IQ4_XS.gguf` | [HF search](https://huggingface.co/models?search=FLUX-3-Image-Klein-pup-Uncensored) | search |
| PUP mmproj | `llm/mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf` | [HF search](https://huggingface.co/models?search=FLUX-3-Image-Klein-pup-Uncensored-mmproj) | search |
| Wan2.2 TAE | `vae/taew2_2.safetensors` | [madebyollin/taew2_2](https://huggingface.co/madebyollin/taew2_2) | direct |
| FLUX.3 VAE | `vae/flux3_ae.safetensors` | [black-forest-labs/flux-3-image-klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) | verify |
| RelayVSR flash VAE | `upscale/relayvsr_flash_vae_x2_fp32.safetensors` | [Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR) | verify |
| Qwen-Image VAE | `qwen_image_2.1_vae_bf16.safetensors` | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) | verify |
| FLUX.1 VAE | `vae/flux1_ae.safetensors` | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | direct |
| FLUX.2/3 VAE | `vae/flux2_small_decoder.safetensors`, `vae/flux3_ae.safetensors` | [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) | verify |
| TAE | `vae/taef1.safetensors`, `taef2`, `taeqi2_1`, `taew2_1`, `taesdxl` | [madebyollin/taef1](https://huggingface.co/madebyollin/taef1) and sibling repos | direct |
| RealESRGAN | `upscale/RealESRGAN_x4plus.pth` | [xinntao/Real-ESRGAN](https://huggingface.co/xinntao/Real-ESRGAN) | verify |
| DMD2 SDXL LoRA | `lora/sdxl/dmd2_sdxl_4step_lora_fp16.safetensors` | [tianweiy/DMD2](https://huggingface.co/tianweiy/DMD2) | verify |
| Z-Image NSFW LoRA | `lora/ZITnsfwLoRA.safetensors` | [Amberamberamber/ZITnsfwLoRAv3](https://huggingface.co/Amberamberamber/ZITnsfwLoRAv3) | verify |

## TTV / I2V — `sd.cpp`

| Role | Local file | Source | Status |
|---|---|---|---|
| FastWan2.2 TI2V 5B | `diffusion/FastWan2.2-TI2V-5B-q6_k.gguf` | [Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF](https://huggingface.co/Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF) | verify |
| Wan UMT5 XXL (uncensored) | `llm/nsfw_wan_umt5-xxl-Q4_K.gguf` | [NSFW-API/NSFW-Wan-UMT5-XXL](https://huggingface.co/NSFW-API/NSFW-Wan-UMT5-XXL) | verify |
| Wan2.2 VAE | `vae/wan2.2_vae.safetensors` | [Wan-AI/Wan2.2](https://huggingface.co/Wan-AI/Wan2.2) | verify |
| Wan2.1 VAE | `vae/wan_2.1_vae.safetensors` | [Wan-AI/Wan2.1](https://huggingface.co/Wan-AI/Wan2.1) | verify |
| Wan2.1 VACE 1.3B | `diffusion/wan2.1-v3-vace-1.3b-q8_0.gguf` | [Comfy-Org/Wan_2.1_ComfyUI_repackaged](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged) | verify |
| SelfForcing VACE Q6_K | `diffusion/Wan2.1_T2V_1.3B_SelfForcing_DMD_VACE-Q6_K.gguf` | [lym00/Wan2.1_T2V_1.3B_SelfForcing_VACE-GGUF](https://huggingface.co/lym00/Wan2.1_T2V_1.3B_SelfForcing_VACE-GGUF) | verify |
| Wan2.1 Fun 1.3B InP | `diffusion/wan2.1-fun-inpaint-1.3b-q8_0.gguf` | [alibaba-pai/Wan2.1-Fun-1.3B-InP](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-InP) | verify |
| SelfForcing LoRA | `lora/wan21/Wan2.1_T2V_1.3B_SelfForcing_DMD-FP16-LoRA-Rank32.safetensors` | [HF search](https://huggingface.co/models?search=Wan2.1-T2V-1.3B-SelfForcing-LoRA) | verify |
| CausVid LoRA | `lora/wan21/Wan_1.3B_CausVid_LoRA_misubi_DiffusersConversion.safetensors` | [HF search](https://huggingface.co/models?search=Wan-1.3B-CausVid-LoRA) | verify |
| RelayVSR x2 | `upscale/relayvsr_x2_lightx2v_int8_convrot.safetensors`, `relayvsr_flash_vae_x2_fp32.safetensors` | [Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR) | verify |

## Derived artifacts (recipes)

See [`docs/QWEN4_PACK.md`](docs/QWEN4_PACK.md) for the Qwen4 pack/profile/MTP/DFlash2
commands. For other derived files, see the recipe column above and
`scripts/download-models.sh --list`.

## ASR — parakeet.cpp / stt_client

| Artifact | Local file | Source | Status |
|---|---|---|---|
| Fluid Speech Pro Q8_0 | `ASR/models/fluid-speech-pro-q8_0.gguf` | [Etherll/Fluid-Speech-Pro-GGUF](https://huggingface.co/Etherll/Fluid-Speech-Pro-GGUF) | verify (898 MiB, CC BY 4.0) |
| Peel Listen 1 `71mb` (CPU ONNX) | `peel-listen-1/71mb/{encoder,decoder,joiner}.int8.onnx`, `tokens.txt` | [BananaPeelLabs/peel-listen-1](https://huggingface.co/BananaPeelLabs/peel-listen-1) | verify (4 files, `sherpa-onnx`, 0 GPU) |

## TTS — Reverb

| Artifact | Local file | Source | Status |
|---|---|---|---|
| Reverb TTS Q8_0 | `TTS/newModels/tts/gguf_reverb/models/reverb-tts-q8_0.gguf` | [JRufer/Reverb-TTS-GGUF](https://huggingface.co/JRufer/Reverb-TTS-GGUF) | verify |

`reverb_sm61` also needs the Reverb torch weights and the Higgs decoder; they are
loaded from the same cache as `audio.cpp`/`reverb_tts`. No weights are committed.

## OCR — PaddleOCR-VL 1.8 / LightOnOCR 3

| Artifact | Local file | Source | Status |
|---|---|---|---|
| PaddleOCR-VL 1.8 Q8_0 | `OCR/models-paddle-18/PaddleOCR-VL-1.8.Q8_0.gguf` | [prithivMLmods/PaddleOCR-VL-1.8-GGUF](https://huggingface.co/prithivMLmods/PaddleOCR-VL-1.8-GGUF) | verify |
| PaddleOCR-VL 1.8 mmproj Q8_0 (800k4320) | `OCR/models-paddle-18/PaddleOCR-VL-1.8.mmproj-q8_0-800k4320.gguf` | derived: `PaddleOCR-VL-1.8.mmproj-bf16.gguf` + `ocr/pad_mmproj_4320.py` + `llama-quantize q8_0` | derived |
| LightOnOCR-3-1B Q8_0 | `OCR/models-lighton/LightOnOCR-3-1B.Q8_0.gguf` | [richardyoung/LightOnOCR-3-1B-GGUF](https://huggingface.co/richardyoung/LightOnOCR-3-1B-GGUF) | verify |
| LightOnOCR-3-1B mmproj | `OCR/models-lighton/LightOnOCR-3-1B.mmproj-q8_0.gguf` | same repo | verify |

The `800k4320` mmproj is not published on Hugging Face. It is generated locally
from the upstream BF16 mmproj (`ffn_down` 4304→4320, `min_pixels=112896`,
`max_pixels=800000`) and quantized to Q8_0; SHA256
`8d0cc235bb5281a668840c59ff7959dcb9e4399569f814cefe5bbbb24a32ffd9`.

## Extensa — Qwen4 NVFP4

| Artifact | Local path | Source | Status |
|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | `qwen4-nvme/extensa/qwen4-35b-a3b-nvfp4/` | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | verify (11 shards) |
| Qwen4-35B-A3B uncensored NVFP4 | `qwen4-nvme/extensa/qwen4-35b-a3b-uncensored-nvfp4/` | [benthecarman/Qwen4-35B-A3B-uncensored-NVFP4](https://huggingface.co/benthecarman/Qwen4-35B-A3B-uncensored-NVFP4) | optional |

## Kindi (optional / unverified)

The local Kindi engine was removed on 2026-12-09 to free NVMe. Model GGUFs may
remain in `koboldcpp/models/`; the packs/config are documented in
`strata_poly_kindi_configs.md`. A fresh upstream clone is required to run it.
