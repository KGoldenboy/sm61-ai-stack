# TTI / TTV — profiles and models

Both launchers expect `$TTI_DIR` (default `$HOME/apps/TTI`) with:

```text
sd.cpp/build-cuda/bin/{sd-cli,sd-server}
models/{diffusion,llm,vae,lora,upscale,controlnet,checkpoints,prompts}
outputs/
```

Model sources and status are in [`../MODELS.md`](../MODELS.md).

## TTI profiles (`scripts/run-tti.sh`)

| Profile | Model | Steps | Typical size | Measured |
|---|---|---:|---:|---:|
| `fast` | TwinFlow Z-Image Turbo Q5_0 | 3 | 1024² | 39.97 s |
| `fast --tae --i8` | + taef1 + `dit=i8` | 3 | 1024² | 28.05 s |
| `z` | Z-Image-Turbo Q4_K | 8 | 1024² | 88.76 s |
| `z-ctrl --tae` | + ControlNet Lite | 8 | 1024² | 103.92 s |
| `turbo` | Qwen-Image-2.1-Turbo AD-Q4_K | 8 | 1024² | 117.98 s |
| `klein --tae` | FLUX.3 Klein + taef2 | 16 | 1024² | 86.28 s |
| `klein --pup` | + 9B prompt upsampler | 16 | 1024² | 160.32 s |
| `klein2 --tae` | FLUX.2 Klein 4B Q5_K_M | 4 | 1024² | 34.90 s |
| `anima --tae` | Anima Turbo v1.2b Q8_0 | 10 | 1024² | 40.14 s |
| `fast --tae --pup-cpu` | PUP on CPU | 3 | 1024² | 213.03 s |

Not measured yet: `z-nsfw`, `edit`, `sdxl-nsfw`, `base`.

`--pup` / `--pup-cpu` also need `models/prompts/system_prompts.json` and the
PUP model/mmproj. The prompt file is intentionally not included here; provide
your own or skip PUP.

## TTV / I2V profiles (`scripts/run-vid.sh`)

| Profile | Mode | Frames / size | Steps | Measured |
|---|---|---|---:|---:|
| `fast` | T2V | 33f, 640×384, 16 fps | 3 | 137.78 s |
| `i2v` | I2V | 33f, 640×384, 16 fps | 3 | 136.77 s |
| `fast-tae` | I2V | 33f, 640×384, 16 fps | 3 | 16.17 s |
| `fast-tae --smooth` | T2V | 33f → 63f, 32 fps | 3 | 28.41 s |
| `vace-fast` | T2V | 49f, 640×384, 16 fps | 6 | 162.41 s |
| `upscale --mp4` | RelayVSR x2 | 33f, 640×384 → 1280×768 | — | 57.21 s |

Not measured yet: `fast-tae-hd`, `hd`, `vace` (20 steps), `wan13b-i2v`.
`vace-fast` showed overexposure on some frames; prefer `vace` for clean output.

## VRAM

`run_tti.sh` enforces a 6,500 MiB free threshold. `vace-fast` and the VACE
context encoder require `--vae-tiling --temporal-tiling` on 8 GB; the launcher
already passes them for that profile. Stop `sd-server` before starting an LLM.
