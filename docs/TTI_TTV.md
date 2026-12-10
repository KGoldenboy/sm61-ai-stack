# TTI / TTV — profiles and models

Both launchers expect `$TTI_DIR` (default `$HOME/apps/TTI`) with:

```text
sd.cpp-sm61/build-sm61/bin/{sd-cli,sd-server}   # TTI, sm_61 INT8 kernels
sd.cpp/build-cuda/bin/{sd-cli,sd-server}        # TTV, stock build
models/{diffusion,llm,vae,lora,upscale,controlnet,checkpoints,prompts}
outputs/
```

Model sources and status are in [`../MODELS.md`](../MODELS.md). Deep dive:
[`TTI_SM61.md`](TTI_SM61.md).

## TTI profiles (`scripts/run-tti.sh`)

`klein2` is the default; `fast` (TwinFlow) is retired.

| Profile | Model | Steps | Size | Measured |
|---|---|---:|---:|---:|
| `klein2 --tae` | FLUX.2 Klein 4B `Q5_K_M` + `taef2` | 4 | 1024² | **34.90 s** |
| `klein2 --i8` | + sm_61 INT8 GEMM | 4 | 512² | **4.92 s** |
| `z --i8` | Z-Image-Turbo `Q4_K` | 6 | 512² | **5.62 s** |
| `anima --i8` | Anima Turbo v1.2b `Q8_0` | 8 | 512² | **2.68 s** |
| `z` | Z-Image-Turbo `Q4_K` | 8 | 1024² | 88.76 s |
| `z-ctrl --tae` | + ControlNet Union 2.1 Lite | 8 | 1024² | 103.92 s |
| `turbo` | Qwen-Image-2.1-Turbo `AD-Q4_K` | 8 | 1024² | 117.98 s |
| `klein --tae` | FLUX.3 Klein + easycache | 16 | 1024² | 86.28 s |
| `anima --tae` | Anima Turbo v1.2b `Q8_0` | 10 | 1024² | 40.14 s |

`--i8` sets `--linear-type dit=i8`; it is auto-enabled for most profiles. The
first `--i8` run is 4–7× slower while `w_requant` reads the checkpoint from LUKS;
stage models on NVMe. `--tae` uses the profile's Tiny AutoEncoder.

`--force-mmq` is **not** a launcher flag. `mmq_y=96` is an ASR W3.2 idea, not TTI.

## TTV / I2V profiles (`scripts/run-vid.sh`)

TTV still uses the **stock** `sd.cpp/build-cuda` build: no sm_61 INT8 kernels.
Do not compare these timings to TTI `--i8`.

| Profile | Mode | Frames / size | Steps | Total |
|---|---|---|---:|---:|
| `fast-tae` | I2V | 33f, 640×384, 16 fps | 3 | **16.17 s** |
| `fast` | T2V | 33f, 640×384, 16 fps | 3 | 137.78 s |
| `fast-tae --smooth` | T2V | 33f → 63f, 32 fps | 3 | 28.41 s |
| `vace-fast` | T2V | 49f, 640×384, 16 fps | 6 | 162.41 s |
| `upscale --mp4` | RelayVSR x2 | 640×384 → 1280×768 | — | 57.21 s |

Not measured yet: `fast-tae-hd`, `hd`, `vace` (20 steps), `wan13b-i2v`.
`vace-fast` showed overexposure on some frames; prefer `vace` for clean output.

To try the sm_61 kernels on video, set
`TTI_BIN_DIR=$HOME/apps/TTI/sd.cpp-sm61/build-sm61/bin` and add `--i8`; this is
not yet benchmarked.

## VRAM

`run-tti.sh` enforces a 6,500 MiB free threshold. `vace-fast` and the VACE
context encoder require `--vae-tiling --temporal-tiling` on 8 GB; the launcher
already passes them for that profile. Stop `sd-server` before starting an LLM.

## Thermal

The card is 130 W capped and the fan is root-locked. 1024² varies 57–90 s for the
same workload; use 512² for A/B. See [`HARDWARE.md`](HARDWARE.md).
