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
| `turbo` | Qwen-Image-2.1-Turbo `AD-Q4_K` + `spectrum` | 8 | 512² / 1024² | **12.12 s** (512²) / **47.99 s** (1024²) |
| `klein` | FLUX.3 Klein + `spectrum` | 12 | 512² / 1024² | **10.52 s** (512²) / **41.73 s** (1024²) |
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

## TTV / I2V — sm_61 kernels (2026-12-11)

TTV uses `sd.cpp-sm61/build-sm61/bin` by default (`TTV_BIN_DIR` overrides) and
exports `SD_SM61_FA2=1`. The stock build remains the rollback.

| Profile | Mode | Frames / size | Total |
|---|---|---|---:|
| `fast` | T2V | 33f, 640×384 | **53 s** (Winograd VAE; 84–97 s before) |
| `fast-tae` | I2V | 33f, 640×384 | **14–15 s** raw / **12 s** `--i8` |
| `hd` | T2V | 17f, 832×480 | **36.7 s** |
| `vace` | T2V | 17f, 640×384 | **205 s** raw / **178 s** `--i8` |
| `vace-fast` | T2V | 17f, 640×384 | **30 s** (`lcm` + Self-Forcing sigmas) |
| `vace-fast` | T2V | 49f, 640×384 | **63.5 s** (`--i8`, FA2) |
| `upscale` | RelayVSR x2 | 33f, 640×384 → 1280×768 | **27 s** (window 17) |

Key changes:

- **FA2 Pascal INT8** (`fattn-sm61-i8.cuh`, Bq=32/Bk=64): `flash_attn` ×2.10 on
  49f, ×2.50 on 33f; 121 regs / 0 spill at D=128. Opt-in `SD_SM61_FA2=1`;
  rollback `SD_DISABLE_SM61_FA2=1`.
- **Winograd Conv3D/Conv2D**: VAE 33f 70.8 → 38.7 s, Conv3D 48.3 → 16.1 s;
  PSNR 56.17 dB / SSIM 0.99950. `SD_DISABLE_SM61_WINOGRAD=1` rolls back.
- **`vace-fast` 49f**: `--vae-tiling --temporal-tiling` is now default for Wan
  2.1 with TAE (OOM fix); `--no-vae-tiling` opts out.
- **RIFE**: `detect_rife_gpu()` picks the GTX 1080 (`-g 1`), JPEG intermediates,
  `-j 2:2:4`; 17 frames 1280×768 10.06 → 2.56 s.
- **RelayVSR**: `window_size=17` (3→2 windows on 33f), direct `.mp4` path,
  `-fps_mode cfr`.

`fast`/`fast-tae --i8` is **opt-in** for TTV (SSIM 0.66 vs raw); `vace --i8` is
default. TTI keeps the stock FA2 kernel (8-step accumulation artifacts).

## TTI — Ideogram 4.6 Dev (opt-in, `sd.cpp-sm61-head` + `--i8`)

`run_tti.sh ideogram` defaults to `$TTI_DIR/sd.cpp-sm61-head/build-sm61`
(`leejet/stable-diffusion.cpp` `bb5af6a` + `sm_61` Winograd/dp4a patches,
falling back to `sd.cpp-ideogram46`), `--linear-type dit=i8`, `--cache-mode
spectrum`, and a Qwen3-VL-8B text encoder on CPU.

| Run | 512² A/B/B/A | 1024² | VRAM |
|---|---:|---:|---:|
| `sd.cpp-sm61-head` `--i8` + `spectrum` | **18.58 s** (−23.3 %) | **85.86 s** (`SSIM 0.9738`) | **6,083 MiB** |
| `sd.cpp-sm61-head` raw + `spectrum` | 22.56 s (−6.8 %; VAE 1.19 s) | — | 5,379 MiB (512²) |
| `sd.cpp-ideogram46` (`9e2415c`) + `spectrum` | 24.22 s (VAE 2.73 s) | 111.85 s (122 s prev.) | 5,921 MiB |

`--no-cache` disables `spectrum` and `TTI_DISABLE_I8=1` disables `--i8`.
1024² default; `serve ideogram` and `--warm` are supported.

## TTV — `wan13b-i2v-fast` (2026-12-15)

`run_vid.sh wan13b-i2v-fast -i img.png "prompt"` runs Wan2.1-Fun-1.3B-InP with
the local `Wan2.1_T2V_1.3B_SelfForcing_DMD-FP16-LoRA-Rank32` LoRA (4 steps `lcm`,
Self-Forcing sigmas, `taew2_1`): 25 frames at `640×384` in **26.51 s**
(sampling `18.70 s`, peak `3,697 MiB` VRAM, `0.000 %` clipping `>=250`).
