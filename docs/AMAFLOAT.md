# AmaFloat on Pascal (`sm_61`) — LFM3-1.7B validation

Tested **2026-12-31** on the GTX 1080 8 GB (`sm_61`, driver `580.196.11`,
CUDA 12.8, 130 W, idle GPU 3 MiB). Upstream:
[`AmaLS367/AmaFloat`](https://github.com/AmaLS367/AmaFloat), Apache-2.0,
pin `e0a1452` (`v0.3.0`, Pascal `sm_60` PTX build).

**Verdict:** the Pascal build works on a real GTX 1080 and is **bit-exact**
against BF16, but it is **not a daily driver** here: lossless BF16 is
10.76 bits/weight vs ~4–5 bpw for the `dp4a` 4-bit stack, so it is slower and
holds fewer models in 8 GB. Keep it as a **BF16 reference / archive** tool
and as a candidate upstream Pascal report.

## Build (`sm_60` PTX with CUDA 12.8)

CUDA 13 dropped `sm_60`; `/opt/cuda` is 13.1, so use `~/cuda-12.8` and the
conda GCC 14 (`~/.conda/envs/sdbuild`) like the other engines. This
machine's `~/cuda-12.8` is stripped of `libnvrtc`/`libcurand`; symlink the
CUDA 12 pip libraries before building (runtime also needs them on
`LD_LIBRARY_PATH`):

```bash
ln -sf ~/.local/lib/python3.13/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12 ~/cuda-12.8/lib/libnvrtc.so
ln -sf ~/.local/lib/python3.13/site-packages/nvidia/curand/lib/libcurand.so.10 ~/cuda-12.8/lib/libcurand.so

export CUDA_ROOT=$HOME/cuda-12.8 CUDA_PATH=$HOME/cuda-12.8
export AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12080
export CC=$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-gcc
export CXX=$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-g++
export NVCC_CCBIN=$CXX
export PATH=$CUDA_ROOT/bin:$HOME/.conda/envs/sdbuild/bin:$PATH
cargo build --release -p amafloat-cli -p amafloat-engine
```

Runtime wrapper (the binaries link `libcublas.so.12` from CUDA 12.8 and
`libnvrtc`/`libcurand` from the pip dirs):

```bash
export LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64:$HOME/.local/lib/python3.13/site-packages/nvidia/cuda_nvrtc/lib:$HOME/.local/lib/python3.13/site-packages/nvidia/curand/lib
```

## Model and config caveat

- `AmaLS367/LFM3-1.7B-AmaFloat`: `model.amaf` `2.325 GB` (67.23 % of the
  `3.458 GB` BF16, 286 tensors, `bf16_hi_huff`, 10.756 bits/weight).
- `LiquidAI/LFM3-1.7B` BF16: `3.458 GB`. Its current `config.json` uses
  `rope_type: "proportional"`, which AmaFloat `0.3.0` rejects
  (`LFM3 full_attention: only default RoPE`). Use the AmaFloat repo's
  `config.json`/tokenizer and pass the BF16 file via `--weights` for the
  baseline:
  `--model models/lfm3-1.7b-amaf --weights models/lfm3-1.7b-bf16/model.safetensors`.

## Results — LFM3-1.7B, prompt 271 tokens, 99 decoded, `--ctx 1024`

A/B/B/A, idle GPU, temperature 0 / greedy, same binary
(`target/release/amafloat-run`).

| Run | Load | Prefill | Decode | Peak VRAM | Output |
|---|---:|---:|---:|---:|---|
| BF16 | 2.63–2.71 s | 960.9–963.5 tok/s | **62.50–62.51 tok/s** | 3,542 MiB | reference |
| `--hz` (HZ2 default) | 5.26–5.38 s | 639.0–639.3 tok/s | 60.96–60.99 tok/s | **2,646 MiB** | identical |
| `--hz` + `AMAF_HZ2=0` (HZ v1) | 12.69 s | 628.1–628.5 tok/s | **69.68–69.79 tok/s** | 2,678 MiB | identical |
| `--hz --kvz` | 17.06 s | 637.2 tok/s | 57.72 tok/s | 2,648 MiB | identical |
| `--hz` + `AMAF_PREFILL=0` | 5.31 s | 71.5 tok/s | 61.01 tok/s | 2,412 MiB | identical |
| `--hz --spec` | 5.43 s | 644.1 tok/s | 61.07 tok/s | 2,646 MiB | not supported for LFM3 (falls back) |

- Output text is byte-identical across all runs (sha256 of the 621-byte
  output: `db8046495076e015fd837bd76a0937444d9663359d6187d129c52c0fd24e4d14`).
- **HZ v1 is 14 % faster than the default HZ2 layout on Pascal**
  (`69.7` vs `61.0 tok/s`, same bits, `+32 MiB` VRAM): `AMAF_HZ2=0` is the
  Pascal workaround until the HZ2 decoder is tuned for `sm_60`.
- Batched prefill **works** on Pascal (the docs ask for a report; no
  "batched prefill off" message). `--kvz` is lossless but ~5 % slower here.

## Cross-check: Qwen3-0.6B and Qwen3.5-0.8B (same prompt, ctx 1024)

| Model | Run | Prefill | Decode | Peak VRAM | Output |
|---|---|---:|---:|---:|---|
| Qwen3-0.6B BF16 | plain | 2,676 tok/s | 143.23 tok/s | 1,430 MiB | reference |
| Qwen3-0.6B | `--hz` (HZ2) | 1,785 tok/s | 136.78 tok/s | 1,142 MiB | identical |
| Qwen3-0.6B | `--hz` + `AMAF_HZ2=0` | 1,920 tok/s | 139.86 tok/s | 1,174 MiB | identical |
| Qwen3-0.6B | `--hz --spec` (HZ2) | 1,926 tok/s | **267.48 tok/s** | 1,176 MiB | identical |
| Qwen3-0.6B | `--hz --spec` + `AMAF_HZ2=0` | 1,813–1,913 tok/s | **272.7–273.9 tok/s** | 1,176 MiB | identical |
| Qwen3-0.6B | `--hz` `AMAF_PREFILL=0` | 171.3 tok/s | 137.17 tok/s | 1,036 MiB | identical |
| Qwen3.5-0.8B BF16 | plain | 2,016 tok/s | 129.01 tok/s | 1,750 MiB | reference |
| Qwen3.5-0.8B | `--hz` (HZ2) | 1,469 tok/s | 124.51 tok/s | 1,366 MiB | identical |
| Qwen3.5-0.8B | `--hz` + `AMAF_HZ2=0` | 1,468 tok/s | **131.41 tok/s** | 1,398 MiB | identical |

- `--spec` **works** on Pascal with Qwen3-0.6B (x1.87 over HZ2 plain, x1.91
  over BF16) and stays bit-identical; HZ1 is also slightly faster with
  `--spec`. The tiny 0.6B model is ALU-bound as upstream predicts, so `--hz`
  is slightly slower than BF16 there.
- `--no-mega --hz` is rejected before loading (`--hz on BF16 needs the
  megakernel`), so `AMAF_HZ2` does not apply to the `hgemv.cu` path.

## Diagnostic (`ptxas` on the `sm_61` JIT)

- `mega_step` uses **128 registers** (2 blocks/SM = 40 blocks, 25 % occupancy)
  with 80 B stack, 20 B spill stores / 16 B spill loads for `mega_hz2_sw`
  (and `mega_hz_sw`). Forcing `SPEC_MINB=3` (80 regs) explodes to 812 B spill
  stores / 1,772 B spill loads — not the free win.
- **0 FP16 instructions** in all builds: the `sm_60`/`sm_61` FP16 fear does
  not apply here.
- The Huffman decoder uses **32-bit** `hi/lo` buffers and 32-bit funnel
  shifts, not `uint64_t`; only the grid barrier uses 64-bit.
- Weight/stream/LUT loads already use `__ldg` (`ld.global.nc`); `ld.global.cg`
  (1,295 in `mega_hz2_sw`) is mostly activations/KV/attention, intentionally
  bypassing stale L1. `uncached_loads()` only rewrites `mega.cu` PTX, not the
  weights path. `hgemv.cu` is the `--no-mega`/graph path, not the megakernel
  decoder (`gemv_hz`/`hz_half` in `mega.cu`).
- Static PTX of `mega_step` is nearly identical between `mega_hz_sw` and
  `mega_hz2_sw` (both: 718 `shf`, 270 `prmt`, 996 `ld.shared`, 80 B stack,
  20/16 B spills; HZ2 only +4 `ld.global.nc`, +19 branches), so the HZ2
  penalty is not instruction count: it points to the paired-stream memory
  pattern (forward/backward columns) or shared-LUT access/bank behaviour on
  GP104. `mega_hz2_sw` has 1,328 B static smem vs 3,888 B for `mega_hz_sw`
  (v1 template LUTs), both still 2 blocks/SM.
- `--hz` prefill is ~27–35 % slower than BF16 on all three models (271-token
  prompt): the prefill path unpacks/uses `pf_*`/cuBLAS staging rather than
  the megakernel GEMV.

### SASS `sm_61` and 400-token confirmation (2026-12-31)

`~/cuda-12.8/bin` has no `cuobjdump`; Triton's bundled
`~/.local/lib/python3.13/site-packages/triton/backends/nvidia/bin/{cuobjdump,nvdisasm}`
(Jan 2025, CUDA 12.x) disassembles the `ptxas` 12.8 `sm_61` cubins.
`mega_step` SASS is also nearly identical:

| Opcode (`mega_step`) | HZ1 | HZ2 |
|---|---:|---:|
| `LDS` | 513 | 513 |
| `SHF` | 556 | 556 |
| `PRMT` | 243 | 243 |
| `FFMA` / `FMUL` | 1,502 / 907 | 1,502 / 907 |
| `LDG.E.CI` | 385 | 345 |
| `LDG.E.CG` | 915 | 915 |
| `BRA` | 505 | 514 |

Whole-file `LDG.E.CI|CG`: 2,182 (HZ1) vs 2,045 (HZ2). So the static SASS
does not explain the 14 % either: it is dynamic memory behaviour (paired
forward/backward streams) or LUT bank conflicts. All three models are far
larger than the 2 MiB L2 (1.1–2.3 GB weights), so the smaller % gain on 0.6B
is dilution by fixed per-token work, not L2 residency.

400-token run on LFM3-1.7B (same 271-token prompt, ctx 1024): HZ2
`60.98 tok/s` (`16.40 ms`), HZ1 `69.54 tok/s` (`14.38 ms`), identical output
sha256; `AMAF_HZ2_ANCHORS=1` changes nothing (HZ2 `60.92`, HZ1 `69.53`).
A true forward-only HZ2 test needs re-encoding the paired layout
(`hgemv2.rs`), not just a decoder switch, so it is not done yet.
- Codec: `amafloat verify` on BF16 vs `.amaf`: `286 tensors bit-identical,
  3.458 GB decoded in 1.81 s (1.91 GB/s)`; fresh `compress` `3.39 s`
  (`1.02 GB/s`), same `2.325 GB` / `67.23 %` and verify `OK`.

## Reproduce

```bash
P="$(printf 'The history of computing began long before electronics. %.0s' {1..30})"
R=./target/release/amafloat-run
$R --model models/lfm3-1.7b-amaf --weights models/lfm3-1.7b-bf16/model.safetensors \
  --ctx 1024 --max-tokens 100 --ignore-eos --prompt "$P"          # BF16
$R --model models/lfm3-1.7b-amaf --weights models/lfm3-1.7b-bf16/model.safetensors \
  --ctx 1024 --max-tokens 100 --ignore-eos --prompt "$P" --hz     # compressed
./target/release/amafloat verify models/lfm3-1.7b-bf16/model.safetensors \
  models/lfm3-1.7b-amaf/model.amaf
```

Upstream "first Pascal report" commands from `docs/older-gpus.md`:
`run`, `run --hz`, `run --hz --spec`, `AMAF_PREFILL=0 run --hz` — all four
pass here (with `--spec` reported as unsupported for LFM3).
