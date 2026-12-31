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
machine's `~/cuda-12.8` is stripped of `libnvrtc`/`libcurand`; keep the
CUDA 12 pip symlinks in a project-local dir (not in `~/cuda-12.8/lib`, to
avoid poisoning other CUDA 12.8 builds with 12.6 libraries):

```bash
mkdir -p ~/apps/amafloat/.cuda12-libs
ln -sf ~/.local/lib/python3.13/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12 ~/apps/amafloat/.cuda12-libs/libnvrtc.so
ln -sf ~/.local/lib/python3.13/site-packages/nvidia/curand/lib/libcurand.so.10 ~/apps/amafloat/.cuda12-libs/libcurand.so

# LIBRARY_PATH reaches the linker without changing Cargo's RUSTFLAGS fingerprint
# (RUSTFLAGS would recompile candle-kernels and every dependency).
export LIBRARY_PATH="$HOME/apps/amafloat/.cuda12-libs"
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
  is slightly slower than BF16 there. `--spec` is prompt-lookup drafting:
  the big win is on the repetitive 30× prompt; on a non-repetitive prompt
  there are no draft hits and it runs at plain decode speed, still
  bit-identical.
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
- Static PTX is nearly identical between `mega_hz_sw` and `mega_hz2_sw`
  (whole file: 718 `shf`, 270 `prmt`, 996 `ld.shared`; inside `mega_step`:
  429 `shf`, 232 `prmt`, 339 `ld.shared`, 80 B stack, 20/16 B spills; HZ2
  only +4 `ld.global.nc`, +19 branches), so the HZ2 penalty is not
  instruction count: it points to the paired-stream memory pattern
  (forward/backward columns) or shared-LUT access/bank behaviour on GP104.
  `mega_hz2_sw` has 1,328 B static smem vs 3,888 B for `mega_hz_sw` (v1
  template LUTs, 7 copies), both still 2 blocks/SM.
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

### Stability on a non-repetitive prompt (2026-12-31)

Prompt: explain binary search + Python function + example calls (49 tokens on
Qwen3-0.6B, 46 on LFM3-1.7B), `--ctx 4096 --max-tokens 256 --ignore-eos`.

| Model | Runs compared | Result |
|---|---|---|
| Qwen3-0.6B | BF16, HZ2, HZ1, HZ1 repeat, HZ2+`--kvz`, HZ1+`--kvz`, HZ2+`--spec`, HZ1+`--spec` | **same sha256** (`d171eb64…`) |
| Qwen3-0.6B | `AMAF_PREFILL=0` | different sha256 (expected: different prefill numerics) |
| LFM3-1.7B | BF16, HZ2, HZ1, HZ1 repeat, HZ1+`--kvz` | **same sha256** (`59de3986…`) |
| LFM3-1.7B | `AMAF_PREFILL=0` | different sha256 (expected) |

So bit-exactness is not an artefact of the repetitive prompt, and repeat runs
show no race in the Pascal grid barrier.

### Per-op profile (`amafloat-run --profile`, LFM3-1.7B HZ1, ms/token)

| Op | Calls | HZ1 | HZ2 | BF16 |
|---|---:|---:|---:|---:|
| `mlp.gate_up` | 24 | **5.717** | 6.898 | 6.511 |
| `mlp.down` | 24 | **3.035** | 3.406 | 3.566 |
| `lm_head` | 1 | **1.948** | 2.296 | 2.127 |
| `conv.in_proj` | 12 | **1.290** | 1.441 | 1.394 |
| `attn.in_proj` | 11 | 0.746 | 0.752 | 0.727 |
| `conv.out_proj` | 13 | 0.562 | 0.548 | 0.559 |
| `attn.o_proj` | 11 | 0.476 | 0.465 | 0.477 |
| `attn` | 11 | 0.379 | 0.367 | 0.380 |
| `in_proj` (embed) | 1 | 0.123 | 0.133 | 0.117 |
| `conv` | 13 | 0.094 | 0.089 | 0.118 |
| **total** | | **14.370** | **16.396** | **15.976** |

HZ1 wins on every weight GEMV; the largest gap is `mlp.gate_up`
(`-1.18 ms` vs HZ2, `-0.79 ms` vs BF16). Attention/conv non-GEMV ops are
identical across layouts.

### Free knobs (no rebuild)

`AMAF_HZ_GPS` changes the slice count (`load.rs:171`). `AMAF_HZ_SPLIT` does
nothing on LFM3 (`split_ops=0`): split-K only triggers when row groups <
warps (`fast.rs:split_slices`), and LFM3's 512-row-group matrices already
exceed the 320 warps of the GTX 1080.

| Run (LFM3, 99 tok) | Decode |
|---|---:|
| HZ1 default (GPS 16) | 69.5–69.7 tok/s |
| HZ1 `AMAF_HZ_GPS=4` | **71.4–71.5 tok/s** (+2.8 %) |
| HZ1 GPS 2 / 6 / 8 / 12 / 24 | 70.8 / 71.1 / 70.9 / 69.8 / 68.7 |
| HZ2 default | 60.8–61.0 tok/s |
| HZ2 `AMAF_HZ_GPS=4` | 65.2 tok/s (+7 %) |
| Qwen3-0.6B HZ1 GPS 4 vs 16 | 138.1 vs 138.4 (flat) |
| Qwen3-0.6B HZ2 GPS 4 vs 16 | 139.1 vs 135.4 (+2.7 %) |
| Qwen3.5-0.8B HZ1 GPS 4 vs 16 | 128.1 vs 130.3 (−1.7 %) |
| Qwen3.5-0.8B HZ2 GPS 4 vs 16 | 128.9 vs 123.6 (+4.4 %) |

GPS 4 helps LFM3 HZ1 and HZ2 on the small models, but slightly hurts
Qwen3.5-0.8B HZ1: not a universal default. LFM3 HZ1 GPS sweep:
1 = 69.93, 2 = 70.81, 4 = 71.43, 6 = 71.07, 8 = 70.92, 12 = 69.78,
16 = 69.47, 24 = 68.70 tok/s (plateau at 4).

### Micro-pass: `u32` LUT, prescaled `wi`, `__ldg` (2026-12-31)

Tested via `AMAF_MEGA_PTX` (PTX compiled with `nvcc -arch=sm_60 -DHZ -DSW`
plus the `uncached_loads` rewrite), `AMAF_HZ2=0`, LFM3-1.7B, 100 tok,
identical output sha256 (`db804649…`) for every variant:

| Variant | Regs / stack / spills | static smem | Decode |
|---|---|---:|---:|
| base (`mega_hz_sw`) | 128 / 80 B / 20·16 B | 3,888 B | 69.61–69.65 tok/s |
| V1: shared `u32 hz1_lut[256]` | 128 / 80 B / 20·16 B | 1,328 B | 69.40–69.48 tok/s |
| V2: V1 + prescaled `t.wi += 128` | 128 / 80 B / 20·16 B | 1,328 B | 69.47 tok/s |
| V3: V2 + `__ldg` on `w1`/`w2`/`inv_freq` | 128 / 80 B / 20·16 B | 1,328 B | 68.93 tok/s |

`--profile` on V1 is identical to base (`mlp.gate_up` 5.715 vs 5.717 ms,
`lm_head` 1.945 vs 1.948 ms, total 14.363 vs 14.370 ms). So the `u16` LUT
bank-sharing was not the bottleneck; no speed gain to keep. The `u32`
experiment still confirms the `mega_hz_sw` static smem can drop from 3,888 B
(7 template copies of `lut[256]`) to ~816 B by sharing the existing `u16`
table at module scope like `hz2_lut` — worth keeping in PR #1 for smem
headroom, with no index-math change.

The 4× `st.local.f32` in `mega_hz_sw` PTX are at `mega.cu:1418` inside the
`if (op.sp)` split-K branch (not executed: `split_ops=0`); the remaining
20/16 B spills are in `logits_tail`. `hz_half` itself has no local memory.

### Upstream PR notes

- `--parallel` with HZ1 works (`amafloat-serve --parallel 2 --hz` with
  `AMAF_HZ2=0`, two concurrent requests answered). `spec_build(2)` has no
  `mega_hz*_spec2` build and falls back to the 4-token `mega_hz_sw_spec`;
  no crash. Adding `mega_hz_spec2` builds is still a nice-to-have for PR #1.
- `LiquidAI/LFM3-1.7B` `rope_type: "proportional"` is only a config label:
  the numbers (`partial_rotary_factor: 0.5`, `rope_theta: 1e6`) match the
  AmaFloat config, and `lfm3()` already implements the proportional
  formula (first `partial_rotary_factor` pairs, exponent over full
  `head_dim`). Allowing `"proportional"` next to `"default"` in
  `llama.rs:lfm3()` is a one-word upstream fix.
- Rebuild with the project-local `.cuda12-libs` dir: `LIBRARY_PATH` reaches
  the linker without changing Cargo's fingerprint, so `cargo build --release
  -p amafloat-cli -p amafloat-engine` succeeded without recompiling
  `candle-kernels`; `RUSTFLAGS=-L ...` also links but invalidates all deps.

### PR #1 local validation (branch `feat/pascal-hz1-lfm3-rope`, commit `6501dc4`)

Changes: `fast/load.rs` defaults `hz2` to `cap >= 70` (`AMAF_HZ2=1/0`
overrides), `llama.rs:lfm3()` accepts `rope_type: "proportional"`,
`mega.cu` shares one `u16 hz1_lut[256]` for HZ1 (`gemv_hz` and `gemv_hz_t`).
`ptxas -arch=sm_61`: `mega_hz_sw` static smem **3,888 → 816 B**, 128 regs,
2 blocks/SM, same 20/16 B spills. Published upstream: Issue
[#52](https://github.com/AmaLS367/AmaFloat/issues/52) and PR
[#53](https://github.com/AmaLS367/AmaFloat/pull/53) (branch
`KGoldenboy:feat/pascal-hz1-lfm3-rope`).

- Direct load of `models/lfm3-1.7b-bf16` with its real
  `rope_type: proportional` config, `--hz` default on Pascal: selects
  `mega_hz_sw` (static 816 B), 70.06 tok/s on the non-repetitive 256-token
  prompt, sha256 `59de3986…` (same as BF16/HZ1 before); repetitive prompt
  99 tok = **69.84 tok/s**.
- `AMAF_HZ2=1`: selects `mega_hz2_sw`, same sha256 `59de3986…`, 61.02 tok/s
  non-repetitive / **61.09 tok/s** repetitive.
- `amafloat-serve --parallel 2 --hz` (default HZ1): two concurrent requests
  answered OK, `mega_hz` static 784 B.
- `cargo test -p amafloat-core -p amafloat-cli -p amafloat-gpu --release`:
  all pass. `cargo test -p amafloat-engine --no-default-features`: 60 pass,
  1 failure `grammar::tests::json_schema` — the last assertion needs
  `models/muse-glimmer-tok/tokenizer.json`, absent locally (pre-existing
  fixture, unrelated).
- `cargo clippy -p amafloat-engine --no-default-features -- -D warnings` and
  `cargo clippy -p amafloat-engine -- -D warnings`: both pass.
- `mega_sw` (BF16) stays at **304 B** static smem (the unused `hz1_lut` is
  dropped by nvcc in non-`HZ` builds); `mega` 272 B, `mega_dory` 240 B.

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
