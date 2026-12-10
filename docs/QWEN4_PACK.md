# Qwen4 pack / profile / drafters

Strata and PolyStrata consume the Qwen4 GGUF plus derived artifacts. The large
artifacts are not in Git; regenerate them from the model.

## Layout

```text
$HOME/apps/qwen4-nvme/
├── qwen4-engram-ple-iq4.gguf
├── mtp-rt-q4/
├── dflash2-qwen4/
└── obliteratus/
    ├── qwen4-obliteratus-trunk40.gguf
    ├── pack-trunk40/
    ├── expert-profile.bin
    └── poly-expert-profile.bin
```

## Pack

```bash
cd "$HOME/apps/strata-qwen4"
python3 terminal/tools/iq_pack.py \
  --gguf "$HOME/apps/qwen4-nvme/obliteratus/qwen4-obliteratus-trunk40.gguf" \
  --out  "$HOME/apps/qwen4-nvme/obliteratus/pack-trunk40" \
  --compat-bf16
```

The current pack contains `compat-bf16.json`, `index.txt`, `native_experts.txt`
and the expert blobs. If the GGUF already has native experts, `--compat-bf16`
is only needed for ordinary Qwen4Exp projections.

## Expert profiles

```bash
cd "$HOME/apps/strata-qwen4"
python3 terminal/tools/make_profile.py \
  --n-layer 40 \
  --out "$HOME/apps/qwen4-nvme/obliteratus/expert-profile.bin"
```

The 24K run rewrites the profile on clean exit because the config uses
`--expert-profile-save`. The PolyStrata profile (`poly-expert-profile.bin`) is
produced by its own run.

## MTP

```bash
cd "$HOME/apps/strata-qwen4"
python3 terminal/tools/mtp_pack.py \
  --src "$HOME/apps/qwen4-nvme/mtp-bf16" \
  --experts q4_0 \
  --out "$HOME/apps/qwen4-nvme/mtp-rt-q4"
```

## DFlash2

```bash
cd "$HOME/apps/strata-qwen4"
python3 terminal/tools/dflash2_pack.py \
  "$HOME/apps/qwen4-nvme/dflash2/model.safetensors" \
  "$HOME/apps/qwen4-nvme/dflash2/config.json" \
  "$HOME/apps/qwen4-nvme/dflash2-qwen4" --q4_0
```

## PLE

`qwen4-engram-ple-iq4.gguf` is passed as `--ple-gguf`; it is a separate large
artifact (~11 GB). Keep it outside Git and verify its source in `MODELS.md`.

## Verify

```bash
./scripts/run_qwen4.sh --help
./scripts/run_polystrata_qwen4.sh --help
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
```

The 24K validation used 23,861 prompt tokens, KV grown to 24,576 cells, 2,315
expert slots, 354.6 tok/s prefill and 31.5 tok/s decode at 7,849 MiB peak.

## Expert type repack (Q3_K postmortem)

`tools/repack_experts_type.py` requantizes routed gate/up experts **in place**
to a shorter block type (Q3_K 110 B inside IQ4_XS 136 B), patching only the
tensor type. Regenerate the pack with `iq_pack.py --compat-bf16` afterwards.

Q3_K was **rejected by measurement**: decode 47.6 → 20.0 tok/s @4K because the
generic CPU `vec_dot` runs at 5.2 GB/s vs 15.0 on the IQ4_XS path. The tool is
still valid for a future **IQ3_XXS/IQ3_S** repack, which uses the fast
`iq256/iq512` kernels (requires the llama.cpp quantize toolchain + imatrix).
