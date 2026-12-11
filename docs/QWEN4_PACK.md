# Qwen4 pack / profile / drafters

Strata and PolyStrata consume the Qwen4 GGUF plus derived artifacts. The large
artifacts are not in Git; regenerate them from the model.

The production model is now `benthecarman/Qwen4-35B-A3B-uncensored-GGUF`
(`IQ4_XS`). The directory name `obliteratus/` is kept only for path stability;
it no longer contains the old Obliteratus release.

## Layout

```text
$QWEN4_ROOT/
├── qwen4-engram-ple-iq4.gguf
├── mtp-rt-q4/
├── dflash2-qwen4/
└── obliteratus/
    ├── qwen4-obliteratus-trunk40.gguf
    ├── pack-trunk40/
    ├── expert-profile.bin
    └── poly-expert-profile.bin
```

## Source and trunk

```bash
hf download benthecarman/Qwen4-35B-A3B-uncensored-GGUF \
  Qwen4-35B-A3B-uncensored-IQ4_XS.gguf --local-dir $HOME/qwen4-staging
cd $HOME/qwen4-staging
python3 "$HOME/apps/strata-qwen4-0177/terminal/tools/qwen4_split_gguf.py" \
  --gguf Qwen4-35B-A3B-uncensored-IQ4_XS.gguf \
  --out  qwen4-obliteratus-trunk40.gguf
```

The full GGUF is 32,556,794,656 bytes (`30.31 GiB`). The trunk view is
20,537,335,648 bytes (`19.13 GiB`), `block_count=40`, without `blk.40.*` and
without `per_layer_token_embd.weight`.

## Pack

```bash
cd "$HOME/apps/strata-qwen4-0177"
python3 terminal/tools/iq_pack.py \
  --gguf "$QWEN4_ROOT/obliteratus/qwen4-obliteratus-trunk40.gguf" \
  --out  "$QWEN4_ROOT/obliteratus/pack-trunk40" \
  --compat-bf16
```

The current pack contains `compat-bf16.json`, `index.txt`, `native_experts.txt`,
`tokenizer/` and the expert blobs (~750 MB). If the GGUF already has native
experts, `--compat-bf16` is only needed for ordinary Qwen4Exp projections.

## Expert profiles

The previous 40x256 profiles are copied as a warm start and the engine rewrites
them on exit (`--expert-profile-save` for Strata; PolyStrata writes its own).

To build a fresh neutral profile instead:

```bash
cd "$HOME/apps/strata-qwen4-0177"
python3 terminal/tools/make_profile.py --no-base \
  --n-layer 40 --n-expert 256 \
  --out "$QWEN4_ROOT/obliteratus/expert-profile.bin"
```

The PolyStrata profile (`poly-expert-profile.bin`) is produced by its own run.

## MTP

The existing `mtp-rt-q4` is compatible (the MTP head is not modified by the
de-censure). The optional 2026-12-07 MTP sidecar:

```bash
cd "$HOME/apps/strata-qwen4-0177"
python3 terminal/tools/mtp_qwen4_rt.py \
  --gguf "$QWEN4_ROOT/mtp-Qwen4-35B-A3B-uncensored-Q4_0.gguf" \
  --experts q4_0 \
  --out "$QWEN4_ROOT/mtp-rt-q4-benthecarman"
```

A/B it against `mtp-rt-q4` before switching the config.

## DFlash2

The current drafter is the RadixArk/Qwen4 checkpoint; it is unchanged by the
de-censure and remains compatible:

```bash
cd "$HOME/apps/strata-qwen4-0177"
python3 terminal/tools/dflash2_pack.py \
  "$QWEN4_ROOT/extensa/qwen4-35b-a3b-dflash2/model.safetensors" \
  "$QWEN4_ROOT/extensa/qwen4-35b-a3b-dflash2/config.json" \
  "$QWEN4_ROOT/dflash2-qwen4" --q4_0
```

## PLE

`qwen4-engram-ple-iq4.gguf` is passed as `--ple-gguf`; it is a separate
one-tensor GGUF (`10.73 GiB`, `IQ4_NL`). The existing file was verified
byte-identical to the benthecarman IQ4_XS PLE on sampled windows, so it is
reused unchanged. Keep it outside Git and verify its source in `MODELS.md`.

## Verify

```bash
./scripts/run_qwen4.sh --help
./scripts/run_polystrata_qwen4.sh --help
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
```

The historical 24K validation numbers (23,861 prompt tokens, 2,315 expert
slots, 354.6 tok/s prefill, 31.5 tok/s decode, 7,849 MiB peak) were measured on
the old Obliteratus trunk. Re-measure on the benthecarman trunk before updating
the tables.

## Expert type repack (Q3_K postmortem)

`tools/repack_experts_type.py` requantizes routed gate/up experts **in place**
to a shorter block type (Q3_K 110 B inside IQ4_XS 136 B), patching only the
tensor type. Regenerate the pack with `iq_pack.py --compat-bf16` afterwards.

Q3_K was **rejected by measurement**: decode 47.6 → 20.0 tok/s @4K because the
generic CPU `vec_dot` runs at 5.2 GB/s vs 15.0 on the IQ4_XS path. The tool is
still valid for a future **IQ3_XXS/IQ3_S** repack, which uses the fast
`iq256/iq512` kernels (requires the llama.cpp quantize toolchain + imatrix).
