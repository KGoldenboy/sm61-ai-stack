# Patches

Local changes on top of upstream commits. Apply as plain unified diffs; each
directory has a `BASE_COMMIT.txt` where relevant. No author names or emails.

| Component | Upstream | Base | Patch |
|---|---|---|---|
| llama.cpp | `ggml-org/llama.cpp` | `patches/llama-qwen4/BASE_COMMIT.txt` | `0001-spark-dspark-aion.patch` (old-GGUF DSpark compat only; Aion and main DSpark are upstream), `0002-fattn-d72-sm61.patch` (OCR) |
| Extensa | `dialectmaterial/extensa` | `4fd5ecf` (P0), then `5828bbc` (P1–P4) | `0001-p0-hardening.patch`, `0002-p1-p4-perf.patch`, `0003-p5a-negative.patch` |
| parakeet.cpp | `mudler/parakeet.cpp` | `2eac2e7` | `0000-ggml-cuda-dispatch-profile.patch` (inside `third_party/ggml`), `0001-fused-conformer.patch`, `0002-coop-tdt-batch.patch`, `0003-bench-tests.patch` |
| audio.cpp | `0xShug0/audio.cpp` | `5b1cd7d` | `0001-reverb-wave2.patch` |
| sd.cpp | `leejet/stable-diffusion.cpp` | `f036d77` | `ttv-cumulative.patch` + `ttv-ggml-cumulative.patch` (TTI + TTV: sm_61 int8 GEMM, Winograd 3D/2D, FA2 INT8). `0001..0004` are the earlier granular TTI-only series, kept for reference; `0003` is a reference submodule bump. |
| Kindi (optional) | `ahtx/kindi` | `patches/kindi/BASE_COMMIT.txt` | `pascal-v0.9.patch` + `0001-run-kindi-16k.patch` |

## Historical patches

`patches/historical/strata-qwen4` and `patches/historical/polystrata` were removed:
- Strata `v0.2.29` ships the sm_61 code.
- PolyStrata `main` has native `--ple-gguf` (PR #496).

The Aion and main Spark2.5 DSpark hunks were dropped from
`patches/llama-qwen4/0001-spark-dspark-aion.patch` (already upstream). It now keeps
only the old-GGUF DSpark SWA/mask compatibility hunks, based on upstream HEAD
`patches/llama-qwen4/BASE_COMMIT.txt`.

## Apply order

```bash
# Extensa (rebased on ec6aa0a before submitting)
git -C ~/apps/extensa apply patches/extensa/0001-p0-hardening.patch
git -C ~/apps/extensa apply patches/extensa/0002-p1-p4-perf.patch
git -C ~/apps/extensa apply patches/extensa/0003-p5a-negative.patch

# parakeet.cpp
git -C ~/apps/ASR/parakeet.cpp/third_party/ggml apply patches/parakeet/0000-*.patch
git -C ~/apps/ASR/parakeet.cpp apply patches/parakeet/0001-*.patch
git -C ~/apps/ASR/parakeet.cpp apply patches/parakeet/0002-*.patch
git -C ~/apps/ASR/parakeet.cpp apply patches/parakeet/0003-*.patch

# sd.cpp
git -C ~/apps/TTI/sd.cpp-sm61 submodule update --init ggml
git -C ~/apps/TTI/sd.cpp-sm61 apply patches/sd.cpp/ttv-cumulative.patch
git -C ~/apps/TTI/sd.cpp-sm61/ggml apply patches/sd.cpp/ttv-ggml-cumulative.patch
```

If a patch no longer applies, the upstream tree moved; rebase it manually and
keep the intent. Do not blind-apply old patches.

Before running `scripts/build-all.sh`, check that `~/apps/llama-qwen4` has no
uncommitted changes: `patches/llama-qwen4/BASE_COMMIT.txt` now points at
upstream HEAD `80d05b1e`, while the local checkout may still hold `0002`.
