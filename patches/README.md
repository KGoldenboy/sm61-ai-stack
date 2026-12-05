# Patches

Local changes on top of upstream commits. Apply as plain unified diffs:

| Component | Upstream | Base | Patch |
|---|---|---|---|
| llama.cpp | `ggml-org/llama.cpp` | `patches/llama-qwen4/BASE_COMMIT.txt` | `0001-spark-dspark-aion.patch` |
| Strata | `Niko1221/Strata` | `patches/strata-qwen4/BASE_COMMIT.txt` | `qwen4-sm61.patch` |
| PolyStrata | `simplexai-labs/PolyStrata` | `patches/polystrata/BASE_COMMIT.txt` | `0001-ple-gguf-shard.patch` |
| Kindi | `ahtx/kindi` | `patches/kindi/BASE_COMMIT.txt` | `pascal-v0.9.patch` + `0001-run-kindi-16k.patch` |

These are **diffs only** (no author names/emails). If a patch no longer applies,
the upstream tree moved; rebase it manually and keep the intent.
