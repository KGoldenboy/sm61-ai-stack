# llama.cpp binary audit — 2026-12-28

## Decision

Use **`llama-dflash2`** (`$HOME/apps/llama-dflash2/build/bin/llama-server`, clean upstream `80d05b1`) as the default `run_llama.sh` binary.

The old `llama.cpp-stock` (`f5b4584`) was moved to `_archive/ai-old/llama.cpp-stock` on 2026-12-15. It remains intact as the historical baseline.

## Hardware / conditions

- GPU: GTX 1080 8 GB, `sm_61`, 130 W cap
- OC: Core +100 / Mem +984 active during all runs
- Start state: 3 MiB used, 34 °C, no compute apps
- Observed during runs: 50–73 °C, 46–60 W, SM 1607–1923 MHz, mem 5499 MHz (bench) / 5005 MHz (server)
- CUDA 12.8, GCC 14.4, `-ngl 999 -fa on -ctk q8_0 -ctv q8_0 -t 4`

## Arm definitions

| Arm | Path | Commit | Build flags |
|---|---|---|---|
| A | `_archive/ai-old/llama.cpp-stock/build/bin` | `f5b4584` | `FORCE_MMQ=OFF`, `FA_ALL_QUANTS=OFF` |
| B | `llama-dflash2/build/bin` | `80d05b1` | `FORCE_MMQ=ON`, `FA_ALL_QUANTS=ON` |

## Text `llama-bench` A/B (ABBAAB, 3 pairs, `-p 512 -n 128 -r 3`)

| Model | Arm | pp512 median tok/s | tg128 median tok/s | B vs A |
|---|---:|---:|---:|---:|
| Ornith 9B `IQ4_XS` | A | 787.83 | 41.26 | — |
| Ornith 9B `IQ4_XS` | B | 792.51 | 41.34 | pp +0.59% / tg +0.21% |
| LFM2.5 8B `Q4_K_M` | A | 2249.17 | 129.36 | — |
| LFM2.5 8B `Q4_K_M` | B | 2268.03 | 128.82 | pp +0.84% / tg −0.42% |
| MiniCPM5 2B `Q6_K` | A | 1790.91 | 78.93 | — |
| MiniCPM5 2B `Q6_K` | B | 1787.10 | 78.96 | pp −0.21% / tg +0.03% |

All deltas are inside ±1%; no regression above 2%.

## Live `llama-server` smoke tests on Arm B (`80d05b1`)

Fixed prompt, `temperature=0`, `seed=42`, `max_tokens=128`.

| Profile | Result | Peak VRAM | Decode tok/s | Draft acceptance / notes |
|---|---|---:|---:|---|
| `ornith-64k` | PASS | 5861 MiB | 39.94 | A: 39.83 tok/s, 5869 MiB; parity with Arm A |
| `spark` | PASS | 4747 MiB | 70.42–72.33 | DSpark draft 65/79 accepted (82.3%); output in `reasoning_content` (finish `length`) |
| `ornith-vl` | PASS | 7789 MiB | 58.82 | DFlash draft 85/125 accepted; mmproj + q4_0 draft KV fit <= 8,050 MiB |
| `nemotron-bolt` | PASS | 3943 MiB | 52.23 | MTP draft 80/185 accepted; fit warning is normal during memory fitting |
| `aion` | PASS | 2847 MiB | 79.09 | Upstream `aion.cpp` works; `llama-qwen4` fallback removed |

## Changes applied

- `scripts/run_llama.sh`: default binary repointed to `llama-dflash2`; removed `aion` → `llama-qwen4` fallback.
- `scripts/verify.sh`: `--lite` and full binary checks now use `llama-dflash2`.
- `scripts/bootstrap.sh`: `--lite` builds `llama-dflash2` at `80d05b1` with `FORCE_MMQ=ON` and `FA_ALL_QUANTS=ON`.
- `MANIFEST.md` and `architecture.md`: updated binary path, commit, and profile count.
- `_archive/ai-old/llama.cpp-stock` left untouched as archive.
- `llama-qwen4` and OCR builds left untouched for OCR and TTI `--pup`.

## Verification

- `bash -n scripts/run_llama.sh scripts/verify.sh scripts/bootstrap.sh`: PASS
- `./scripts/verify.sh --lite`: PASS (all checks OK)
- `./scripts/verify.sh` (full): all llama/OCR/scripts checks PASS; FAIL remains on pre-existing unrelated items: missing `/home/arco/apps/polystrata/build-sm61-mmq/strata-poly` and missing TTI `TwinFlow_Z_Image_Turbo_exp-Q5_0.gguf`.

## Not changed / known limits

- `llama-cvector-generator` remains unbuilt in both `llama-dflash2` and `llama-qwen4`; `run-steering-vector.sh` still cannot run until that target is built.
- `ornith-vl` smoke test sent text only; mmproj loaded successfully, no image request was sent.
- `llama-qwen4` and OCR builds remain untouched.
