# Benchmark method — what makes a number usable

The GTX 1080 is power-capped and thermally noisy. A number without this context
is not comparable, so every table in this repo follows the rules below.

## 1. One engine at a time

- Idle GTX 1080 = **3 MiB**. Check before and after each run.
- All launchers source `scripts/check_gpu_free.sh` (500 MiB for LLMs, 6,500 MiB
  for TTI). `sd-server` must be stopped before an LLM.
- If decode collapses, free VRAM or lower context/reserve; do not run two engines.

## 2. Tag the PCIe state

The x8 → x16 change is worth up to **+95 % prefill** on some workloads. Every
table must say **Pre-x16** or **Post-x16**. The x16 numbers were taken after the
second NVMe was removed (see `docs/HARDWARE.md`).

Check under load:

```bash
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv
```

## 3. Thermal protocol

- Start ≤50 °C, idle power, 0 compute apps; A/B/B/A ordering.
- **512² is stable to ±0.1 s**; 1024² varies 57–90 s for the same workload.
- Use 512² for A/B, or per-op `cudaEvent` timings (`SD_PROFILE_OPS=1`,
  `GGML_CUDA_OP_PROFILE=1`).
- The fan helper raises the fan only during a generation; 75 % keeps ~1,873 MHz
  at 77 °C.

## 4. Adoption rule

A flag/change is adopted only if **both** hold:

1. same-day A/B gain **≥ +5 %** (or a clear memory/quality win), and
2. quality gate passes: NIAH 4/4, WER not worse, or bit/byte parity.

A single-run win below the noise floor is recorded as “not demonstrated”, not
as a result. The rejected ledger (`docs/REJECTED.md`) exists for this reason.

## 5. Quality gates

| Domain | Gate |
|---|---|
| LLM long context | NIAH 4/4 at 4K/24K/64K; greedy-token parity where applicable |
| Extensa | `extensa-test` 63/63 (PR7) or 79/79 (opt-v2); bit-exact LUT/parity |
| ASR | WER vs the 68 s and 1,232 s French fixtures; word-timestamp parity |
| TTS | seed-42 byte-identical WAV; C1/C3 code parity; Fluid-Q8 WER |
| TTI | PSNR `inf` / maxdiff 0 for kernel changes; 512² for A/B |
| Kernels | `ptxas -v` + `cuobjdump`: **0 stack / 0 spill** on every hot kernel |

## 6. Record what you measured

- LLM raw history: `bench/results.metrics.jsonl` (metrics only, no prompts/text).
- Current curated tables: `All_benchmarks.md`.
- TTI/TTV artifacts live outside Git (`TTI/outputs/`); do not commit media.
- ASR/TTS numbers in this repo are **self-reported prose** unless a raw log is
  linked. Treat them as measurements, not as a reproducible CI gate.

## 7. Noise you must not hide

- CPU-side MoE benchmarks carry **±30 %** run-to-run variance depending on
  machine load; compare phase columns, not only tok/s.
- 1024² TTI is thermal-noise dominated; a 57 s vs 90 s difference can be the
  same binary.
- `strata` 24K prefill showed ±3.3 % between identical runs; a <5 % “gain” is
  not a gain.
