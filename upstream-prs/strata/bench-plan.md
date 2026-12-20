# Strata sm_61 paired-benchmark plan (Wave 3)

Status: **plan only. No Strata `BENCH_REPORT` item is submitted yet.** The audit found the local Strata sm_61 performance claims lack raw paired-run artifacts, so evidence is insufficient for an upstream benchmark report or any default-change proposal.

## Scope

Covers the missing Strata sm_61 evidence related to local items SM61-014, SM61-020, SM61-021, and SM61-025 (GTX 1080 8 GB, Qwen4 sm_61 configuration/flags). PolyStrata rows are out of scope (separate repo and report).

## Baseline and artifacts

- Build from current Strata commit `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2` (0.2.35 / engine 0.1.85) or a newer named commit. Record the exact commit, engine version, and build options before the first run.
- Use upstream benchmark entry points: `strata bench run` (standard protocol per `docs/BENCHMARK_PROTOCOL.md`, currently draft), `tools/bench.sh` (Linux quick report), or `python terminal/tools/strata_bench.py`. Do not use the local `bench/bench.py` harness; it cannot launch Strata.
- Keep each run's raw output: `results.json` (standard run) or the `docs/bench-results/<date>-community-<gpu>-<model>/` folder with `README.md`, `results.json`, and `engine-log-excerpt.txt`. Do not commit model files or packs.
- Save sanitized launch configs, prompts/scripts, and per-run logs next to the results. Remove credentials and private paths before publishing.

## Machine setup and controls

1. Stop all other engines and GPU workloads. One engine at a time. Check idle GPU memory (local method: 3 MiB idle) before and after each run.
2. Record PCIe state under load with `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv`. Tag every result as **Post-x16** (or the observed state). The local x8 -> x16 change is worth up to +95% prefill on some workloads.
3. Start each run with GPU temperature <= 50 C, idle power, and no compute apps. Record start/end temperature, clocks, power limit, and fan state. Use the local thermal protocol; do not hide noise.
4. Record hardware/software per `docs/COMMUNITY_BENCHMARKS.md`: GPU model/VRAM, CPU, RAM, storage, PCIe link, OS, driver, CUDA version, Strata commit, engine version, release binary or source build, changed build options, background workloads, and power limits.
5. Record model and configuration: exact repository/revision, quantization, GGUF filenames, custom packs/profiles with hashes or reproducible prep steps, context, KV type/streaming, expert cache, low-RAM mode, prefill setting, CPU workers, MTP, reasoning, sampling, calibration/speed-projection state.
6. Record workload: exact command/script, shareable prompts or generation instructions, actual prompt/generated token counts, output cap, repetitions, cache state, and whether loading/warm-up is included.

## A/B/B/A procedure

Use this for any config comparison (for example fixed `--prefill 4096` vs `auto`, or local flag arms such as `--pcie-frac 0` / `--adapt-async 1`). Change only one setting between arms and list every changed setting.

1. Warm up once with the model load only, then discard that timing.
2. Run arms in **A / B / B / A** order, with a fresh engine start and fresh prompt for each run. Do not reuse a prompt prefix; a reused prompt is marked `nonconforming` by `strata bench run`.
3. Run at least **3 runs per arm** (use 4+ when noise is visible). Report all runs, not only the best, with **median and range** for prompt tok/s, decode tok/s, and TTFT.
4. Preserve each run's `results.json`, engine log, config, and prompt. Include the raw `results.json` in a collapsible `<details>` block in the report/PR text.
5. Keep prompt throughput, decode throughput, TTFT, total latency, and memory separate. Do not compute decode tok/s by dividing generated tokens by total request time.

## Report format and submission

Follow `docs/COMMUNITY_BENCHMARKS.md` and its report template:

- Title: `# Community benchmark on GPU name`.
- Sections: Hardware and software; Model and configuration; Method; Results table with columns for configuration, actual prompt tokens, reused tokens, generated tokens, runs, prompt tok/s median/range, decode tok/s median/range, TTFT seconds median/range; Correctness and limitations.
- Link per-run JSON/CSV and logs; list failures and skipped cases; use `not measured` for missing values.
- One model/GPU/context is enough per report. Results-only PR separate from engine changes, under `docs/bench-results/YYYY-MM-DD-<hardware>/`.
- Run a small correctness/quality check (for example `terminal/tools/needle_bench.py` for NIAH 4/4, or bit/token parity) and include the results and limits.

## What NOT to claim

- Do not submit or cite the local summary tables as upstream measurements: local `bench/results.jsonl` is absent, `bench/results.metrics.jsonl` has only old `phase4_qwen4` rows (`--prefill 512`, reserves 384/512), and `All_benchmarks.md` / `strata_poly_kindi_configs.md` lack raw per-run JSON, prompts, A/B/B/A order, thermal start, NIAH logs, and consistent chat-4K values.
- Do not present fixed `--prefill 4096` as a general default while open issue **#9280** reports that fixed 4096 bypasses the engine `auto` chunk rule on NVIDIA Qwen4 (prompts 17-21% faster with `auto` on the reporter's card). Resolve this with same-day paired A/B on the target card; do not generalize from one machine.
- Do not claim the `STRATA_*` switches as new local work: `STRATA_DEQUANT_WIDE` and `STRATA_SM61_TABLE` are on by default for sm_61; `STRATA_DENSE_F32`, `STRATA_IQ_STAGE_TABLES`, and `STRATA_I8_PASCAL_GRID` are opt-in/off by default; `STRATA_EXPERIMENTAL_SM60` is a CMake option (OFF by default, ON in release cuda12 builds) and `STRATA_PDL_RESTRICT`/`kPdlPrefetch` behavior is already upstream at 0.2.35 / 0.1.85.
- Do not call pre-existing reports standard results: upstream `docs/COMMUNITY_BENCHMARKS.md` says reports made before the draft protocol existed are not standard results, and the draft `BENCHMARK_PROTOCOL.md` remains draft until a pilot runs on two hardware types.
- Do not claim sm_61 Qwen4 stability without re-testing open issue **#8210** (verify timeout after `max_tokens=1` on Qwen4 q4_lite, still open).
- Do not propose default changes from a single-run win below the noise floor; local method requires >= +5% same-day A/B gain plus a quality gate.

## Exit criteria before submitting any Strata benchmark report

- At least one full standard run (`strata bench run`) or documented quick-suite run on the named commit with raw `results.json` and engine log.
- Paired A/B/B/A evidence for any compared setting, with >= 3 runs per arm, median/range, PCIe tag, thermal start <= 50 C, and one-engine-at-a-time checks.
- Quality gate recorded (NIAH or parity) and limitations stated.
- Maintainer duplicate check against existing benchmark PRs (#837/#843 and others) and open #9280 before posting.
