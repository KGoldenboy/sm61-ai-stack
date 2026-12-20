# [Benchmark] GTX 1080 8 GB (Pascal, sm_61): Qwen4-35B-A3B IQ4_XS on strata-poly

> **DRAFT - NOT READY TO POST.**
> This candidate is built from local repo notes only. The numbers are provisional
> (one run per configuration), were not captured on current upstream HEAD, and
> have no retained per-request JSON or prompts. A rerun on a named current
> commit/release with raw artifacts is **REQUIRED** before human submission.
> No PR has been opened or pushed.

## Problem and result

Problem: PolyStrata's community benchmark list has no `strata-poly` report for
Qwen4-35B-A3B uncensored IQ4_XS on a GTX 1080 8 GB (`sm_61`) using BasinKV
`sphere/wht_int4` plus the MTP sidecar and `--draft-screen`.

Result (provisional, pending rerun): local one-run tables report 44.3 chat
tok/s at 32K and 41.9 at 128K for the MTP sidecar + `--draft-screen` config on
`v0.2.20-poly.13`, and 35.0/35.3 decode tok/s with 702.4/414.5 prefill tok/s at
4K/64K on a later `main` + MMQ build. These are **not three-run medians** and
lack raw per-request logs, so this draft does not claim them as a finished
community result.

## Related discussion

- `#837` (open PR): GTX 1080 8 GB (Pascal), Qwen4-35B-A3B **UD-Q4_K_XL**,
  poly.14, Linux Mint, CUDA 12.9.1, `tools/bench.sh` setup defaults. Same GPU
  and CPU class, different model quant and configuration.
- `#843` (open PR): GTX 1070 8 GB Pascal, Windows, Inkling 2 Mini
  UD-IQ2_XXS. Different card/model; shows active Pascal benchmark interest.
- `#340` (open issue): prompt reading ~17% slower on Turing (`sm_75`) since
  Strata's prompt kernels became default; MMQ build restores it. This local
  build uses `-DSTRATA_POLY_MMQ=ON`, the acknowledged workaround. This report
  does **not** request a default change and has no paired `sm_61` default-vs-MMQ
  A/B.
- This candidate differs from `#837` in model (`benthecarman` IQ4_XS
  uncensored), BasinKV configuration (`sphere/wht_int4`), MTP sidecar +
  `--draft-screen`, and MMQ build flags. Coordinate with `#837`/`#843` before
  posting so the reports do not overlap.
- **Maintainer note (flag before submission):** PolyStrata contributor and
  benchmark docs at mirror HEAD `5f617bd` still point to `Niko1221/Strata` in
  several places (`.github/CONTRIBUTING.md`, issue templates,
  `.github/scripts/item-check.js`, `docs/COMMUNITY_BENCHMARKS.md:448`,
  `docs/BENCHMARK_PROTOCOL.md:455`). This report must go to
  `simplexai-labs/PolyStrata`; do not open it on `Niko1221/Strata`, and do not
  duplicate the separate docs-link fix here (packaged as `DOCS-01-fix-wrong-repo-links.md`).

## Approach

Results-only benchmark report. No engine change, no default change. Proposed
upstream file layout (after rerun) is a new folder
`docs/bench-results/YYYY-MM-DD-community-gtx1080-qwen4-iq4xs/` containing
`README.md`, per-run JSON/CSV, prompts and scripts, plus the regenerated
`docs/bench-results/README.md` index. Keep it separate from any engine or
`[Docs]` link PR.

### Proposed report body (`README.md`, community template)

# Community benchmark on NVIDIA GTX 1080 8 GB (Pascal, sm_61)

Measured on DATE by HANDLE. Draft note: local numbers are one run per
configuration and provisional; rerun required before posting.

#### Hardware and software

- GPU and VRAM; CPU; installed RAM; storage; PCIe link if known: NVIDIA GTX
  1080 8 GB (`sm_61`, GP104), 20 SMs, no Tensor Cores; Intel i7-6700K 4C/4T,
  HT off; 31 GiB DDR4-2666; NVMe; PCIe Gen3 x16 post-fix (check under load,
  idle may show Gen1 due to ASPM).
- OS; driver; CUDA or ROCm: Linux kernel 7.3.7-arch1-1; NVIDIA driver
  580.196.11; CUDA 12.8.61 userspace; OS distribution name not recorded.
- Strata commit; engine version; release binary or source build: PolyStrata
  `simplexai-labs/PolyStrata` source build target `strata-poly`. Local pins are
  behind mirror HEAD `5f617bd2f6d64e2955c0dd748e4341b4f580cb02`: `poly.13`
  (`7c055a7`), `poly.14` (`f145c0a`), production `main` (`3649b66fa`).
  Build flags: `-DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_POLY_MMQ=ON
  -DCMAKE_CUDA_ARCHITECTURES=61`. Named current commit/release for the rerun:
  not yet selected.
- Background workloads and any power limits: 130 W cap, fan root-locked;
  thermal protocol requires start <=50 C and one engine at a time.
  `tumblerd` paused during the poly.13 notes; background state of later runs
  not recorded.

#### Model and configuration

- Model repository and revision; quantization; GGUF filenames:
  Qwen4-35B-A3B uncensored (`benthecarman`) IQ4_XS; quantization IQ4_XS;
  revision and exact GGUF filenames not recorded in the cited tables (local
  config templates still reference the older ex-Obliteratus path, so do not
  copy them as the model identity without checking).
- Vision encoder; custom packs or profiles: not applicable / not measured;
  local expert profile file used (not measured as a pack result).
- Context; KV type and streaming; cache; prefill; low-RAM mode: contexts 32K
  and 128K; BasinKV `--basinkv --basinkv-index sphere --basinkv-kv-quant
  wht_int4`; `--ple-direct`; `--ram-experts-mib -1`; `--stage-ring 1
  --stage-next 1`; `--prompt-batch 2048`; `--defer-rank 4`; `--prompt-cache 3`;
  no-draft (`--no-draft`) vs MTP sidecar Q4_0 (`--draft-model ...
  mtp-Qwen4-35B-A3B-uncensored-Q4_0.gguf --draft-screen`).
- MTP; reasoning; sampling; calibration; experimental speed projection:
  MTP sidecar Q4_0 with `--draft-screen`; thinking/sampling settings in the
  cited local chat/prompt rows not recorded; temperature / reasoning state:
  not measured.

```text
# Proposed rerun command shape; exact current-commit paths/config must be fixed
# by bench-plan.md before posting. Local pins are not current HEAD.
POLYSTRATA_DIR=<checkout> BUILD=<build-dir> \
  scripts/build-polystrata-poly13.sh   # or current-commit equivalent
# strata-poly args per config:
--model <qwen4-iq4xs-gguf> --ple-gguf <ple-gguf> --ple-direct \
  --expert-profile <profile> --max-context <32768|131072> \
  --basinkv --basinkv-index sphere --basinkv-kv-quant wht_int4 \
  --defer-rank 4 --ram-experts-mib -1 --prompt-cache 3 \
  --stage-ring 1 --stage-next 1 --prompt-batch 2048 \
  [--draft-model <mtp-Q4_0.gguf> --draft-screen | --no-draft]
```

#### Method

Link prompts and scripts: **not available** (no prompts or scripts retained for
the cited local tables; rerun must save them). Local rows came from
`strata_bench.py --runs 1`; chat rows used 3 short prompts, 4K/16K prompt rows
generated 24 tokens. Output cap, warm-up, loading time, prompt reuse,
expert-cache state, timing boundaries and memory measurement: not recorded in
the cited notes except load times and peak VRAM in section 1.3d (17.5-27.1 s
load, 7,533-7,917 MiB VRAM). No TTFT, actual prompt tokens, reused tokens, or
generated tokens were retained per run.

#### Results

All rows are **one run per configuration**; median and range are `not measured`
(one run only). Tokens and TTFT are `not measured` unless stated.

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| poly.13, 32K, MTP sidecar + `--draft-screen`, chat | not measured | not measured | not measured | 1 | not measured | 44.3 (1 run; median/range not measured) | not measured |
| poly.13, 128K, MTP sidecar + `--draft-screen`, chat | not measured | not measured | not measured | 1 | not measured | 41.9 (1 run; median/range not measured) | not measured |
| poly.13, 32K, MTP sidecar + `--draft-screen`, 4K prompt | not measured | not measured | 24 (per notes) | 1 | not measured | 35.9 (1 run; median/range not measured) | not measured |
| poly.13, 32K, MTP sidecar + `--draft-screen`, 16K prompt | not measured | not measured | 24 (per notes) | 1 | not measured | 43.4 (1 run; median/range not measured) | not measured |
| poly.13, 32K, `sphere/wht_int4`, no-draft, chat | not measured | not measured | not measured | 1 | not measured | 32.7 (1 run; median/range not measured) | not measured |
| poly.13, 32K, `quest/int8`, no-draft, chat | not measured | not measured | not measured | 1 | not measured | 31.0 (1 run; median/range not measured) | not measured |
| poly.13, 32K, `benthecarman` IQ4_XS `mtp32k`, short chat | not measured | not measured | not measured | 1 | not measured | 42.4 (1 run; median/range not measured) | not measured |
| poly.14 (`f145c0a`), 32K, `benthecarman` IQ4_XS `mtp32k`, short chat | not measured | not measured | not measured | 1 | not measured | 40.2 (1 run; median/range not measured) | not measured |
| poly.14 (`f145c0a`), 32K, `benthecarman` IQ4_XS `mtp32k`, 4K prompt | not measured | not measured | not measured | 1 | 596.5 (1 run; per notes PP) | not measured | not measured |
| poly.14 (`f145c0a`), 32K, `benthecarman` IQ4_XS `mtp32k`, 16K prompt | not measured | not measured | not measured | 1 | 583.4 (1 run; per notes PP) | not measured | not measured |
| local `main` (`3649b66fa`) + MMQ, 128K, ex-Obliteratus trunk (not benthecarman), 4K | not measured | not measured | not measured | 1 | 702.4 (1 run; per notes prefill) | 35.0 (1 run; per notes 4K chat) | 5.9 (1 run; per notes) |
| local `main` (`3649b66fa`) + MMQ, 128K, ex-Obliteratus trunk (not benthecarman), 64K | not measured | not measured | not measured | 1 | 414.5 (1 run; per notes prefill) | 35.3 (1 run; per notes 64K) | 145.2 (1 run; 60K prefill per notes) |

Per-run data and logs: **not available** in the local repo for poly.13/poly.14.
Local `bench/results.metrics.jsonl` holds older-model rows without prompts. The
`main` + MMQ rows above are from the ex-Obliteratus `UD-IQ4_XS` trunk, not
`benthecarman` IQ4_XS; do not merge them as same-model results without a rerun.
Failures and skipped cases: DMTP q8 at 32K was measured and rejected (31.6
chat / 22.1 4K, 2,055 experts vs 2,469); 128K NIAH depth 50 passed once (1/1,
107,805 tokens, 384 s), not a 4/4 sweep. Other failures are not recorded.

#### Correctness and limitations

- Correctness checks: NIAH 128K depth 50 found once (1/1) on poly.13; local
  `main` + MMQ notes report NIAH 4/4 at 4K/64K on the ex-Obliteratus trunk
  (different model trunk). No full NIAH sweep, no seed/parity check, no
  quality benchmark on the cited IQ4_XS runs. Expected/observed answers for
  chat/prompt rows: not recorded.
- Limitations: one run per configuration; local pins behind mirror HEAD
  `5f617bd`; no raw per-request JSON/CSV, prompts or scripts; no tokens/TTFT;
  mixture of chat decode rates and prompt throughput across tables; `main` +
  MMQ data on a different model trunk; thermal/background state incomplete.
- Untested: same-commit default-vs-MMQ A/B on `sm_61`; Tile/other GPUs;
  standard benchmark protocol (targets Qwen3.8 only); long-context sweeps to
  full 128K on the benthecarman IQ4_XS config.

## Validation

**Passed:**

- None re-executed or independently verified by this draft/audit. Local repo
  documents self-report the measurements above, and self-report the builds
  (`v0.2.20-poly.13` `7c055a7`; `poly.14` `f145c0a`; local `main` `3649b66fa` +
  MMQ) on GTX 1080 `sm_61`. These are **self-reported only, not run or checked
  by the audit** and must be reproduced by the rerun before submission.
- Static audit (read-only, not a GPU test): the flags used exist at mirror HEAD
  `5f617bd` (`--basinkv`, `--basinkv-index sphere`, `--basinkv-kv-quant
  wht_int4`, `--ple-direct`, `--draft-screen`, `--defer-rank`,
  `--ram-experts-mib`, `--stage-ring`, `--stage-next`, `--prompt-batch`,
  `--no-draft`).

**Failed:**

- None observed by this draft. No GPU rerun has been performed.

**Not run:**

- GPU rerun on a named current PolyStrata commit/release: **not run** (required).
- Three-run medians/ranges with retained per-request JSON/CSV, prompts and
  scripts: **not run**.
- Standard benchmark protocol (`strata bench run --suite standard-v1`): **not
  run and not applicable**; `BENCHMARK_PROTOCOL.md` is a draft targeting
  Qwen3.8, not Qwen4.
- `python tools/bench_results_index.py --check`: not run (no folder added yet).
- Paired `sm_61` default-vs-`-DSTRATA_POLY_MMQ=ON` A/B: not run; no
  default-change request.
- HIP/SYCL/Metal: not run; report is CUDA `sm_61` data only.

## Limits

- This report is provisional and must not be posted as-is. Rerun is REQUIRED
  (`bench-plan.md` lists the protocol, interleaved A/B/B/A runs, raw artifacts
  and the exact target folder).
- Current upstream HEAD `5f617bd` is newer than all local pins; do not label
  these numbers as HEAD results.
- The wrong-repo links in PolyStrata contributor/benchmark docs must be flagged
  or fixed before submission.
- **Human confirmation required** before creating any branch, commit, push, PR,
  or issue. The human submitter must confirm the rerun data, current commit,
  hardware state, and coordination with `#837`/`#843`.
