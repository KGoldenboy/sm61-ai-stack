# PolyStrata Audit — Scope C

Read-only audit of `$STACK` against `$STACK/.upstream-cache/PolyStrata`. No files were modified in the repository or mirrors; no upstream write action was performed.

## 1. Method / versions

| Item | Value |
|---|---|
| Local repo | `$STACK` at `5dc725a21c2fc75cc5f48d5ca1b176d1d49bd237` |
| Local inventory | `$STACK/docs/upstream/LOCAL_INVENTORY.json` — 91 items (`SM61-001`..`SM61-091`) |
| Rules read | `$STACK/docs/upstream/UPSTREAM_RULES.md` |
| PolyStrata mirror | `$STACK/.upstream-cache/PolyStrata` |
| PolyStrata HEAD | `5f617bd2f6d64e2955c0dd748e4341b4f580cb02` (matches live `simplexai-labs/PolyStrata` `main` queried 2026-12-20) |
| PolyStrata version | `AGENTS.md`: version 0.2.20, engine 0.1.66 |
| Strata mirror (cross-repo only) | `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2` (0.2.35, engine 0.1.85) |
| GitHub access | `gh` authenticated as `KGoldenboy`; targeted issue/PR endpoints and issue-list pages were read-only. Bulk `gh search issues` hit the GitHub search rate limit (HTTP 403), so unqueried older keyword results are `UNVERIFIED_OFFLINE`. |
| Validation performed | Static file inspection, `git apply --check` against the read-only mirror, read-only `gh api` calls. No builds and no GPU runs were performed. |

Primary upstream files read: `AGENTS.md`, `.github/CONTRIBUTING.md`, `.github/pull_request_template.md`, `.github/ISSUE_TEMPLATE/*`, `.github/scripts/item-check.js`, `docs/COMMUNITY_BENCHMARKS.md`, `docs/BENCHMARK_PROTOCOL.md`, `docs/OLDER_GPUS.md`, `docs/SOURCE_INSTALL.md`, `docs/models/qwen4.md`, `docs/BASINKV.md`, `engine/CMakeLists.txt`, `engine/cmake/strata_poly.cmake`, `engine/cmake/backends/cuda.cmake`, `engine/cmake/strata_ggml.cmake`, `engine/src/poly/main.cpp`, `engine/src/poly/engine.hpp`, `engine/src/poly/engine.cpp`, `engine/src/poly/dense_tc.cu`, `engine/src/poly/prefill_q8_gemm.cu`, `engine/include/strata/kernels/dp4a.hpp`, `terminal/serve/server.py`, `terminal/serve/server_parts/engines.py`, `terminal/tools/*`, `tools/bench_results_index.py`.

## 2. Zero-byte core rule and local path separation

### Confirmed rule

PolyStrata `AGENTS.md` lines 44–50 (absolute path `$STACK/.upstream-cache/PolyStrata/AGENTS.md`):

> **Zero-byte diff on the Strata project's core.** Keep upstream Strata core engine files byte-identical (0-byte diff) so merges from upstream stay clean: do not edit `engine/src/` outside `engine/src/poly/`, `engine/include/`, or upstream `strata` core files in `engine/cmake/`, `engine/metal/`, or `engine/sycl/`. Fixes for the upstream `strata` core go to Strata first and come here on the next merge. Put PolyStrata and `strata-poly` changes in `engine/src/poly/` (and `engine/cmake/strata_poly.cmake`), PolyStrata's `strata-poly` paths in `engine/metal/` and `engine/sycl/`, `terminal/`, and `docs/`.

PolyStrata `.github/CONTRIBUTING.md` lines 65–71 states the same 0-byte rule and the same allowed paths. The same file lines 174–178 requires `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]`, `[Other]` title prefixes; line 178 says no commit trailer rule is found (template mandatory, commit footer `standard`).

### Separation applied in this audit

| Category | Belongs to | NOT allowed in PolyStrata |
|---|---|---|
| `strata-poly` engine | `engine/src/poly/`, `engine/cmake/strata_poly.cmake`, `strata-poly` paths in `engine/metal/` & `engine/sycl/`, `terminal/`, `docs/` | — |
| Shared Strata core | `Niko1221/Strata`; arrives via merge | Any edit to `engine/src/` outside `engine/src/poly/`, `engine/include/`, or upstream `engine/cmake/`, `engine/metal/`, `engine/sycl/` core files |
| Qwen3.8 / Strata engine fixes | `Niko1221/Strata` | Duplicating Qwen3.8 fixes in PolyStrata |
| PolyStrata repo metadata / contributor docs | PolyStrata `.github/`, `docs/` (no core engine files) | Engine core files |

Concrete local examples:

- `$STACK/patches/historical/polystrata/0001-ple-gguf-shard.patch` touches only `engine/src/poly/{engine.cpp,engine.hpp,main.cpp,runtime.hpp}` — allowed scope, but obsolete (see below).
- `$STACK/patches/historical/strata-qwen4/qwen4-sm61.patch` touches `engine/src/core/verify.cpp`, `engine/src/kernels/cuda/*.cu`, `engine/src/program/generate.cpp`, `engine/include/strata/...`, `engine/cmake/backends/cpu.cmake`, and Strata `terminal/*` paths. It cannot be submitted to PolyStrata under the 0-byte rule; it is a `WRONG_REPO_ROUTE` to `Niko1221/Strata` (and is historical, superseded by Strata v0.2.29).
- `$STACK/strata_poly_kindi_configs.md` mixes Strata-engine levers (`--pcie-frac`, `STRATA_ROUTE_TAIL_SKIP`, `STRATA_I8_PASCAL_GRID`, `STRATA_HC_SPLIT`, `STRATA_DENSE_F32`, `--lookup-chain`, Strata MTP notes) with `strata-poly` levers. Only its PolyStrata sections are candidates for PolyStrata evidence; Strata sections route to `Niko1221/Strata` (Scope B).
- `$STACK/docs/QWEN4_PACK.md` describes the Strata `pack-trunk40` pipeline (`qwen4_split_gguf.py`, `iq_pack.py`, 40×256 `make_profile.py`, `mtp_qwen4_rt.py`, `--expert-profile-save`). Those tools are not in the PolyStrata mirror; PolyStrata `docs/models/qwen4.md` explicitly reads Unsloth’s 2-shard GGUF directly with mmap and says “no `iq_pack.py` repack step”. Do not propose this Strata pack workflow to PolyStrata.

## 3. Duplicate-check results (live GitHub, read-only)

### 3.1 Known issues / PRs

| Ref | Live state (2026-12-20) | Relevance to local items |
|---|---|---|
| `#340` | **Open issue**, `[Engine] Prompt reading ~17% slower on Turing (sm_75) since Strata's own prompt kernels became default; MMQ build restores it` (created 2026-11-25, updated 2026-12-15). Maintainer `VecSzn` 2026-12-01: `-DSTRATA_POLY_MMQ=ON is staying in the build and not being removed. We'll keep it for CUDA until our own prompt kernels match it on Turing sm_75.` Comment 2026-12-15: keeping open to track Turing no-Tensor-Core prompt speed. | Local PolyStrata builds use `-DSTRATA_POLY_MMQ=ON` on `sm_61` (`SM61-018/023`). This is the acknowledged upstream workaround; do not open a duplicate default-change issue. Also note Turing `sm_75` is the reporter target; `sm_61` evidence is not in the issue. |
| `#419` | **Closed issue**, fixed on `main` in `b7255beab` / `7cef9524a`, shipped in `v0.2.20-poly.11` (`bell_pending_`, `sync_st` serviced pending rings). Mirror has `bell_pending_` at `engine/src/poly/engine.cpp:1573,3127` and `sync_st` calls. | `ALREADY_UPSTREAM`; do not re-submit. |
| `#188` | **Closed issue**, `[Engine] Feature request: TurboQuant-style low-bit KV for strata-poly`. Maintainer `VecSzn` 2026-11-22: `Both --kv q4_0 and --kv-resident are in v0.2.19-poly.1 from PR 180 and there's nothing below 4 bits planned for now.` Mirror has `KvFmt::kQ4_0` (`engine/src/poly/engine.hpp:80`) and `--kv-resident` checks (`engine.cpp:5608`). | `ALREADY_UPSTREAM` / closed by design; no local item proposes lower-bit KV. |
| `#516` | **Closed issue**, `[Engine] poly11 Git clone missing ready-made strata-poly` (created 2026-12-06, closed 2026-12-07). Fixed in `5a201de1a` (`terminal/setup.py`): explains release mismatch and prints `git checkout <latest-release-tag>`; follow-up comments closed. | `ALREADY_UPSTREAM`; local builds are source builds, no local setup fix needed. |
| `#496` | **Closed issue** (not a PR): `[Engine] strata-poly: let a Qwen4 run take its PLE n-gram table from a named file...`, closed 2026-12-07. Mirror implements `--ple-gguf` (`engine/src/poly/engine.cpp:5563,5586,10227,10310`; `engine.hpp:225`; `main.cpp:3898,6734`) and tests reference `#496` (`engine/src/poly/poly_regression_test.cpp:2916-3167`). Local `patches/historical/polystrata/0001-ple-gguf-shard.patch` fails `git apply --check` against mirror HEAD. | `ALREADY_UPSTREAM`; drop historical patch. Note local docs call `#496` a “PR”; live item is an issue whose implementation is in `engine/src/poly/`. |
| `#586` | **Merged PR** 2026-12-10, `[Engine] poly/qwen4: BasinKV multi-token graphs & async UVA rebuild...`. | Local `strata_poly_kindi_configs.md:277` says “PR #586 non mergée”; stale note. |
| `#591` | **Merged PR** 2026-12-08, `[Engine] stop allocating the block summary index on externally scored BasinKV layers`. | Matches local note; upstream. |
| `#727` / `#737` | **Merged PRs** 2026-12-14 (`poly/qwen4: isolate BasinKV batch-MTP guess rows in attn_rows`; `poly: add batch-safe FLUSH_CACHE...`). | Local `All_benchmarks.md` 1.3d lists poly.14 with `#727` + `#737`; merged upstream. |
| `#740` | **Merged PR** 2026-12-16 in `v0.2.20-poly.16` (`94381a2a8`), `[Engine] fix sm_61 build: skip __grid_constant__ below compute_70`. Mirror has `STRATA_GRID_CONST` in `engine/src/poly/dense_tc.cu:25-29` and `engine/src/poly/prefill_q8_gemm.cu:33-37`. | `ALREADY_UPSTREAM`; **do not submit any sm_61 build patch for `__grid_constant__`**. |
| `#712` | **Open issue** asking whether `sm_70` / V100 is possible for `strata-poly`. `docs/OLDER_GPUS.md:107-121` already documents `strata-poly` compiling for `sm_61` and `sm_70` with CUDA 12.4/12.8. | Related older-GPU context; not a local item. |
| `#837` | **Open PR**, `[Benchmark] GTX 1080 8 GB (Pascal, CUDA 12 engine): Qwen4-35B-A3B UD-Q4_K_XL`, poly.14, Linux Mint, i7-6700K, 62.7 GiB RAM, CUDA 12.9.1, `tools/bench.sh` setup defaults. | **Same GPU family as local rig** (local: GTX 1080 8 GB, i7-6700K, 31 GiB RAM, CUDA 12.8, benthecarman IQ4_XS + BasinKV sphere/wht_int4 + MTP sidecar / poly.13–poly.14). Distinct model quant/config, but coordinate and do not duplicate the same configuration. |
| `#843` | **Open PR**, `[Benchmark] GTX 1070 8 GB (Pascal, CUDA 12 engine, Windows): Inkling 2 Mini UD-IQ2_XXS`. | Shows active Pascal benchmark interest; different model/card. |
| `#836` | **Open issue**, `[Other] setup: offer to install a CUDA 12.x toolkit for Pascal / Volta cards on Linux`. | Local manual CUDA 12 build recipe (`BUILD.md`, `docs/HARDWARE.md`) is a workaround; do not open a duplicate setup issue. |
| `#756` | **Open issue**, `[Engine] With --ple-direct the reader's counts live only in the exit summary...`. | Related PLE observability; local `ple-pagecache-audit.py` is not a duplicate fix. |
| `#805` / `#810` | Open/closed activity around `STRATA_POLY_WIDE_MMA` opt-in/default regression (Gemma 4 loops). | Local items do not touch `wide_mmvq`; do not duplicate. |
| `#869` | **Open issue**, `[Engine] Tesla V100: Qwen4 decode is slower after poly.14 (router copy skipped when all experts are in VRAM)` (reproduced on poly.14/15/16 source builds for sm_70). | Volta regression; not sm_61, but warns against changing shared defaults without cross-card testing. |
| `#818` | Open issue title only (from issue list): `[Engine] poly.15 drops Qwen4 decode ~13% vs poly.12 on sm_75 22 GB...`. | Existing Turing decode regression tracking; do not duplicate. |

### 3.2 Live inconsistency: contributor/benchmark links point to `Niko1221/Strata`

This is present in the live PolyStrata HEAD and is a clean `[Docs]` fix candidate (no engine core files):

- `$STACK/.upstream-cache/PolyStrata/.github/CONTRIBUTING.md`:
  - lines 10–11: “Search [issues](https://github.com/Niko1221/Strata/issues) and [pull requests](https://github.com/Niko1221/Strata/pulls)”;
  - line 24: “Use the matching [issue form](https://github.com/Niko1221/Strata/issues/new/choose)”.
- `$STACK/.upstream-cache/PolyStrata/.github/ISSUE_TEMPLATE/{bug_report,benchmark,config,feature_request,question}.yml`: contributor/benchmark/troubleshooting links all use `Niko1221/Strata`.
- `$STACK/.upstream-cache/PolyStrata/.github/scripts/item-check.js:178`: `const CONTRIB = 'https://github.com/Niko1221/Strata/blob/main/.github/CONTRIBUTING.md';` — this is why the bot comment on issue `#340` (and `#419`, `#516`) links to `Niko1221/Strata/.../CONTRIBUTING.md`.
- `$STACK/.upstream-cache/PolyStrata/docs/COMMUNITY_BENCHMARKS.md:448`: “Open a pull request against `Niko1221/Strata:main`.” This conflicts with line 119 of the same file (“open an issue at `simplexai-labs/PolyStrata`”) and with the guide’s own separation of PolyStrata `strata-poly` reports (lines 21–114).
- `$STACK/.upstream-cache/PolyStrata/docs/COMMUNITY_BENCHMARKS.md` template line ~443 still says `Strata commit; engine version; release binary or source build:` (copy-paste wording).
- `$STACK/.upstream-cache/PolyStrata/docs/BENCHMARK_PROTOCOL.md:455`: “Open a results-only PR against `Niko1221/Strata:main`.”
- Also visible copy-paste: `$STACK/.upstream-cache/PolyStrata/docs/MCP_SERVER.md:28` (`git clone https://github.com/Niko1221/Strata`) and `$STACK/.upstream-cache/PolyStrata/docs/STRIX_HALO.md:73` (`git clone https://github.com/Niko1221/Strata.git && cd PolyStrata`).
- References that are **intentional** and must stay: upstream core routing (`AGENTS.md:44-50`, `.github/CONTRIBUTING.md:66-68`), project credit in READMEs/HOW_IT_WORKS, and any release/feed URLs the maintainers intentionally host at `Niko1221/Strata`. Do not bulk-replace those.

**Recommended route:** keep `simplexai-labs/PolyStrata` for `strata-poly` issues/PRs/benchmarks. Before submission, flag this inconsistency (or land the docs link fix) so contributors do not open reports on the wrong repo.

## 4. Already-upstream and wrong-repo findings (summary)

- **`--ple-gguf` / shard loader** is native at PolyStrata HEAD (`engine/src/poly/engine.cpp`, `engine.hpp`, `main.cpp`, `poly_regression_test.cpp`; `docs/OLDER_GPUS.md:181`). `SM61-007` is `ALREADY_UPSTREAM`; delete the historical patch from the active stack.
- **`sm_61` build fix (`__grid_constant__`)** is already merged via `#740` (`dense_tc.cu`, `prefill_q8_gemm.cu`). No local sm_61 build PR is needed.
- **`strata-poly` CUDA 12 / sm_61 / sm_70 support** is documented upstream (`docs/OLDER_GPUS.md:107-121`) and builds with `-DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61`. `STRATA_DP4A` fallback in `engine/include/strata/kernels/dp4a.hpp` is shared core. Local build script/configs need no engine patch.
- **Shared Strata SM61 switches** present in PolyStrata mirror (shared core, already upstream): `STRATA_DEQUANT_WIDE=0`, `STRATA_SM61_TABLE=0`, `STRATA_DENSE_F32=1`, `STRATA_IQ_STAGE_TABLES=1`, `STRATA_SM60_PERF=0`, `STRATA_Q8_SM60=1` (`docs/OLDER_GPUS.md:148-159`; `docs/DETAILS.md:1511`; `engine/src/kernels/cuda/dequant_bf16.cu`, `native_mmvq.cu`, `iq_kernels.cu`, `engine/include/strata/kernels/dp4a.hpp`). These are `ALREADY_UPSTREAM`, not local PolyStrata PRs. Do not duplicate them in PolyStrata; core fixes go to `Niko1221/Strata`.
- **Local PolyStrata flags/configs** were checked against `engine/src/poly/main.cpp` / `engine.hpp` at HEAD: `--basinkv`, `--basinkv-index sphere`, `--basinkv-kv-quant wht_int4`, `--ple-direct`, `--draft-screen`, `--dmtp`, `--dmtp-weights`, `--defer-rank`, `--ram-experts-mib`, `--stage-ring`, `--stage-next`, `--prompt-batch`, `--vram-pool`, `--expert-profile`, `--dflash2`, `--draft-vocab`, `--prompt-cache`, `--no-draft`, `--kv q8_0`, `--max-context` all exist at HEAD. `STRATA_NO_ARENA_THP` is shared core; `STRATA_POLY_DF2_QUANT` is in `engine/src/poly/dflash2_poly.cu`; `STRATA_PLE_DIRECT` is opt-in (`engine.hpp:219-225`; `STRATA_POLY_AUTO_PLE_DIRECT` exists). No engine code change is implied by any local launcher/config.
- **`-DSTRATA_POLY_MMQ=ON`** exists at HEAD (`engine/CMakeLists.txt:648`, `engine/cmake/strata_poly.cmake:267`), requires `STRATA_GGML_DIR` with `ggml-cuda` (mirror has `engine/third_party/strata-llama/ggml/src/ggml-cuda/mmq.cuh`). It is the acknowledged workaround in `#340`; do not change the default without measurements and scope agreement.

## 5. Item-by-item audit table

All local source paths are absolute under `$STACK/`. Upstream target paths are under `$STACK/.upstream-cache/PolyStrata/`. “Core diff” means risk of violating the 0-byte Strata-core rule.

| SM61 ID | Source (local) | Upstream status vs PolyStrata HEAD `5f617bd` | Proposed disposition | Target files (upstream) | Core-diff risk | Default change / issue-first? | CUDA/HIP/SYCL impact | Benchmark evidence status | Minimal one-problem-per-PR split |
|---|---|---|---|---|---|---|---|---|---|
| SM61-006 | `$STACK/patches/historical/strata-qwen4/qwen4-sm61.patch` | Fails against PolyStrata mirror; touches Strata core paths (`engine/src/core/verify.cpp`, `engine/src/kernels/cuda/*`, `engine/include/strata/*`, `engine/src/program/generate.cpp`, `engine/cmake/backends/cpu.cmake`, Strata `terminal/*`); historical Strata 0.1.73, superseded by Strata v0.2.29. | `WRONG_REPO_ROUTE` to `Niko1221/Strata` (Scope B); do not apply/submit to PolyStrata. Historical rollback only. | None for PolyStrata; Strata Scope B owns any destination. | **HIGH — forbidden core paths if sent to PolyStrata.** | Default change historically yes; issue-first no (superseded). | CUDA/CMake/CPU (Strata core only). | Historical measure; superseded. | None for PolyStrata. |
| SM61-007 | `$STACK/patches/historical/polystrata/0001-ple-gguf-shard.patch` | **ALREADY_UPSTREAM**: `--ple-gguf` implemented in `engine/src/poly/engine.cpp`, `engine.hpp:225`, `main.cpp:3898,6734`; `#496` tests; local patch fails `git apply --check`. | `ALREADY_UPSTREAM`; drop historical patch from local stack; optionally clean stale `architecture.md:53` mention. | None (no PR). | None (patch was only `engine/src/poly/`, allowed, but obsolete). | Default unchanged (opt-in `--ple-gguf`); no issue. | Shared `src/poly`; CUDA/HIP/CPU/Metal use parser. | Local no new benchmark; upstream tests cover. | None; verify once then delete local patch. |
| SM61-009 | `$STACK/configs/llama-swap.yaml.in` | Local router template; has PolyStrata route `run_polystrata_qwen4.sh`. | `KEEP_LOCAL`. | None. | None. | No; no. | Shell. | None. | None. |
| SM61-010 | `$STACK/sm61` | Local CLI facade; local paths. | `KEEP_LOCAL`. | None. | None. | No; no. | Shell/Python. | None. | None. |
| SM61-011 | `$STACK/scripts/gpu-run.sh` | Local VRAM-wait wrapper. | `KEEP_LOCAL`. | None. | None. | No; no. | Shell. | None. | None. |
| SM61-012 | `$STACK/docs/BENCH_METHOD.md` | Local methodology doc; not upstream file. | `KEEP_LOCAL` (reference for local measurements; upstream report must use its own template). | None. | None. | No; no. | Docs. | Supports local evidence; not a report itself. | None. |
| SM61-013 | `$STACK/docs/HARDWARE.md` | Local machine notes; includes PolyStrata prefill 702.4 vs 517.4 x8→x16. | `KEEP_LOCAL`. | None. | None. | No; no. | Docs. | Local context for report (PCIe x16, driver, CUDA). | None. |
| SM61-014 | `$STACK/All_benchmarks.md` | Local curated tables; contains both Strata and `strata-poly` Qwen4 rows (1.3, 1.3a, 1.3c, 1.3d). Not upstream content. | `BENCH_REPORT` for the `strata-poly` portion only; Strata rows route to `Niko1221/Strata` (Scope B); local file remains local. | `$STACK/.upstream-cache/PolyStrata/docs/bench-results/YYYY-MM-DD-community-gtx1080-.../{README.md,results.json}` + per-run JSON/CSV/scripts/prompts; regenerate `docs/bench-results/README.md` with `python tools/bench_results_index.py`. Do not edit `docs/COMMUNITY_BENCHMARKS.md` unless maintainers ask. | None (docs only). | Default no; issue-first no for a results-only report, but avoid duplicate `#837` and flag the wrong-repo link inconsistency first. | Hardware report is CUDA sm_61 only; no engine code. | **Local evidence exists but provisional**: one run per config in 1.3c/1.3d/POLY13; older 1.3 tables on ex-Obliteratus trunk; `strata_bench.py --runs 1`; no retained per-request JSON for poly.13/14 in the repo. Needs rerun/raw JSON before upstream submission. | One results-only benchmark report PR; keep Strata rows out; separate from engine changes. |
| SM61-015 | `$STACK/bench/results.metrics.jsonl` | Local sanitized metrics (182 rows; 14 rows `phase=polystrata_qwen4` plus 2 older `strata-poly` rows). Older models (`Qwen4-35B-A3B-Uncensored-IQ4_XS`/`UD-IQ4_XS`) and older args (`--ple-gguf`, `--basinkv`, etc.); no prompts. Not upstream format. | `BENCH_REPORT` supporting evidence / `KEEP_LOCAL` raw source; convert only with rerun/validated per-run JSON. | Same report folder as SM61-014; per-run `results.json` (and any small scripts/prompts) under `docs/bench-results/...`. | None. | Default no; no. | Data only. | Has per-request engine timings (`timings_pp/tg1/tg2`, VRAM peak), but old pins/releases and no prompts; insufficient alone for a standards-based report. | Fold into the single benchmark report PR (SM61-014); do not create a second data PR. |
| SM61-016 | `$STACK/bench/bench.py` (+ `vision.py`, `bench/README.md`) | Local harness; upstream already has `tools/strata_bench.py` and `tools/bench.sh`. | `KEEP_LOCAL`. | None. | None. | No; no. | Python. | Optional local harness. | None. |
| SM61-017 | `$STACK/MODELS.md` (+ `models.lock`, `MANIFEST.md`) | Local catalogue/pins/paths; not upstream. | `KEEP_LOCAL`. | None. | None. | No; no. | Docs. | None. | None. |
| SM61-018 | `$STACK/BUILD.md` | Local multi-engine build pins/commands; PolyStrata command uses `--target strata-poly`-equivalent full build, `-DSTRATA_POLY_MMQ=ON`, `-DSTRATA_EXPERIMENTAL_SM60=ON`, CUDA 12.8. Upstream `docs/OLDER_GPUS.md` already documents CUDA 12 `strata-poly` compilation; `docs/SOURCE_INSTALL.md` direct NVIDIA command only shows `--target strata` (possible small docs gap; not a local patch). | `KEEP_LOCAL` for the local pinned file. Optional separate `PR_DIRECT` docs fix if coordinator wants: document `--target strata-poly` in source build; do not bundle with benchmark or `#340`. | Optional: `docs/SOURCE_INSTALL.md`, `docs/OLDER_GPUS.md` (docs only). | None (docs only; no engine files). | Default no; focused docs fix can go PR; no issue required. | Docs mention CUDA 12 flags; no code impact. | Local build not benchmarked as an upstream report; `#340` covers MMQ prompt workaround. | Keep local; if pursued, one separate `[Docs]` PR only for source-build target clarity (not part of main PolyStrata pack unless requested). |
| SM61-019 | `$STACK/README.md` (+ `architecture.md`, `architectures.md`) | Local overview; mixed engines; stale `architecture.md:53` says local PolyStrata patch exists while native `--ple-gguf` is upstream. | `KEEP_LOCAL`; fix local doc if desired (no upstream PR). Strata content belongs Scope B if ever routed. | None. | None. | No; no. | Docs. | Local numbers. | None. |
| SM61-020 | `$STACK/strata_poly_kindi_configs.md` | Local mixed notebook: Strata section 1, PolyStrata section 2, Kindi section 3. PolyStrata flags all verified at HEAD; Strata-only levers (`STRATA_I8_PASCAL_GRID`, `STRATA_HC_SPLIT` etc.) are core/Strata, not strata-poly. | `KEEP_LOCAL`; Strata sections are `WRONG_REPO_ROUTE` to `Niko1221/Strata` if ever upstreamed; PolyStrata measured rows feed `BENCH_REPORT` only. | None directly; extract PolyStrata rows into report folder (SM61-014). | None; do not edit core files. | No; no (do not batch issues). | Docs; PolyStrata rows CUDA sm_61. | Measured locally (pre/post-x16; one-run provisional); includes rejected lever notes; not conformant format. | Split Strata/PolyStrata; report one benchmark PR, no code PRs from notebook. |
| SM61-021 | `$STACK/scripts/run_qwen4.sh` (+ `configs/strata/strata-qwen4-obliteratus.json.in`) | Strata-engine launcher/config (Qwen4 on `strata`), not `strata-poly`. | `WRONG_REPO_ROUTE` to `Niko1221/Strata` (Scope B); local rig file stays `KEEP_LOCAL`. | None for PolyStrata. | Would be wrong repo; launcher config not core files, but belongs to Strata scope. | No; no. | CUDA/shell (Strata engine). | Strata benchmark evidence (All_benchmarks 1.3), not PolyStrata. | None for PolyStrata; Strata Scope B may decide. |
| SM61-022 | `$STACK/scripts/run_polystrata_qwen4.sh` (+ `configs/polystrata/polystrata-qwen4-obliteratus*.json.in`, `polystrata-qwen4-isvalorum-iq3s-128k.json`) | All flags present at PolyStrata HEAD; `server.py --engine strata` is valid for `strata-poly` (`terminal/serve/server.py:16897`). Launcher uses local paths/worktrees. | `KEEP_LOCAL` (rig launcher/configs); no upstream code change. | None. | None. | No; no. | CUDA shell; configs use CUDA sm_61 builds. | Local measured results (128K/4K/64K etc.) feed benchmark candidate. | None upstream (config paths are rig-specific); benchmark report only. |
| SM61-023 | `$STACK/scripts/run_polystrata_poly13.sh` + `$STACK/scripts/build-polystrata-poly13.sh` + `configs/polystrata/polystrata-qwen4-poly13-*.json.in` | Options verified at HEAD (`STRATA_POLY_MMQ`, `STRATA_EXPERIMENTAL_SM60`, target `strata-poly`, `STRATA_GGML_DIR=third_party/strata-llama` exists). Local pin `v0.2.20-poly.13` (`7c055a7`) is behind mirror HEAD `5f617bd`. | `KEEP_LOCAL` (build/launcher for older release); do not propose default MMQ change (`#340` open). | None. | None. | Default no; issue-first no. | CUDA sm_61 build; HIP/SYCL not touched. | `docs/POLY13.md` + All_benchmarks 1.3c one-run provisional; NIAH 128K 1/1 only. | No PR; data feeds SM61-014 report after rerun on current release/HEAD. |
| SM61-024 | `$STACK/scripts/download-isvalorum-qwen4.sh` (+ `prepare-isvalorum-single-shard.sh`) | Local model acquisition/split-header helper; not upstream. | `KEEP_LOCAL`. | None. | None. | No; no. | Shell/Python. | IsValorum results in All_benchmarks 1.3d (one run); optional benchmark configuration only. | None; data optionally in report. |
| SM61-025 | `$STACK/docs/QWEN4_PACK.md` + `$STACK/docs/POLY13.md` | Mixed: `POLY13.md` is `strata-poly` build/bench note; `QWEN4_PACK.md` documents Strata pack/profile/MTP tools absent from PolyStrata mirror (PolyStrata docs say direct GGUF, no `iq_pack`). | `KEEP_LOCAL`; `POLY13` data -> `BENCH_REPORT`; Strata-only `QWEN4_PACK` workflow -> `WRONG_REPO_ROUTE` to `Niko1221/Strata` if ever upstreamed. | Report folder as SM61-014; no PolyStrata doc PR for Strata pack steps. | None; keep 0-byte core untouched. | No; no. | Docs; PolyStrata rows CUDA sm_61. | Poly.13 one-run provisional; `QWEN4_PACK` mostly Strata pipeline description. | Split PolyStrata benchmark evidence from Strata pack/profile instructions. |
| SM61-039 | `$STACK/tools/repack_experts_type.py` | Local Qwen4 expert repack tool; Q3_K result rejected; PolyStrata reads GGUF in place. | `KEEP_LOCAL`. | None. | None. | No; no. | Python. | Negative Q3_K benchmark only. | None. |
| SM61-076 | `$STACK/scripts/check_gpu_free.sh` (+ `with-gpu-lock.sh`) | Local VRAM/GPU safety wrappers used by PolyStrata launchers. | `KEEP_LOCAL`. | None. | None. | No; no. | Shell. | None. | None. |
| SM61-078 | `$STACK/scripts/check-sm61-ptx.sh` (+ `tests/test_check_sm61_ptx.sh`) | Local PTX scanner/compile gate; upstream has `tools/check_cuda_spills.py`, `tools/check_isa_guard.py`. | `KEEP_LOCAL` (no upstream PR). | None. | None. | No; no. | CUDA tooling/Python. | None for engine. | None. |
| SM61-080 | `$STACK/scripts/ple-pagecache-audit.py` (+ `tests/test_ple_hotlist.py`) | Local Linux mmap+mincore PLE residency probe; no equivalent upstream tool found. Related open issue `#756` covers `--ple-direct` counters, not residency probe. | `KEEP_LOCAL` (not a bugfix; avoid speculative feature issue). | None (if maintainers ever ask, `terminal/tools/` is allowed, not core). | None. | Default no; feature would be issue-first if ever proposed. | Python/Linux. | Tested locally; not engine benchmark. | None. |
| SM61-081 | `$STACK/scripts/expert-hotlist-tool.py` (+ `tests/test_ple_hotlist.py`) | Local parser/hotlist exporter for STRP/PolyStrata text/EXWP0001; upstream has `terminal/tools/blend_poly_profile.py`, `histogram_profile.py`; local tool hardcodes Qwen4 0..40/0..255. | `KEEP_LOCAL`. | None. | None. | No; feature issue-first if ever proposed. | Python. | Local coverage measurements; not engine benchmark. | None. |
| SM61-082 | `$STACK/scripts/kv-trace-proxy.py` (+ `kv-trace-report.py`, `tests/test_kv_trace_proxy.py`) | Local generic OpenAI/Anthropic KV trace proxy; not PolyStrata-specific. | `KEEP_LOCAL`. | None. | None. | No; no. | Python. | Local tests; not engine benchmark. | None. |
| SM61-087 | `$STACK/scripts/bootstrap.sh` + `build-all.sh` + `verify.sh` | Local stack automation; `build-all.sh` clones PolyStrata at local pin `3649b66fa`, builds `strata-poly` with MMQ/sm60 flags. | `KEEP_LOCAL`. | None. | None. | No; no. | Shell/CMake/CUDA. | None. | None. |
| SM61-089 | `$STACK/docs/ROUTER.md` | Local router doc; mentions PolyStrata model route. | `KEEP_LOCAL`. | None. | None. | No; no. | Docs. | None. | None. |
| SM61-091 | `$STACK/.env.example` | Local env template (`QWEN4_ROOT`, router bind). | `KEEP_LOCAL`. | None. | None. | No; no. | Shell/env. | None. | None. |

Items not listed above are out of PolyStrata scope: `SM61-001..005` (llama.cpp / Scope A), `SM61-008` (llama.cpp), `SM61-026..038` (Extensa/mostly local), `SM61-040..046` (parakeet), `SM61-047..049` (ASR), `SM61-050..055` (audio.cpp/TTS), `SM61-056..066` (sd.cpp/TTI), `SM61-067..069` (Kindi), `SM61-070..075` (OCR), `SM61-077` (swap), `SM61-079` (steering), `SM61-083..086` (DS4/DUNNO), `SM61-088` (KoboldCpp), `SM61-090` (nvdriver draft). None contains a `strata-poly` change.

## 6. Benchmark report candidates

### Upstream format and separation requirements

From `$STACK/.upstream-cache/PolyStrata/docs/COMMUNITY_BENCHMARKS.md`:

- PolyStrata’s own `strata-poly` reports are listed **separately** from Strata’s Qwen3.8 engine reports under “The models PolyStrata adds” (lines 21–114); the page intro still uses Strata wording and line 448 wrongly says PR against `Niko1221/Strata:main` (flagged above).
- Results-only PR adds one folder `docs/bench-results/YYYY-MM-DD-<hardware>/` (or current naming convention `YYYY-MM-DD-community-<gpu>-<model>/`) with `README.md`, per-run JSON/CSV, and small scripts/prompts. Keep separate from engine changes.
- Template sections required:
  - `# Community benchmark on GPU name` + “Measured on DATE by HANDLE...”
  - `## Hardware and software` (GPU/VRAM, CPU, RAM, storage, PCIe link, OS, driver, CUDA/ROCm, PolyStrata commit, engine version, release/source build, background/power limits)
  - `## Model and configuration` (repo/revision, quantization, GGUF filenames, vision/packs/profiles, context/KV/cache/prefill/low-RAM, MTP/reasoning/sampling/calibration, exact launch command)
  - `## Method` (prompts/scripts link, output cap, repetitions, warm-up, loading, prompt reuse, expert-cache state, timing boundaries, memory measurement)
  - `## Results` table: `Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range`; link per-run data/logs; include failures/skipped cases; total latency/memory observations with units when measured.
  - `## Correctness and limitations` (checks, expected/observed, untested behavior; use `not measured` for missing values).
- One model/GPU/context is enough; report all measured runs; publish poor results/failures; never omit cases not produced.
- `docs/BENCHMARK_PROTOCOL.md` is still draft (`strata-qwen38-thinking-v1-draft.1`), and `strata bench run --suite standard-v1` targets the Qwen3.8 Flash-Next profile, not Qwen4. Do not label a Qwen4 `strata-poly` report as a standard-protocol result; use the community guide and report template (existing reports are legacy/nonstandard).
- `python tools/bench_results_index.py` regenerates `docs/bench-results/README.md`; `--check` must pass.

### Candidate A — primary `BENCH_REPORT`

**Title:** `[Benchmark] GTX 1080 8 GB (Pascal, CUDA 12 engine): Qwen4-35B-A3B uncensored IQ4_XS, BasinKV sphere/wht_int4 + MTP sidecar on strata-poly`

**Source evidence:** `$STACK/All_benchmarks.md` sections 1.3, 1.3a, 1.3c, 1.3d; `$STACK/docs/POLY13.md`; `$STACK/strata_poly_kindi_configs.md` section 2; `$STACK/bench/results.metrics.jsonl` (older poly rows only).

**Existing numbers (one run/config, provisional):**
- GTX 1080 8 GB `sm_61`, i7-6700K 4C/4T, 31 GiB DDR4-2666, NVMe, PCIe Gen3 x16 post-fix, driver 580.196.11, CUDA 12.8.61.
- `strata-poly` source builds: `v0.2.20-poly.13` (`7c055a7`), poly.14 (`f145c0a`), production `main 3649b66fa` + `-DSTRATA_POLY_MMQ=ON`; CUDA 12.8; target `strata-poly`.
- Qwen4-35B-A3B uncensored `IQ4_XS` (benthecarman), `--basinkv --basinkv-index sphere --basinkv-kv-quant wht_int4`, `--ple-direct`, `--ram-experts-mib -1`, `--stage-ring 1 --stage-next 1 --prompt-batch 2048`, `--defer-rank 4`, `--no-draft` vs MTP sidecar `Q4_0` + `--draft-screen`.
- Examples: poly.13 32K chat 44.3 tok/s (4K 35.9 / 16K 43.4, 2,469 experts), 128K chat 41.9 (4K 38.8 / 16K 44.7, 2,458 experts); `sphere/wht_int4` 32K chat 32.7 vs `quest/int8` 31.0; main+MMQ 128K 4K/64K prefill 702.4/414.5 and decode 35.0/35.3 (ex-Obliteratus trunk; not benthecarman); poly.14 vs poly.13 benthecarman table in 1.3d; 128K NIAH depth 50 found once (1/1, not 4/4).

**Gaps / work before submission:**
- Local pins are behind mirror HEAD (`5f617bd`, which includes poly.15/poly.16-era changes and `#740`, `#837` is on poly.14). Rebuild/re-measure on a named commit/release to match the report.
- Retain per-request JSON/CSV and prompts/scripts; local `bench/results.metrics.jsonl` is older-model data and has no prompts; poly.13/poly.14 tables are aggregate only.
- Aim for ≥3 measured runs with median/range; if only one run exists, state that explicitly. Report actual prompt/reused/generated tokens and TTFT; current tables mix `strata_bench.py` chat/prompt rates.
- Do not claim standard protocol (`strata bench run --suite standard-v1` is Qwen3.8 draft).
- Coordinate with open PR `#837` (same GTX 1080/i7-6700K, different model quant `UD-Q4_K_XL` and setup defaults). This candidate differs in model (`benthecarman` IQ4_XS uncensored) and configuration (BasinKV sphere/wht_int4 + MTP sidecar + MMQ), so it is not a duplicate; link/reference `#837` and `#843` in Related discussion or PR body.
- Note the wrong-repo contributor/benchmark link inconsistency before opening the PR (or land the docs fix first).

### Candidate B — optional extension

IsValorum 3-bit Qwen4 variant (`VAL-APEX-MiniPlus-V3-Abliterated`, 128K, `sphere/wht_int4`, 4,475→4,569 experts, 8.9 GiB pinned; short chat 32.5 no-draft vs 49.0 agent with MTP) from `All_benchmarks.md` 1.3d / `docs/REJECTED.md`. Same hardware; one run; can be included as a second configuration in the Candidate A report if rerun with the same protocol, or left in local notes. Do not create a separate PR without raw data.

### Candidate C — negative / limitations material

Local rejected levers (`--vram-pool`, `--cold-lut`, `DMTP q8`, `--draft-head-q4`, etc., in `$STACK/docs/REJECTED.md` and `strata_poly_kindi_configs.md`) can be cited in the report’s “Correctness and limitations” or discussed as local experience; they are not separate upstream PRs.

## 7. Cross-repo overlaps

- **Strata core (Scope B / `Niko1221/Strata`)**: `SM61-006`, `SM61-021`, the Strata sections of `SM61-020`, the Strata pack/profile/MTP workflow in `SM61-025`, and the Strata build slices of `SM61-018` belong to Strata, not PolyStrata. Any edit to `engine/include/` or `engine/src/` outside `engine/src/poly/` is forbidden in PolyStrata by the 0-byte rule; such fixes must go upstream to Strata first.
- **Shared Strata SM61 core features**: `STRATA_DEQUANT_WIDE`, `STRATA_SM61_TABLE`, `STRATA_DENSE_F32`, `STRATA_IQ_STAGE_TABLES`, `STRATA_SM60_PERF`, `STRATA_Q8_SM60`, `STRATA_HC_SPLIT`, `STRATA_I8_PASCAL_GRID`, `STRATA_DP4A` fallback are shared core/Strata work already present in PolyStrata via merge (or absent), not local PolyStrata PRs. Do not duplicate Qwen3.8/Strata core fixes in PolyStrata.
- **Benchmark separation**: `All_benchmarks.md` and `strata_poly_kindi_configs.md` contain both Strata and PolyStrata results. Only `strata-poly` rows go to PolyStrata `docs/bench-results`; Strata Qwen4 rows go to Niko1221/Strata. PolyStrata `docs/COMMUNITY_BENCHMARKS.md` explicitly separates “The models PolyStrata adds” (`strata-poly`) from Strata’s Qwen3.8 reports.
- **Open cross-card issues**: `#340` (Turing prompt/MMQ), `#869` (V100 decode regression), `#818` (sm_75 decode regression) are upstream issue threads; local sm_61 use of `-DSTRATA_POLY_MMQ=ON` is the known workaround, not a new fix. Any new evidence should be a comment/benchmark on the existing thread, not a duplicate issue.
- **Qwen4 model handling**: PolyStrata upstream already has `--ple-gguf` (native) and direct 2-shard GGUF loading (`docs/models/qwen4.md`); local `QWEN4_PACK.md`’s Strata `pack-trunk40`/`iq_pack.py`/`qwen4_split_gguf.py`/`mtp_qwen4_rt.py` workflow is not a PolyStrata gap; do not propose it as a PolyStrata docs change.

## 8. Open risks / blockers

1. **Wrong-repo links in live PolyStrata**: `.github/CONTRIBUTING.md`, issue templates, `.github/scripts/item-check.js`, `docs/COMMUNITY_BENCHMARKS.md:448`, `docs/BENCHMARK_PROTOCOL.md:455` point contributors/benchmark submitters to `Niko1221/Strata`; the issue bot repeats that link. Proposed fix: one focused `[Docs] fix contributor and benchmark links to PolyStrata` PR (files above; retain intentional upstream core-route lines and release/feed references; run `python tools/check --only docs` and JS tests). Until fixed, flag before submitting any report/issue so it is not posted to the wrong repo.
2. **Benchmark duplication and freshness**: open `#837` already covers GTX 1080 `Qwen4-35B-A3B UD-Q4_K_XL` on poly.14; open `#843` covers GTX 1070 Inkling. Local report candidate differs in model quant/configuration but uses older pins (`3649b66fa`/poly.13/poly.14) and one-run provisional data without retained raw per-request JSON/prompts for poly.13/14. Rerun on a current commit/release with `--runs 3` and raw evidence before submission; do not label the numbers as current HEAD results.
3. **MMQ default on `sm_61`**: local builds rely on `-DSTRATA_POLY_MMQ=ON`; `#340` is open for Turing `sm_75` and maintainers committed to keeping MMQ as an option. No paired `sm_61` default-vs-MMQ A/B exists in local files, so no default-change issue/PR is justified; measure same-commit default vs MMQ before adding `sm_61` data to `#340`.
4. **Local data vs upstream HEAD drift**: mirror HEAD `5f617bd` is newer than local production pin `3649b66fa` and poly.13/14 (`7c055a7`/`f145c0a`); local notes still say `#586` unmerged (it merged 2026-12-10), `architecture.md:53` still mentions a local `--ple-gguf` patch (obsolete), and local build/launcher scripts point to local worktrees. Refresh local pins/docs before citing numbers or submitting.
5. **Search API rate limit**: targeted `gh api` issue/PR checks succeeded, but broad keyword searches via `gh search issues` returned HTTP 403 after quota. Older or unqueried issues/PRs may contain additional duplicates; re-run duplicate searches before posting.
6. **Evidence quality**: all audit findings are static/read-only from local files and the live mirror; no GPU build or hardware run was performed in this audit. Local benchmark numbers are self-reported repository data, not independently reproduced here; `#340`/`#419`/`#188`/`#516` facts are from live GitHub responses on 2026-12-20. `UNVERIFIED_OFFLINE` applies to any duplicate not covered by the targeted queries/list pages.

### Recommended minimal PolyStrata actions

1. **Drop/verify `SM61-007`**: confirm native `--ple-gguf` works on current local build; remove historical patch from active stack/docs references.
2. **One `[Docs]` PR**: fix contributor/benchmark/issue-template links and wording from `Niko1221/Strata` to `simplexai-labs/PolyStrata` (keeping intentional upstream core-route and release-feed references); no engine/core files touched.
3. **One `BENCH_REPORT` PR** (after rerun/raw data): `strata-poly` Qwen4 report for GTX 1080 `sm_61` under `docs/bench-results/…/README.md` + per-run JSON/CSV + scripts/prompts + `docs/bench-results/README.md` index; separate from Strata Qwen3.8/Strata core rows; coordinate with `#837`/`#843`.
4. **No PolyStrata code PRs from this inventory**: `SM61-006/021` and Strata sections route to `Niko1221/Strata`; `SM61-007` and `#740` are already upstream; remaining local PolyStrata items are rig launchers/configs/tools (`KEEP_LOCAL`) or shared local tools with no upstream bugfix.
