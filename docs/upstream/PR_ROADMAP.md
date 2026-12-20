# PR Roadmap — human-executed submission checklist

Generated 2026-12-20 from `docs/upstream/CONTRIBUTION_MATRIX.md`, the three audits, and the three `upstream-prs/*/manifest.json` files. All packs are local drafts. Nothing has been pushed, posted, or opened on GitHub. Human review and explicit confirmation are mandatory for every command below (llama.cpp AGENTS.md and the plan's hard safety gate).

## Manifest counts (keep in sync)

| Pack | Manifest items | PR_DIRECT | ISSUE_FIRST | BENCH_REPORT | ALREADY_UPSTREAM | KEEP_LOCAL | Files |
|---|---:|---:|---:|---:|---:|---:|---|
| `llama.cpp` | 11 | 1 | 5 | 0 | 2 | 3 | 1 patch, 1 PR draft, 5 issue drafts, `bench-plan.md` |
| `Strata` | 5 | 0 | 4 | 0 | 1 | 0 | 4 issue drafts, `bench-plan.md` |
| `PolyStrata` | 4 | 1 | 0 | 2 | 1 | 0 | 1 `[Docs]` patch + PR draft, 1 provisional benchmark PR draft, `bench-plan.md` |
| **Total** | **20** | **2** | **9** | **2** | **4** | **3** | 20 files under `upstream-prs/` |

Matrix-wide dispositions across the 91 inventory items: 1 `PR_DIRECT`, 9 `ISSUE_FIRST`, 2 `BENCH_REPORT`, 4 `ALREADY_UPSTREAM`, 54 `KEEP_LOCAL` (3 recorded in the llama manifest + 51 local-only outside manifests), 21 `WRONG_REPO_ROUTE` to other upstream owners outside these three packs. The PolyStrata `[Docs]` link fix (`POLYSTRATA-04`) is an audit follow-up with no SM61 inventory ID.

## Submission order (spaced out — no PR burst)

Follow the priority order below. Submit at most one item per repo per review cycle, wait for maintainer feedback, and re-run the duplicate check immediately before every action. Never post all drafts at once.

### P0 — build fixes / bugs

No P0 item is ready for submission in the three target-repo packs. The matrix's P0 rows are outside these packs and route to other owners (`dialectmaterial/extensa` SM61-026/027/028, `mudler/parakeet.cpp` SM61-046, `leejet/stable-diffusion.cpp` SM61-062); they need their own rebase/evidence before any upstream action.

### P1 — opt-in fix / docs candidate

#### 1. PolyStrata `[Docs]` contributor link fix (audit follow-up, `POLYSTRATA-04`)

Draft: `upstream-prs/polystrata/DOCS-01-fix-wrong-repo-links.md`; patch: `upstream-prs/polystrata/02-fix-wrong-repo-links.patch`. This is the smallest change in the packs. It touches docs, issue forms and bot text only, with 0-byte diff on Strata core files. Re-run the duplicate search before posting.

```bash
STACK="$(git rev-parse --show-toplevel)"

# Re-check duplicate work before posting
gh pr list --repo simplexai-labs/PolyStrata --state open --search "CONTRIBUTING"

cd /path/to/human/PolyStrata
git fetch origin
git switch -c docs/fix-wrong-repo-links origin/main
git apply --check "$STACK/upstream-prs/polystrata/02-fix-wrong-repo-links.patch"
git apply "$STACK/upstream-prs/polystrata/02-fix-wrong-repo-links.patch"
python3 tools/check_links.py
python3 -W ignore -m unittest tools/test_check_links.py -q
node --test .github/scripts/item-check.test.js
git add .github docs
git commit -m "[Docs] fix contributor and benchmark links to PolyStrata"
git push -u origin docs/fix-wrong-repo-links
gh pr create --repo simplexai-labs/PolyStrata \
  --title "[Docs] fix contributor and benchmark links to PolyStrata" \
  --body-file "$STACK/upstream-prs/polystrata/DOCS-01-fix-wrong-repo-links.md"
```

#### 2. llama.cpp PR_DIRECT — Spark2.5 final-layer input (`SM61-003`, `LLAMA-03`)

Draft: `upstream-prs/llama-cpp/PR-01-spark25-final-layer-input.md`; patch: `upstream-prs/llama-cpp/01-spark25-final-layer-input.patch`. Only submit after the human runs the hardware test from the PR draft/bench-plan (a Spark2.5 target whose draft `target_layer_ids` includes `n_layer`; current GGUFs do not exercise it) and confirms the duplicate search is still clear. New llama.cpp contributors may have only one open PR at a time.

```bash
STACK="$(git rev-parse --show-toplevel)"
cd "$STACK"

# Re-check duplicate work and contributor PR limit
gh issue view 31295 --repo ggml-org/llama.cpp --comments
gh pr list --repo ggml-org/llama.cpp --state open --search "spark2-5 target_layer_ids"
gh pr list --repo ggml-org/llama.cpp --author @me --state all

# Apply in a human fork/clone of ggml-org/llama.cpp (replace /path/to/human/llama.cpp)
cd /path/to/human/llama.cpp
git fetch origin
git switch -c spark25-final-layer-input origin/master
git apply --check "$STACK/upstream-prs/llama-cpp/01-spark25-final-layer-input.patch"
git apply "$STACK/upstream-prs/llama-cpp/01-spark25-final-layer-input.patch"
git diff --stat

# Build and run the hardware test from the draft before committing/pushing.
# Then commit with the required trailer (never Co-authored-by:):
git add src/models/spark2-5.cpp
git commit -m "spark2-5 : capture final layer input for target_layer_ids" -m "Assisted-by: DeepSeek"
git push -u origin spark25-final-layer-input
gh pr create --repo ggml-org/llama.cpp \
  --title "spark2-5 : capture final layer input for target_layer_ids" \
  --body-file "$STACK/upstream-prs/llama-cpp/PR-01-spark25-final-layer-input.md"
```

### P2 — scope-agreement issues before any PR

All nine items below are `ISSUE_FIRST`. Do not open a PR until maintainers agree in the issue. Keep titles and AI/AI-disclosure notes as drafted; llama.cpp requires `Assisted-by: DeepSeek` on any later commit, never `Co-authored-by:`, and public text ending `_Written with DeepSeek_`.

#### llama.cpp issues (post one at a time; re-check duplicates first)

```bash
STACK="$(git rev-parse --show-toplevel)"

# 3. D=72 sm_61 int8 FA kernel (SM61-004) - coordinate on open #34204/#34201/#34930
gh issue view 34204 --repo ggml-org/llama.cpp --comments
gh issue create --repo ggml-org/llama.cpp \
  --title "cuda : sm_61 D=72 int8 flash-attention kernel for PaddleOCR-VL ViT" \
  --body-file "$STACK/upstream-prs/llama-cpp/ISSUE-01-sm61-d72-int8-fattn.md"

# 4. Winograd Conv3D opt-in (SM61-058) - only after above has been reviewed / spaced out
gh search prs --repo ggml-org/llama.cpp --state open -- "winograd conv3d"
gh issue create --repo ggml-org/llama.cpp \
  --title "cuda : opt-in Winograd Conv3D path for Pascal sm_61" \
  --body-file "$STACK/upstream-prs/llama-cpp/ISSUE-02-winograd-conv3d-sm61.md"

# 5. Winograd Conv2D opt-in (SM61-059)
gh issue create --repo ggml-org/llama.cpp \
  --title "cuda : opt-in Winograd Conv2D and pointwise SGEMM path for pre-Turing CUDA" \
  --body-file "$STACK/upstream-prs/llama-cpp/ISSUE-03-winograd-conv2d-sm61.md"

# 6. Pascal FA2 int8 maskless/non-causal (SM61-060) - overlaps #34201/#34930/#34204
gh issue create --repo ggml-org/llama.cpp \
  --title "cuda : Pascal sm_61 int8 flash-attention (FA2) kernel, non-causal maskless scope" \
  --body-file "$STACK/upstream-prs/llama-cpp/ISSUE-04-fa2-pascal-int8.md"

# 7. Vision FFN non-block-aligned conversion padding (SM61-072)
gh search issues --repo ggml-org/llama.cpp "PaddleOCR mmproj feed_forward_length"
gh issue create --repo ggml-org/llama.cpp \
  --title "conversion : pad non-block-aligned vision FFN width for PaddleOCR-VL mmproj" \
  --body-file "$STACK/upstream-prs/llama-cpp/ISSUE-05-conversion-pad-vision-ffn.md"
```

#### Strata issues (low priority, optional; `[Area]` prefix required)

These four are optional tooling proposals, not blockers. Strata rules warn against speculative issue batches; post at most one at a time and only if the human still wants that tool.

```bash
STACK="$(git rev-parse --show-toplevel)"

# 8. Expert type repack tool (SM61-039) - Q3_K was measured negative; low priority
gh issue create --repo Niko1221/Strata \
  --title "[Other] Add opt-in Qwen4 routed-expert type repack tool" \
  --body-file "$STACK/upstream-prs/strata/ISSUE-01-repack-experts-type-tool.md"

# 9. sm_61 PTX guard scanner (SM61-078)
gh issue create --repo Niko1221/Strata \
  --title "[Other] Add opt-in sm_61 CUDA PTX guard scanner" \
  --body-file "$STACK/upstream-prs/strata/ISSUE-02-check-sm61-ptx-tool.md"

# 10. PLE page-cache residency audit (SM61-080)
gh issue create --repo Niko1221/Strata \
  --title "[Other] Add opt-in PLE page-cache residency audit tool" \
  --body-file "$STACK/upstream-prs/strata/ISSUE-03-ple-pagecache-audit-tool.md"

# 11. STRP v1 profile coverage tool (SM61-081)
gh issue create --repo Niko1221/Strata \
  --title "[Other] Add opt-in STRP v1 expert profile coverage tool" \
  --body-file "$STACK/upstream-prs/strata/ISSUE-04-strp-profile-coverage-tool.md"
```

### P3 — benchmark reports (only after rerun + raw artifacts)

#### PolyStrata benchmark report (`SM61-014`, `SM61-015`, `POLYSTRATA-01/02`)

Draft: `upstream-prs/polystrata/PR-01-benchmark-gtx1080-qwen4-iq4xs.md`. It is marked **DRAFT — NOT READY TO POST**: the local numbers are one-run provisional from pins behind mirror HEAD and lack retained per-request JSON/prompts. Complete `upstream-prs/polystrata/bench-plan.md` first (current named commit, 3 interleaved runs, raw results, fixed prompts/scripts, thermal/PCIe checks).

```bash
STACK="$(git rev-parse --show-toplevel)"

# Only after the rerun in upstream-prs/polystrata/bench-plan.md is complete:
cd /path/to/human/PolyStrata
git fetch origin
git switch -c benchmark-gtx1080-qwen4-iq4xs origin/main
mkdir -p docs/bench-results/YYYY-MM-DD-community-gtx1080-qwen4-iq4xs
# Put README.md (community template heading "# Community benchmark on NVIDIA GTX 1080 8 GB (sm_61)"),
# per-run JSON/CSV, prompts and scripts in that folder.
python tools/bench_results_index.py
python tools/bench_results_index.py --check
git add docs/bench-results
git commit -m "[Benchmark] GTX 1080 8 GB: Qwen4-35B-A3B IQ4_XS on strata-poly"
git push -u origin benchmark-gtx1080-qwen4-iq4xs
# Re-check open #837/#843 coordination and the wrong-repo docs links before posting.
gh pr create --repo simplexai-labs/PolyStrata \
  --title "[Benchmark] GTX 1080 8 GB (Pascal, sm_61): Qwen4-35B-A3B IQ4_XS on strata-poly" \
  --body-file "$STACK/upstream-prs/polystrata/PR-01-benchmark-gtx1080-qwen4-iq4xs.md"
```

Also flag (do not bundle into the report): live PolyStrata `.github/CONTRIBUTING.md`, issue templates, `.github/scripts/item-check.js`, `docs/COMMUNITY_BENCHMARKS.md:448`, and `docs/BENCHMARK_PROTOCOL.md:455` still point contributors to `Niko1221/Strata`. The separate focused `[Docs]` fix is packaged as `POLYSTRATA-04` (section 1 above); post it before or instead of the report, while keeping intentional upstream core-routing text.

#### Strata benchmark evidence

No Strata `BENCH_REPORT` is submitted because the local notebook claims lack raw paired artifacts. Use `upstream-prs/strata/bench-plan.md` to run the missing same-day paired measurements before proposing any report or default change.

## ALREADY_UPSTREAM — safe to delete / stop applying locally

These four inventory items are already upstream and should not be resubmitted:

- **SM61-001** — Aion Instruct model support, merged as llama.cpp PR #34205 (`77aef257b3`). Aion hunks were dropped from `patches/llama-qwen4/0001-spark-dspark-aion.patch`; verify local Aion GGUF loads on current llama.cpp HEAD.
- **SM61-002** — Spark2.5 DFlash main support, merged via llama.cpp #34316/#34254/#34431/#29286 (`fc_norm`, optional Q/K norms, `wqkv_gate`, erf GELU, per-layer input). Those hunks were dropped from `patches/llama-qwen4/0001-spark-dspark-aion.patch`; only the residual old-GGUF `n_swa += 1`/`markov_w1` compatibility change remains local and must not be submitted as-is (tracked by open #31985). Local production `spark` profile already runs stock llama.cpp.
- **SM61-006** — Strata Qwen4 sm_61 work, superseded by Strata v0.2.29+/current 0.2.35 / engine 0.1.85. Removed from the local tree: `patches/historical/strata-qwen4/` (including `qwen4-sm61.patch` and `BASE_COMMIT.txt`). Also already upstream in Strata at HEAD: `STRATA_DEQUANT_WIDE`, `STRATA_SM61_TABLE`, `STRATA_DENSE_F32`, `STRATA_IQ_STAGE_TABLES`, `STRATA_PDL_RESTRICT`/`kPdlPrefetch`, `STRATA_EXPERIMENTAL_SM60`, `STRATA_I8_PASCAL_GRID` — do not PR them again.
- **SM61-007** — PolyStrata `--ple-gguf` shard loader, native upstream (#496). Removed from the local tree: `patches/historical/polystrata/` (including `0001-ple-gguf-shard.patch` and `BASE_COMMIT.txt`). Current PolyStrata HEAD also already contains the sm_61 `__grid_constant__` build fix (#740) and shared `STRATA_*` sm_61 switches; do not duplicate.

Other already-upstream cleanup spotted by audits (not separate inventory dispositions): llama.cpp `conv2d.cu` `use_simt` eligibility and `common.cuh` `ggml_cuda_i8_blas_available` hunk in `patches/sd.cpp/ttv-ggml-cumulative.patch` are obsolete (first already upstream, second absent at HEAD); control-vector #33786 is merged (local docs claiming it missing are stale); `ggml.cpp` `--moe-cache-mib/--moe-cache-cpu-share/--moe-cache-fit`, `--ple`/`--shard`, `--spec-type draft-mtp/dspark/dflash` already exist.

## KEEP_LOCAL — remain private to sm61-ai-stack

**54 inventory items** stay local (3 local-to-llama items recorded in the llama manifest: SM61-005 debug op profiler, SM61-061 Pascal graphs duplicate of #27721, SM61-073 NVML stub tracked by #32847; 51 local-only outside manifests):

- **Rig launchers / configs / CLI (SM61-008–011, 016–017, 021–024, 047–049, 054, 065, 069, 086–091):** `run_llama.sh` profiles, llama-swap template, `sm61` CLI, `gpu-run.sh`, local bench harness, models manifest, Strata/PolyStrata launchers (flags already upstream), IsValorum helpers, ASR/Cohere client scripts, TTS config/batch, TTI/TTV launchers, Kindi launcher, DUNNO wrapper, setup/build pipeline, KoboldCpp, router doc, nvdriver draft, `.env.example`.
- **Machine/rig notes and local reports (SM61-012–013, 018–020, 025, 036–038, 055, 066, 075):** benchmark method, hardware/system notes, pinned build doc, README/architecture, mixed config notebooks, Extensa reports/harness, TTS report, TTI/TTV reports, OCR reports; refresh stale pins locally before citing.
- **Local-only tools and debug/negative artifacts (SM61-033–035, 051–053, 057, 064, 070–071, 074, 076–077, 079, 082–084):** Extensa negative/opt-in patch and porting docs, standalone Reverb engine/tools, sd.cpp debug profiler/archive patches, OCR pipeline/bench scripts, GPU safety wrappers, swap setup, steering assets, KV trace proxy, DS4 common/audit docs.
- **Duplicate / tracked-elsewhere local patches (SM61-005, 061, 073):** GGML_CUDA_OP_PROFILE instrumentation, Pascal CUDA graphs (duplicate open #27721; local TTI result neutral), NVML header stub (existing open #32847; no duplicate issue).

`WRONG_REPO_ROUTE` (21 items) belong to other upstream owners outside these three packs and are not part of this roadmap's PRs: Extensa (SM61-026–032), parakeet.cpp (SM61-040–046), audio.cpp (SM61-050), stable-diffusion.cpp (SM61-056, 062, 063), Kindi (SM61-067–068), DUNNO engine (SM61-085).

## Missing benchmarks to run on `sm_61` before perf PRs

No `llama-bench`/`llama-perplexity` raw outputs exist in the repo; local benchmark tables are chat/NIAH summaries, many one-run and some pre-x16. Run and save raw output (in PR `<details>`) on the exact commit and hardware: GTX 1080 8 GiB `sm_61`, i7-6700K 4C/4T, 31 GiB DDR4-2666, NVMe, PCIe Gen3 x16 tagged under load, driver 580.196.11, kernel 7.3.7-arch1-1, CUDA 12.8.61, GCC 14.4.0, CMake 4.4.3, idle GPU, start temp <=50 C, A/B/B/A or interleaved pairs, 3–5 runs, full commands:

- **llama.cpp SM61-003:** hardware test with `target_layer_ids` containing `n_layer`, using the build/flags and fixed-prompt server command in `upstream-prs/llama-cpp/PR-01-spark25-final-layer-input.md`; assert non-null final-layer embedding and unchanged default path when `n_layer` is absent. No speed claim.
- **llama.cpp SM61-004:** isolated same-binary OCR A/B `GGML_FA_D72_SM61=0` vs `=1` (identical MMQ/build flags, 5 A/B/B/A runs, fixed image/prompt, recall parity) plus `test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=72.*hsv=72.*type_KV=f16'`; `llama-bench` cannot pass `--mmproj`. Also run full `FLASH_ATTN_EXT` tests.
- **llama.cpp SM61-058/059:** after an accepted issue and rebase, `test-backend-ops test/perf -b CUDA0 -o 'CONV_2D.*,CONV_3D.*'` on sm_61 and at least one sm_70+ CUDA device against CPU reference, plus image/video PSNR/SSIM A/B; state that `llama-perplexity`/`llama-bench` cannot exercise conv kernels.
- **llama.cpp SM61-060:** `test-backend-ops test/perf -b CUDA0 -o FLASH_ATTN_EXT` for D=64/128 F16/F32 KV, plus causal/mask support test and `llama-perplexity`/`llama-bench` only if standard causal inference is supported (current prototype is maskless/non-causal).
- **llama.cpp SM61-072:** after conversion fix, `llama-quantize PaddleOCR-VL mmproj q8_0` succeeds with metadata `feed_forward_length` and Q8_0 tensor types verified; OCR recall/time parity; perplexity does not exercise vision mmproj.
- **Strata:** follow `upstream-prs/strata/bench-plan.md` — 3-run paired A/B/B/A `strata bench run` / `tools/bench.sh` on current commit with raw `results.json`, prompts/scripts, thermal <=50 C and PCIe x16 tag; resolve fixed `--prefill 4096` vs `auto` open #9280 before any default change.
- **PolyStrata:** follow `upstream-prs/polystrata/bench-plan.md` — current named commit/release, 3-run paired A/B/B/A (`--no-draft` vs MTP sidecar + `--draft-screen`, sphere/wht_int4 vs comparisons), save per-run JSON/CSV + prompts/scripts in `docs/bench-results/YYYY-MM-DD-community-gtx1080-qwen4-iq4xs/`, run `python tools/bench_results_index.py`, and coordinate #837/#843 before posting.
- **All llama.cpp PRs:** put full reproducible commands and raw `llama-bench`/`llama-perplexity` output in `<details>`, name hardware/backend, state exact models tested, and list what was not tested (CPU/Vulkan/Metal, sm_70+ runtime, unsupported flags).
