# Upstream Contribution Plan v2 — High-ROI `WRONG_REPO_ROUTE` Repos (`Extensa`, `DUNNO`, `sd.cpp`, `parakeet.cpp`, `audio.cpp`)

## Execution Protocol — MANDATORY

1. **Working Directory**: Execute ALL work inside `$STACK` (the `sm61-ai-stack` repository). Abort immediately if the current repository is not `sm61-ai-stack` (never touch `nvdriver-gp104-1080` or any other sibling directory).
2. **Orchestrate, don't hoard**: You are the Principal Orchestrator (DeepSeek). You MUST delegate independent scopes to OpenCode subagents via the `task` / `subagent` tool (`explore` for read-only audits/research, `general` for file writes and scoped command execution) rather than executing all 5 repos sequentially in your main context window.
3. **Parallelize per Wave**: For every Wave containing multiple independent scopes, dispatch ALL scopes in parallel by emitting their subagent calls in a **single batched turn**. Wait until **every** scope in Wave $N$ completes and passes verification before starting Wave $N+1$.
4. **Strict Scope & File Isolation**: In each subagent prompt, supply ONLY that scope's context, exact shared contracts, and its **closed allowlist of writable files**. Subagents MUST NEVER create/edit any file outside their allowlist, anticipate another Wave, leave edits inside `.upstream-cache/`, or touch v1 artifacts (`PLAN.md`, `docs/upstream/`, `upstream-prs/`, `scripts/verify_upstream_packs.py`).
5. **Main Agent Responsibilities**: Reserve your main session for cross-Wave coordination, resolving integration mismatches, cloning/fetching shared read-only mirrors in `.upstream-cache/`, global validation, generating `docs/upstream-v2/PR_ROADMAP_V2.md`, and running the final local `git add` + `git commit` inside `sm61-ai-stack`.
6. **Hard Upstream Safety Gate & Privacy**:
   - NEVER execute `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create`, or `gh issue comment` on any upstream repository. Produce local, human-reviewable patch packs and drafts ONLY.
   - NEVER commit `.upstream-cache/`, private paths (`/home/<user>/`, `/mnt/ssd/`), tokens, personal voice data, OCR images, or `Co-authored-by:` trailers. Use `$STACK` / `$HOME` / `$CUDA_HOME` everywhere inside `docs/upstream-v2/` and `upstream-prs-v2/`.
   - Do NOT touch `~/apps/llama-qwen4` or run `scripts/build-all.sh` (local `llama-qwen4` has uncommitted `0002` edits on `bce709a` while `BASE_COMMIT.txt` moved to `80d05b1e`).

---

## Verified v2 Upstream Targets (Re-verify Live in Wave 1/2)

These 5 repositories hold the **21 `WRONG_REPO_ROUTE` items** discovered by v1 (`9ea896a` / `956f241`):

| Target Repo | URL | Inventory IDs | Known Upstream State & Key Checks (Dec 2026) | Explicit Exclusions (Do NOT Package as PRs) |
|---|---|---|---|---|
| `extensa` | `https://github.com/dialectmaterial/extensa` | `SM61-026..032` | C++20/CUDA, Pascal `sm_61` through Blackwell `sm_120a`. Modularized since `ec6aa0a` (`engine_{init,decode,prefill,cache}.cpp`, `gemv_*.cu`, `ops_*.cu`). `SM61_DP4A_REPORT.md`, PR #6 (`+1u` OOB), PR #7 (`18cdfbf`+`f69677e`) already upstream. Check `EXTENSA_DENSE_BF16` reject checks, 6 `flush_deferred_keep_err` abort leaks, `f32_shared_gate` bound, zombie-slot restore, and `extensa-test` failure (`run_prefill_misses` vs `run_grouped_misses`, `pa.is_partially_pinned()`). | `SM61-033` (`0003-p5a-negative.patch`: slower negative result), `SM61-034` (`pr1411-gdn-cudagraph-mtp.patch`: noisy/no clear gain, keep local opt-in). |
| `dunno-engine` | `https://github.com/lotar/dunno-engine` | `SM61-085` | Apache-2.0, Release 1.0.2+, `proxy/dunno_proxy.py` (`PROXY_MINIMAL_MODE=1`). Upstream already added an **answer-phase loop guard** and `MIN_P_BV_GUARD=1`. Check deterministic `tools` JSON canonicalization bug (Python dict equality ignores key order -> busts KV prefix) AND whether `LOOP_GUARD` in minimal mode is superseded or still needed. | `SM61-086` (`run_with_dunno.sh`, local presets, `llama-swap` glue). |
| `stable-diffusion.cpp` | `https://github.com/leejet/stable-diffusion.cpp` | `SM61-056`, `SM61-058..060`, `SM61-062`, `SM61-063` | Has `CONTRIBUTING.md`, `AGENTS.md`, `CLAUDE.md` (AI allowed with thorough human review & understanding every line). Open issue #611 on Winograd for `ggml_conv_2d`. Check `src/dgl/ops/ffmpeg.cpp` (`-vsync 1` -> `-fps_mode cfr`), `src/core/cuda/i8_gemm_sm61.*`, Winograd 3D/2D in `ggml` submodule, and `fattn-sm61-i8.cuh` (maskless non-causal fits diffusion!). Separate parent-repo vs `ggml`-submodule patches. | `sage_attention_sm61.cu` (1.66x slower draft), `op_prof.h` / `SD_I8_DEBUG` / `SD_PROFILE_*`, `SM61-061` (Pascal graphs dup of llama.cpp #27721), `SM61-064` archive. |
| `parakeet.cpp` | `https://github.com/mudler/parakeet.cpp` | `SM61-040..046` | Has `AGENTS.md`; ships `cuda12/linux` release images (#52), `docs/batching.md` (`transcribe_16k_batch`). Check overlap between `SM61-044` and upstream batching, custom-op dispatch on `third_party/ggml`, fused Conformer, `pk-conformer-sm61` / `pk-tdt-sm61`, bench tests, and `SM61-046` (P0 GPU-only fused glue guard + mel fix). | `GGML_CUDA_OP_PROFILE` debug profiler hunks inside `0000-ggml-cuda-dispatch-profile.patch`. |
| `audio.cpp` | `https://github.com/0xShug0/audio.cpp` | `SM61-050` | Apache-2.0, has `CONTRIBUTING.md`. Reverb-TTS is a **community model** (#1401, lighter review than core, still needs reproducible validation). Check `generator.h`, `generator.cpp`, `session.cpp` (split `target_main`/`target_polish` graphs, head row slices saving ~75% logits D2H, mask uploaded once). | `SM61-051..055` (`reverb_sm61` standalone CUDA engine & local A/B tools). |

---

## Target Output Layout & Shared Contracts (Frozen in Wave 1)

Preserve v1 files untouched. All v2 artifacts live in dedicated folders:

```text
.upstream-cache/                        # GIT-IGNORED shallow read-only mirrors (reused from v1)
  extensa/
  dunno-engine/
  stable-diffusion.cpp/                 # + shallow ggml/ submodule if present
  parakeet.cpp/                         # + shallow third_party/ggml/ submodule if present
  audio.cpp/
docs/upstream-v2/
  UPSTREAM_RULES_V2.md                  # Live policy checklist per repo + HEAD SHAs
  V2_TARGETS.json                       # Frozen mapping of the 21 v2 SM61-* items
  V2_MATRIX.md                          # Canonical Wave 2 Gate routing table
  PR_ROADMAP_V2.md                      # Final P0 -> P1 -> P2 human submission checklist
  audits/
    extensa-audit.md                    # Scope A (Wave 2)
    dunno-audit.md                      # Scope B (Wave 2)
    sd-cpp-audit.md                     # Scope C (Wave 2)
    parakeet-audit.md                   # Scope D (Wave 2)
    audio-cpp-audit.md                  # Scope E (Wave 2)
upstream-prs-v2/
  extensa/                              # Scope F (Wave 3)
  dunno-engine/                         # Scope G (Wave 3)
  sd-cpp/                               # Scope H (Wave 3)
  parakeet/                             # Scope I (Wave 3)
  audio-cpp/                            # Scope J (Wave 3)
scripts/
  verify_upstream_packs_v2.py           # Created in Wave 1, executed globally in Wave 4
```

### Canonical `disposition` Enum (unchanged from v1)
- `PR_DIRECT` — Focused, minimal bugfix / port / opt-in perf / docs PR ready to submit after stated verification.
- `ISSUE_FIRST` — Large refactor, architecture/default change, numerical change needing scope agreement, or submodule routing decision (`ggml` vs parent repo).
- `ALREADY_UPSTREAM` — Already landed or superseded at upstream HEAD; drop/archive locally.
- `NEEDS_REBENCH` — Code gap still real, but local numbers were measured on an older base and MUST be re-measured before opening a PR (draft issue/PR prepared, flagged `NOT READY TO POST`).
- `KEEP_LOCAL` — Debug profiler, negative result, or machine-specific workaround.

### JSON Schema — `docs/upstream-v2/V2_TARGETS.json`
```json
{
  "generated_at_utc": "ISO-8601",
  "v1_commit_sha": "956f241",
  "repos": {
    "extensa": {
      "upstream_repo": "dialectmaterial/extensa",
      "mirror_path": ".upstream-cache/extensa",
      "head_sha": "40-hex-sha",
      "inventory_ids": ["SM61-026", "SM61-027", "SM61-028", "SM61-029", "SM61-030", "SM61-031", "SM61-032"]
    }
  }
}
```

### JSON Schema — `upstream-prs-v2/<repo>/manifest.json`
```json
{
  "upstream_repo": "owner/name",
  "upstream_base_sha": "40-hex-sha",
  "submodule_target": "none | ggml | third_party/ggml",
  "submodule_base_sha": "40-hex-sha | null",
  "items": [
    {
      "pack_id": "EXT-01",
      "source_inventory_ids": ["SM61-027"],
      "disposition": "PR_DIRECT | ISSUE_FIRST | NEEDS_REBENCH | ALREADY_UPSTREAM | KEEP_LOCAL",
      "title": "concise upstream-compliant title",
      "related_upstream_issues": [],
      "patch_file": "01-slug.patch | null",
      "patch_target": "root | ggml | third_party/ggml",
      "draft_file": "PR-01-slug.md | ISSUE-01-slug.md | null",
      "changes_defaults": false,
      "opt_in_flag": "ENV_VAR=1 | null",
      "requires_human_confirmation": true,
      "commit_footer_rule": "standard | Assisted-by: DeepSeek"
    }
  ]
}
```

---

## Wave 1 — Foundation, Shallow Mirrors & Frozen v2 Contracts

Execute **sequentially** inside `[Main Agent]`. Do NOT launch Wave 2 until every Wave 1 verification passes.

- [x] **Step 1.1 — Verify `sm61-ai-stack` baseline and preserve v1 artifacts**
  > Fait : Aucun fichier modifié (lecture seule) | Vérif : baseline propre hors PLAN.md, `.upstream-cache/` ignoré, HEAD `5d6b389`
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: None (read-only).
  - **Read-only files**: `PLAN.md`, `docs/upstream/CONTRIBUTION_MATRIX.md`, `docs/upstream/LOCAL_INVENTORY.json`, `patches/README.md`, `patches/extensa/REBASE_NOTES.md`, `.gitignore`.
  - **Pitfalls to avoid**: Do NOT modify `PLAN.md`, `docs/upstream/`, `upstream-prs/`, or `~/apps/llama-qwen4`. Confirm `.upstream-cache/` is ignored in `.gitignore`.
  - **Verification**: `git status --short --branch && grep -n '\.upstream-cache' .gitignore && git log -n 2 --oneline`

- [x] **Step 1.2 — Shallow-clone the 5 v2 upstream mirrors (plus shallow submodules where needed)**
  > Fait : `.upstream-cache/{extensa,dunno-engine,stable-diffusion.cpp,parakeet.cpp,audio.cpp}/` + submodules `ggml/` et `third_party/ggml/` | Vérif : 5 HEAD + 2 submodule SHAs vérifiés, miroirs propres
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `.upstream-cache/{extensa,dunno-engine,stable-diffusion.cpp,parakeet.cpp,audio.cpp}/` (git-ignored).
  - **Actions**:
    1. Shallow-clone (`--depth 1`) each of the 5 repos into `.upstream-cache/` (or fetch/reset if already present).
    2. For `stable-diffusion.cpp` and `parakeet.cpp`, initialize ONLY the `ggml` / `third_party/ggml` submodule shallowly (`git submodule update --init --depth 1 <subpath>`), and record both parent and submodule HEAD SHAs. Skip unrelated submodules (`docs`, `assets`, etc.).
    3. Verify read-only `gh auth status`.
  - **Pitfalls to avoid**: Never create branches, commits, or write remotes inside `.upstream-cache/`. Never copy model weights.
  - **Verification**:
    ```bash
    for d in extensa dunno-engine stable-diffusion.cpp parakeet.cpp audio.cpp; do
      echo -n "$d: "; git -C ".upstream-cache/$d" rev-parse HEAD
    done
    test -d .upstream-cache/stable-diffusion.cpp/ggml/.git && git -C .upstream-cache/stable-diffusion.cpp/ggml rev-parse HEAD || echo "sd.cpp ggml submodule absent"
    test -d .upstream-cache/parakeet.cpp/third_party/ggml/.git && git -C .upstream-cache/parakeet.cpp/third_party/ggml rev-parse HEAD || echo "parakeet third_party/ggml absent"
    ```

- [x] **Step 1.3 — Extract live contribution rules for all 5 repos**
  > Fait : `docs/upstream-v2/UPSTREAM_RULES_V2.md` | Vérif : `RULES_V2_OK`
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `docs/upstream-v2/UPSTREAM_RULES_V2.md`.
  - **Read-only files**: `.upstream-cache/{extensa,dunno-engine,stable-diffusion.cpp,parakeet.cpp,audio.cpp}/{CONTRIBUTING.md,.github/CONTRIBUTING.md,AGENTS.md,CLAUDE.md,.github/pull_request_template.md,README.md}` (whichever exist per repo).
  - **Contract**: One section per repo recording exact HEAD SHA (and submodule SHA if any), license, default branch, commit/title conventions, AI usage/disclosure rules, required tests/checks, submodule routing policy (`sd.cpp` / `parakeet.cpp`), and community-model rules (`audio.cpp`). Quote actual files read; mark missing policy files as `NONE_AT_HEAD`.
  - **Pitfalls to avoid**: Never copy rules from `llama.cpp` or `Strata` onto these repos unless their own docs say so.
  - **Verification**: `test -s docs/upstream-v2/UPSTREAM_RULES_V2.md && for k in extensa dunno-engine stable-diffusion.cpp parakeet.cpp audio.cpp; do grep -q "$k" docs/upstream-v2/UPSTREAM_RULES_V2.md; done && echo RULES_V2_OK`

- [x] **Step 1.4 — Freeze `V2_TARGETS.json`**
  > Fait : `docs/upstream-v2/V2_TARGETS.json` | Vérif : 22 IDs (7/1/6/7/1) + secondary cross-check, JSON OK
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `docs/upstream-v2/V2_TARGETS.json`.
  - **Read-only files**: `docs/upstream/CONTRIBUTION_MATRIX.md`, `docs/upstream/LOCAL_INVENTORY.json`.
  - **Contract**: Match the `V2_TARGETS.json` schema exactly. Include ALL 21 `WRONG_REPO_ROUTE` IDs (`SM61-026..032`, `SM61-040..046`, `SM61-050`, `SM61-056`, `SM61-058..060`, `SM61-062..063`, `SM61-085`) — wait: double-check `SM61-058..060` (currently `llama.cpp` `ISSUE_FIRST` in v1) and `SM61-067..068` (`Kindi`, excluded here because unverified since 2026-12-08). Explicitly add `"secondary_cross_check_ids": ["SM61-058", "SM61-059", "SM61-060"]` under `sd-cpp` so Scope C audits them cleanly without silently duplicating v1! Record exact `head_sha` (and `submodule_head_sha` if present).
  - **Pitfalls to avoid**: Do NOT modify `docs/upstream/LOCAL_INVENTORY.json` or `CONTRIBUTION_MATRIX.md`.
  - **Verification**: `python3 -c "import json; d=json.load(open('docs/upstream-v2/V2_TARGETS.json')); assert set(d['repos'])=={'extensa','dunno-engine','sd-cpp','parakeet','audio-cpp'}; print({k:len(v['inventory_ids']) for k,v in d['repos'].items()})"`

- [x] **Step 1.5 — Create v2 automated pack validator**
  > Fait : `scripts/verify_upstream_packs_v2.py` | Vérif : `VALIDATOR_V2_COMPILE_OK`
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `scripts/verify_upstream_packs_v2.py`.
  - **Contract**: Stdlib-only read-only validator accepting `--repo-root .` that checks:
    1. All 5 `upstream-prs-v2/{extensa,dunno-engine,sd-cpp,parakeet,audio-cpp}/manifest.json` exist and match the v2 schema (`disposition` enum, valid `source_inventory_ids` referencing `LOCAL_INVENTORY.json`, `requires_human_confirmation: true`, `patch_target` in `{"root","ggml","third_party/ggml"}`).
    2. Zero `Co-authored-by:` in any `*.md` / `*.patch` under `upstream-prs-v2/`.
    3. Zero private local path leaks (`/home/<user>`, `/mnt/ssd`, `user@`) in any file under `upstream-prs-v2/` AND `docs/upstream-v2/`.
    4. Every `PR_DIRECT` item has both a non-empty `patch_file` and `draft_file`; every `patch_file` passes `git -C <target_dir> apply --check <abs_patch>` where `<target_dir>` is `.upstream-cache/<mirror>` for `root`, or `.upstream-cache/<mirror>/<patch_target>` for submodule patches!
    5. Every `draft_file` exists, is non-empty, and never includes fabricated measurements or unflagged static-analysis claims.
  - **Pitfalls to avoid**: Do NOT modify `scripts/verify_upstream_packs.py` (v1 validator stays untouched). Strictly read-only execution.
  - **Verification**: `python3 -m py_compile scripts/verify_upstream_packs_v2.py && echo VALIDATOR_V2_COMPILE_OK`

---

## Wave 2 — Parallel Upstream Audits (5 `explore` Subagents in ONE Turn)

**Batch ALL FIVE subagent calls (`Scope A`..`Scope E`) in a single turn.** Each subagent runs read-only against its assigned mirror and local patches and returns its complete Markdown audit report (if `explore` cannot write files, `[Main Agent]` writes each returned report exclusively to its assigned path under `docs/upstream-v2/audits/`).

- [x] **Step 2.1 — Audit `dialectmaterial/extensa`**
  > Fait : `docs/upstream-v2/audits/extensa-audit.md` | Vérif : tokens SM61-026..032 présents, audit live OK
  - **Executor**: `[Subagent: explore | Scope: A — Extensa Audit]`
  - **Files to create/modify (exclusive allowlist)**: `docs/upstream-v2/audits/extensa-audit.md`.
  - **Read-only files**: `docs/upstream-v2/{V2_TARGETS.json,UPSTREAM_RULES_V2.md}`, `patches/extensa/{0001-p0-hardening.patch,0002-p1-p4-perf.patch,README.md,REBASE_NOTES.md}`, `extensa/{README.md,SM61_DP4A_REPORT.md,SM61_OPT_V2.md}`, `.upstream-cache/extensa/`.
  - **Tasks**:
    1. Map every hunk of `SM61-026`, `SM61-027`, `SM61-028` (P0) and `SM61-029..032` (P1–P4) onto the **modularized** HEAD files (`engine_{init,decode,prefill,cache}.cpp`, `gemv_*.cu`, `ops_*.cu`, `gemm.cu`, `tests/`).
    2. Explicitly classify each P0 sub-item: already upstream vs still missing (`f32_shared_gate` bound, 6 `flush_deferred_keep_err` early-exit leaks, zombie-slot restore, 13 `EXTENSA_DENSE_BF16=1` reject checks + tests, `alignas(16)`/subnormal guards, async H2D `enqueue_gids_h2d`).
    3. Check live open/closed issues & PRs via read-only `gh` (mark `UNVERIFIED_OFFLINE` on API error/limit), especially around `extensa-test` failures (`run_prefill_misses` vs `run_grouped_misses`, `pa.is_partially_pinned()`).
    4. Assign `disposition` (`PR_DIRECT` / `ISSUE_FIRST` / `NEEDS_REBENCH` / `ALREADY_UPSTREAM` / `KEEP_LOCAL`), non-Pascal risk (`sm_75`..`sm_120a`), and minimal one-problem-per-PR split (P0 safety separated from P1/P2/P3/P4 perf!).
  - **Pitfalls to avoid**: Explicitly exclude `SM61-033` (P5A negative) and `SM61-034` (`pr1411` noisy). Do NOT write patches yet.
  - **Verification**: `test -s docs/upstream-v2/audits/extensa-audit.md && grep -E 'SM61-02[6-9]|SM61-03[0-2]' docs/upstream-v2/audits/extensa-audit.md | head -n 10`

- [x] **Step 2.2 — Audit `lotar/dunno-engine`**
  > Fait : `docs/upstream-v2/audits/dunno-audit.md` | Vérif : tokens SM61-085/canonical présents, audit live OK
  - **Executor**: `[Subagent: explore | Scope: B — DUNNO Audit]`
  - **Files to create/modify (exclusive allowlist)**: `docs/upstream-v2/audits/dunno-audit.md`.
  - **Read-only files**: `docs/upstream-v2/{V2_TARGETS.json,UPSTREAM_RULES_V2.md}`, `addons/dunno-proxy/scripts/prepare_sidecar.py`, `addons/dunno-proxy/{README.md,smoke.py}`, `.upstream-cache/dunno-engine/`.
  - **Tasks**:
    1. Inspect `proxy/dunno_proxy.py` (and tests) at HEAD vs `prepare_sidecar.py`'s **two** patches: (a) deterministic `tools` JSON canonicalization (Python dict equality ignores key order!), (b) opt-in `LOOP_GUARD` in minimal mode.
    2. Verify whether upstream's existing answer-phase loop guard supersedes (b) or operates at a different layer (engine vs SSE proxy).
    3. Check live open/closed PRs/issues via read-only `gh`.
    4. Produce minimal 1-PR split (ideally canonicalization fix + unit test ONLY, zero `sm61` wrapper paths!).
  - **Pitfalls to avoid**: Do NOT include `SM61-086` (`run_with_dunno.sh` / local presets). Do NOT write patches yet.
  - **Verification**: `test -s docs/upstream-v2/audits/dunno-audit.md && grep -E 'SM61-085|canonical' docs/upstream-v2/audits/dunno-audit.md | head -n 8`

- [x] **Step 2.3 — Audit `leejet/stable-diffusion.cpp`**
  > Fait : `docs/upstream-v2/audits/sd-cpp-audit.md` | Vérif : tokens SM61-056/058..060/062/063/fps_mode/#611 présents
  - **Executor**: `[Subagent: explore | Scope: C — sd.cpp Audit]`
  - **Files to create/modify (exclusive allowlist)**: `docs/upstream-v2/audits/sd-cpp-audit.md`.
  - **Read-only files**: `docs/upstream-v2/{V2_TARGETS.json,UPSTREAM_RULES_V2.md}`, `patches/sd.cpp/{ttv-cumulative.patch,ttv-ggml-cumulative.patch,head-bb5af6a/ttv-head-cumulative.patch,README.md}`, `docs/{TTI_SM61.md,TTI_TTV.md,REJECTED.md}`, `.upstream-cache/stable-diffusion.cpp/` (and its `ggml/` submodule).
  - **Tasks**:
    1. Strictly separate **parent-repo** hunks (`src/dgl/ops/ffmpeg.cpp`, `src/core/cuda/i8_gemm_sm61.*`, `int8.cu`, `requantize.cu`, `registration.cu`, `ggml_extend*.{cpp,h}`) from **`ggml`-submodule** hunks (`conv3d.cu`, `conv2d.cu`, `fattn-sm61-i8.cuh`, `fattn.cu`, `common.cuh`).
    2. Check `SM61-062` (`-vsync 1` -> `-fps_mode cfr`) at HEAD — highest-probability 1-line PR!
    3. Audit `SM61-056` (strip `sage_attention_sm61.cu`, `op_prof.h`, `SD_I8_DEBUG`!), `SM61-058`/`059`/`060` (secondary cross-check: Winograd & maskless FA2 INT8 fit `sd.cpp` far better than `llama.cpp`!), and `SM61-063` (`bb5af6a` delta).
    4. Cross-check open issue #611 (Winograd `ggml_conv_2d`) and recent `sd.cpp` PRs/issues via read-only `gh`. Confirm HIP/ROCm/Vulkan/Metal compile guard requirements per `CONTRIBUTING.md`.
  - **Pitfalls to avoid**: Explicitly drop `sage_attention_sm61.cu`, `op_prof.h`, `SD_PROFILE_*`, `SM61-061` (Pascal graphs dup of `llama.cpp` #27721), and `patches/sd.cpp/archive/`.
  - **Verification**: `test -s docs/upstream-v2/audits/sd-cpp-audit.md && grep -E 'SM61-0(56|58|59|60|62|63)|fps_mode|#611' docs/upstream-v2/audits/sd-cpp-audit.md | head -n 10`

- [x] **Step 2.4 — Audit `mudler/parakeet.cpp`**
  > Fait : `docs/upstream-v2/audits/parakeet-audit.md` | Vérif : tokens SM61-040..046/batching présents
  - **Executor**: `[Subagent: explore | Scope: D — parakeet.cpp Audit]`
  - **Files to create/modify (exclusive allowlist)**: `docs/upstream-v2/audits/parakeet-audit.md`.
  - **Read-only files**: `docs/upstream-v2/{V2_TARGETS.json,UPSTREAM_RULES_V2.md}`, `patches/parakeet/{0000-ggml-cuda-dispatch-profile.patch,0001-fused-conformer.patch,0002-coop-tdt-batch.patch,0003-bench-tests.patch,0004-sm61-glue-mel-fix.patch}`, `docs/ASR.md`, `.upstream-cache/parakeet.cpp/` (and its `third_party/ggml/`).
  - **Tasks**:
    1. Audit `SM61-040..046` hunk-by-hunk against HEAD, separating `third_party/ggml` submodule hunks from parent-repo hunks.
    2. Check overlap of `SM61-044` (coop TDT batch) with upstream `docs/batching.md` / `Model::transcribe_16k_batch` and verify #52 CUDA 12 Linux workflow impact.
    3. Prioritize `SM61-046` (P0: GPU-only fused glue guard + mel fix) and verify whether `SM61-040` `pk-conformer-sm61` / `pk-tdt-sm61` kernels pass `sm_61` 0-stack/0-spill without breaking `sm_70+`, CPU, Metal, or Vulkan builds.
    4. Cross-check live open/closed PRs/issues via read-only `gh`.
  - **Pitfalls to avoid**: Strip `GGML_CUDA_OP_PROFILE` debug instrumentation from `SM61-040`. Do NOT write patches yet.
  - **Verification**: `test -s docs/upstream-v2/audits/parakeet-audit.md && grep -E 'SM61-04[0-6]|batching' docs/upstream-v2/audits/parakeet-audit.md | head -n 10`

- [x] **Step 2.5 — Audit `0xShug0/audio.cpp`**
  > Fait : `docs/upstream-v2/audits/audio-cpp-audit.md` | Vérif : tokens SM61-050/reverb/target_polish présents
  - **Executor**: `[Subagent: explore | Scope: E — audio.cpp Audit]`
  - **Files to create/modify (exclusive allowlist)**: `docs/upstream-v2/audits/audio-cpp-audit.md`.
  - **Read-only files**: `docs/upstream-v2/{V2_TARGETS.json,UPSTREAM_RULES_V2.md}`, `patches/audio.cpp/0001-reverb-wave2.patch`, `docs/TTS.md`, `.upstream-cache/audio.cpp/`.
  - **Tasks**:
    1. Compare every hunk of `SM61-050` (`include/engine/community_models/reverb/generator.h`, `src/community_models/reverb/generator.cpp`, `src/community_models/reverb/session.cpp`) against HEAD (post-#1401 Reverb community model).
    2. Check whether target graph splitting (`target_main` / `target_polish`), head row slices (~75% D2H logits reduction), single polish mask upload, and timing stats are backend-neutral (CPU/CUDA/Metal/Vulkan) and preserve seed-42 / parity expectations.
    3. Cross-check live open/closed Reverb PRs/issues via read-only `gh` (especially #1401 follow-ups).
    4. Define minimal single-PR split and exact validation command (community-model rules in `CONTRIBUTING.md`).
  - **Pitfalls to avoid**: Explicitly exclude `SM61-051..055` (standalone `reverb_sm61` CUDA engine & local A/B tools). Do NOT write patches yet.
  - **Verification**: `test -s docs/upstream-v2/audits/audio-cpp-audit.md && grep -E 'SM61-050|reverb|target_polish' docs/upstream-v2/audits/audio-cpp-audit.md | head -n 8`

- [x] **Step 2.6 — Synthesize canonical `V2_MATRIX.md` (Wave 2 Gate)**
  > Fait : `docs/upstream-v2/V2_MATRIX.md` | Vérif : 22 IDs mappés, `CLEAN_DOCS_PRIVACY`
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `docs/upstream-v2/V2_MATRIX.md`.
  - **Read-only files**: `docs/upstream-v2/V2_TARGETS.json`, `docs/upstream-v2/audits/{extensa,dunno,sd-cpp,parakeet,audio-cpp}-audit.md`.
  - **Contract**: Every ID in `V2_TARGETS.json` (`inventory_ids` + `secondary_cross_check_ids`) appears **exactly once** with: Target Repo, `patch_target` (`root`/`ggml`/`third_party/ggml`), Final `disposition`, Proposed PR/Issue slug, Priority (`P0` -> `P1` -> `P2`), Deduplication status, and Blocker.
  - **Pitfalls to avoid**: Do NOT launch Wave 3 until 100% of v2 IDs are mapped and every `PR_DIRECT` item is genuinely minimal (one problem per PR).
  - **Verification**:
    ```bash
    python3 -c "
    import json,re
    t=json.load(open('docs/upstream-v2/V2_TARGETS.json'))
    ids={i for v in t['repos'].values() for i in v['inventory_ids']+v.get('secondary_cross_check_ids',[])}
    txt=open('docs/upstream-v2/V2_MATRIX.md').read()
    missing=ids-set(re.findall(r'SM61-\d+',txt))
    assert not missing, f'Missing: {missing}'
    print('All v2 IDs mapped:', len(ids))
    "
    ```

---

## Wave 3 — Parallel Patch-Pack & Draft PR Generation (5 `general` Subagents in ONE Turn)

**Batch ALL FIVE subagent calls (`Scope F`..`Scope J`) in a single turn.** Each subagent writes **exclusively** inside its own `upstream-prs-v2/<repo>/` folder. If a subagent edits a mirror temporarily to generate a clean `git diff`, **do NOT** — wait: multiple parallel scopes use **separate** mirrors (`.upstream-cache/<own_repo>/`), so zero mirror collision exists! Still, every subagent MUST `git checkout -- .` and verify `git status --short` is empty inside its mirror before returning.

- [x] **Step 3.1 — Build `extensa` patch pack & drafts**
  > Fait : `upstream-prs-v2/extensa/**` (2 patches, 6 drafts, bench-plan, manifest) | Vérif : `EXTENSA_PACK_OK`, miroir propre
  - **Executor**: `[Subagent: general | Scope: F — Extensa Pack]`
  - **Files to create/modify (exclusive allowlist)**: `upstream-prs-v2/extensa/**` (`manifest.json`, `*.patch`, `PR-*.md`, `ISSUE-*.md`, `bench-plan.md`).
  - **Read-only files**: `docs/upstream-v2/{V2_MATRIX.md,UPSTREAM_RULES_V2.md,audits/extensa-audit.md}`, `patches/extensa/`, `.upstream-cache/extensa/`.
  - **Tasks**:
    1. Generate minimal, rebased unified patch(es) against `.upstream-cache/extensa` HEAD for each `PR_DIRECT` P0 item (e.g. `EXTENSA_DENSE_BF16=1` reject checks + tests; `flush_deferred_keep_err` early-exit leak fixes; `f32_shared_gate` bound — **one problem per patch**).
    2. For P1–P4 perf items still applicable on modularized HEAD, mark `NEEDS_REBENCH` (or `ISSUE_FIRST`), write focused `ISSUE-*.md` or `PR-*.md` drafts marked `NOT READY TO POST` until post-x16 paired A/B + `extensa-test` green.
    3. Write `bench-plan.md` covering `configure.py --cuda-arch=61`, `extensa-test` failure investigation (`run_prefill_misses` vs `run_grouped_misses`, `pa.is_partially_pinned()`), and idle 418/16K/32K A/B without regressing `sm_120a`.
    4. Write `manifest.json` (`requires_human_confirmation: true`). Verify `git apply --check` for every `.patch` and zero `/home/<user>`.
  - **Pitfalls to avoid**: Never bundle P0 hardening with P1–P4 perf. Exclude `SM61-033` (P5A negative) and `SM61-034` (`pr1411`). Restore `.upstream-cache/extensa` clean if touched.
  - **Verification**: `python3 -m json.tool upstream-prs-v2/extensa/manifest.json >/dev/null && for p in upstream-prs-v2/extensa/*.patch; do [ -e "$p" ] && git -C .upstream-cache/extensa apply --check "$PWD/$p"; done && echo EXTENSA_PACK_OK`

- [x] **Step 3.2 — Build `dunno-engine` patch pack & drafts**
  > Fait : `upstream-prs-v2/dunno-engine/**` (patch + test unitaire, 1 draft, bench-plan, manifest) | Vérif : `DUNNO_PACK_OK`, 140 tests OK, miroir propre
  - **Executor**: `[Subagent: general | Scope: G — DUNNO Pack]`
  - **Files to create/modify (exclusive allowlist)**: `upstream-prs-v2/dunno-engine/**`.
  - **Read-only files**: `docs/upstream-v2/{V2_MATRIX.md,UPSTREAM_RULES_V2.md,audits/dunno-audit.md}`, `addons/dunno-proxy/scripts/prepare_sidecar.py`, `.upstream-cache/dunno-engine/`.
  - **Tasks**:
    1. Generate a surgical patch against `.upstream-cache/dunno-engine` HEAD for the deterministic `tools` canonicalization bug (plus a minimal stdlib unit test proving reordered keys produce identical canonicalized JSON and serialized prompt!).
    2. Include `LOOP_GUARD` ONLY if Wave 2 proved upstream's answer-phase loop guard does NOT supersede it; otherwise document it dropped in `PR-01`.
    3. Run the minimal unit test on the patched mirror (if Python stdlib-only), record exact output, restore mirror clean.
    4. Write `PR-01-*.md`, `bench-plan.md` (KV prefix hit comparison with reordered tool keys), and `manifest.json`.
  - **Pitfalls to avoid**: Zero `sm61` wrapper scripts or local paths. Restore `.upstream-cache/dunno-engine` clean.
  - **Verification**: `python3 -m json.tool upstream-prs-v2/dunno-engine/manifest.json >/dev/null && for p in upstream-prs-v2/dunno-engine/*.patch; do [ -e "$p" ] && git -C .upstream-cache/dunno-engine apply --check "$PWD/$p"; done && echo DUNNO_PACK_OK`

- [x] **Step 3.3 — Build `stable-diffusion.cpp` patch pack & drafts**
  > Fait : `upstream-prs-v2/sd-cpp/**` (1 patch root + 3 patches ggml, 4 drafts, bench-plan, manifest) | Vérif : `SDCPP_PACK_OK`, miroirs parent/ggml propres
  - **Executor**: `[Subagent: general | Scope: H — sd.cpp Pack]`
  - **Files to create/modify (exclusive allowlist)**: `upstream-prs-v2/sd-cpp/**`.
  - **Read-only files**: `docs/upstream-v2/{V2_MATRIX.md,UPSTREAM_RULES_V2.md,audits/sd-cpp-audit.md}`, `patches/sd.cpp/`, `.upstream-cache/stable-diffusion.cpp/` (and its `ggml/`).
  - **Tasks**:
    1. Generate **separate, one-problem-per-PR** patches:
       - `patch_target: "root"`: trivial `ffmpeg.cpp` `-vsync 1` -> `-fps_mode cfr` (`PR_DIRECT`, P0!).
       - `patch_target: "root"`: `i8_gemm_sm61` (`SM61-056`, stripped of `sage_attention_sm61.cu`, `op_prof.h`, and `SD_I8_DEBUG`!).
       - `patch_target: "ggml"`: Winograd Conv3D (`SM61-058`), Winograd Conv2D (`SM61-059`, #611 ref), and maskless FA2 INT8 (`SM61-060`) — each opt-in or clearly labeled `ISSUE_FIRST` if maintainers route `ggml` changes upstream.
    2. Write `PR-*.md` / `ISSUE-*.md` matching `sd.cpp` `CONTRIBUTING.md` (explicit AI review statement, exact PSNR/SSIM/wall limits, HIP/Vulkan/Metal compile status `Not run`).
    3. Write `bench-plan.md` (512² A/B/B/A thermal protocol, `<=50 C`, fan fixed; avoid 1024² noise!).
    4. Write `manifest.json` with accurate `patch_target` (`root` vs `ggml`) and `submodule_base_sha`.
  - **Pitfalls to avoid**: Zero `sage_attention_sm61.cu`, `op_prof.h`, `SD_PROFILE_*`, or `SM61-061` (dup of `llama.cpp` #27721). Restore both `.upstream-cache/stable-diffusion.cpp` and its `ggml/` submodule clean.
  - **Verification**: `python3 -m json.tool upstream-prs-v2/sd-cpp/manifest.json >/dev/null && python3 -c "import json,pathlib,subprocess; m=json.load(open('upstream-prs-v2/sd-cpp/manifest.json')); [subprocess.check_call(['git','-C',str(pathlib.Path('.upstream-cache/stable-diffusion.cpp') if i['patch_target']=='root' else pathlib.Path('.upstream-cache/stable-diffusion.cpp/ggml')),'apply','--check',str(pathlib.Path('upstream-prs-v2/sd-cpp',i['patch_file']).resolve())]) for i in m['items'] if i.get('patch_file')]; print('SDCPP_PACK_OK')"`

- [x] **Step 3.4 — Build `parakeet.cpp` patch pack & drafts**
  > Fait : `upstream-prs-v2/parakeet/**` (6 patches, 7 drafts, bench-plan, manifest) | Vérif : `PARAKEET_PACK_OK`, miroirs propres, zéro debug profiler
  - **Executor**: `[Subagent: general | Scope: I — parakeet.cpp Pack]`
  - **Files to create/modify (exclusive allowlist)**: `upstream-prs-v2/parakeet/**`.
  - **Read-only files**: `docs/upstream-v2/{V2_MATRIX.md,UPSTREAM_RULES_V2.md,audits/parakeet-audit.md}`, `patches/parakeet/`, `.upstream-cache/parakeet.cpp/` (and its `third_party/ggml/`).
  - **Tasks**:
    1. Generate clean atomic patches matching Wave 2 routing (prioritize `SM61-046` P0 fused-glue CPU guard + mel fix; keep `third_party/ggml` submodule patches separated from parent-repo patches; strip `GGML_CUDA_OP_PROFILE`!).
    2. Write `PR-*.md` / `ISSUE-*.md` (especially coordinate `SM61-044` with upstream `docs/batching.md`!), noting `0 stack / 0 spill` gate and WER parity requirements.
    3. Write `bench-plan.md` (exact `parakeet.cpp` French/LibriSpeech WER + RTF A/B, noting CPU/Metal/Vulkan not tested).
    4. Write `manifest.json` with accurate `patch_target` (`root` vs `third_party/ggml`) and `submodule_base_sha`.
  - **Pitfalls to avoid**: Zero `GGML_CUDA_OP_PROFILE` debug instrumentation. Restore `.upstream-cache/parakeet.cpp` and `third_party/ggml` clean.
  - **Verification**: `python3 -m json.tool upstream-prs-v2/parakeet/manifest.json >/dev/null && python3 -c "import json,pathlib,subprocess; m=json.load(open('upstream-prs-v2/parakeet/manifest.json')); [subprocess.check_call(['git','-C',str(pathlib.Path('.upstream-cache/parakeet.cpp') if i['patch_target']=='root' else pathlib.Path('.upstream-cache/parakeet.cpp/third_party/ggml')),'apply','--check',str(pathlib.Path('upstream-prs-v2/parakeet',i['patch_file']).resolve())]) for i in m['items'] if i.get('patch_file')]; print('PARAKEET_PACK_OK')"`

- [x] **Step 3.5 — Build `audio.cpp` patch pack & drafts**
  > Fait : `upstream-prs-v2/audio-cpp/**` (1 patch, 1 draft, bench-plan, manifest) | Vérif : `AUDIOCPP_PACK_OK`, miroir propre
  - **Executor**: `[Subagent: general | Scope: J — audio.cpp Pack]`
  - **Files to create/modify (exclusive allowlist)**: `upstream-prs-v2/audio-cpp/**`.
  - **Read-only files**: `docs/upstream-v2/{V2_MATRIX.md,UPSTREAM_RULES_V2.md,audits/audio-cpp-audit.md}`, `patches/audio.cpp/0001-reverb-wave2.patch`, `docs/TTS.md`, `.upstream-cache/audio.cpp/`.
  - **Tasks**:
    1. Generate clean rebased patch `01-reverb-wave2-head-slices.patch` against `.upstream-cache/audio.cpp` HEAD (keeping scope tight to `community_models/reverb/{generator.h,generator.cpp,session.cpp}`; split timing stats out if maintainers prefer).
    2. Write `PR-01-reverb-wave2.md` matching `audio.cpp` `CONTRIBUTING.md` community-model guidelines, explaining the ~75% logits D2H savings, seed-42 byte-parity check to run, and honest `Not run` hardware checks.
    3. Write `bench-plan.md` (no personal voice reference data! Use public/synthetic prompt + `seed 42` parity + D2H/pass ms breakdown).
    4. Write `manifest.json` (`requires_human_confirmation: true`).
  - **Pitfalls to avoid**: Zero personal voice references, zero `reverb_sm61` standalone files. Restore `.upstream-cache/audio.cpp` clean.
  - **Verification**: `python3 -m json.tool upstream-prs-v2/audio-cpp/manifest.json >/dev/null && for p in upstream-prs-v2/audio-cpp/*.patch; do [ -e "$p" ] && git -C .upstream-cache/audio.cpp apply --check "$PWD/$p"; done && echo AUDIOCPP_PACK_OK`

---

## Wave 4 — Integration, Global Verification & Local Git Commit

Execute **sequentially** inside `[Main Agent]`.

- [x] **Step 4.1 — Verify mirrors are untouched & run global v2 pack validator**
  > Fait : Aucun fichier (validation) | Vérif : miroirs propres, `VERIFY_UPSTREAM_PACKS_V2_OK`, v1 `OK: 3 packs validated`, `CLEAN_PRIVACY_AND_TRAILERS`
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: None (if validation catches any defect, fix ONLY the specific failing file and re-run).
  - **Verification**:
    ```bash
    for d in extensa dunno-engine stable-diffusion.cpp parakeet.cpp audio.cpp; do
      test -z "$(git -C ".upstream-cache/$d" status --short)" || { echo "DIRTY: $d"; exit 1; }
    done
    python3 scripts/verify_upstream_packs_v2.py --repo-root .
    python3 scripts/verify_upstream_packs.py --repo-root .   # confirm v1 stayed green
    grep -rnE '/home/[^/ ]+|/mnt/ssd|co-authored-by:' upstream-prs-v2 docs/upstream-v2 && exit 1 || echo "CLEAN_PRIVACY_AND_TRAILERS"
    ```

- [x] **Step 4.2 — Generate final human-executable `PR_ROADMAP_V2.md`**
  > Fait : `docs/upstream-v2/PR_ROADMAP_V2.md` | Vérif : roadmap non vide + `VERIFY_UPSTREAM_PACKS_V2_OK`
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `docs/upstream-v2/PR_ROADMAP_V2.md`.
  - **Read-only files**: `docs/upstream-v2/{V2_MATRIX.md,UPSTREAM_RULES_V2.md}`, `upstream-prs-v2/*/manifest.json`, `upstream-prs-v2/*/bench-plan.md`, `docs/upstream/PR_ROADMAP.md` (read-only cross-reference).
  - **Contract**:
    - Exact manifest counts table kept 100% in sync with all 5 `manifest.json` files.
    - Ordered **P0 (instant tiny fixes: `sd.cpp` `-fps_mode cfr`, `dunno-engine` canonicalization, `extensa` P0 hardening, `parakeet` glue guard) -> P1 (opt-in perf: `audio.cpp` Reverb Wave-2, `sd.cpp` INT8 GEMM, `parakeet` conformer/TDT) -> P2 (scope-agreement / `NEEDS_REBENCH`: `extensa` P1–P4, `sd.cpp` `ggml`-submodule Winograd/FA2)** checklist.
    - Copy-pasteable **human-only** `git` + `gh` commands (with fresh duplicate checks before each PR/issue, spaced out — NO PR burst!).
    - Brief reminder pointing back to v1's single quick win (`POLYSTRATA-04` docs link PR) and warning NOT to blindly run `scripts/build-all.sh` while `~/apps/llama-qwen4` is dirty on `bce709a`.
  - **Pitfalls to avoid**: Do NOT run any `gh` write command. Do NOT alter v1 files.
  - **Verification**: `test -s docs/upstream-v2/PR_ROADMAP_V2.md && python3 scripts/verify_upstream_packs_v2.py --repo-root .`

- [x] **Step 4.3 — Final cleanliness check & mandatory local Git commit**
  > Fait : `PLAN.md`, `PLAN_V2.md` (copie plan v2 coché), `docs/upstream-v2/`, `upstream-prs-v2/`, `scripts/verify_upstream_packs_v2.py` | Vérif : commit local `Assisted-by: DeepSeek`, aucun `.upstream-cache` staged, statut propre
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: Local Git index/commit in `sm61-ai-stack` ONLY:
    - `PLAN_V2.md`
    - `docs/upstream-v2/`
    - `upstream-prs-v2/`
    - `scripts/verify_upstream_packs_v2.py`
  - **Pitfalls to avoid**:
    - Confirm `.upstream-cache/`, v1 folders, and unrelated local files are untouched/unstaged.
    - NEVER run `git push` or any `gh` write command.
    - Commit trailer MUST be `Assisted-by: DeepSeek` (NEVER `Co-authored-by:`).
  - **Verification**:
    ```bash
    git status --short
    git add PLAN_V2.md docs/upstream-v2 upstream-prs-v2 scripts/verify_upstream_packs_v2.py
    git diff --cached --name-only | grep '^\.upstream-cache' && exit 1 || echo "NO_CACHE_STAGED"
    git commit -m "docs(upstream-v2): audit and package PR packs for Extensa, DUNNO, sd.cpp, parakeet.cpp, and audio.cpp

    Assisted-by: DeepSeek"
    git log -n 1 --stat
    git status --short
    ```
