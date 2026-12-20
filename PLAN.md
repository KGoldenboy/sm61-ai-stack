# Upstream Contribution Plan — `sm61-ai-stack` → `llama.cpp`, `Strata`, `PolyStrata`

## Execution Protocol — MANDATORY

1. **Orchestrate, don't hoard**: You are the Principal Orchestrator (DeepSeek). You MUST delegate independent scopes to OpenCode subagents via the `task` / `subagent` tool (`explore` for read-only analysis/audits, `general` for file writes and scoped command execution) instead of executing everything sequentially in your own context window.
2. **Parallelize per Wave**: For every Wave containing multiple independent scopes, dispatch ALL scopes in parallel by emitting their subagent calls in a single batched turn. Wait until **every** scope in Wave $N$ completes and passes verification before starting Wave $N+1$.
3. **Strict Scope & File Isolation**: In each subagent prompt, supply ONLY that scope's context, exact shared contracts, and its **closed allowlist of writable files**. Subagents MUST NEVER create/edit any file outside their allowlist, anticipate another Wave, or modify any upstream repository working tree directly.
4. **Main Agent Responsibilities**: Reserve your main session for cross-Wave coordination, resolving integration mismatches, executing shared commands (shallow upstream fetches into `.upstream-cache/`, global audits, final verification), and running the final `git add` + `git commit` inside `sm61-ai-stack`.
5. **Hard Upstream Safety Gate**: NEVER execute `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create`, or `gh issue comment` on any upstream repository. Produce local, human-reviewable patch packs and PR drafts ONLY. Human oversight and approval are mandatory before any public submission (explicitly enforced by `ggml-org/llama.cpp/AGENTS.md` — violation risks a maintainer ban).

---

## Verified Upstream Landscape Snapshot (Reference Only — Re-verify Live in Wave 1/2)

Use this baseline as search guidance when auditing local patches against upstream HEAD:

| Upstream Repo | Pascal (`sm_61`) / Build Constraints | Already Upstreamed / Baseline Features to Check First (Do NOT Duplicate) | Known Active Areas / Gaps Worth Cross-Checking | Strict Contribution Rules |
|---|---|---|---|---|
| `ggml-org/llama.cpp` | CUDA 13 dropped offline `sm_60`/`sm_61` compilation; CUDA 12.x required (12.9 collides with glibc 2.41+ C23 `sinpi`/`cospi`/`rsqrt` `noexcept(true)`). | MoE GPU expert cache (`--moe-cache-mib`, PR #29887), `--moe-cache-cpu-share`, `--moe-cache-fit`, `scripts/moe-cache-tune.py`, `--ple`, `--spec-type draft-mtp`. | #30235 (`Q8_0` DP4A MMQ `I=64` vs `I=128` on `sm_61`), #30163 (per-device `--moe-cache-mib`), #31911 (`moe-cache-tune.py` free VRAM under-report with `-md`), #35042 (`--moe-cache-fit` + unrelated `-ot` OOM), #28338 (`ggml_cuda_op_top_k` VMM OOM on GTX 1080 Ti), #22032 / #19020 (Pascal Flash Attention bugs/slowdowns), #32718 / #32744 (`inkling2_loop`). | `CONTRIBUTING.md` + `AGENTS.md`: commit trailer MUST use `Assisted-by: <name>` (NEVER `Co-authored-by:`). Mandatory duplicate check before coding. Fill AI usage disclosure in PR template. End public text with `_Written with <name>_`. Small, focused PRs — no PR bursts. |
| `Niko1221/Strata` | Build with `-DSTRATA_EXPERIMENTAL_SM60=ON` and CUDA 12.x (`docs/OLDER_GPUS.md`). Core Qwen3.8 engine + specialized binaries (`strata-dsv41`, `strata-q36`, `strata-inkling`, `qwen4` / `q4_lite`). | `STRATA_DEQUANT_WIDE` (default ON for `sm_61`/`sm_86`, bit-exact), `STRATA_SM61_TABLE` (default ON for `sm_61`: expert mode 8 + `native_mmvq_il`), `STRATA_DENSE_F32=1` (opt-in `cublasSgemm`), `STRATA_IQ_STAGE_TABLES=1` (opt-in), `STRATA_PDL_RESTRICT` / `kPdlPrefetch` fix below `sm_70` (#1469/#1470, `fbb3624`). | #4173 (`strata-dsv41` missing `sm_70` guard for `nvcuda::wmma` in `ds4_gguf.cu`/`ds4_iq.cu`), #3508 / #5268 (`strata-q36` / `qwen35moe` fixed expert cache & long-prompt decode drop on `sm_61`), #6769 (GTX 1080 Ti Gyro-M 0.1.64→0.1.66 regression), #8210 (GTX 1080 Ti `q4_lite` verify timeout), #2855 (`strata-vision` rebuild on GPU arch change), #3503 (`cuda12` Linux pkg missing `sm_60` / Dockerfile missing `git`), #5502 (`tune_knobs.py` missing per-arch switches), #1029 (`MULTI_GPU.md` vs `OLDER_GPUS.md` Pascal split), #2251 (`STRATA_GGML_DIR` newer `llama.cpp` MMQ API). | `CONTRIBUTING.md` + `AGENTS.md` + `docs/COMMUNITY_BENCHMARKS.md`: real measured numbers required (no claims without benchmarks). Get scope agreement (issue first) before refactors, architecture changes, or **default flips**. One problem per PR. Cross-backend build check (CUDA/HIP). Area prefix required (`[Engine]`, `[Benchmark]`, `[Docs]`, `[Other]`) or bot closes issue/PR. |
| `simplexai-labs/PolyStrata` | Formerly `VecSzn/PolyStrata` (MIT). Keeps Strata's engine for Qwen3.8 + its own **`strata-poly`** engine (GLM 5.3 Flash, DeepSeek V4 Flash, LFM2.5, Qwen3.6, Qwen4-35B-A3B, Ornith 1.5, Gemma 4, Tiel Coder, MiniCPM-V). Supports `-DSTRATA_EXPERIMENTAL_SM60=ON` with CUDA 12.x. | Shares `STRATA_DEQUANT_WIDE` on `sm_61` (`docs/DETAILS.md`). Qwen3.8 fixes belong in **`Niko1221/Strata` first**, NOT duplicated here, unless `strata-poly`-specific. | #340 (prompt kernels vs MMQ perf on `sm_75`), #419 (`bell_serve()` doorbell sync abort), #188 (long-context low-bit KV cache in `strata-poly`), #516 (ready-made `strata-poly` build lookup), Pascal `sm_61` parity/ergonomics inside `src/poly/` & CUDA 12 setup. | `CONTRIBUTING.md` + `AGENTS.md`: same area-prefix + template bot rules (`[Engine]`, etc.). Keep `strata-poly` benchmarks separate from Strata benchmarks (`docs/COMMUNITY_BENCHMARKS.md`). |

---

## Target Output Layout & Shared Contracts (Frozen in Wave 1)

All artifacts live exclusively inside `sm61-ai-stack` (never modify upstream clones):

```text
.upstream-cache/                  # GIT-IGNORED shallow read-only mirrors (NEVER commit)
  llama.cpp/
  Strata/
  PolyStrata/
docs/upstream/
  LOCAL_INVENTORY.json            # Exact inventory of all sm61-ai-stack patches/forks/tweaks
  UPSTREAM_RULES.md               # Live policy checklist extracted from each upstream repo
  CONTRIBUTION_MATRIX.md          # Canonical routing table: local change -> upstream repo / drop / keep-local
  PR_ROADMAP.md                   # Final prioritized, human-executed submission sequence
  audits/
    llama-cpp-audit.md            # Scope A output (Wave 2)
    strata-audit.md               # Scope B output (Wave 2)
    polystrata-audit.md           # Scope C output (Wave 2)
upstream-prs/
  llama-cpp/                      # Scope D output (Wave 3): manifest.json, *.patch, PR-*.md, ISSUE-*.md, bench-plan.md
  strata/                         # Scope E output (Wave 3): manifest.json, *.patch, PR-*.md, ISSUE-*.md, bench-plan.md
  polystrata/                     # Scope F output (Wave 3): manifest.json, *.patch, PR-*.md, ISSUE-*.md, bench-plan.md
scripts/
  verify_upstream_packs.py        # Created in Wave 1, executed globally in Wave 4
```

### Canonical Routing Enum (`disposition`)
Every inventoried local change MUST be assigned exactly one `disposition`:
- `PR_DIRECT` — Focused, minimal bugfix/perf/docs change ready for a PR (keeps defaults unchanged or opt-in flag).
- `ISSUE_FIRST` — Changes defaults, architecture, refactors, or crosses major boundaries; open a scope-agreement issue first.
- `BENCH_REPORT` — No code change needed; submit reproducible hardware measurements per upstream benchmark format.
- `ALREADY_UPSTREAM` — Superseded or already landed in upstream HEAD; drop from local patch stack after verification.
- `WRONG_REPO_ROUTE` — Lives in a downstream fork here (e.g. `PolyStrata` copy of Strata engine) but must be submitted to the true owner (`Niko1221/Strata` or `ggml-org/llama.cpp`).
- `KEEP_LOCAL` — Personal rig paths, hardcoded GPU IDs, private steering configs, or machine-specific workarounds.

### JSON Schema — `docs/upstream/LOCAL_INVENTORY.json`
```json
{
  "generated_at_utc": "ISO-8601",
  "repo_head_sha": "string",
  "items": [
    {
      "id": "SM61-001",
      "source_path": "relative/path/in/sm61-ai-stack",
      "kind": "patch | submodule_diff | fork_file | script | config | kernel | doc | env_tuning",
      "target_hint": "llama.cpp | Strata | PolyStrata | shared | local",
      "base_commit_or_version": "string | null",
      "summary": "one-line factual description",
      "changes_default_behavior": false,
      "has_measured_benchmark": false,
      "touched_backends": ["cuda", "hip", "cpu", "python", "cmake", "docs"]
    }
  ]
}
```

### JSON Schema — `upstream-prs/<repo>/manifest.json`
```json
{
  "upstream_repo": "ggml-org/llama.cpp | Niko1221/Strata | simplexai-labs/PolyStrata",
  "upstream_base_sha": "40-hex-sha",
  "items": [
    {
      "pack_id": "STRATA-PR-01",
      "source_inventory_ids": ["SM61-003"],
      "disposition": "PR_DIRECT | ISSUE_FIRST | BENCH_REPORT | ALREADY_UPSTREAM | WRONG_REPO_ROUTE | KEEP_LOCAL",
      "title": "[Area] concise title",
      "related_upstream_issues": ["#4173"],
      "patch_file": "01-slug.patch | null",
      "draft_file": "PR-01-slug.md | ISSUE-01-slug.md | null",
      "changes_defaults": false,
      "opt_in_flag": "STRATA_FOO=1 | null",
      "requires_human_confirmation": true,
      "commit_footer_rule": "Assisted-by: DeepSeek | standard"
    }
  ]
}
```

---

## Wave 1 — Foundation, Local Inventory & Frozen Upstream Contracts

Execute **sequentially** inside `[Main Agent]`. No parallel subagents until Wave 1 verification passes.

- [x] **Step 1.1 — Inspect `sm61-ai-stack` structure and ensure clean baseline**
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: None (read-only inspection). Ensure `.upstream-cache/` is ignored in `.gitignore` (modify `.gitignore` ONLY if `.upstream-cache/` is missing).
  - **Read-only files**: `README.md`, `.gitmodules` (if present), all top-level directories, patch files, scripts, benchmark logs, and `git status` / `git log -n 20 --oneline`.
  - **Pitfalls to avoid**: Do NOT modify any local inference code, submodules, or configs. Do NOT run any GPU builds or installs.
  - **Verification**: `git status --short && grep -n '\.upstream-cache' .gitignore`
  > Fait : `.gitignore` (ajout `.upstream-cache/`) | Verif : `.upstream-cache/` ignoré (ligne 83), seuls `PLAN.md` et le plan sont ajoutés

- [x] **Step 1.2 — Clone/update shallow read-only upstream mirrors**
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `.upstream-cache/llama.cpp/`, `.upstream-cache/Strata/`, `.upstream-cache/PolyStrata/` (git-ignored).
  - **Actions**: Shallow-clone (`--depth 1`) `https://github.com/ggml-org/llama.cpp`, `https://github.com/Niko1221/Strata`, and `https://github.com/simplexai-labs/PolyStrata` into `.upstream-cache/` (or fetch `--depth 1` if already present). Record exact HEAD SHAs for all three repos. Also check whether `gh auth status` is available (read-only) to inform Wave 2 duplicate checks.
  - **Pitfalls to avoid**: Never clone with write remotes or create branches/commits inside `.upstream-cache/`. Never copy local files into `.upstream-cache/`.
  - **Verification**: `for d in llama.cpp Strata PolyStrata; do echo -n "$d: "; git -C ".upstream-cache/$d" rev-parse HEAD; done`
  > Fait : `.upstream-cache/{llama.cpp,Strata,PolyStrata}` (clones shallow ignorés) | Verif : llama.cpp `80d05b1e`, Strata `1503ce9f`, PolyStrata `5f617bd2`

- [x] **Step 1.3 — Extract live upstream contribution rules**
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `docs/upstream/UPSTREAM_RULES.md`.
  - **Read-only files**: `.upstream-cache/{llama.cpp,Strata,PolyStrata}/{CONTRIBUTING.md,AGENTS.md,.github/pull_request_template.md}` (and `docs/COMMUNITY_BENCHMARKS.md` / `docs/OLDER_GPUS.md` where present).
  - **Contract**: Produce one section per repo listing exact commit trailer rules (`Assisted-by:` vs banned `Co-authored-by:`), AI disclosure rules, area-prefix requirements, issue-first triggers, benchmark evidence rules, and exact HEAD SHA read.
  - **Pitfalls to avoid**: Do NOT rely solely on memory — quote actual rules found in the fetched files and flag any rule changes since the snapshot table above.
  - **Verification**: `test -s docs/upstream/UPSTREAM_RULES.md && grep -E 'HEAD|Assisted-by|Co-authored-by|COMMUNITY_BENCHMARKS' docs/upstream/UPSTREAM_RULES.md | head -n 20`
  > Fait : `docs/upstream/UPSTREAM_RULES.md` | Verif : fichier non vide, 3 HEAD SHAs, trailers et règles benchmark présents

- [x] **Step 1.4 — Build complete inventory of all `sm61-ai-stack` modifications**
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `docs/upstream/LOCAL_INVENTORY.json`.
  - **Read-only files**: Entire `sm61-ai-stack` repo (all `*.patch`, `*.diff`, forked C/C++/CUDA/Python/CMake/shell files, submodule dirty diffs, benchmark result files, docs, run configs).
  - **Contract**: Strictly match the `LOCAL_INVENTORY.json` schema above. Every distinct logical modification gets a unique stable ID `SM61-001`, `SM61-002`, etc. Separate bundled multi-feature patches into logical items when possible (note parent patch path in `source_path` and hunk description in `summary`).
  - **Pitfalls to avoid**: Do NOT assign final upstream `disposition` yet — that happens after Wave 2 parallel audits. Do NOT omit "small" env-var tuning docs or benchmark logs — they may qualify as `BENCH_REPORT` or `PR_DIRECT` docs fixes.
  - **Verification**: `python3 -c "import json; d=json.load(open('docs/upstream/LOCAL_INVENTORY.json')); assert d['items']; assert len({x['id'] for x in d['items']})==len(d['items']); print('OK items:', len(d['items']))"`
  > Fait : `docs/upstream/LOCAL_INVENTORY.json` | Verif : `OK items: 91` (IDs uniques)

- [x] **Step 1.5 — Create automated pack validator script**
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `scripts/verify_upstream_packs.py`.
  - **Contract**: Accept `--repo-root .` and validate:
    1. All three `upstream-prs/{llama-cpp,strata,polystrata}/manifest.json` exist and match the manifest schema (`disposition` enum, valid `source_inventory_ids` referencing `LOCAL_INVENTORY.json`, required `requires_human_confirmation: true`).
    2. No `Co-authored-by:` appears in any `*.md` draft or `*.patch` file under `upstream-prs/`.
    3. Every `llama-cpp` PR/commit draft contains `Assisted-by:` and an AI usage disclosure line plus `_Written with ` footer.
    4. Every `strata` and `polystrata` draft title starts with a valid `[Area]` prefix matching `UPSTREAM_RULES.md`.
    5. Every listed `patch_file` exists, is non-empty, and passes `git -C .upstream-cache/<repo> apply --check <abs_patch_path>` (or report exact conflict reason with exit code 1 unless marked `ISSUE_FIRST` / `BENCH_REPORT` with `patch_file: null`).
  - **Pitfalls to avoid**: Keep script stdlib-only (no `pip install`). Never modify any file during verification (strictly read-only).
  - **Verification**: `python3 -m py_compile scripts/verify_upstream_packs.py`
  > Fait : `scripts/verify_upstream_packs.py` | Verif : `py_compile` OK, stdlib-only en lecture seule

---

## Wave 2 — Parallel Upstream Audits (Read-Only `explore` Subagents)

**Batch ALL THREE subagent calls (`Scope A`, `Scope B`, `Scope C`) in a single turn.** Each subagent runs with a clean context, read-only against `.upstream-cache/` and `sm61-ai-stack`, and writes ONLY its single assigned audit report.

- [x] **Step 2.1 — Audit local changes against `ggml-org/llama.cpp`**
  - **Executor**: `[Subagent: explore | Scope: A — llama.cpp Audit]`
  - **Files to create/modify (exclusive allowlist)**: `docs/upstream/audits/llama-cpp-audit.md` *(note: if `explore` is strictly read-only in your OpenCode config, return the full Markdown report to `[Main Agent]` to write this single file — do NOT touch any other file)*.
  - **Read-only files**: `docs/upstream/LOCAL_INVENTORY.json`, `docs/upstream/UPSTREAM_RULES.md`, relevant `sm61-ai-stack` source/patch files for `llama.cpp`/`ggml` items, and `.upstream-cache/llama.cpp/`.
  - **Tasks**:
    1. For every `SM61-*` item with `target_hint` in `{"llama.cpp", "shared"}` (plus any kernel/GGUF/MoE/build tweak that could belong in `ggml`/`llama.cpp`), compare hunk-by-hunk against `.upstream-cache/llama.cpp/` HEAD.
    2. Check existing upstream issues/PRs (via read-only `gh search issues`/`gh pr list` if authenticated, otherwise mark `UNVERIFIED_OFFLINE`) — explicitly cross-check #30235, #30163, #31911, #35042, #28338, #22032, #19020, #32718, #32744.
    3. Assign proposed `disposition`, exact target files in `llama.cpp`, whether changes break non-Pascal backends (`sm_70+`, CPU, Vulkan, Metal), whether `Assisted-by:` + duplicate check pass, and exact minimal split for **one problem per PR**.
    4. Explicitly list any items that overlap with `Strata`/`PolyStrata` (flag as `WRONG_REPO_ROUTE` if they belong in Strata instead).
  - **Pitfalls to avoid**: Do NOT audit `Strata` (`Scope B`) or `PolyStrata` (`Scope C`) internals. Do NOT write `.patch` files (Wave 3). Do NOT run `gh pr create` or post comments.
  - **Verification**: `test -s docs/upstream/audits/llama-cpp-audit.md && grep -E 'SM61-|disposition' docs/upstream/audits/llama-cpp-audit.md | head -n 10`
  > Fait : `docs/upstream/audits/llama-cpp-audit.md` | Verif : rapport Scope A complet (PR_DIRECT/ISSUE_FIRST/ALREADY_UPSTREAM, doublons #34201/#34930/#32847/#27721)

- [x] **Step 2.2 — Audit local changes against `Niko1221/Strata`**
  - **Executor**: `[Subagent: explore | Scope: B — Strata Audit]`
  - **Files to create/modify (exclusive allowlist)**: `docs/upstream/audits/strata-audit.md` *(same read-only fallback rule as Step 2.1 if `explore` cannot write)*.
  - **Read-only files**: `docs/upstream/LOCAL_INVENTORY.json`, `docs/upstream/UPSTREAM_RULES.md`, relevant `sm61-ai-stack` source/patch files for `Strata`/`strata-*` items, and `.upstream-cache/Strata/`.
  - **Tasks**:
    1. Compare every `SM61-*` item with `target_hint` in `{"Strata", "shared"}` (AND check any `PolyStrata` patches that actually modify Strata's core Qwen3.8 engine!) against `.upstream-cache/Strata/` HEAD.
    2. Explicitly detect already-upstreamed `sm_61` work: `STRATA_DEQUANT_WIDE`, `STRATA_SM61_TABLE`, `STRATA_DENSE_F32`, `STRATA_IQ_STAGE_TABLES`, `STRATA_PDL_RESTRICT` / `kPdlPrefetch` (< `sm_70`). Mark those `ALREADY_UPSTREAM`.
    3. Cross-check known issues/PRs (read-only `gh` if available): #4173 (`strata-dsv41` `wmma` guard), #3508 / #5268 (`strata-q36` / `qwen35moe`), #6769, #8210, #2855, #3503, #5502 (`tune_knobs.py`), #1029 (`MULTI_GPU.md`), #2251 (`STRATA_GGML_DIR`).
    4. Flag every item that changes defaults or flips switches on `sm_61` as `ISSUE_FIRST` (scope agreement required before PR). Verify HIP compat header impact for every CUDA change.
    5. Verify whether each perf claim has reproducible paired A/B measurements matching `docs/COMMUNITY_BENCHMARKS.md`.
  - **Pitfalls to avoid**: Do NOT audit `llama.cpp` core (`Scope A`) or `strata-poly`-only code (`Scope C`). Do NOT write patches yet (Wave 3).
  - **Verification**: `test -s docs/upstream/audits/strata-audit.md && grep -E 'SM61-|ALREADY_UPSTREAM|ISSUE_FIRST|PR_DIRECT' docs/upstream/audits/strata-audit.md | head -n 10`
  > Fait : `docs/upstream/audits/strata-audit.md` | Verif : rapport Scope B complet (ALREADY_UPSTREAM sm_61, outils candidats ISSUE_FIRST, gaps de preuve)

- [x] **Step 2.3 — Audit local changes against `simplexai-labs/PolyStrata`**
  - **Executor**: `[Subagent: explore | Scope: C — PolyStrata Audit]`
  - **Files to create/modify (exclusive allowlist)**: `docs/upstream/audits/polystrata-audit.md` *(same read-only fallback rule as Step 2.1 if `explore` cannot write)*.
  - **Read-only files**: `docs/upstream/LOCAL_INVENTORY.json`, `docs/upstream/UPSTREAM_RULES.md`, relevant `sm61-ai-stack` source/patch files for `PolyStrata`/`strata-poly` items, and `.upstream-cache/PolyStrata/`.
  - **Tasks**:
    1. Strictly separate **Strata-engine** changes (route to `Niko1221/Strata` as `WRONG_REPO_ROUTE`!) from **`strata-poly`-engine** changes (`src/poly/`, `include/strata/hip_compat`, PolyStrata-specific CMake/setup/docs/benchmarks).
    2. Compare every `strata-poly` / PolyStrata-specific `SM61-*` item against `.upstream-cache/PolyStrata/` HEAD.
    3. Cross-check known issues/PRs (read-only `gh` if available): #340 (prompt kernels vs MMQ), #419 (`bell_serve()` doorbell sync), #188 (long-context low-bit KV), #516 (ready-made build discovery).
    4. Identify `BENCH_REPORT` opportunities for `PolyStrata/docs/COMMUNITY_BENCHMARKS.md` (remembering PolyStrata tracks `strata-poly` reports separately from Strata's).
  - **Pitfalls to avoid**: Do NOT propose duplicating Qwen3.8/Strata core fixes inside `PolyStrata`. Do NOT touch `Scope A` or `Scope B` files.
  - **Verification**: `test -s docs/upstream/audits/polystrata-audit.md && grep -E 'SM61-|strata-poly|WRONG_REPO_ROUTE' docs/upstream/audits/polystrata-audit.md | head -n 10`
  > Fait : `docs/upstream/audits/polystrata-audit.md` | Verif : rapport Scope C complet (regle 0-byte, liens wrong-repo, candidat BENCH_REPORT)

- [x] **Step 2.4 — Synthesize canonical `CONTRIBUTION_MATRIX.md` (Wave 2 Gate)**
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `docs/upstream/CONTRIBUTION_MATRIX.md`.
  - **Read-only files**: `docs/upstream/LOCAL_INVENTORY.json`, `docs/upstream/audits/{llama-cpp,strata,polystrata}-audit.md`.
  - **Contract**: Every single `SM61-*` ID from `LOCAL_INVENTORY.json` MUST appear **exactly once** with: Target Repo (`llama.cpp` | `Strata` | `PolyStrata` | `local`), Final `disposition`, Proposed PR/Issue slug, Priority (`P0` build-break/bugfix → `P1` opt-in perf/docs → `P2` scope-agreement feature/default → `P3` benchmark report), Deduplication status, and Blocker (e.g. "needs paired A/B bench on `sm_61`").
  - **Pitfalls to avoid**: Never assign the same `SM61-*` change to two upstream repos simultaneously (route to primary owner first; mark secondary note in comments). Do NOT launch Wave 3 until 100% of `LOCAL_INVENTORY.json` IDs are accounted for.
  - **Verification**: `python3 -c "import json,re; ids={x['id'] for x in json.load(open('docs/upstream/LOCAL_INVENTORY.json'))['items']}; txt=open('docs/upstream/CONTRIBUTION_MATRIX.md').read(); found=set(re.findall(r'SM61-\d+', txt)); missing=ids-found; assert not missing, f'Missing: {missing}'; print('All IDs mapped:', len(ids))"`
  > Fait : `docs/upstream/CONTRIBUTION_MATRIX.md` | Verif : `All IDs mapped: 91`

---

## Wave 3 — Parallel Patch-Pack & Draft PR Generation (`general` Subagents)

**Batch ALL THREE subagent calls (`Scope D`, `Scope E`, `Scope F`) in a single turn.** Each subagent owns an isolated folder under `upstream-prs/` and NEVER modifies `.upstream-cache/` or sibling folders.

- [x] **Step 3.1 — Build `llama.cpp` patch pack & drafts**
  - **Executor**: `[Subagent: general | Scope: D — llama.cpp Pack]`
  - **Files to create/modify (exclusive allowlist)**: `upstream-prs/llama-cpp/**` (`manifest.json`, `*.patch`, `PR-*.md`, `ISSUE-*.md`, `bench-plan.md`).
  - **Read-only files**: `docs/upstream/CONTRIBUTION_MATRIX.md`, `docs/upstream/UPSTREAM_RULES.md`, `docs/upstream/audits/llama-cpp-audit.md`, `sm61-ai-stack` sources for assigned items, `.upstream-cache/llama.cpp/`.
  - **Tasks**:
    1. Generate clean, minimal, unified diffs (`git diff`-compatible, `--no-color`, Unix LF, no unrelated whitespace) rebased cleanly onto `.upstream-cache/llama.cpp/` HEAD for each `PR_DIRECT` item routed to `llama.cpp`. Keep **one problem per patch**.
    2. Write PR/Issue drafts using `.upstream-cache/llama.cpp/.github/pull_request_template.md`, including:
       - Truthful **AI usage disclosure** field
       - Commit message snippet using `Assisted-by: DeepSeek` (ZERO `Co-authored-by:`)
       - End-of-body footer `_Written with DeepSeek_`
       - Exact hardware/CUDA 12.x/driver/build/repro matrix and what was NOT tested
    3. Write `bench-plan.md` specifying exact `llama-bench` / `llama-server` A/B commands (default vs patch, paired runs, `sm_61` + glibc/CUDA notes) for any item lacking upstream-grade evidence.
    4. Write `manifest.json` matching the Wave 1 schema with `requires_human_confirmation: true`.
  - **Pitfalls to avoid**: Do NOT touch `upstream-prs/strata/`, `upstream-prs/polystrata/`, or `.upstream-cache/`. Do NOT run full `cmake --build` inside `.upstream-cache/`. Do NOT generate bulk speculative PRs — keep only verified, high-signal items.
  - **Verification**: `python3 -c "import json,pathlib,subprocess; m=json.load(open('upstream-prs/llama-cpp/manifest.json')); [subprocess.check_call(['git','-C','.upstream-cache/llama.cpp','apply','--check',str(pathlib.Path('upstream-prs/llama-cpp',i['patch_file']).resolve())]) for i in m['items'] if i.get('patch_file')]; print('llama-cpp patches apply clean:', len(m['items']))"`
  > Fait : `upstream-prs/llama-cpp/` (1 patch + PR, 5 issues, bench-plan, manifest 11 items) | Verif : `llama-cpp patches apply clean: 11`, `git apply --check` OK

- [x] **Step 3.2 — Build `Strata` patch pack & drafts**
  - **Executor**: `[Subagent: general | Scope: E — Strata Pack]`
  - **Files to create/modify (exclusive allowlist)**: `upstream-prs/strata/**` (`manifest.json`, `*.patch`, `PR-*.md`, `ISSUE-*.md`, `bench-plan.md`).
  - **Read-only files**: `docs/upstream/CONTRIBUTION_MATRIX.md`, `docs/upstream/UPSTREAM_RULES.md`, `docs/upstream/audits/strata-audit.md`, `sm61-ai-stack` sources for assigned items, `.upstream-cache/Strata/`.
  - **Tasks**:
    1. Generate minimal unified patches against `.upstream-cache/Strata/` HEAD for each `PR_DIRECT` item (one problem per PR, opt-in env switch whenever behavior could change, byte-identical default path verified, HIP compat stubs included whenever CUDA runtime/header symbols are added).
    2. For every `ISSUE_FIRST` item (default changes, new per-arch tables, refactors), create `ISSUE-*.md` asking for scope agreement with `[Engine]` / `[Docs]` / `[Benchmark]` prefix and all required template fields (matching `UPSTREAM_RULES.md` so the GitHub Actions bot won't auto-close it).
    3. For every `BENCH_REPORT` item, format results per `docs/COMMUNITY_BENCHMARKS.md` (exact hardware, PCIe width, driver, CUDA 12.x, CPU/RAM, commit SHA, interleaved rounds, raw logs checklist, "what I did not test").
    4. Write `manifest.json` matching the Wave 1 schema with `requires_human_confirmation: true`.
  - **Pitfalls to avoid**: Do NOT touch `upstream-prs/llama-cpp/`, `upstream-prs/polystrata/`, or `.upstream-cache/`. Do NOT resubmit already-upstreamed `STRATA_DEQUANT_WIDE` / `STRATA_SM61_TABLE` / `STRATA_DENSE_F32` / `STRATA_PDL_RESTRICT` logic.
  - **Verification**: `python3 -c "import json,pathlib,subprocess; m=json.load(open('upstream-prs/strata/manifest.json')); [subprocess.check_call(['git','-C','.upstream-cache/Strata','apply','--check',str(pathlib.Path('upstream-prs/strata',i['patch_file']).resolve())]) for i in m['items'] if i.get('patch_file')]; print('strata patches apply clean:', len(m['items']))"`
  > Fait : `upstream-prs/strata/` (4 issues [Other], bench-plan, manifest 5 items) | Verif : `strata patches apply clean: 5` (aucun patch, aucun coeur modifie)

- [x] **Step 3.3 — Build `PolyStrata` patch pack & drafts**
  - **Executor**: `[Subagent: general | Scope: F — PolyStrata Pack]`
  - **Files to create/modify (exclusive allowlist)**: `upstream-prs/polystrata/**` (`manifest.json`, `*.patch`, `PR-*.md`, `ISSUE-*.md`, `bench-plan.md`).
  - **Read-only files**: `docs/upstream/CONTRIBUTION_MATRIX.md`, `docs/upstream/UPSTREAM_RULES.md`, `docs/upstream/audits/polystrata-audit.md`, `sm61-ai-stack` sources for assigned items, `.upstream-cache/PolyStrata/`.
  - **Tasks**:
    1. Generate minimal unified patches against `.upstream-cache/PolyStrata/` HEAD strictly for `strata-poly` / PolyStrata-specific items (one problem per PR, CUDA/HIP parity noted, default path preserved).
    2. Write `[Engine]` / `[Benchmark]` / `[Docs]` PR and Issue drafts matching PolyStrata's template and bot checks.
    3. Format any `strata-poly` `BENCH_REPORT` separately from Strata's Qwen3.8 engine benchmarks.
    4. Write `manifest.json` matching the Wave 1 schema with `requires_human_confirmation: true`.
  - **Pitfalls to avoid**: Do NOT duplicate Strata Qwen3.8 engine patches here (leave those in `Scope E`). Do NOT touch `upstream-prs/llama-cpp/`, `upstream-prs/strata/`, or `.upstream-cache/`.
  - **Verification**: `python3 -c "import json,pathlib,subprocess; m=json.load(open('upstream-prs/polystrata/manifest.json')); [subprocess.check_call(['git','-C','.upstream-cache/PolyStrata','apply','--check',str(pathlib.Path('upstream-prs/polystrata',i['patch_file']).resolve())]) for i in m['items'] if i.get('patch_file')]; print('polystrata patches apply clean:', len(m['items']))"`
  > Fait : `upstream-prs/polystrata/` (PR benchmark provisoire + bench-plan, manifest 3 items) | Verif : `polystrata patches apply clean: 3` (aucun patch code)

---

## Wave 4 — Integration, Global Verification & Local Git Commit

Execute **sequentially** inside `[Main Agent]`.

- [x] **Step 4.1 — Run global automated validation across all three packs**
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: None (if validation catches any defect in a pack, patch ONLY the specific failing file and re-run).
  - **Read-only files**: `scripts/verify_upstream_packs.py`, `docs/upstream/**`, `upstream-prs/**`, `.upstream-cache/**`.
  - **Pitfalls to avoid**: Never silence a validator check to make it pass. Fix every real policy violation (`Co-authored-by:`, missing `Assisted-by:`, missing `[Area]` prefix, patch conflict against HEAD).
  - **Verification**: `python3 scripts/verify_upstream_packs.py --repo-root .`
  > Fait : `upstream-prs/strata/manifest.json`, chemins prives dans `upstream-prs/llama-cpp/bench-plan.md` + `upstream-prs/strata/ISSUE-02-check-sm61-ptx-tool.md` | Verif : `OK: 3 packs validated` (exit 0)

- [x] **Step 4.2 — Generate final human-executable `PR_ROADMAP.md`**
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: `docs/upstream/PR_ROADMAP.md`.
  - **Read-only files**: `docs/upstream/CONTRIBUTION_MATRIX.md`, `docs/upstream/UPSTREAM_RULES.md`, `upstream-prs/*/manifest.json`, `upstream-prs/*/bench-plan.md`.
  - **Contract**: Produce a concise, ordered submission checklist grouped by **P0 (build fixes / bugs) → P1 (opt-in perf & docs) → P2 (scope-agreement issues before PRs) → P3 (benchmark reports)**, plus:
    - Exact copy-pasteable `git` / `gh` commands for the **human** to run (spaced out — no PR burst!).
    - Explicit list of `ALREADY_UPSTREAM` items that can be safely **deleted** from `sm61-ai-stack` to cut maintenance debt.
    - Explicit list of `KEEP_LOCAL` items that should remain private to `sm61-ai-stack`.
    - Reminder of exact missing benchmarks to run on the user's `sm_61` hardware before submitting perf PRs.
  - **Pitfalls to avoid**: Do NOT run any of the `gh` submission commands yourself. Do NOT leave stale/contradictory counts vs `manifest.json` files.
  - **Verification**: `test -s docs/upstream/PR_ROADMAP.md && python3 scripts/verify_upstream_packs.py --repo-root .`
  > Fait : `docs/upstream/PR_ROADMAP.md` | Verif : roadmap non vide + `OK: 3 packs validated` (compteurs 19 items alignes sur les 3 manifests)

- [x] **Step 4.3 — Final workspace cleanliness check & mandatory Git commit (LOCAL ONLY)**
  - **Executor**: `[Main Agent]`
  - **Files to create/modify**: Local Git index/commit in `sm61-ai-stack` ONLY:
    - `.gitignore` (only if modified in Step 1.1)
    - `PLAN.md` (if present in working tree)
    - `docs/upstream/`
    - `upstream-prs/`
    - `scripts/verify_upstream_packs.py`
  - **Pitfalls to avoid**:
    - Double-check `.upstream-cache/` is **NOT** staged or committed!
    - Do NOT commit any unrelated dirty files from `sm61-ai-stack`.
    - Do NOT run `git push` or any `gh pr` / `gh issue` write command.
    - In commit message, do NOT use `Co-authored-by:` — use `Assisted-by: DeepSeek`.
  - **Verification**:
    ```bash
    git status --short
    git add .gitignore docs/upstream upstream-prs scripts/verify_upstream_packs.py
    git diff --cached --stat | grep -v '\.upstream-cache'
    git commit -m "docs(upstream): audit sm61-ai-stack and prepare PR packs for llama.cpp, Strata, and PolyStrata

    Assisted-by: DeepSeek"
    git log -n 1 --stat
    ```
  > Fait : `.gitignore`, `PLAN.md`, `docs/upstream/`, `upstream-prs/`, `scripts/verify_upstream_packs.py` | Verif : `OK: 3 packs validated`, commit local `docs(upstream)` avec `Assisted-by: DeepSeek`, `.upstream-cache/` non suivi

