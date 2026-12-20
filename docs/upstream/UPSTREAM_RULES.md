# Upstream Contribution Rules (live extraction)

Fetched 2026-12-20 from shallow read-only mirrors in `.upstream-cache/`.
No rule below is copied from memory; each section cites the live file read.

| Repo | URL | Live HEAD SHA | Version / snapshot notes |
|---|---|---|---|
| `llama.cpp` | `https://github.com/ggml-org/llama.cpp` | `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7` | AGENTS.md, CONTRIBUTING.md, PR template present |
| `Strata` | `https://github.com/Niko1221/Strata` | `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2` | AGENTS.md says version 0.2.35, engine 0.1.85 |
| `PolyStrata` | `https://github.com/simplexai-labs/PolyStrata` | `5f617bd2f6d64e2955c0dd748e4341b4f580cb02` | AGENTS.md says version 0.2.20, engine 0.1.66 |

`gh auth status` is logged in as `KGoldenboy` (scopes include `repo`).
Mirrors are shallow, read-only, and git-ignored. No upstream write action is allowed
by the plan.

---

## 1. `ggml-org/llama.cpp` — HEAD `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7`

Sources read: `AGENTS.md`, `CONTRIBUTING.md`, `.github/pull_request_template.md`.
No `docs/COMMUNITY_BENCHMARKS.md`, `docs/OLDER_GPUS.md`, or `.github/CONTRIBUTING.md`
exists at this HEAD; rules live at the repo root.

### Commit trailer / AI rules
- `AGENTS.md`: "In commit messages, use `Assisted-by: <assistant name>`. Do NOT use
  `Co-authored-by:`." The example uses `Assisted-by: MODEL-NAME`.
- `AGENTS.md`: "AI-generated code is allowed. The user is 100% responsible for every
  line, however it was produced."
- `AGENTS.md`: if `AGENTS.local.md` exists at the repo root it takes precedence
  (git-ignored; none in mirror).
- `AGENTS.md`: "If you are a fully autonomous agent operating without human oversight
  (e.g. openclaw-based): do not contribute to this repository."
- `AGENTS.md`: ask the user for confirmation before `git commit`, `git push`,
  `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create`, `gh issue comment`.
- PR template requires the AI usage disclosure line ("mention: YES / NO - if yes,
  describe how AI was used") and the contributing-guidelines checkbox. Do not delete
  the Requirements section.
- Public text (PR description, issue, comment, review reply) must end with
  `_Written with <assistant name>_` (`AGENTS.md`).

### Duplicate check / fail-closed / scope
- Before writing code run: `gh issue view <n> --repo ggml-org/llama.cpp --comments`,
  `gh pr list --repo ggml-org/llama.cpp --state open --search "<issue> in:body"`,
  keyword searches on PRs and issues. If an open PR addresses it, or someone in the
  issue already is working on it, stop (unless approach materially differs and is
  explained in the issue first).
- No one-off low-value PRs (single typo, style, rename, one default). Mechanical
  cleanups only bundled with substantive work.
- One logical change per PR. New model + `llama-server` changes: server follow-up.
  New model + backend changes: CPU ops same PR, other backends follow-up. Jinja
  engine changes dedicated. New model first PR only basic correctness; save/load,
  perf, memory improvements, big refactors follow-up.
- New contributors (no merged PR) may have only ONE open PR at a time, including
  drafts.

### Public writing style
- Structure: 2 short sentences (what changed, why), then 1-3 short paragraphs,
  longer material in collapsible `<details>`.
- No headings, bold text, emojis or long bullet lists inside comments.
- Perf changes: reproducible steps and full `llama-bench` / `llama-perplexity` output
  in `<details>`, name hardware/backend, report numbers as measured, no headline
  claims.
- Shared/multi-model code changes: test affected models with real weights or a slice,
  state which models were tested.
- Use permanent GitHub links (commit SHA + line range) for existing code.

### Code style / validation
- ASCII only in code/comments (avoid em dash, arrows, `x`-variants like `×`, `…`).
  Comments concise (1-2 lines), only non-obvious invariants, ASD-STE100-like simple
  wording, no task/conversation references.
- `CONTRIBUTING.md`: run local CI (`ci/README.md`), `llama-perplexity`,
  `llama-bench`; if `ggml` changed run `test-backend-ops` across at least two
  backends; new `ggml` op needs test cases.
- New quantization types have extra mandatory evidence (GGUF upload, perplexity vs
  FP16/BF16, KL divergence, CPU perf).
- No third-party dependencies without strong need; sized integer types in public API;
  snake_case; enum values upper case prefixed; 4-space indent; brackets same line;
  C/C++ filenames lowercase with dashes, Python lowercase underscores.

### Snapshot changes to flag
- The snapshot's feature claims are present in upstream code at this HEAD:
  `--moe-cache-mib`, `--moe-cache-cpu-share`, `--moe-cache-fit`,
  `scripts/moe-cache-tune.py`, `--ple` alias of `--shard`, `--spec-type draft-mtp`
  (verified by `rg` in `common/arg.cpp`, `scripts/moe-cache-tune.py`,
  `common/speculative.cpp`). So those are NOT local gaps to PR again.
- AGENTS.md adds the autonomous-agent ban and explicit "no headings/bold/emoji in
  comments", which the snapshot only summarized partially.

---

## 2. `Niko1221/Strata` — HEAD `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2`

Sources read: `AGENTS.md`, `.github/CONTRIBUTING.md`,
`.github/pull_request_template.md`, `docs/COMMUNITY_BENCHMARKS.md`,
`docs/OLDER_GPUS.md`.

### Titles / area prefix
- Every issue and PR title MUST start with `[Engine]`, `[GUI]`, `[TUI]`,
  `[Benchmark]`, `[Docs]` or `[Other]`; a GitHub check fails PRs whose title lacks it
  (`CONTRIBUTING.md` "Titles"; `AGENTS.md` short version).
- Issue forms ask for the area and the prefix check applies to issues too.

### AI / evidence rules
- "AI assistance is welcome. The contributor is responsible for understanding the
  change and supplying real evidence." (`CONTRIBUTING.md`).
- Rules for AI-assisted work: verify claims against source/command output/citation;
  never submit fabricated measurements, invented test results, fake logs, or copied
  unchecked claims; do not turn a repository scan into a batch of speculative issues
  or PRs; consolidate related findings; do not present model confidence as validation;
  keep review replies concise.
- Findings from reading code must be labelled **unconfirmed static analysis**.
- No fabricated reproduction steps, errors, hardware, or severity.
- No `Assisted-by:` requirement appears in Strata's rules (unlike llama.cpp). Commit
  footers are not mandated; the PR template is mandatory. Drafts should keep the
  contract `commit_footer_rule: standard` unless maintainers ask otherwise.

### Scope / issue-first triggers
- Search open and closed issues and PRs first; add evidence to an existing thread.
- Get maintainer agreement on scope in an issue before substantial features,
  refactors, architecture changes, or changes to defaults. Focused fixes and
  benchmark reports can go straight to a PR.
- One problem per PR; do not open competing attempts; do not resubmit a declined
  proposal under another title/agent.
- New feature must be opt-in and the default path stays byte-identical to the last
  release; say how you checked.
- Change a default only where measured faster, with numbers and hardware.
- Build every backend a file touches (CUDA, HIP, SYCL) before review.
- `AGENTS.md` validates with `python tools/check` (the full GitHub Checks step set:
  py-tests, py-serve, py-tools, host-typecheck/test/build, cmake-cpu, cmake-metal,
  cuda-compile, hip-compile, snapshot, docs), not only the touched folder.

### PR body requirements
- Template: Problem and result; Related discussion (issue URL + scope agreement, or
  "none"); Approach; Validation split into **Passed**, **Failed**, **Not run**;
  Limits.
- Lead with problem and result, not file narration. Exact commands, revision,
  environment, observed outcomes; include relevant output/log.
- A mock, static check, or successful build does not establish hardware correctness;
  if required hardware is missing, keep PR draft and say what remains unverified.

### Benchmark report rules
- `docs/COMMUNITY_BENCHMARKS.md`: standard benchmark via `strata bench run` or
  `tools/bench.sh` / `tools/BENCH.bat` (the draft `BENCHMARK_PROTOCOL.md` remains
  draft until a pilot runs on two hardware types; pre-existing reports are not
  standard results).
- Submit results-only PR with `docs/bench-results/YYYY-MM-DD-<hardware>/README.md`
  + per-run JSON/CSV + scripts/prompts. Separate from engine changes.
- Report template sections: title `# Community benchmark on GPU name`, Hardware and
  software, Model and configuration, Method, Results table (actual prompt tokens,
  reused tokens, generated tokens, runs, prompt tok/s median/range, decode tok/s
  median/range, TTFT median/range), Correctness and limitations.
- One model/GPU/context is enough; include failures and skipped cases; never omit
  measurements/logs not produced.

### Snapshot changes / live status
- AGENTS.md version 0.2.35 / engine 0.1.85 (snapshot had no version pin).
- Live `docs/OLDER_GPUS.md` and code confirm `STRATA_EXPERIMENTAL_SM60=ON` for
  CUDA 12 builds, `STRATA_DEQUANT_WIDE` on by default for `sm_61`,
  `STRATA_SM61_TABLE` on by default for `sm_61`, `STRATA_DENSE_F32=1` opt-in,
  `STRATA_IQ_STAGE_TABLES=1` opt-in (Pascal). These are ALREADY UPSTREAM, not local
  contributions. `STRATA_PDL_RESTRICT` appears as a kernel qualifier in
  `engine/src/kernels/cuda/native_moe.cu`; no separate user-facing switch was found
  in the docs checked.

---

## 3. `simplexai-labs/PolyStrata` — HEAD `5f617bd2f6d64e2955c0dd748e4341b4f580cb02`

Sources read: `AGENTS.md`, `.github/CONTRIBUTING.md`,
`.github/pull_request_template.md`, `docs/COMMUNITY_BENCHMARKS.md`,
`docs/OLDER_GPUS.md`.

### Titles / area prefix / AI rules
- Same title contract and template as Strata: `[Engine]`, `[GUI]`, `[TUI]`,
  `[Benchmark]`, `[Docs]`, `[Other]`; bot fails a PR without the prefix.
- Same AI-evidence rules: real evidence required, mark static reading as unconfirmed
  static analysis, no fabricated logs/measurements, no speculative issue batches.
- No commit trailer requirement found; template mandatory.

### Scope / zero-byte diff rule (PolyStrata-specific, critical)
- `AGENTS.md` and `.github/CONTRIBUTING.md`: keep upstream Strata core files
  **byte-identical (0-byte diff)**. Do NOT edit `engine/src/` outside
  `engine/src/poly/`, or `engine/include/`, or upstream `strata` core files in
  `engine/cmake/`, `engine/metal/`, `engine/sycl/`. Fixes for the upstream `strata`
  core go to `Niko1221/Strata` first and arrive here on the next merge.
- PolyStrata / `strata-poly` changes go in `engine/src/poly/`,
  `engine/cmake/strata_poly.cmake`, PolyStrata's `strata-poly` paths in
  `engine/metal/` and `engine/sycl/`, `terminal/`, and `docs/`.
- One problem per PR; opt-in feature, default path byte-identical; scope agreement
  issue first for substantial features/refactors/default changes; search duplicates
  first.
- Build every backend a file touches (CUDA, HIP, SYCL).
- Dropped paths after Strata merges (`app/`, web Chat files) are enforced by
  `tools/test_dropped_paths.py`; `python tools/check` runs the check set.
- `python terminal/tools/polystrata_names.py` rewrites project naming after merges.

### Benchmark report rules
- Same template and split as Strata, but `docs/COMMUNITY_BENCHMARKS.md` separates
  PolyStrata's own `strata-poly` reports from Strata's Qwen3.8 engine reports.
- Note: at this HEAD PolyStrata's `CONTRIBUTING.md` and `COMMUNITY_BENCHMARKS.md`
  still tell contributors to open issues/PRs against `Niko1221/Strata` in several
  places (apparent copy-paste from upstream). The plan's routing contract remains
  `simplexai-labs/PolyStrata` for `strata-poly` items; flag this inconsistency for
  maintainers before submission rather than opening on the wrong repo blindly.
- Live `docs/OLDER_GPUS.md` confirms the same SM60/SM61 switches as Strata
  (`STRATA_EXPERIMENTAL_SM60=ON`, `STRATA_DEQUANT_WIDE=0`, `STRATA_SM61_TABLE=0`,
  `STRATA_DENSE_F32=1`, `STRATA_SM60_PERF=0`, `STRATA_Q8_SM60=1`). These belong to
  the shared/upstream Strata engine or `strata-poly` paths; do not duplicate core
  fixes in PolyStrata.

---

## Cross-repo summary

| Rule | llama.cpp | Strata | PolyStrata |
|---|---|---|---|
| Required title prefix | No fixed prefix; squash format on merge | `[Area]` required | `[Area]` required |
| Commit trailer | `Assisted-by: <name>` (never `Co-authored-by:`) | standard (no helper rule) | standard (no helper rule) |
| AI disclosure | PR template field + `_Written with <name>_` footer | Evidence rules, no footer mandate | Evidence rules, no footer mandate |
| Autonomy restriction | Autonomous agents without human oversight must not contribute; confirm before any GitHub write | Human oversight implied; contributor responsible | Same |
| Issue first | Large/new patterns; duplicate check mandatory | Features, refactors, architecture, default changes | Same + 0-byte Strata core rule |
| Default behavior | One logical change; no busywork | New feature opt-in, default byte-identical | Same |
| Validation split | CI + perf evidence | Passed / Failed / Not run separately | Passed / Failed / Not run separately |
| Benchmarks | llama-bench/perplexity in `<details>` | `docs/COMMUNITY_BENCHMARKS.md` template + `docs/bench-results/` | Same, `strata-poly` reports separate |
| Sync target from snapshot | Verified options already present | `STRATA_DEQUANT_WIDE`/`SM61_TABLE` etc. present in live docs/code | Same shared engine notes |
