# PR Roadmap V2 — Human-Executed Submission Checklist

Generated 2026-12-20 (UTC). All artifacts are local, human-reviewable drafts under `upstream-prs-v2/`; this roadmap only documents commands for a human to run later. No upstream write action (`git push`, `gh pr create`, `gh issue create`, comments/reviews) was executed while building this workspace.

Safety gate: submit one focused item at a time. Before every PR or issue, re-run a fresh duplicate search against live upstream state. Space submissions out (no PR burst). Never exceed the target repo's open-PR cap (audio.cpp: max 3 open PRs including drafts). Use personal forks for PRs; sd.cpp requires personal forks (org-owned forks are auto-closed). Keep human review responsibility; follow each repo's AI trailer rule from its manifest (`commit_footer_rule`). Never include raw logs, private paths, personal voice data, weights, or generated audio/images.

## Manifest Counts (synced with `upstream-prs-v2/*/manifest.json`)

| Pack | Upstream repo | patch_target(s) | Items | PR_DIRECT | ISSUE_FIRST | NEEDS_REBENCH | ALREADY_UPSTREAM | KEEP_LOCAL | Patch files | Draft files | Bench plan |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `extensa` | `dialectmaterial/extensa` | root | 7 | 2 | 0 | 4 | 1 | 0 | 2 | 6 | yes |
| `dunno-engine` | `lotar/dunno-engine` | root | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | yes |
| `sd-cpp` | `leejet/stable-diffusion.cpp` (+ `ggml` submodule) | root, ggml | 6 | 1 | 3 | 0 | 1 | 1 | 4 | 4 | yes |
| `parakeet` | `mudler/parakeet.cpp` (+ `third_party/ggml` submodule) | root, third_party/ggml | 7 | 5 | 2 | 0 | 0 | 0 | 6 | 7 | yes |
| `audio-cpp` | `0xShug0/audio.cpp` | root | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | yes |
| **Total** | — | — | **22** | **10** | **5** | **4** | **2** | **1** | **14** | **19** | **5** |

Workspace variables used below (set once in your shell; never commit personal absolute paths):

```sh
export STACK="${STACK:?set STACK to the sm61-ai-stack checkout}"
export WORK="$HOME/upstream-prs-v2-work"
export GH_USER="$(gh api user -q .login)"
mkdir -p "$WORK"
gh auth status
```

Generic fresh-clone helper for a PR repo (run once per repo):

```sh
clone_for_pr() {  # usage: clone_for_pr owner/repo local-name
  gh repo fork "$1" --clone=false >/dev/null 2>&1 || true
  [ -d "$WORK/$2" ] || gh repo clone "$1" "$WORK/$2" -- --origin upstream
  local fork_url
  fork_url="$(gh repo view "$GH_USER/${1#*/}" --json sshUrl -q .sshUrl)"
  if git -C "$WORK/$2" remote get-url origin >/dev/null 2>&1; then
    git -C "$WORK/$2" remote set-url origin "$fork_url"
  else
    git -C "$WORK/$2" remote add origin "$fork_url"
  fi
  git -C "$WORK/$2" fetch upstream --prune
}
```

---

## P0 — Instant / Safety First

Ordered: (1) sd.cpp `fps_mode` already upstream (no PR), (2) DUNNO canonicalization PR, (3) Extensa P0 hardening PRs, (4) parakeet glue-guard / P0 coordination issue. Do not start P1 before the duplicate check and test gate for each P0 item pass.

### P0.1 — `stable-diffusion.cpp` `-fps_mode cfr` — no PR needed (`SM61-062`)

Already merged upstream via PR #2616 (merge commit `bb5af6a8ae0eb55b76586a1b0874e11dfdd701b3`). Current `src/dgl/ops/ffmpeg.cpp:202` uses `-fps_mode cfr` and `:207-216` falls back to `-vsync 1` for legacy FFmpeg. Drop the stale local hunk; verify only:

```sh
gh pr view 2616 --repo leejet/stable-diffusion.cpp --json state,mergedAt,mergeCommit
```

### P0.2 — DUNNO proxy tools canonicalization (`SM61-085`, `PR_DIRECT`)

Artifacts: `upstream-prs-v2/dunno-engine/01-canonicalize-tools-key-order.patch`, `PR-01-canonicalize-tools-key-order.md`, `bench-plan.md`.

```sh
clone_for_pr lotar/dunno-engine dunno-engine
cd "$WORK/dunno-engine"
gh pr list --repo lotar/dunno-engine --state all --search "canonicalize tools key order" --limit 20
gh issue list --repo lotar/dunno-engine --state all --search "canonicalize tools" --limit 20
# If PR #11 is still open, check it does not touch canonicalize_request; rebase if needed.
git switch -c fix/canonicalize-tools-key-order upstream/main
git apply --check "$STACK/upstream-prs-v2/dunno-engine/01-canonicalize-tools-key-order.patch"
git apply "$STACK/upstream-prs-v2/dunno-engine/01-canonicalize-tools-key-order.patch"
python3 -B -I proxy/test_dunno_proxy.py
git add proxy/dunno_proxy.py proxy/test_dunno_proxy.py
git commit -m "fix(proxy): canonicalize tools key order when list order matches"
git push -u origin fix/canonicalize-tools-key-order
gh pr create --repo lotar/dunno-engine --base main --head "$GH_USER:fix/canonicalize-tools-key-order" \
  --title "fix(proxy): canonicalize tools key order when list order matches" \
  --body-file "$STACK/upstream-prs-v2/dunno-engine/PR-01-canonicalize-tools-key-order.md"
```

### P0.3 — Extensa P0 hardening (`SM61-026`, `SM61-027`, `PR_DIRECT` root)

Artifacts: `upstream-prs-v2/extensa/{01-deferred-tail-slot-restore-hardening.patch,02-dense-bf16-batched-guards.patch,PR-*.md,bench-plan.md}`. First isolate pre-existing `extensa-test` host failures (`run_prefill_misses` vs `run_grouped_misses`, `pa.is_partially_pinned()`) on clean HEAD; record them honestly in the PR body, do not hide them. Submit sequentially (PR 01 then PR 02, spaced apart).

```sh
clone_for_pr dialectmaterial/extensa extensa
cd "$WORK/extensa"
# PR 01 / SM61-026
gh pr list --repo dialectmaterial/extensa --state all --search "deferred tail-slot restore" --limit 20
gh search prs --repo dialectmaterial/extensa "extensa sm61"
git switch -c fix/deferred-tail-slot-restore upstream/main
git apply --check "$STACK/upstream-prs-v2/extensa/01-deferred-tail-slot-restore-hardening.patch"
git apply "$STACK/upstream-prs-v2/extensa/01-deferred-tail-slot-restore-hardening.patch"
python3 configure.py --models=qwen4_moe --cuda-arch=61 && ninja
./build/extensa-test
git add -A && git commit -m "fix(qwen4): harden deferred tail-slot restore and pageable H2D bounce"
git push -u origin fix/deferred-tail-slot-restore
gh pr create --repo dialectmaterial/extensa --base main --head "$GH_USER:fix/deferred-tail-slot-restore" \
  --title "fix(qwen4): harden deferred tail-slot restore and pageable H2D bounce" \
  --body-file "$STACK/upstream-prs-v2/extensa/PR-01-deferred-tail-slot-restore-hardening.md"

# PR 02 / SM61-027 (repeat duplicate check after PR 01)
gh pr list --repo dialectmaterial/extensa --state all --search "dense-BF16 batched guards" --limit 20
git switch -c fix/dense-bf16-batched-guards upstream/main
git apply --check "$STACK/upstream-prs-v2/extensa/02-dense-bf16-batched-guards.patch"
git apply "$STACK/upstream-prs-v2/extensa/02-dense-bf16-batched-guards.patch"
python3 configure.py --models=qwen4_moe --cuda-arch=61 && ninja
./build/extensa-test
git add -A && git commit -m "fix(ops): guard remaining dense-BF16 batched paths and engine entries"
git push -u origin fix/dense-bf16-batched-guards
gh pr create --repo dialectmaterial/extensa --base main --head "$GH_USER:fix/dense-bf16-batched-guards" \
  --title "fix(ops): guard remaining dense-BF16 batched paths and engine entries" \
  --body-file "$STACK/upstream-prs-v2/extensa/PR-02-dense-bf16-batched-guards.md"
```

### P0.4 — parakeet.cpp fused-glue guard coordination (`SM61-046`, `ISSUE_FIRST` P0 guard)

Artifacts: `upstream-prs-v2/parakeet/ISSUE-07-fused-glue-guard.md`. The mel hunk is already upstream (`src/mel.cpp:42-43`, commit `8a27154`; PR #121 is a stale duplicate). The remaining glue guard depends on `SM61-043`/`SM61-041`, so post an issue/coordination note, not a code PR.

```sh
gh issue list --repo mudler/parakeet.cpp --state all --search "fused glue sm61" --limit 20
gh issue list --repo mudler/parakeet.cpp --state all --search "mel use-after-free" --limit 20
gh issue create --repo mudler/parakeet.cpp \
  --title "SM61 fused-glue guard needs explicit CUDA gating (coordinate with mel fix already upstream)" \
  --body-file "$STACK/upstream-prs-v2/parakeet/ISSUE-07-fused-glue-guard.md"
```

---

## P1 — Focused Opt-In Performance PRs

Ordered: audio.cpp Reverb Wave-2 -> sd.cpp `sm_61` INT8 GEMM -> parakeet conformer/TDT stack (root + submodule coordination). Re-run duplicate checks and full local validation before each. No old benchmark numbers may be presented as fresh evidence.

### P1.1 — audio.cpp Reverb Wave-2 (`SM61-050`, `PR_DIRECT` root)

Artifacts: `upstream-prs-v2/audio-cpp/01-reverb-wave2-head-slices.patch`, `PR-01-reverb-wave2.md`, `bench-plan.md`.

```sh
clone_for_pr 0xShug0/audio.cpp audio.cpp
cd "$WORK/audio.cpp"
gh pr list --repo 0xShug0/audio.cpp --state all --search "reverb target head slice" --limit 20
gh issue list --repo 0xShug0/audio.cpp --state all --search "reverb" --limit 20
gh pr list --repo 0xShug0/audio.cpp --state open --limit 30   # keep total open PRs <= 3
git switch -c perf/reverb-head-slices upstream/main
git apply --check "$STACK/upstream-prs-v2/audio-cpp/01-reverb-wave2-head-slices.patch"
git apply "$STACK/upstream-prs-v2/audio-cpp/01-reverb-wave2-head-slices.patch"
# Run validation from bench-plan.md (CPU/CUDA/Vulkan builds, reverb_rules_test, parity, quality, seed-42 hash, timing/RSS/VRAM)
git add include/engine/community_models/reverb/generator.h \
  src/community_models/reverb/generator.cpp src/community_models/reverb/session.cpp
git commit -m "perf(reverb): slice target head outputs and upload polish mask once"
git push -u origin perf/reverb-head-slices
gh pr create --repo 0xShug0/audio.cpp --base main --head "$GH_USER:perf/reverb-head-slices" \
  --title "perf(reverb): slice target head outputs and upload polish mask once" \
  --body-file "$STACK/upstream-prs-v2/audio-cpp/PR-01-reverb-wave2.md"
```

### P1.2 — sd.cpp `sm_61` INT8 GEMM (`SM61-056`, `PR_DIRECT` root)

Artifacts: `upstream-prs-v2/sd-cpp/01-sm61-i8-gemm.patch`, `PR-01-sm61-i8-gemm.md`, `bench-plan.md`. Compile matrix + 512² A/B/B/A (seed 42, <=50 C, fan fixed, compare `i8` vs `TTI_DISABLE_I8=1`) required before posting; treat all prior local measurements as prior-only.

```sh
clone_for_pr leejet/stable-diffusion.cpp sd-cpp
cd "$WORK/sd-cpp"
gh pr list --repo leejet/stable-diffusion.cpp --state all --search "sm_61 int8 gemm" --limit 20
git switch -c feat/sm61-i8-gemm upstream/master
git apply --check "$STACK/upstream-prs-v2/sd-cpp/01-sm61-i8-gemm.patch"
git apply "$STACK/upstream-prs-v2/sd-cpp/01-sm61-i8-gemm.patch"
# Run compile guards + 512^2 A/B from bench-plan.md; run scripts/format-code.sh
git add src/core/cuda/CMakeLists.txt src/core/cuda/i8_gemm_sm61.cu \
  src/core/cuda/i8_gemm_sm61.h src/core/cuda/int8.cu
git commit -m "feat(cuda): add sm_61 int8 dp4a GEMM path"
git push -u origin feat/sm61-i8-gemm
gh pr create --repo leejet/stable-diffusion.cpp --base master --head "$GH_USER:feat/sm61-i8-gemm" \
  --title "feat(cuda): add sm_61 int8 dp4a GEMM path" \
  --body-file "$STACK/upstream-prs-v2/sd-cpp/PR-01-sm61-i8-gemm.md"
```

### P1.3 — parakeet.cpp conformer/TDT stack (`SM61-041`, `SM61-042`, `SM61-043`, `SM61-044`, plus optional `SM61-045`)

Artifacts: `upstream-prs-v2/parakeet/{02-conformer-sm61-kernels.patch,03-tdt-sm61-kernel.patch,04-fused-conformer.patch,05-coop-tdt-batch.patch,06-sm61-dev-bench-tools.patch,PR-*.md,ISSUE-01-custom-op-dispatch.md,bench-plan.md}`. Order: post ISSUE-01 first and wait for maintainers to choose the submodule route, then land the kernel stack, then root 04/05 (which depend on the kernel stack). `third_party/ggml` is a git submodule; never stage a dirty submodule with `git add third_party/ggml`. This repo applies in-tree patches from `third_party/ggml-patches/` via `scripts/apply_ggml_patches.sh` during CMake configure. Choose the route maintainers confirm: (a) in-tree patch queue (commit only new `third_party/ggml-patches/` files in the parent repo, leave submodule pointer untouched), or (b) upstream PR to `ggml-org/ggml` / `llama.cpp` followed by a coordinated submodule bump. Include the full trailer format from `AGENTS.md`, for example `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`, no `Signed-off-by` from AI. Human performs review/tests. Gate on ptxas 0-stack/0-spill and WER parity before posting; mark unrun backends `Not run`.

```sh
clone_for_pr mudler/parakeet.cpp parakeet
cd "$WORK/parakeet"
# First: dispatch/kernel routing coordination issue SM61-040 (wait for maintainer answer)
gh issue list --repo mudler/parakeet.cpp --state all --search "custom-op dispatch sm61" --limit 20
gh issue create --repo mudler/parakeet.cpp \
  --title "ggml CUDA custom-op dispatch hook for SM61 conformer/TDT kernels (routing question)" \
  --body-file "$STACK/upstream-prs-v2/parakeet/ISSUE-01-custom-op-dispatch.md"

# Route (a) — maintainers accept in-tree patches under third_party/ggml-patches/:
# combine the coordinated kernel patches into one parent-repo PR (copy files, do NOT stage submodule).
gh pr list --repo mudler/parakeet.cpp --state all --search "sm61 conformer tdt kernels" --limit 20
git switch -c feat/sm61-conformer-tdt-patches upstream/master
cp "$STACK/upstream-prs-v2/parakeet/01-custom-op-dispatch.patch" \
  third_party/ggml-patches/0005-sm61-cuda-custom-op-dispatch.patch
cp "$STACK/upstream-prs-v2/parakeet/02-conformer-sm61-kernels.patch" \
  third_party/ggml-patches/0006-sm61-cuda-conformer-kernels.patch
cp "$STACK/upstream-prs-v2/parakeet/03-tdt-sm61-kernel.patch" \
  third_party/ggml-patches/0007-sm61-cuda-tdt-kernel.patch
git -C third_party/ggml apply --check "$PWD/third_party/ggml-patches/0006-sm61-cuda-conformer-kernels.patch"
git -C third_party/ggml apply --check "$PWD/third_party/ggml-patches/0007-sm61-cuda-tdt-kernel.patch"
bash scripts/apply_ggml_patches.sh
# Run bench-plan gates; then commit ONLY the parent-repo patch files:
git add third_party/ggml-patches/
git status --short   # third_party/ggml must NOT be staged
git commit -m "cuda: add SM61 conformer and TDT kernels (in-tree ggml patches)" \
  -m "Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]"
git push -u origin feat/sm61-conformer-tdt-patches
gh pr create --repo mudler/parakeet.cpp --base master --head "$GH_USER:feat/sm61-conformer-tdt-patches" \
  --title "cuda: add SM61 conformer and TDT kernels (in-tree ggml patches)" \
  --body-file "$STACK/upstream-prs-v2/parakeet/PR-02-conformer-sm61-kernels.md"

# Route (b) — maintainers prefer upstream ggml PRs:
# submit 01+02+03 to ggml-org/ggml or llama.cpp per maintainer guidance; after merge, bump the
# third_party/ggml gitlink in a separate coordinated parakeet PR. Do not stage a dirty submodule.
# gh pr create --repo ggml-org/ggml --head "$GH_USER:<branch>" --title "cuda: SM61 custom-op dispatch and conformer/TDT kernels" \
#   --body-file "$STACK/upstream-prs-v2/parakeet/PR-02-conformer-sm61-kernels.md"

# PR 04 (SM61-043) root fused conformer; AFTER the submodule kernel route lands
gh pr list --repo mudler/parakeet.cpp --state all --search "fused conformer cuda" --limit 20
git switch -c feat/cuda-fused-conformer upstream/master
git apply --check "$STACK/upstream-prs-v2/parakeet/04-fused-conformer.patch"
git apply "$STACK/upstream-prs-v2/parakeet/04-fused-conformer.patch"
git add -A && git commit -m "feat(cuda): add fused conformer graph and device prep" \
  -m "Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]"
git push -u origin feat/cuda-fused-conformer
gh pr create --repo mudler/parakeet.cpp --base master --head "$GH_USER:feat/cuda-fused-conformer" \
  --title "feat(cuda): add fused conformer graph and device prep" \
  --body-file "$STACK/upstream-prs-v2/parakeet/PR-04-fused-conformer.md"

# PR 05 (SM61-044) root coop TDT batch; coordinate open PR #46/#101
gh pr list --repo mudler/parakeet.cpp --state all --search "coop tdt batch" --limit 20
git switch -c feat/cuda-coop-tdt-batch upstream/master
git apply --check "$STACK/upstream-prs-v2/parakeet/05-coop-tdt-batch.patch"
git apply "$STACK/upstream-prs-v2/parakeet/05-coop-tdt-batch.patch"
git add -A && git commit -m "feat(cuda): add cooperative TDT batched decode hook" \
  -m "Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]"
git push -u origin feat/cuda-coop-tdt-batch
gh pr create --repo mudler/parakeet.cpp --base master --head "$GH_USER:feat/cuda-coop-tdt-batch" \
  --title "feat(cuda): add cooperative TDT batched decode hook" \
  --body-file "$STACK/upstream-prs-v2/parakeet/PR-05-coop-tdt-batch.md"
```

Optional P2 developer tools (`SM61-045`) only if stripped tools are wanted upstream: duplicate check `gh pr list --repo mudler/parakeet.cpp --state all --search "sm61 bench tools"`, branch from `upstream/master`, apply `06-sm61-dev-bench-tools.patch`, commit with `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`, PR body `PR-06-sm61-dev-bench-tools.md`. Otherwise keep local.

---

## P2 — Scope Agreement / `NEEDS_REBENCH` (Do Not Post Yet)

Do not run these `gh create` commands until the listed gate passes and a fresh duplicate check is clean. Extensa requires re-port onto HEAD + fresh paired A/B/B/A + KLD `<= 0.025` + sm_75..120a parity; sd.cpp ggml items route to `ggml-org/llama.cpp` (submodule maintainer coordination; root companion blocked). Parakeet optional tools already listed above.

### P2.1 — Extensa P1–P4 perf (`SM61-029`..`SM61-032`, `NEEDS_REBENCH`)

Artifacts (all start with `NOT READY TO POST`): `upstream-prs-v2/extensa/ISSUE-03-...` through `ISSUE-06-...`, `bench-plan.md`. After re-port/verification, run duplicate check then issue/PR from `$STACK`:

```sh
gh issue list --repo dialectmaterial/extensa --state all --search "sm61 fp8 int8 dp4a" --limit 20
gh issue list --repo dialectmaterial/extensa --state all --search "sm61 q6 smem dp4a" --limit 20
gh issue list --repo dialectmaterial/extensa --state all --search "qsa indexer sgemm" --limit 20
gh issue list --repo dialectmaterial/extensa --state all --search "sm61 tiled prefill moe" --limit 20
# ONLY after fresh paired A/B and parite gates pass:
gh issue create --repo dialectmaterial/extensa \
  --title "SM61 FP8-to-INT8 dp4a re-port and re-benchmark (coordinate opt-in)" \
  --body-file "$STACK/upstream-prs-v2/extensa/ISSUE-03-extensa-sm61-fp8-int8-dp4a.md"
# Repeat spaced-out for ISSUE-04, ISSUE-05, ISSUE-06 after each re-port/rebench gate.
```

### P2.2 — sd.cpp ggml submodule items (`SM61-058`, `SM61-059`, `SM61-060`, `ISSUE_FIRST`)

Artifacts: `upstream-prs-v2/sd-cpp/{04-winograd-conv3d-sm61.patch,05-winograd-conv2d-sm61.patch,06-fa2-pascal-int8.patch,ISSUE-*.md,bench-plan.md}`. `ggml/CONTRIBUTING.md` routes core `ggml` changes to `ggml-org/llama.cpp`; do not submit as sd.cpp root PR and do not update the submodule in a root PR. `SM61-060` has open duplicates (`ggml-org/llama.cpp#34201`, `#34930`, issue `#34204`) — coordinate, do not file a duplicate.

```sh
gh issue list --repo ggml-org/llama.cpp --state all --search "winograd conv3d sm61" --limit 20
gh issue list --repo ggml-org/llama.cpp --state all --search "winograd conv2d sm61" --limit 20
gh issue list --repo ggml-org/llama.cpp --state all --search "sm61 flash attention int8" --limit 20
# For 058/059 after maintainer scope check (spaced out):
gh issue create --repo ggml-org/llama.cpp \
  --title "cuda: add sm_61 Winograd Conv3D path (opt-in policy)" \
  --body-file "$STACK/upstream-prs-v2/sd-cpp/ISSUE-04-winograd-conv3d-sm61.md"
gh issue create --repo ggml-org/llama.cpp \
  --title "cuda: add sm_61 Winograd Conv2D and Pascal INT8 BLAS availability" \
  --body-file "$STACK/upstream-prs-v2/sd-cpp/ISSUE-05-winograd-conv2d-sm61.md"
# Do NOT create for 060: comment/participate in #34204/#34201/#34930 only; draft is NOT READY TO POST.
```

### P2.3 — No-action / already upstream items

- `SM61-028` (`extensa`): code already upstream; optional test-only follow-up only.
- `SM61-062` (`sd-cpp`): already merged via #2616.
- `SM61-063` (`sd-cpp`): local snapshot folded into `SM61-056`/`SM61-059`; no separate PR.

---

## Reminders

- **v1 quick win still pending**: the single v1 quick win `POLYSTRATA-04` (docs link PR) remains the lightest separate contribution; do not bundle it with any v2 pack.
- **Do not blindly run `scripts/build-all.sh`**: local `$HOME/apps/llama-qwen4` has uncommitted `0002` edits while `BASE_COMMIT.txt` moved to `80d05b1e`; keep it untouched.
- Local `sm61-ai-stack` commit trailer for this v2 work is `Assisted-by: DeepSeek` only; never add AI co-author trailers to upstream commits.
