# PR-01: Deferred tail-slot restore hardening (`SM61-026`, P0)

- Target repo: `dialectmaterial/extensa` (Apache-2.0)
- Base: `main` at `f8d6844d99297742d773f54e5a578e42bb3a1a4f`
- Routing: `patch_target: "root"`, `PR_DIRECT`, `P0`
- Patch: `01-deferred-tail-slot-restore-hardening.patch` (relative to `$STACK/upstream-prs-v2/extensa/`)
- Scope: residual P0 bug fixes only. P1-P4 performance levers are excluded.

## Summary

This patch closes the remaining deferred >4K prefill tail-slot restore hazards on the
modularized `engine_prefill.cpp` / `engine_init.cpp` tree:

1. **Bare sync at `src/models/qwen4_moe/engine_prefill.cpp:588`**: wrap the early exit
   with the existing `flush_ignore()` lambda so a previously deferred tail restore is not
   leaked on stream-sync failure.
2. **Cross-chunk `deferred_prompt_hits_`**: add member storage in
   `include/extensa/models/qwen4_moe/engine.hpp` and accumulate prompt hits across all
   deferred chunks. Clear it on flush, release, reset, VRAM-shrink sentinel resets, and
   after a successful restore in both restore paths.
3. **`pick_restore_candidates(...)`**: add a free helper in
   `src/models/qwen4_moe/engine_prefill.cpp` (declared in `engine.hpp`) that sorts
   non-resident experts by descending LRFU, preserves the CPU-only skip filter, and
   optionally tops up with zero-score non-resident experts. Cold fill passes
   `top_up_zero_score=false`; full-cache refill passes `true`. Rewind
   `free_slot_cursor_` when the candidate set is smaller than the tail range.
4. **Detach-first + rollback in both restore paths**:
   - Non-seed restore detaches tail gids from `slot_to_expert_` and `expert_to_slot_`
     before H2D, copies through `PinnedArena::copy_h2d_batch_async`, reattaches only
     after copy sync success, and on failure leaves the tail detached, marks
     `device_expert_map_dirty_`, and rebuilds the host heap.
   - Prompt-seed and overlap restore move `deferred_active_slots_ = 0xFFFFFFFFu` after
     successful copy + sync; on any copy/sync failure they detach the failed tail
     assignments, restore the cursor, mark dirty, and rebuild the heap.
5. **Pageable / mmap H2D bounce residual**: remove the `!file_backed_experts` and
   `batch >= 512` restrictions from `can_unpinned_bounce`, so `--expert-store mmap` and
   small batches use the pinned `h_promo_bounce_` ring; queue `advise_willneed` for
   file-backed experts inside both bounce paths.
6. **Test**: add `test_p0_pick_restore_candidates_no_zombie()` in
   `tests/test_qwen4_kernels.cpp` covering hot-first ordering, zero-score top-up,
   want clamping, and the CPU-only skip mask; register it in `tests/test_common.hpp`
   and `tests/test_main.cpp`.

## Files touched

- `include/extensa/models/qwen4_moe/engine.hpp`
- `src/models/qwen4_moe/engine_prefill.cpp`
- `src/models/qwen4_moe/engine_init.cpp`
- `tests/test_common.hpp`
- `tests/test_main.cpp`
- `tests/test_qwen4_kernels.cpp`

## Validation

### Local checks performed

- Fresh `origin/main` at `f8d6844d99297742d773f54e5a578e42bb3a1a4f`: `git apply --check` — PASS after rebase.
- Rebased onto current upstream split/pruned sources (`engine_prefill.cpp`, `engine_init.cpp`, `engine.hpp`, tests).

### Build validation performed

- Host build environment: CUDA 12.8 (`nvcc`), GCC 14.4 (conda toolchain), system `liburing`/`pcre2` headers and libraries, GTX 1080 `sm_61`.
- Built with `configure.py --models=qwen4_moe --cuda-arch=61` on a clean `f8d6844` checkout with both P0 patches applied; `./build/extensa-test` passes `test_p0_pick_restore_candidates_no_zombie()` and `test_p0_bf16_ref_batched_guards()`.
- Full suite stops on the pre-existing baseline failure `ops::q6_is_bitplane(q6)` (`tests/test_qwen4_kernels.cpp`, base line 2367 / patched line 2414), reproduced on an unpatched `f8d6844` build. GPU/model runtime tests and performance measurements remain not run.

### Hardware, build, and model validation

The following are **Not run** in the authoring environment (no CUDA GPU, no model weights):

- Build: `python3 configure.py --models=qwen4_moe --cuda-arch=61 && ninja` — Not run.
- Compile checks: `--cuda-arch=75` and `--cuda-arch=120a` — Not run.
- Unit tests: `./build/extensa-test` on sm_61 and sm_120a — Not run.
- Baseline isolation: reproduce `tests/test_qwen4_phases.cpp` `run_prefill_misses` vs
  `run_grouped_misses` mismatch and `pa.is_partially_pinned()` failure on clean HEAD
  before claiming green — Not run.
- Runtime hardening checks: abort mid-prefill (>4.5K prompt) then immediate follow-up
  request; `--idle-sleep` wake reset; `--expert-store mmap` partial-pin partial H2D —
  Not run.
- Paired A/B/B/A benchmark on sm_61 or sm_120a — Not run. No performance gain is
  claimed for this hardening patch.
- Dense-BF16 reference KLD measurement — Not run.

### Commands for the reviewing host

```bash
cd $STACK
python3 configure.py --models=qwen4_moe --cuda-arch=61
ninja
./build/extensa-test
# 418-token idle prompt, fixed generation, profile on:
./build/extensa generate $HOME/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --ctx 131072 --max-tokens 224 --temp 0 --profile \
  --prompt "Write a Python function to merge two sorted linked lists."
```

## Risks and non-Pascal behavior

- Low risk: changes are host-side deferred-slot state and error paths only; no CUDA
  kernel changed.
- sm_75 / sm_86 / sm_89 / sm_120a: verify happy-path deferred prompt seed and restore
  behavior remains unchanged with a targeted prefill run.
- Open PR #18 is test-only on `tests/test_prefill_moe.hpp` and
  `tests/test_qwen4_kernels.cpp`; coordinate on the test registration hunk if it lands.

## Clicking Verification

- [ ] Confirm upstream dedup is still clean: no open/merged duplicate issue or PR for
  deferred tail-slot restore, zombie slots, or pageable bounce.
- [ ] Apply the patch on a clean checkout at `f8d6844d99297742d773f54e5a578e42bb3a1a4f`
  and confirm `git apply --check` succeeds.
- [ ] Review the 6 changed files; confirm no docs, benchmark assets, or P1-P4
  performance hunks are included.
- [ ] Confirm commit message follows repository conventions and `AGENTS.md` trailer
  policy (`commit_footer_rule: "standard"`).
- [ ] On a CUDA host, run the build, `./build/extensa-test` (after isolating the known
  baseline failures), and the mid-prefill abort check above.
- [ ] Status of GPU/model/perf checks: **Not run** in this workspace.
