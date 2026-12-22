# PR-02: Dense-BF16 batched guards (`SM61-027`, P0)

- Target repo: `dialectmaterial/extensa` (Apache-2.0)
- Base: `main` at `f8d6844d99297742d773f54e5a578e42bb3a1a4f`
- Routing: `patch_target: "root"`, `PR_DIRECT`, `P0`
- Patch: `02-dense-bf16-batched-guards.patch` (relative to `$STACK/upstream-prs-v2/extensa/`)
- Scope: residual P0 guards only. Seven of the original 13 batched ops already route to
  BF16 fallbacks upstream; this patch does not re-add reject assertions for those seven.

## Summary

Under `EXTENSA_DENSE_BF16=1`, packed quantized weight pointers are null while
`bf16_ref` is set. Six batched ops still launched on null packed pointers. This patch
adds clean host-side rejection:

- `src/ops/gemv_q6.cu`:
  - `gemv_q6_gather_batch`: reject `w.bf16_ref != nullptr || w.blocks == nullptr`.
  - `hc_read_fused_q6_fp8_batch`: reject null/dense-ref `down.blocks` or `up.data`.
- `src/ops/gemv_q6_lmhead.cu` (split from `gemv_q6.cu` upstream):
  - `gemv_q6_lmhead_argmax_batch`: reject `w.bf16_ref != nullptr || w.blocks == nullptr`.
  - `gemv_q6_lmhead_topk_batch`: reject `w.bf16_ref != nullptr || w.blocks == nullptr`.
- `src/ops/gemv_fp8_bf16.cu`:
  - `hc_read_fused_fp8_batch`: reject null/dense-ref `down.data` or `up.data`.
  - `shared_expert_fused_fp8_batch`: reject null/dense-ref `gate_w.data`,
    `up_w.data`, or `down_w.data`.

Engine entry-point guards:

- `src/models/qwen4_moe/engine_prefill_cache.cpp`:
  - `forward_batch` routes per-token through `forward_token()` when
    `w_->lm_head.bf16_ref != nullptr`, preserving cancellation, context checks, and
    last-token logits behavior.
  - `forward_multimodal_batch` rejects cleanly with an actionable error when packed
    dense weights are unavailable.
- `src/models/qwen4_moe/engine_decode_spec.cpp`:
  - `speculative_step` rejects cleanly when `w_->lm_head.bf16_ref != nullptr`.
- `src/models/qwen4_moe/engine_decode.cpp` (unchanged): `run_hyper_conn_read_batch`
  reaches the clean `hc_read_fused_q6_fp8_batch` rejection instead of launching on
  null pointers.

Test update:

- Add `test_p0_bf16_ref_batched_guards()` in `tests/test_qwen4_kernels.cpp` asserting
  clean rejection for the 6 remaining ops; register it in `tests/test_common.hpp` and
  `tests/test_main.cpp`. The 7 ops that now route to BF16 fallbacks keep the existing
  upstream fallback coverage and are not asserted as rejections.

## Files touched

- `src/ops/gemv_q6.cu`
- `src/ops/gemv_q6_lmhead.cu`
- `src/ops/gemv_fp8_bf16.cu`
- `src/models/qwen4_moe/engine_prefill_cache.cpp`
- `src/models/qwen4_moe/engine_decode_spec.cpp`
- `tests/test_common.hpp`
- `tests/test_main.cpp`
- `tests/test_qwen4_kernels.cpp`

## Validation

### Local checks performed

- Fresh `origin/main` at `f8d6844d99297742d773f54e5a578e42bb3a1a4f`: `git apply --check` — PASS after rebase.
- Rebased onto current upstream module split (`gemv_q6_lmhead.cu`, `engine_prefill_cache.cpp`, `engine_decode_spec.cpp`).

### Build validation performed

- Host build environment: CUDA 12.8 (`nvcc`), GCC 14.4 (conda toolchain), system `liburing`/`pcre2` headers and libraries, GTX 1080 `sm_61`.
- Built with `configure.py --models=qwen4_moe --cuda-arch=61` on a clean `f8d6844` checkout with both P0 patches applied; `./build/extensa-test` passes `test_p0_bf16_ref_batched_guards()` (6 remaining batched ops reject null packed weights).
- Full suite stops on the pre-existing baseline failure `ops::q6_is_bitplane(q6)` (`tests/test_qwen4_kernels.cpp`, base line 2367 / patched line 2414), reproduced on an unpatched `f8d6844` build. GPU/model runtime and KLD checks remain not run.

### Hardware, build, and model validation

The following are **Not run** in the authoring environment (no CUDA GPU, no model weights):

- Build: `python3 configure.py --models=qwen4_moe --cuda-arch=61 && ninja` — Not run.
- Compile checks: `--cuda-arch=75`, `--cuda-arch=86`, `--cuda-arch=89`, and
  `--cuda-arch=120a` — Not run.
- Unit tests: `./build/extensa-test` — Not run; isolate the known baseline
  `tests/test_qwen4_phases.cpp` failures on clean HEAD before claiming green.
- Dense-BF16 runtime check:
  `EXTENSA_DENSE_BF16=1 ./build/extensa dump-logits ...` and a batched
  generate/verify run with `--dflash` — Not run. Expected result: clean host error for
  speculative verify under dense BF16, and per-token fallback for `forward_batch`.
- Paired A/B/B/A benchmark on sm_61 / sm_120a — Not run. No performance gain is
  claimed for this guard patch.
- KLD measurement — Not run.

### Commands for the reviewing host

```bash
cd $STACK
python3 configure.py --models=qwen4_moe --cuda-arch=61
ninja
./build/extensa-test
EXTENSA_DENSE_BF16=1 ./build/extensa dump-logits \
  $HOME/.local/share/models/qwen4-35b-a3b-nvfp4 \
  --prompt "Write a Python function to merge two sorted linked lists." \
  --out $STACK/build/dense_bf16.f32
```

## Risks and non-Pascal behavior

- Low risk: guards are cross-architecture host checks; the same null packed pointers
  occur on sm_75, sm_86, sm_89, and sm_120a under `EXTENSA_DENSE_BF16=1`.
- Default path (`EXTENSA_DENSE_BF16` unset) is unchanged except for earlier, clearer
  failures on corrupt/null weights.
- Prefill BF16 fallback paths in `engine_prefill_cache.cpp` remain unchanged.
- Open PR #18 is test-only on `tests/test_qwen4_kernels.cpp`; coordinate on the test
  registration hunk if it lands.

## Clicking Verification

- [ ] Confirm upstream dedup is still clean: no open/merged duplicate issue or PR for
  dense-BF16 batched op guards or `--dflash` rejection.
- [ ] Apply the patch on a clean checkout at `f8d6844d99297742d773f54e5a578e42bb3a1a4f`
  and confirm `git apply --check` succeeds.
- [ ] Review the 7 changed files; confirm no reject assertions were added for the 7
  ops that already have BF16 fallbacks.
- [ ] Confirm commit message follows repository conventions and `AGENTS.md` trailer
  policy (`commit_footer_rule: "standard"`).
- [ ] On a CUDA host, run the build, `./build/extensa-test` after isolating baseline
  failures, and a dense-BF16 batched run with the guard test.
- [ ] Status of GPU/model/perf checks: **Not run** in this workspace.
