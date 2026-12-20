# NOT READY TO POST — `extensa-sm61-q6-smem-dp4a` (`SM61-030`, P1, NEEDS_REBENCH)

- Target repo: `dialectmaterial/extensa` (`patch_target: "root"`, Apache-2.0)
- Base: `main` at `5aef5e8805ac0b4ed5921d6af3af43902453ba33`
- Disposition: `NEEDS_REBENCH`
- Proposed opt-in env flag: `EXTENSA_SM61_Q6_SMEM_DP4A=1` (default off until re-measured)

## Why this is not ready to post

The P2 SMEM-tiled Q6 `__dp4a` kernels and V=1 routes were moved/split during the
modularization (`gemv_sm61.cu`, `gemv_q6.cu`, `gemv_moe_nvfp4.cu`). Target symbols such
as `gemv_q6_sm61_smem_batch_dp4a_kernel` are absent at HEAD. The old patch must be
re-ported to the new file layout and re-measured.

## Target files and line references from the audit

- Kernel implementations: `src/ops/gemv_sm61.cu:1694-2489`.
- Wrapper/dispatch targets:
  - `src/ops/gemv_q6.cu:8537-8600` (still no sm61 V=1 dp4a route for `gemv_q6`; batch
    dispatch at `gemv_q6.cu:8585-8600` already sends batch to sm61).
  - `src/ops/gemv_moe_nvfp4.cu:5180-5235` (still no sm61 V=1 dp4a route for
    `gemv_nvfp4`; dispatch at `gemv_moe_nvfp4.cu:5197` already dispatches batch to
    sm61).
- Tests: `tests/test_qwen4_kernels.cpp:700-776,1116-1200,1346-1420,1537+`.

## Re-port and gating requirements

- Keep new SMEM kernels inside `src/ops/gemv_sm61.cu`.
- Gate dispatch behind `detail::sm61_device()` / `blas_.is_sm61()` with
  `EXTENSA_SM61_Q6_SMEM_DP4A=1` (`=0` escape); keep non-sm61 paths byte-for-byte
  unchanged.
- Do not rebind or alter sm_75/sm_86/sm_89/sm_120a kernels.
- Re-check the V=1 route behavior for `gemv_q6` and `gemv_nvfp4` against the current
  wrapper signatures.

## Required validation gates

- Build and test on sm_61 with `--cuda-arch=61`; resolve/isolate the known baseline
  `extensa-test` failures before claiming green.
- Post-x16 idle paired A/B/B/A on sm_61 using `tools/bench_ab.py` with `--aa` and
  `--min-gain-ms`: 418-token fixed prompt (`--ctx 131072 --max-tokens 224 --temp 0
  --profile`), 16K, and 32K cases.
- `KLD <= 0.025` against the reference.
- sm_75, sm_86, sm_89, and sm_120a paths must remain bit-identical; compile-check and
  run parity where hardware is available.
- No old gains may be claimed without fresh paired runs.

## Validation status

All hardware, GPU, and benchmark checks are **Not run** in the authoring environment.
Only the audit references and source layout were inspected locally. No patch is
included for this item yet.

## Clicking Verification

- [ ] Header still says `NOT READY TO POST`; do not post yet.
- [ ] Re-check live upstream issues/PRs immediately before posting.
- [ ] Confirm target paths and line references against HEAD.
- [ ] Confirm `EXTENSA_SM61_Q6_SMEM_DP4A` is opt-in and sm61-only.
- [ ] Attach fresh post-x16 paired A/B/B/A results, KLD, and non-sm61 parity evidence
  before changing the header.
- [ ] GPU/model/benchmark checks: **Not run**.
