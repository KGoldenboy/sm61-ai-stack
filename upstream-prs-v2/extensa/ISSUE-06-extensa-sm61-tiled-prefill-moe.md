# NOT READY TO POST — `extensa-sm61-tiled-prefill-moe` (`SM61-032`, P1, NEEDS_REBENCH)

- Target repo: `dialectmaterial/extensa` (`patch_target: "root"`, Apache-2.0)
- Base: `main` at `5aef5e8805ac0b4ed5921d6af3af43902453ba33`
- Disposition: `NEEDS_REBENCH`
- Proposed opt-in env flag: `EXTENSA_SM61_MOE_TILED=1` (default off until re-measured)

## Why this is not ready to post

The grouped MoE kernel was reorganized and moved into `gemv_sm61.cu` with a new
signature; the old tiled-prefill-MoE symbol
`nvfp4_grouped_gate_up_tiled_q8_dp4a_sm61_kernel` is absent at HEAD. The engine also
replaced the split resident/miss loops with a single `launch_moe_wave` lambda. The old
+3.1% MoE / +0.6% prefill figures need fresh re-measurement after re-porting.

## Target files and line references from the audit

- Grouped kernel: `src/ops/gemv_sm61.cu:2599-2710`
  (`nvfp4_experts_batch_grouped_q8`) with new signature arguments including
  `zero_out`, `x_q8_ready`, `num_unique_dev`, `gate_softcap`, `up_softcap` (no
  `max_cnt` parameter yet).
- Declaration: `include/extensa/ops/gemv.hpp:583-610`.
- Engine launch: `src/models/qwen4_moe/engine_prefill.cpp:3200-3265` (single
  `launch_moe_wave` lambda; derive `max_cnt` from `w.nu` /
  `h_all_ucnt[w.u0 + u]`). Old split resident/miss loops no longer exist.
- Timers: MoE timers partly replaced by `EXTENSA_MOE_SUBPROFILE`
  (`engine_prefill.cpp:1446-1447`).
- Tests: `tests/test_qwen4_kernels.cpp` and existing grouped MoE tests.

## Re-port and gating requirements

- Implement the tiled kernel inside `src/ops/gemv_sm61.cu` and invoke it only from the
  sm61 `nvfp4_experts_batch_grouped_q8` path.
- Gate with `EXTENSA_SM61_MOE_TILED=1` and `sm61_device()`; default off.
- Do not alter the head-7x scheduler or grouped NVFP4 path on sm_120a.
- Target parity: `rel < 5.9e-7` against the current sm61 grouped kernel.

## Required validation gates

- Build and test on sm_61 with `--cuda-arch=61`; isolate the known baseline
  `extensa-test` panic before claiming green.
- Post-x16 idle paired A/B/B/A on sm_61 using `tools/bench_ab.py` (`--aa`,
  `--min-gain-ms`) at 418-token fixed prompt (`--ctx 131072 --max-tokens 224 --temp 0
  --profile`), 16K, and 32K prompts; record phase timings including MoE stages.
- `KLD <= 0.025` against the reference.
- sm_75, sm_86, sm_89, and sm_120a must remain bit-identical; verify the head-7x
  scheduler and grouped NVFP4 path are unchanged.
- No old +3.1% / +0.6% claim without fresh paired runs.

## Validation status

All hardware, GPU, and benchmark checks are **Not run** in the authoring environment.
Only the audit line references and source layout were inspected locally. No patch is
included for this item yet.

## Clicking Verification

- [ ] Header still says `NOT READY TO POST`; do not post yet.
- [ ] Re-check upstream issues/PRs right before posting.
- [ ] Confirm target paths, kernel signature, and `launch_moe_wave` integration at
  HEAD.
- [ ] Confirm `EXTENSA_SM61_MOE_TILED` is opt-in and sm61-only.
- [ ] Attach fresh post-x16 paired A/B/B/A results, `rel < 5.9e-7` parity, KLD, and
  sm_75..sm_120a parity evidence before changing the header.
- [ ] GPU/model/benchmark checks: **Not run**.
