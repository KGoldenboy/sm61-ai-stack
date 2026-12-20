# NOT READY TO POST — `extensa-sm61-fp8-int8-dp4a` (`SM61-029`, P1, NEEDS_REBENCH)

- Target repo: `dialectmaterial/extensa` (`patch_target: "root"`, Apache-2.0)
- Base: `main` at `5aef5e8805ac0b4ed5921d6af3af43902453ba33`
- Disposition: `NEEDS_REBENCH` (not a cherry-pick; re-port and re-measure before posting)
- Proposed opt-in env flag: `EXTENSA_SM61_FP8_INT8=1` (default off until re-measured;
  explicit `=0` remains an escape hatch)

## Why this is not ready to post

The original P1 FP8-to-per-row INT8 `__dp4a` kernel/layout targets symbols and weight
layouts that no longer exist at HEAD (`quantize_bf16_to_i8_rowwise`,
`sm61_use_int8_fp8`, `is_int8` are absent). Upstream refactored the tree into
`gemv_sm61.cu`, `gemv_q6.cu`, `gemv_fp8_bf16.cu`, and modular engine files, and changed
`Fp8Matrix` / shared-expert layouts. The patch must be re-ported against HEAD and
re-measured before it can be proposed.

## Target files and line references from the audit

- Layout types: `include/extensa/ops/fp8_pack.hpp:40-60` (`Fp8Matrix` now also carries
  `nvfp4_gscales` and `q6_256`) and `include/extensa/ops/fp8_pack.hpp:88-102`
  (`MxFp8Matrix` owns shared-expert weights).
- Weight loading: `src/models/qwen4_moe/weights.cpp:411-445` and
  `src/models/qwen4_moe/weights.cpp:1517-1530`.
- Packing/quantization targets: `src/ops/fp8_pack.cu:82-109`,
  `src/ops/gemm.cu:1852,2791`.
- Kernel/dispatch targets: `src/ops/gemv_sm61.cu:907,982,1143,2723-2875,3278-3335`
  (shared-expert MxFP8 path is `shared_expert_fused_mxfp8_batch_sm61` at
  `gemv_sm61.cu:2810-2875`; `gemv_mxfp8` at `src/ops/gemv_fp8_bf16.cu:2294`).
- Engine touchpoint: `src/models/qwen4_moe/engine_prefill.cpp:3202`.
- Tests: `tests/test_qwen4_kernels.cpp`.

## Re-port and gating requirements

- Re-scope the shared-expert hunk to MxFP8 or drop it; gate only on
  `sm61_use_int8_fp8()` and avoid `q6_256`/NVFP4 shared layouts.
- Gate packing and dispatch on `sm61_use_int8_fp8()` (`major == 6 && minor == 1` plus
  the `EXTENSA_SM61_FP8_INT8=0` escape). Keep the flag opt-in (`=1` required) until
  re-measured.
- Do not modify `MxFp8Matrix`, NVFP4, or FP8-TC paths used on sm_80+.

## Required validation gates

- Build and test on sm_61: `python3 configure.py --models=qwen4_moe --cuda-arch=61`,
  `ninja`, `./build/extensa-test` after isolating the known baseline test failures.
- Post-x16 idle paired A/B/B/A on sm_61 using `tools/bench_ab.py` with `--aa` noise
  floor and `--min-gain-ms`: 418-token fixed prompt (`--ctx 131072 --max-tokens 224
  --temp 0 --profile`), 16K, and 32K prompt cases. Record prefill/decode and phase
  timings.
- KLD gate: `KLD <= 0.025` against the BF16 reference.
- Cross-architecture gate: sm_75, sm_86, sm_89, and sm_120a must remain bit-identical;
  compile-check and run parity/KLD checks as available.
- Do not claim any old gain without fresh paired runs.

## Validation status

All hardware, GPU, and benchmark checks are **Not run** in the authoring environment.
Only the upstream audit line references and file layout checks were inspected locally.
No patch is included for this item yet.

## Clicking Verification

- [ ] Header still says `NOT READY TO POST`; do not open an upstream issue or PR yet.
- [ ] Re-check upstream dedup and open PRs right before posting.
- [ ] Confirm re-port target paths against HEAD before editing.
- [ ] Confirm `EXTENSA_SM61_FP8_INT8` is opt-in and plumbed through `sm61_use_int8_fp8()`.
- [ ] Attach fresh post-x16 paired A/B/B/A results, KLD, and sm_75..sm_120a parity
  evidence before changing the header.
- [ ] GPU/model/benchmark checks: **Not run**.
