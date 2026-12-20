# NOT READY TO POST — `extensa-qsa-indexer-sgemm` (`SM61-031`, P1, NEEDS_REBENCH)

- Target repo: `dialectmaterial/extensa` (`patch_target: "root"`, Apache-2.0)
- Base: `main` at `5aef5e8805ac0b4ed5921d6af3af43902453ba33`
- Disposition: `NEEDS_REBENCH`
- Proposed opt-in env flag: `EXTENSA_INDEXER_GEMM=1` (default off until re-measured)

## Why this is not ready to post

`ops_qsa.cu` and the QSA interface were refactored. `select_window` changed signature
and new prefill helpers exist (`qsa_indexer_score_fp8_prefill`,
`qsa_indexer_topk_prefill`). The old target symbol
`qsa_indexer_select_window_gemm` is absent at HEAD. The SGEMM sparse-indexer lever must
be re-ported into `ops_qsa.cu` and re-measured at 16K/32K.

## Target files and line references from the audit

- Interface: `include/extensa/models/qwen4_moe/ops.hpp:989-1055` (changed
  `select_window` signature plus `qsa_indexer_score_fp8_prefill` /
  `qsa_indexer_topk_prefill`).
- Implementation: `src/models/qwen4_moe/ops_qsa.cu:10144-10365`.
- Engine prefill:
  - sm61 `pf_f32` still loops per sub-batch at
    `src/models/qwen4_moe/engine_prefill.cpp:2240,2604`.
  - fp8-tc path already calls the new prefill functions at
    `engine_prefill.cpp:2378-2390,2501-2512`.
  - Borrow layout changed (`off_w_extra = 64 MiB`); timers are mostly superseded by
    `EXTENSA_QSA_SUBPROFILE` (`engine_prefill.cpp:1463-1465,3670-3690`).
- Tests: `tests/test_qwen4_kernels.cpp` and `tests/test_prefill_qsa.cu` / existing
  `test_prefill_qsa_gdn_v4()` coverage.

## Re-port and gating requirements

- Re-port the indexer-select SGEMM into `src/models/qwen4_moe/ops_qsa.cu` with the
  current `select_window` signature and borrow layout.
- Gate it with `EXTENSA_INDEXER_GEMM=1` on the sm61 `pf_f32` branch only.
- Keep the existing fallback when scratch is below 4 MiB or shapes do not match.
- Do not change the fp8-tc prefill path on sm_120a; verify `test_prefill_qsa_gdn_v4`
  remains unchanged.

## Required validation gates

- Build and test on sm_61 with `--cuda-arch=61`; isolate the known baseline
  `extensa-test` failures first.
- Post-x16 idle paired A/B/B/A on sm_61 using `tools/bench_ab.py` (`--aa`,
  `--min-gain-ms`) at 16K and 32K prompts, plus the 418-token fixed prompt profile.
- `KLD <= 0.025` against the reference.
- sm_75, sm_86, sm_89, and sm_120a must remain bit-identical; verify sm_120a prefill and
  `test_prefill_qsa_gdn_v4` parity.
- No old gains without fresh measurements.

## Validation status

All hardware, GPU, and benchmark checks are **Not run** in the authoring environment.
Only the audit line references and source layout were inspected locally. No patch is
included for this item yet.

## Clicking Verification

- [ ] Header still says `NOT READY TO POST`; do not post yet.
- [ ] Re-check upstream issues/PRs right before posting.
- [ ] Confirm target paths, `select_window` signature, and borrow layout at HEAD.
- [ ] Confirm `EXTENSA_INDEXER_GEMM` is opt-in, sm61-only, and keeps the scratch/shape
  fallback.
- [ ] Attach fresh post-x16 paired A/B/B/A results, KLD, and sm_75..sm_120a parity
  evidence before changing the header.
- [ ] GPU/model/benchmark checks: **Not run**.
