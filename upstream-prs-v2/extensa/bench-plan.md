# Extensa Bench and Validation Plan (`SM61-026`..`SM61-032`)

Workspace convention: `$STACK` is the repository root; model weights are referenced as
`$HOME/.local/share/models/qwen4-35b-a3b-nvfp4` and
`$HOME/.local/share/models/qwen4-35b-a3b-dflash2`. Do not commit absolute machine
paths or logs.

## 1. Build and smoke configuration

Use a clean checkout of `dialectmaterial/extensa` at base
`5aef5e8805ac0b4ed5921d6af3af43902453ba33` (the local mirror is
`$STACK/.upstream-cache/extensa`). Apply candidate patches in a separate scratch
checkout so the mirror stays clean.

```bash
cd $STACK
git -C .upstream-cache/extensa rev-parse HEAD   # expect 5aef5e88...
git -C .upstream-cache/extensa status --short   # expect empty

# Choose a scratch worktree / copy under $STACK for each variant:
# base, base+01, base+02, and (after re-port) each opt-in perf flag.
git -C .upstream-cache/extensa apply --check \
  $STACK/upstream-prs-v2/extensa/01-deferred-tail-slot-restore-hardening.patch
git -C .upstream-cache/extensa apply --check \
  $STACK/upstream-prs-v2/extensa/02-dense-bf16-batched-guards.patch

# In the scratch tree:
python3 configure.py --models=qwen4_moe --cuda-arch=61
ninja
./build/extensa-test
```

Compile checks for cross-architecture safety:

```bash
python3 configure.py --models=qwen4_moe --cuda-arch=75 && ninja
python3 configure.py --models=qwen4_moe --cuda-arch=86 && ninja
python3 configure.py --models=qwen4_moe --cuda-arch=89 && ninja
python3 configure.py --models=qwen4_moe --cuda-arch=120a && ninja
```

Record exact configure flags, compiler/CUDA versions, and any host-only link/include
workarounds used to build (for example `liburing`/`pcre2` paths) without committing
machine-specific paths.

## 2. Baseline `extensa-test` failure investigation

The authoring notes record a pre-existing baseline `extensa-test` failure on the test
host. Isolate it on clean HEAD before attributing any failure to a patch:

1. Run `./build/extensa-test` on clean HEAD and capture the first failing assertion.
2. Reproduce the two known sites separately:
   - `tests/test_qwen4_phases.cpp:5046-5117` (`run_prefill_misses` vs
     `run_grouped_misses` tolerance/`max_diff < 1e-5f`).
   - `tests/test_qwen4_phases.cpp:4439-4590` (`pa.is_partially_pinned()`).
3. Determine whether the mismatch is host/tolerance dependent (CPU MoE ordering or
   partial-pin arena state) by rerunning the targeted test and checking clean HEAD.
4. Record the exact failing assertion and hardware/OS details. Do not fold a test-only
   workaround into PR-01 or PR-02; resolve or track it separately before claiming a
   green suite.

## 3. Idle post-x16 paired A/B/B/A protocol

Use `tools/bench_ab.py` on the target GPU host. Keep the machine idle between runs and
allow VRAM to return to the idle baseline (the reference notes ~3 MiB after exit).
"Post-x16" means the measurements are taken after the x16 GPU/prefill warm configuration
is established; keep the same protocol for A and B.

Baseline the noise floor first:

```bash
python3 tools/bench_ab.py --help   # confirm current flags
python3 tools/bench_ab.py --aa     # A/A noise floor with --min-gain-ms from repo notes
```

For each variant pair (A = clean HEAD, B = candidate patch/flag), run interleaved
`A/B/B/A`:

- Fixed 418-token prompt: `--ctx 131072 --max-tokens 224 --temp 0 --profile`.
- 16K prompt case.
- 32K prompt case.

Record prefill/decode throughput, total ms, and phase timings (`setup`, `pref`, `ple`,
`hc`, `gdn`, `qsa`, `moe`, `restore`, plus `EXTENSA_MOE_SUBPROFILE` /
`EXTENSA_QSA_SUBPROFILE` where relevant). Enforce the configured `--min-gain-ms`; do not
claim a gain without fresh paired runs.

## 4. Fidelity and cross-architecture checks

- KLD: measure against the BF16 reference (`EXTENSA_DENSE_BF16=1` dump-logits flow) and
  require `KLD <= 0.025` (or bit-exactness where applicable).
- Dense-BF16 guard checks: run `EXTENSA_DENSE_BF16=1` with `dump-logits` and a batched
  generate/verify (`--dflash`) run; expect clean host rejection in
  `speculative_step` / `forward_multimodal_batch` and per-token fallback in
  `forward_batch`.
- Non-regression on `sm_120a`, `sm_75`, `sm_86`, and `sm_89`: compile with the
  corresponding `--cuda-arch`, run `./build/extensa-test` where a GPU is available, and
  verify bit-identical outputs or `KLD <= 0.025` against the baseline.
- `SM61-026`: host/error-path only; verify happy-path deferred prompt seed is unchanged
  on sm_120a, plus mid-prefill abort and `--expert-store mmap` partial-pin H2D checks on
  sm_61.
- `SM61-029`..`SM61-032`: opt-in flags only (`EXTENSA_SM61_FP8_INT8=1`,
  `EXTENSA_SM61_Q6_SMEM_DP4A=1`, `EXTENSA_INDEXER_GEMM=1`,
  `EXTENSA_SM61_MOE_TILED=1`); verify default-off paths are bit-identical and
  non-sm61 paths are untouched.

## 5. Authoring status

All runtime, GPU, build, KLD, and paired benchmark checks above are **Not run** in the
authoring workspace. This plan defines the evidence required before posting any patch
or issue; it does not claim any old gain.

## Clicking Verification

- [ ] Confirm the mirror HEAD SHA and clean status before running any patch checks.
- [ ] Confirm the scratch tree is outside `.upstream-cache/extensa` or restored clean
  after patch generation.
- [ ] Attach fresh `extensa-test` baseline logs and resolved-failure notes.
- [ ] Attach fresh post-x16 paired A/B/B/A logs with `--aa` noise floor, `KLD <= 0.025`,
  and `sm_75`/`sm_86`/`sm_89`/`sm_120a` parity results.
- [ ] Confirm no old performance gains are quoted without new measurements.
- [ ] GPU/model/benchmark status during authoring: **Not run**.
