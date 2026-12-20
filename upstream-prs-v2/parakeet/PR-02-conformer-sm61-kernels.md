# PR-02: SM61 conformer kernels for ggml CUDA (SM61-041)

- Disposition: `PR_DIRECT`
- Priority: P1
- Inventory ID: `SM61-041`
- Repository target: `mudler/parakeet.cpp` / `third_party/ggml`
- Patch: `02-conformer-sm61-kernels.patch`
- Patch target: `third_party/ggml` submodule at `e705c5fed490514458bdd2eaddc43bd098fcce9b`
- Suggested branch: `parakeet-ggml-conformer-sm61-kernels`
- Commit subject suggestion: `cuda: add SM61 conformer kernels for fused conv, relpos attention, and glue`
- Related upstream items: `mudler/parakeet.cpp#102` (adjacent GPU decode performance); coordinate `#46` if batched TDT kernels are reviewed together; coordinate `#51` for CUDA 12 portfolio builds and `#126` for pre-Ampere graph behavior.

## Summary

Adds two new files under `src/ggml-cuda/`:

- `pk-conformer-sm61.cu` and `pk-conformer-sm61.cuh`, extracted from the local cumulative snapshot.
- Fused SM61 Conformer convolution core: GLU, pad mask, depthwise convolution, bias, folded BatchNorm, and SiLU in one kernel.
- Fused relative-position attention core with the existing v1 path as the default fallback and the SGEMM path as the default when its scratch limit allows.
- Glue kernels for LayerNorm, bias+SiLU, and bias+half-add, exposed as custom ops for `SM61-046`.
- Dispatch entry points `pk_cuda_is_custom_op` and `pk_cuda_compute_custom` shared with the custom-op result.

## Stripped from the local snapshot

- All debug profiler instrumentation and environment print instrumentation are stripped.
- Experimental attention variant v2 is removed entirely (the audit recorded a WER regression from 6.22% to 7.25%); only the v1/SGEMM default paths remain.
- No test code or test scripts are included in the patch.
- No model files, generated logs, or private paths are included.

## Coordination and dependencies

- Route decision pending maintainer reply in `ISSUE-01-custom-op-dispatch.md`: the patch may be committed as a parent-repo file under `third_party/ggml-patches/` (applied by `scripts/apply_ggml_patches.sh`; never stage a dirty `third_party/ggml`) or submitted upstream to `ggml-org/ggml` followed by a coordinated gitlink bump.
- Patch `01-custom-op-dispatch.patch` (`SM61-040`) adds the `ggml-cuda.cu` include and dispatch cases that call `pk_cuda_compute_custom` / `pk_cuda_is_custom_op` from this patch. Patch 02 defines those shared symbols.
- Patch 02 includes `pk-tdt-sm61.cuh` and wires the `pk_tdt_greedy_q8` name to `launch_tdt_greedy_q8`, which is provided by `03-tdt-sm61-kernel.patch` (`SM61-042`). Patches 01, 02, and 03 apply independently under `git apply --check`, but they must land together for compilation.
- Parent `SM61-043` is responsible for creating the conv/attention custom ops only on an explicit CUDA backend and preserving CPU/Metal/Vulkan/ROCm fallback. The glue ops depend on `SM61-043` plus this patch for `SM61-046`.
- No default behavior changes in this patch alone; kernels are inactive until the parent emits the named custom ops.

## Verification and validation

- `git apply --check` on `third_party/ggml` at base `e705c5fed490514458bdd2eaddc43bd098fcce9b`: passed during pack generation.
- Static grep for stripped debug profiler tokens under `upstream-prs-v2/parakeet`: passed (no matches).
- `Not run` in this session: CUDA compile for `50-virtual;61-real`, ptxas 0-stack/0-spill checks on `sm_61`, `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, and `sm_120a`, GPU runtime tests, WER parity checks on French/LibriSpeech clips, CPU/Metal/Vulkan/HIP builds, and model-dependent ctest runs. See `bench-plan.md`.
- Required gate before upstream submission: 0 stack and 0 spill on `sm_61` and `sm_70+`; WER parity versus the unfused path; explicit CUDA gating in the parent; CPU/Metal/Vulkan fallback compile and smoke checks; no profiler/debug pollution.

## Upstream AI policy and submission notes

Per `mudler/parakeet.cpp` `AGENTS.md`:

- Commits with AI involvement require an `Assisted-by:` trailer (for example `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`). The pack commit footer rule is `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`.
- No AI co-author trailers. Only a human submitter may add `Signed-off-by` for the Developer Certificate of Origin.
- The human submitter must review, test, and understand every changed line.
- Do not open a submodule PR without maintainer coordination; keep this patch separate from parent root changes and do not include test scripts in the commit.
- GPU backends are not exercised by upstream CI, so record manual GPU validation explicitly.

## Checklist

- [ ] Human contributor reviewed every changed line and confirms dispatch symbol ownership.
- [ ] Attach `Not run` and actual GPU/ptxas/WER results in the PR description.
- [ ] Confirm no debug profiler strings or experimental attention v2 material remain.
- [ ] Coordinate with patches 01 and 03 before submission.
