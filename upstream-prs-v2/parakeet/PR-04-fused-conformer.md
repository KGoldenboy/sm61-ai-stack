# PR-04: CUDA fused conformer root graph and device prep (SM61-043)

- Disposition: `PR_DIRECT`
- Priority: P1
- Inventory ID: `SM61-043`
- Repository target: `mudler/parakeet.cpp` (root repo)
- Patch: `04-fused-conformer.patch`
- Patch target: root parent at `01abde80dd018570f7590bf59fcb46a495e8c0c2`
- Suggested branch: `parakeet-cuda-fused-conformer`
- Commit subject suggestion: `perf(cuda): build fused conformer ops only on CUDA`
- Related upstream items: `mudler/parakeet.cpp#102` (adjacent GPU decode performance); coordinate `#51` for CUDA 12 portfolio builds; coordinate `#121` only as a dropped stale mel duplicate (not touched by this patch).

## Summary

Root patch extracted from the local fused-conformer change:

- Adds fused Conformer convolution and relative-position attention graph nodes using custom ops.
- Adds BatchNorm fold preparation at weight realization, plus Q8 pointwise-conv and Q8 TDT packed-weight preparation.
- Adds `GraphInputPool::alloc_i32` and `Joint::loader()` accessors needed by the fused graph builders.
- Replaces the original non-CPU guards with an explicit CUDA predicate: `pk::active_backend_is_cuda()` checks the active backend device name prefix `CUDA`. The CPU early return in `ModelLoader::realize_weights()` is preserved.
- Scopes the Q8 pwconv, Q8 TDT, and BatchNorm fold device preparation to CUDA only (`ggml_backend_name(backend)` prefix `CUDA`). Existing CPU/Metal/Vulkan/ROCm behavior and host-side BatchNorm fallback remain intact.
- Keeps the existing opt-out controls for A/B measurement: `PARAKEET_NO_FUSED_CONV=1`, `PARAKEET_NO_FUSED_ATTN=1`, `PARAKEET_NO_Q8_PWCONV=1`, `PARAKEET_NO_Q8_TDT=1`.

## Stripped from the local snapshot

- All timing/profiler helpers and instrumentation are stripped, including the profiler-only `src/common.hpp` hunk and timers. No debug profiler symbols or macro names are present.
- No test scripts, benchmark artifacts, model files, fixtures, or private paths are included.
- The mel fix from the local glue patch is not included because it is already upstream at `src/mel.cpp:42-43`; the fused glue guard itself belongs to `SM61-046` and is not part of this patch.

## Dependencies and coordination

- Depends on `SM61-041` (`02-conformer-sm61-kernels.patch`) for the custom-op kernel implementations and on `SM61-040` (`01-custom-op-dispatch.patch`) for CUDA dispatch. Until those submodule patches land together, the new custom ops have no CUDA implementations and the backend will treat them as unsupported/fallback or fail at compile time.
- The Q8 TDT packed weights prepared here are consumed by `SM61-044` (`05-coop-tdt-batch.patch`) and `SM61-042` (`03-tdt-sm61-kernel.patch`). Review the root and submodule patches as a coordinated stack.
- Explicit CUDA gating ensures CPU, Metal, Vulkan, and ROCm keep the original paths and do not emit CUDA-only custom ops. Any fallback failure on non-CUDA must fail closed to the unfused graph.
- Upstream `docs/batching.md` and `transcribe_16k_batch` are untouched. Coordinate adjacent performance work in PR `#102` and issue `#51`.

## Verification and validation

- `git apply --check` on the parent mirror at `01abde80dd018570f7590bf59fcb46a495e8c0c2`: passed during pack generation.
- Static grep for stripped debug profiler tokens under `upstream-prs-v2/parakeet`: passed (no matches).
- `Not run` in this session: model-independent ctest, model-dependent ctest, CUDA compile and runtime, CPU/Metal/Vulkan/HIP compile checks, WER and RTF A/B measurements on French and LibriSpeech clips, reference transcript verification on `tests/fixtures/speech.wav`, ptxas inspection, and zero-profiler runtime log checks. See `bench-plan.md`.
- Required gate before upstream submission: CPU/Metal/Vulkan compile checks, WER parity versus unfused/CPU paths, RTF A/B with each opt-out, reference transcript match, and no profiler/debug output.

## Upstream AI policy and submission notes

Per `mudler/parakeet.cpp` `AGENTS.md`:

- Commits with AI involvement require an `Assisted-by:` trailer (for example `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`). The pack commit footer rule is `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`.
- No AI co-author trailers. Only a human submitter may add `Signed-off-by` for the Developer Certificate of Origin.
- The human submitter must review, test, and understand every changed line.
- Preserve the persistent `ggml_gallocr`, zero-copy weights, and packed ternary/weight invariants in `AGENTS.md`; do not include test code or test scripts in the PR.
- GPU backends are not exercised in upstream CI; attach manual validation and explicit `Not run` items.

## Checklist

- [ ] Human contributor reviewed every changed line and guard replacement.
- [ ] CPU, Metal, Vulkan, and HIP builds tested and fallback confirmed.
- [ ] WER parity and RTF A/B results attached with raw measurements.
- [ ] No profiler strings, test scripts, or local absolute paths present.
