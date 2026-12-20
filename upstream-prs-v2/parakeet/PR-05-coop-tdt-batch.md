# PR-05: CUDA cooperative TDT batched decode hook (SM61-044)

- Disposition: `PR_DIRECT`
- Priority: P1
- Inventory ID: `SM61-044`
- Repository target: `mudler/parakeet.cpp` (root repo)
- Patch: `05-coop-tdt-batch.patch`
- Patch target: root parent at `01abde80dd018570f7590bf59fcb46a495e8c0c2`
- Suggested branch: `parakeet-cuda-coop-tdt-batch`
- Commit subject suggestion: `perf(cuda): use cooperative TDT batch decode on CUDA`
- Related upstream items: `mudler/parakeet.cpp#46` (replayable transducer CUDA graphs; coordinate), `mudler/parakeet.cpp#101` (Vulkan batched encoder rel-pos matmul on CPU), `mudler/parakeet.cpp#126` and `mudler/parakeet.cpp#51` (pre-Ampere graph and CUDA 12 tracking). This complements upstream `docs/batching.md` / `transcribe_16k_batch`; it is not a duplicate API.

## Summary

Root patch extracted from the local cooperative TDT batching change:

- Adds `try_gpu_transducer_greedy_batch` declaration in `src/transducer_batch.hpp` and its implementation in `src/transducer_batch.cpp`.
- Hooks the GPU batched greedy path early in `transducer_greedy_batch` and `tdt_greedy`.
- Keeps the `kMaxSlice=4` slicing per batch group, meta packing, packed Q8 weight lookups, and host fallback when the hook returns false.
- Replaces the original non-CPU guard with an explicit CUDA predicate: `pk::current_route() == nullptr` and `pk::global_backend().is_cuda()`. CPU pool routes, Metal, Vulkan, ROCm, and missing packed Q8 weights fall back to the existing host loop.
- Preserves existing CPU bit-exact batch behavior and upstream `transcribe_16k_batch` APIs.

## Stripped from the local snapshot

- All `src/model.cpp` profiler hunks are dropped; `src/model.cpp` is unchanged.
- All `src/tdt.cpp` timing variables, log lines, and profiler branches are removed.
- No debug profiler macro names or debug print instrumentation remain.
- No test scripts, model files, generated outputs, or private paths are included.

## Dependencies and coordination

- Depends on `SM61-042` (`03-tdt-sm61-kernel.patch`) for `pk_tdt_greedy_q8`, `SM61-041` (`02-conformer-sm61-kernels.patch`) for the shared dispatch symbols, and `SM61-040` (`01-custom-op-dispatch.patch`) for CUDA dispatch.
- Needs the Q8 split weights prepared by `SM61-043` (`04-fused-conformer.patch`); when those tensors are absent, the helper returns false and the host loop runs.
- Explicit CUDA gating preserves CPU, Metal, Vulkan, and ROCm fallback; no custom op is emitted on non-CUDA.
- Coordinate with `#46` (CUDA graphs), `#101` (Vulkan batching fallback), and `#126`/`#51`. Keep the existing batching API contract and do not touch `docs/batching.md` semantics.
- No test code or test scripts are included in the patch.

## Verification and validation

- `git apply --check` on the parent mirror at `01abde80dd018570f7590bf59fcb46a495e8c0c2`: passed during pack generation.
- Static grep for stripped debug profiler tokens under `upstream-prs-v2/parakeet`: passed (no matches).
- `Not run` in this session: model-independent ctest, model-dependent ctest (`test_transducer_greedy_batch`, `test_transducer_greedy_batch_rnnt`, `test_exact_batch`, `test_capi_batch`, `test_capi_batch_json`, `test_transcribe_batch_ts`), GPU batch parity for B=1..16 against the CPU oracle, cooperative launch runtime, CUDA graph interaction checks, CPU/Metal/Vulkan/HIP compile checks, WER/RTF A/B, and reference transcript verification. See `bench-plan.md`.
- Required gate before submission: parity for B=1..16 including `kMaxSlice=4` boundaries, fallback behavior with packed weights absent, fallback on CPU/Metal/Vulkan, WER/RTF comparison versus upstream generic GPU batch and CPU, and zero profiler pollution.

## Upstream AI policy and submission notes

Per `mudler/parakeet.cpp` `AGENTS.md`:

- Commits with AI involvement require an `Assisted-by:` trailer (for example `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`). The pack commit footer rule is `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`.
- No AI co-author trailers. Only a human submitter may add `Signed-off-by` for the Developer Certificate of Origin.
- The human submitter must review, test, and understand every changed line.
- Keep batching behavior compatible with `docs/batching.md` and `AGENTS.md` performance invariants; do not include test scripts or private paths.
- GPU backends are not exercised in upstream CI; attach manual validation and explicit `Not run` items.

## Checklist

- [ ] Human contributor reviewed every changed line and CUDA guard.
- [ ] B=1..16 parity and fallback results attached.
- [ ] Coordinate with patches 01/02/03 and root patches 04/05/06.
- [ ] No profiler strings, test scripts, or local absolute paths present.
