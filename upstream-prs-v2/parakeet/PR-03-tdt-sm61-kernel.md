# PR-03: SM61 cooperative TDT greedy kernel for ggml CUDA (SM61-042)

- Disposition: `PR_DIRECT`
- Priority: P1
- Inventory ID: `SM61-042`
- Repository target: `mudler/parakeet.cpp` / `third_party/ggml`
- Patch: `03-tdt-sm61-kernel.patch`
- Patch target: `third_party/ggml` submodule at `e705c5fed490514458bdd2eaddc43bd098fcce9b`
- Suggested branch: `parakeet-ggml-tdt-sm61-kernel`
- Commit subject suggestion: `cuda: add SM61 cooperative TDT greedy kernel`
- Related upstream items: `mudler/parakeet.cpp#46` (replayable transducer CUDA graphs; coordinate, do not duplicate), `#126` (pre-Ampere CUDA graph limits), `#51` (CUDA 12 / sm70 release tracking), and `#102` (adjacent GPU decode performance).

## Summary

Adds two new files under `src/ggml-cuda/`:

- `pk-tdt-sm61.cuh` declares `launch_tdt_greedy_q8`.
- `pk-tdt-sm61.cu` implements the persistent GPU-resident split-Q8_32 TDT/RNNT greedy decoder extracted from the local snapshot: cooperative launch support check, `kMaxBatch=4`, `kMaxCtas=80`, grid synchronization, packed LSTM/joint weight layout, and greedy output packing.
- The direct byte dot product now calls the existing `ggml_cuda_dp4a` wrapper. That wrapper uses `__dp4a` only when `__CUDA_ARCH__ >= 610` (`GGML_CUDA_CC_DP4A`) with an `GGML_USE_MUSA` branch and a portable scalar fallback, so CUDA 12 default multi-arch builds including `50-virtual` compile without requiring the instruction. The HIP path continues through the wrapper's existing vendor logic.
- Cooperative launch and `grid.sync()` behavior are kept; the launcher rejects devices without cooperative-launch support.

## Stripped from the local snapshot

- No debug profiler instrumentation or debug-only environment print paths are included.
- No test scripts or model files are included in the patch.
- Only the kernel and its launcher declaration are added; no parent `src/` files are touched.

## Coordination and dependencies

- Patch 01 (`SM61-040`) adds the `ggml-cuda.cu` custom-op dispatch; patch 02 (`SM61-041`) defines the shared `pk_cuda_is_custom_op` / `pk_cuda_compute_custom` dispatch symbols and references `launch_tdt_greedy_q8` from this patch. Each patch is independently `git apply --check` clean, but the submodule changes compile together.
- Parent `SM61-044` creates the `pk_tdt_greedy_q8` custom op only on an explicit CUDA backend, caps slices at `kMaxSlice=4`, and falls back to the host loop when the backend is not CUDA or packed weights are absent.
- Coordinate with open PR `#46` (replayable transducer CUDA graphs) and with `#101` for non-CUDA batching fallback. Confirm graph capture interactions on `sm_70+` and check `#126`/`#51` before claiming pre-Ampere compatibility.
- No default behavior changes in this patch alone.

- Route decision pending maintainer reply in `ISSUE-01-custom-op-dispatch.md`: the patch may be committed as a parent-repo file under `third_party/ggml-patches/` (applied by `scripts/apply_ggml_patches.sh`; never stage a dirty `third_party/ggml`) or submitted upstream to `ggml-org/ggml` followed by a coordinated gitlink bump.

## Verification and validation

- `git apply --check` on `third_party/ggml` at base `e705c5fed490514458bdd2eaddc43bd098fcce9b`: passed during pack generation.
- Static grep for stripped debug profiler tokens under `upstream-prs-v2/parakeet`: passed (no matches).
- `Not run` in this session: CUDA compile for the default multi-arch list with `50-virtual`, ptxas 0-stack/0-spill checks on `sm_61`, `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, and `sm_120a`, cooperative launch and grid synchronization runtime tests, CUDA graph capture/replay tests, HIP/ROCm compile and runtime, WER parity checks on French/LibriSpeech clips, and CPU/Metal/Vulkan runtime fallback tests. See `bench-plan.md`.
- Required gate before submission: 0 stack and 0 spill per listed architecture; GPU parity for batch sizes 1..16 against the CPU oracle; cooperative launch/graph checks on `sm_70+`; no debug or profiler pollution.

## Upstream AI policy and submission notes

Per `mudler/parakeet.cpp` `AGENTS.md`:

- Commits with AI involvement require an `Assisted-by:` trailer (for example `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`). The pack commit footer rule is `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`.
- No AI co-author trailers. Only a human submitter may add `Signed-off-by` for the Developer Certificate of Origin.
- The human submitter must review, test, and understand every changed line.
- Keep submodule changes separate from the parent root patch; do not include test scripts or private paths.
- GPU backends are not exercised by upstream CI; report manual GPU results and `Not run` items explicitly.

## Checklist

- [ ] Human contributor reviewed every changed line and dispatch dependency with patch 02.
- [ ] Attach GPU parity, cooperative-launch, graph, and ptxas evidence.
- [ ] Verify `50-virtual` build compiles through the scalar wrapper fallback.
- [ ] Coordinate with upstream PR `#46` and adjacent `#102`/`#126`/`#51`.
