# Issue Draft: CUDA custom-op dispatch for SM61 kernels (SM61-040)

- Disposition: `ISSUE_FIRST`
- Priority: P1
- Inventory ID: `SM61-040`
- Target repository: `mudler/parakeet.cpp` / `third_party/ggml`
- Patch: `01-custom-op-dispatch.patch`
- Patch target: `third_party/ggml` submodule at `e705c5fed490514458bdd2eaddc43bd098fcce9b` (ggml v0.13.0)
- Suggested issue topic: `parakeet-ggml-cuda-custom-op-dispatch`
- Draft status: human coordination issue required before any upstream PR

## Routing and coordination

`third_party/ggml` is pinned at v0.13.0 and is applied through in-tree patches in this project. Keep submodule changes separate from parent `mudler/parakeet.cpp` root patches and record the base SHA above.

Action required before posting or submitting code:

1. Confirm with maintainers which repository/route should own the small CUDA custom-op dispatch hook: add coordinated in-tree patches under `third_party/ggml-patches/` (applied by `scripts/apply_ggml_patches.sh` at configure time; parent repo commits only the patch files, never a dirty submodule), or send an upstream PR to `ggml-org/ggml` (or `llama.cpp` routing per `ggml` maintainers) followed by a coordinated `third_party/ggml` gitlink bump. The upstream duplicate search was not exhaustive offline; check live upstream before posting.
2. Coordinate symbol ownership with `SM61-041` (conformer kernels, patch `02-conformer-sm61-kernels.patch`) and `SM61-042` (TDT kernel, patch `03-tdt-sm61-kernel.patch`). This dispatch hunk calls `pk_cuda_compute_custom` and `pk_cuda_is_custom_op` and includes `pk-conformer-sm61.cuh`; those declarations and definitions arrive in patch 02. Patch 01 is deliberately minimal and does not compile by itself without the coordinated kernel patches.
3. Coordinate the parent gating work (`SM61-043`/`SM61-044`) so custom ops are created only on an explicit CUDA backend and CPU/Metal/Vulkan/ROCm retain their existing paths.
4. Related upstream items to watch: `mudler/parakeet.cpp#126` (CUDA graphs on pre-Ampere hardware), `mudler/parakeet.cpp#51` (CUDA 12 / sm70 release tracking), and adjacent GPU decode work in `#102`.
5. Do not open a PR until the maintainers confirm the dispatch approach and symbol ownership. No live parakeet duplicate was found for this dispatch hook.

## Summary of patch

- Adds `#include "pk-conformer-sm61.cuh"` to `src/ggml-cuda/ggml-cuda.cu`.
- Adds `case GGML_OP_CUSTOM:` to `ggml_cuda_compute_forward()` and dispatches to `pk_cuda_compute_custom(ctx, dst)`.
- Adds `case GGML_OP_CUSTOM:` to `ggml_backend_cuda_device_supports_op()` and returns `pk_cuda_is_custom_op(op)`.
- Keeps the change to three small syntactic hunks. All debug profiler instrumentation from the local snapshot is stripped completely.
- Does not include graph hook hunks, model changes, test scripts, fixtures, or private paths.

## Dependencies and fallback policy

- Patch 01 needs the header and dispatch symbols from patch 02 (`SM61-041`). Patch 02 also has a coordinated dependency on the TDT launcher from patch 03 (`SM61-042`). Each patch is separately `git apply --check` clean against the recorded base, but the kernel files should be reviewed and landed as one coordinated submodule change.
- Dispatch is compiled only into the CUDA backend. CPU, Metal, Vulkan, and ROCm builds do not gain custom-op entry points, and parent guards are expected to keep non-CUDA backends on the existing code paths.
- No default behavior changes in this patch alone.

## Validation

- Patch `apply --check` on `third_party/ggml` at base `e705c5fed490514458bdd2eaddc43bd098fcce9b`: passed during pack generation.
- Static grep for stripped debug profiler tokens under `upstream-prs-v2/parakeet`: passed (no matches).
- `Not run` in this session: CUDA compile, `sm_61`/`sm_70`/`sm_75`/`sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_120a` builds, ptxas 0-stack/0-spill checks, GPU runtime, CUDA graph runtime, CPU/Metal/Vulkan/HIP builds, model tests, and WER/RTF A/B runs. See `bench-plan.md`.

## Upstream AI policy and submission notes

Per `AGENTS.md` in `mudler/parakeet.cpp`:

- AI involvement requires an `Assisted-by:` trailer in commits (for example `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`). Commit footer rule for this pack is `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`.
- No AI co-author trailers. Only a human submitter may add `Signed-off-by` for the Developer Certificate of Origin.
- The human submitter is responsible for reviewing, testing, and understanding every changed line.
- Do not push or open the issue/PR from an agent session; a human submits it after confirming maintainer routing.

## Checklist

- [ ] Human maintainer routing confirmed for the ggml submodule patch queue.
- [ ] Coordinates with patches 02 and 03 and parent `SM61-043`/`SM61-044`.
- [ ] Dedup check repeated against live upstream before posting.
- [ ] No test scripts, profiler/debug names, or absolute local paths included.
