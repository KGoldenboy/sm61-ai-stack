# PR-06: Optional SM61 developer benchmark tools (SM61-045)

- Disposition: `PR_DIRECT` (optional dev-tool split; may be kept local)
- Priority: P2
- Inventory ID: `SM61-045`
- Repository target: `mudler/parakeet.cpp` (root repo)
- Patch: `06-sm61-dev-bench-tools.patch`
- Patch target: root parent at `01abde80dd018570f7590bf59fcb46a495e8c0c2`
- Suggested branch: `parakeet-sm61-dev-bench-tools`
- Commit subject suggestion: `tools: add optional SM61 developer benchmark utilities`
- Related upstream items: none open for these tools; coordinate adjacent performance work in `mudler/parakeet.cpp#102` and keep separate from batching PRs.

## Summary

Adds three developer-only executables in `tests/CMakeLists.txt`, not registered as ctest tests:

- `bench_encoder_blocks`: block-level encoder timing with optional attention output dump.
- `bench_mmq_q8`: Q8_0 versus F32 GEMM timing on the persistent backend.
- `bench_attn_parity`: synthetic fused rel-pos attention custom-op runner for parity comparisons.

## Stripped from the local snapshot

- The debug dump-only branch in `bench_attn_parity.cpp` is removed.
- The empty abort callback is replaced with a real error path that throws when the custom op is ever scheduled on a CPU fallback.
- No debug profiler names or instrumentation remain.
- No benchmark assertions are added to ctest; these remain developer tools only.
- No test scripts, benchmark outputs, model weights, or private paths are included.

## Coordination and limitations

- This patch is intentionally separate from kernel/batching PRs and does not change library defaults.
- `bench_encoder_blocks` retains the GPU mel assumption noted in the audit; it should compile on CPU/Metal/Vulkan builds or be dropped from any upstream PR if it cannot stay portable there.
- `bench_attn_parity` and the other tools use caller-provided file paths and synthetic inputs; they do not commit fixtures or machine-specific paths.
- Keep local if maintainers do not want developer tools under `tests/`; do not bundle this patch into `SM61-043` or `SM61-044`.
- Coordinate with `#102` only to avoid overlap in benchmark tooling.

## Verification and validation

- `git apply --check` on the parent mirror at `01abde80dd018570f7590bf59fcb46a495e8c0c2`: passed during pack generation.
- Static grep for stripped debug profiler tokens under `upstream-prs-v2/parakeet`: passed (no matches).
- `Not run` in this session: CPU/Metal/Vulkan/CUDA compile checks, running any of the three tools, model-independent ctest, model-dependent ctest, GPU mel runtime, WER/RTF measurements, and reference transcript verification. See `bench-plan.md`.
- Required gate before submission: compile all backend configurations on CI-like settings, verify no ctest registration, and confirm the tools do not require GPU mel on CPU/Metal/Vulkan.

## Upstream AI policy and submission notes

Per `mudler/parakeet.cpp` `AGENTS.md`:

- Commits with AI involvement require an `Assisted-by:` trailer (for example `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`). The pack commit footer rule is `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`.
- No AI co-author trailers. Only a human submitter may add `Signed-off-by` for the Developer Certificate of Origin.
- The human submitter must review, test, and understand every changed line.
- Do not include test scripts, raw benchmark logs, generated outputs, or private paths in the PR.
- GPU backends are not exercised in upstream CI; report manual validation and explicit `Not run` items.

## Checklist

- [ ] Human contributor decided whether to submit these tools or keep them local.
- [ ] CPU/Metal/Vulkan/CUDA compile checks passed.
- [ ] Confirm no ctest registration or model files added.
- [ ] No debug or profiler strings remain in the patch.
