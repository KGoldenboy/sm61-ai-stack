# Issue Draft: SM61 fused glue guard coordination (SM61-046)

- Disposition: `ISSUE_FIRST`
- Priority: P0 guard requirement
- Inventory ID: `SM61-046`
- Repository target: `mudler/parakeet.cpp` (root repo)
- Patch: none (`patch_file: null`)
- Patch target: root parent at `01abde80dd018570f7590bf59fcb46a495e8c0c2`
- Suggested issue topic: `parakeet-cuda-sm61-fused-glue-guard`
- Draft status: `NOT READY TO POST` — coordinate and wait for `SM61-043` and `SM61-041`

## Status and routing

- No standalone code patch is proposed. The local mel hunk is already upstream at `src/mel.cpp:42-43` (commit `8a27154`); issue `mudler/parakeet.cpp#121` is a stale duplicate of that already-applied mel fix. Drop the mel hunk.
- The remaining fused-glue hunk from the local snapshot cannot patch HEAD standalone: it depends on `src/conformer.cpp` changes from `SM61-043` (`04-fused-conformer.patch`) and on the glue kernel implementations from `SM61-041` (`02-conformer-sm61-kernels.patch`). It must fold into a future revision of `SM61-043` plus `SM61-041` if accepted.
- Mark this draft `NOT READY TO POST` until `SM61-043` and `SM61-041` are accepted and the maintainer agrees to include fused glue. Do not duplicate an issue before that point.

## Required guard and parity policy

If fused glue ships later, it must satisfy all of the following:

- Gate custom ops on an explicit CUDA backend predicate (`pk::active_backend_is_cuda()`), not a non-CPU check. CPU, Metal, Vulkan, and ROCm must remain on the unfused graph path.
- Preserve CPU early-return behavior and existing fallback paths; custom ops must only be emitted when the CUDA backend supplies the glue kernels.
- Replace the original non-CPU guards in both batched and scalar conformer builders with the explicit CUDA gate.
- Provide parity evidence for fused glue (`layernorm`, `bias+SiLU`, `bias+half-add`). The audit recorded self-reported parity of 99.9886% character and 99.86% word accuracy; this is not bit-exact, so rerun WER parity and RTF A/B on HEAD before submission.
- Prefer an explicit opt-in or documented opt-out A/B control; no default change without measured WER/RTF proof and human review.
- Coordinate with `#121` (stale mel duplicate; close/do not repost), `#102` (adjacent GPU decode performance), `#46` (graph work), and `#101` (Vulkan batching fallback).

## Local evidence status

- Prior audit values are self-reported only and were not rerun during pack generation.
- `Not run` in this session: WER parity, RTF A/B, CUDA compile/runtime, ptxas 0-stack/0-spill checks per architecture, CPU/Metal/Vulkan/HIP compile and runtime, model-independent ctest, model-dependent ctest, and reference transcript verification. See `bench-plan.md`.

## Upstream AI policy and submission notes

Per `mudler/parakeet.cpp` `AGENTS.md`:

- Any future commit with AI involvement requires an `Assisted-by:` trailer (for example `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`). The pack commit footer rule is `Assisted-by: DeepSeek:deepseek-v4.1-flash [OpenCode]`.
- No AI co-author trailers. Only a human submitter may add `Signed-off-by` for the Developer Certificate of Origin.
- The human submitter must review, test, and understand every changed line.
- Do not post this issue or submit code until the dependency and coordination items above are resolved by a human. Do not include test scripts or private paths.

## Checklist

- [ ] Maintainer confirms whether fused glue is wanted after `SM61-043`/`SM61-041`.
- [ ] Fold glue guard into `SM61-043` and kernel glue into `SM61-041`; no standalone patch.
- [ ] Re-run WER/RTF parity and CUDA gate checks before any submission.
- [ ] Close/ignore stale mel duplicate `#121` without reposting the mel hunk.
