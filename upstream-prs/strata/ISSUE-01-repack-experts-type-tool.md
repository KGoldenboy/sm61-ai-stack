# [Other] Add opt-in Qwen4 routed-expert type repack tool

> AI-prepared draft for maintainer scope discussion. The contributor must review and verify every claim before posting. No PR exists yet; this issue asks for scope agreement first.

## Problem

Users who experiment with Qwen4 native-expert packs have no in-tree utility to requantize routed expert tensors (gate/up/down) of a Qwen4Exp trunk GGUF to a shorter block type in place and regenerate the pack. A local stack tool (`tools/repack_experts_type.py`) does this, but it is not upstream. The local Q3_K experiment was rejected by measurement, so this is a low-priority utility, mainly useful for future IQ3_XXS/IQ3_S repacking.

## Environment

- Strata HEAD inspected: `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2` (version 0.2.35, engine 0.1.85).
- Local stack HEAD: `5dc725a21c2fc75cc5f48d5ca1b176d1d49bd237` (source inspection only).
- Tool type: Python/NumPy CPU utility. No GPU, build, or test run was performed in the audit.

## Reproduce

Local tool docstring command (not executed during the read-only audit):

```sh
python tools/repack_experts_type.py <trunk.gguf> <out.gguf> --roles gate,up --type Q3_K
python tools/iq_pack.py --gguf <out.gguf> --out <pack dir> --compat-bf16
```

## Expected

An opt-in tool would let a user rewrite selected routed-expert tensors to a shorter GGML block type without changing tensor offsets, patch the tensor-info type field, and print a clear reminder to regenerate the native-experts pack with `iq_pack.py`. It would ship with unit tests.

## Actual

- No equivalent generic in-place expert-type repack tool was found at upstream HEAD (unconfirmed static analysis).
- The local copy sits in `tools/` while it imports `_paths` and `strata_quants`, which live in `terminal/tools/`; the local `tools/` directory contains only this file, so those imports cannot resolve there (unconfirmed static analysis).
- No committed unit test exists for the tool (unconfirmed static analysis).
- Static reading of the local tool shows `convert_tensor()` always calls `quantize_q3_k()` regardless of `--type`, so the CLI effectively implements the Q3_K encoder only and should reject unsupported target types explicitly (unconfirmed static analysis).

## Evidence

Local repository facts from the audit (not re-run):

- Local `docs/QWEN4_PACK.md:117-126` says the tool requantizes routed gate/up experts in place to a shorter block type (Q3_K 110 B inside IQ4_XS 136 B), patching only the tensor type, and requires regenerating the pack with `iq_pack.py --compat-bf16`.
- The same local doc reports Q3_K was rejected by measurement (decode 47.6 -> 20.0 tok/s at 4K; prompt 462 vs 588 tok/s). These are quoted summary values; the audit found no raw logs or paired artifacts for them.
- The local doc says the tool remains valid for a future IQ3_XXS/IQ3_S repack, which requires the llama.cpp quantize toolchain and imatrix.
- Audit duplicate search found no direct duplicate; #604 is an unrelated resident-placement issue. Upstream has trellis reencode and `qwen4_split_gguf.py --iq1s-as-iq1m`, but no generic in-place expert type repack tool was found (unconfirmed static analysis).

## Reproduction status

Unconfirmed static analysis. Validation NOT RUN: this audit was read-only and ran no GPU, build, or test commands.

## Proposed behavior and scope request

- Add an opt-in CLI tool only (suggested location: `terminal/tools/repack_experts_type.py`) plus unit tests (`terminal/tools/test_repack_experts_type.py`).
- Tests: Q3_K encoder round-trip / bit-exact dequantization, in-place size/type/offset assertions, and CLI error cases.
- Fix the import path for the `terminal/tools/` location.
- No engine code change, no default change, and no `tools/check` wiring. The default path stays byte-identical; the tool only runs when invoked explicitly.
- Please confirm scope and placement first. Should only the Q3_K encoder be accepted, with IQ3_XXS/IQ3_S as a separate future PR, or should this stay local given the negative Q3_K result?

## Tradeoffs

- In-place shrinking leaves the unread tail of each converted tensor span and patches only the type; an existing pack is not reusable and must be regenerated.
- The tool only shrinks blocks that fit inside the source span and only handles 256-weight blocks.
- Low upstream value because Q3_K was rejected locally; maintenance cost is small but nonzero.

## Validation

NOT RUN. Read-only audit; no build, unit test, or GPU benchmark was run.
