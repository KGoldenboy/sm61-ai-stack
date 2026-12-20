# [Other] Add opt-in sm_61 CUDA PTX guard scanner

> AI-prepared draft for maintainer scope discussion. The contributor must review and verify every claim before posting. No PR exists yet; this issue asks for scope agreement first.

## Problem

Contributors working on Pascal (`sm_61`) CUDA builds can miss unguarded sm_80+ constructs in `.cu`/`.cuh` sources (for example `cp.async`, `mma.sync`, `wmma::`, `__nv_bfloat16`, `L2::256B`, `ld.global.nc.L1::no_allocate`) until a CUDA 12 sm_60/61 compile fails or a PTX check catches them. A local stack script (`scripts/check-sm61-ptx.sh`) scans for these constructs with a preprocessor-conditional parser and can compile one file to sm_61 PTX. It is not upstream, and its local copy is tied to one machine path and CUDA version.

## Environment

- Strata HEAD inspected: `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2` (version 0.2.35, engine 0.1.85).
- Local stack HEAD: `5dc725a21c2fc75cc5f48d5ca1b176d1d49bd237` (source inspection only).
- Local script hardcodes a user-specific `REQUIRED_NVCC` path under `$HOME/cuda-12.8/bin/nvcc`, requires an nvcc reporting CUDA release 12.8, and rejects CUDA 13.x and other versions. It also references a local conda host compiler path under `$HOME/.conda/envs/sdbuild/...` (unconfirmed static analysis).
- Upstream CI at HEAD compiles an sm_60/61 matrix with CUDA 12.9 in `.github/workflows/backends.yml:67-88` (unconfirmed static analysis).

## Reproduce

Local script interface (not executed during the read-only audit):

```sh
bash scripts/check-sm61-ptx.sh <file.cu|file.cuh|dir>
bash scripts/check-sm61-ptx.sh --compile-ptx <file.cu>
```

The local self-test file is `tests/test_check_sm61_ptx.sh`. The audit did not run it.

## Expected

An opt-in checker would report unguarded Pascal-incompatible constructs or verify generated sm_61 PTX without relying on a hardcoded home-directory path, and would document how missing or differently versioned CUDA toolkits are handled.

## Actual

- No equivalent lexical sm_61 preprocessor scanner was found at upstream HEAD (unconfirmed static analysis).
- The local script fails to be portable because of the hardcoded user-specific CUDA 12.8 `REQUIRED_NVCC` default and exact CUDA 12.8 requirement; the local self-test even asserts that hardcoded path exists (unconfirmed static analysis).
- Local docs claim self-tests passed, but the audit did not run them and found no upstream equivalent.

## Evidence

Local repository facts from the audit (not re-run):

- Local `scripts/check-sm61-ptx.sh` scans for the six patterns above with comment/string stripping and `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else` handling around `__CUDA_ARCH__`, and `--compile-ptx` compiles with `nvcc -ptx -arch=sm_61` and rejects `.target sm_80`, `cp.async`, and `mma.sync` in the PTX (unconfirmed static analysis).
- Local tests exist in `tests/test_check_sm61_ptx.sh` (reported as 7 test groups in local docs); they were not run by the audit.
- Existing upstream overlap (unconfirmed static analysis): `tools/check_isa_guard.py` checks linked binaries for wide x86 ISA instructions, `tools/check_cuda_spills.py` checks `cuobjdump` resource usage for stack/local memory, and the CI `backends.yml` sm_60/61 compile matrix compiles CUDA sources. None is a lexical sm_61 source scanner. Audit duplicate search found no duplicate issue.

## Reproduction status

Unconfirmed static analysis. Validation NOT RUN: this audit was read-only and ran no GPU, build, or test commands.

## Proposed behavior and scope request

- Add an opt-in tool only (suggested location: `tools/check_sm61_ptx.py` or `.sh`) with self-tests beside it.
- Replace the hardcoded nvcc path with portable discovery (for example `NVCC`/`CUDA_HOME`/`PATH`) and an explicit version policy. Please confirm: accept any CUDA 12.x, keep 12.8-only, and how should a missing toolkit behave (skip with a distinct exit code like existing checks, or fail)?
- Remove the machine-specific conda host compiler path or make it an explicit opt-in override.
- Do not change existing `tools/check` defaults or CI checks in the same PR; a separate PR can wire it into `tools/check` if maintainers want that after scope agreement.
- No engine code change; default path stays byte-identical; the tool only runs when invoked.

## Tradeoffs

- Overlaps existing CI sm_60/61 compile checks and `tools/check_cuda_spills.py`; the lexical scanner is a fast heuristic and can produce false positives or miss macro-generated code.
- Adds a new check script and tests to maintain; may be more useful as a local contributor tool than a CI gate.
- `--compile-ptx` depends on an installed CUDA 12 toolkit and cannot run without it.

## Validation

NOT RUN. Read-only audit; no build, self-test, or GPU command was run.
