# [Other] Add opt-in PLE page-cache residency audit tool

> AI-prepared draft for maintainer scope discussion. The contributor must review and verify every claim before posting. No PR exists yet; this issue asks for scope agreement first.

## Problem

When a PLE file is memory-mapped from disk, users have no simple in-tree way to check whether its pages are resident in the Linux page cache without reading the file bytes and perturbing the cache. A local stack script (`scripts/ple-pagecache-audit.py`) uses read-only `mmap` plus `mincore` to report resident bytes and warns when a PLE-named file exceeds a 2 GiB residency threshold. It is not upstream.

## Environment

- Strata HEAD inspected: `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2` (version 0.2.35, engine 0.1.85).
- Local stack HEAD: `5dc725a21c2fc75cc5f48d5ca1b176d1d49bd237` (source inspection only).
- Platform contract: Linux only, using ctypes `mmap`/`mincore` and `/proc/meminfo`. No Windows or macOS portability is claimed.
- No GPU, build, or test run was performed in the audit.

## Reproduce

Local script interface (not executed during the read-only audit):

```sh
python3 scripts/ple-pagecache-audit.py --file <path> --json
python3 scripts/ple-pagecache-audit.py --file <path> --watch-sec 5
```

## Expected

An opt-in diagnostics tool would report resident/total MiB, resident percentage, `MemAvailable`/`Cached` from `/proc/meminfo`, and a warning flag/reason for high PLE page-cache residency, with JSON and human output and a watch mode.

## Actual

- No equivalent PLE page-cache residency probe was found at upstream HEAD (unconfirmed static analysis).
- The local tool is Linux-only and has tests in the local stack (`tests/test_ple_hotlist.py`), but it is not upstream.
- Local docs report one live check on a PLE file, but the audit did not run it.

## Evidence

Local repository facts from the audit (not re-run):

- Local `scripts/ple-pagecache-audit.py` maps 64 MiB read-only chunks, calls `mincore` without reading bytes, sums resident pages, and emits a JSON/human report. Warning logic triggers `PAGE_CACHE_PRESSURE_WARN` when the file basename matches `(^|[-_.])ple([-_.]|$)` (case-insensitive) and resident bytes exceed 2048 MiB (unconfirmed static analysis).
- Local `docs/DS4_GEMS_INTEGRATION.md:119-126` records a 2026-12-18 local check on `qwen4-engram-ple-iq4.gguf`: total 10,986.57 MiB, resident 0.0 MiB (0.0%), MemAvailable 23,524.14 MiB, Cached 17,549.00 MiB, `warn=false`. These are quoted local doc values, not verified by the audit.
- Upstream has PLE options and docs but no equivalent residency probe (unconfirmed static analysis). Audit duplicate search found no duplicate; related open issue #756 (PolyStrata: `--ple-direct` reader counts appear only in the exit summary) is PLE observability context, not the same fix.

## Reproduction status

Unconfirmed static analysis. Validation NOT RUN: this audit was read-only and ran no GPU, build, or test commands.

## Proposed behavior and scope request

- Add an opt-in diagnostics tool only (suggested location: `terminal/tools/ple_pagecache_audit.py`) plus tests (`terminal/tools/test_ple_pagecache_audit.py`).
- Tests: JSON schema, warning threshold/filename logic, chunked probe, missing/zero-size files, and `mincore` no-fault behavior where testable.
- Document the Linux-only `mincore` contract; do not claim Windows/macOS support. `mincore` can raise `OSError` (for example `ENOMEM`) on exotic filesystems; this is reported as an error, not hidden.
- No engine code change, no default change, and no `tools/check` wiring. Default path stays byte-identical; the tool only runs when invoked.
- Please confirm whether this diagnostics tool fits Strata, or whether maintainers prefer it to remain a local/community script. If accepted, should the 2048 MiB threshold and PLE basename regex be configurable flags or fixed defaults?

## Tradeoffs

- Linux-only implementation via ctypes and `/proc/meminfo`; no cross-platform path.
- The 2048 MiB warning threshold and basename pattern are heuristics, not measured universal limits.
- Adds a small maintenance surface for a diagnostics-only tool that does not affect engine behavior.

## Validation

NOT RUN. Read-only audit; no build, test, or GPU command was run.
