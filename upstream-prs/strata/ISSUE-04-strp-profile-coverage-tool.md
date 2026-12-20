# [Other] Add opt-in STRP v1 expert profile coverage tool

> AI-prepared draft for maintainer scope discussion. The contributor must review and verify every claim before posting. No PR exists yet; this issue asks for scope agreement first.

## Problem

Users who inspect Strata STRP v1 expert profiles have no small standalone tool to parse an STRP file, report its shape and ranked-pair validity, and compute top-K slot coverage for a chosen number of VRAM slots. A local stack script (`scripts/expert-hotlist-tool.py`) parses STRP v1 and also supports PolyStrata text and Extensa EXWP0001 formats. Only the Strata STRP portion could have upstream value.

## Environment

- Strata HEAD inspected: `1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2` (version 0.2.35, engine 0.1.85).
- Local stack HEAD: `5dc725a21c2fc75cc5f48d5ca1b176d1d49bd237` (source inspection only).
- Tool type: Python standard library CPU utility. No GPU, build, or test run was performed in the audit.

## Reproduce

Local script interface (not executed during the read-only audit):

```sh
python3 scripts/expert-hotlist-tool.py --profile <profile> --vram-slots <N> --out-hotlist out.json
```

## Expected

An opt-in STRP v1 tool would validate the header, ranked pairs, optional inverse rank table, and malformed inputs, then print shape/coverage and optionally write a hotlist. It would not change engine behavior or the default path.

## Actual

- No standalone generic STRP coverage tool was found at upstream HEAD, but upstream already has STRP v1 parsing/verification and profile-writing tools (unconfirmed static analysis).
- The local tool bundles three formats (Strata STRP, PolyStrata ASCII text, Extensa EXWP0001) and a local JSON hotlist schema, so it cannot be submitted as-is without a split.
- Local profiles used for the reported coverage numbers are not checked into the repository; the audit did not re-run the tool.

## Evidence

Local repository facts from the audit (not re-run):

- Local `scripts/expert-hotlist-tool.py` parses STRP v1 (24-byte header, ranked `(layer, expert)` pairs, optional inverse rank table with consistency check), rejects truncated files, bad magic/version, zero shape, out-of-range pairs, duplicate pairs, and mismatched inverse tables; coverage is rank-only `K/n_ranked` (unconfirmed static analysis).
- Upstream overlap (unconfirmed static analysis): `terminal/tools/extract_qwen4_strp.py` extracts and verifies STRP v1 from `.strata` containers; `terminal/tools/qwen4_neutral_profile.py` writes STRP v1; `make_profile.py`/`make_profile_mix.py` manage profiles.
- Local `docs/DS4_GEMS_INTEGRATION.md:123-126` records 2026-12-18 coverage at 2,315 / 3,233 slots: Strata STRP (rank-only) 22.61% / 31.57%; PolyStrata 67.30% / 75.96%; Extensa 66.64% / 77.04%. These are quoted local doc values on local profiles not checked into the repo, not verified by the audit.
- Local tests exist in `tests/test_ple_hotlist.py` (15 tests for this tool and the PLE page-cache tool per local docs); the audit did not run them.
- Audit duplicate search found no duplicate (`hotlist` returned 0 results); partial overlap with existing STRP tools only.

## Reproduction status

Unconfirmed static analysis. Validation NOT RUN: this audit was read-only and ran no GPU, build, or test commands.

## Proposed behavior and scope request

- If maintainers want it: add one opt-in STRP-only tool (suggested location: `terminal/tools/profile_coverage.py` or similar) plus tests for malformed-file cases, inverse-table validation, and coverage output.
- Keep PolyStrata text parsing, Extensa EXWP0001 parsing, and the local JSON hotlist schema out of the upstream PR unless maintainers explicitly ask for them.
- No engine code change, no default change, no `tools/check` wiring; default path stays byte-identical.
- Please confirm whether this is useful given the overlap with `extract_qwen4_strp.py` / `qwen4_neutral_profile.py`, and whether the output should be human-readable only or a defined machine-readable format.

## Tradeoffs

- Partial overlap with existing upstream STRP tooling; maintainers may decide the remaining coverage calculation is too small to own.
- Rank-only STRP coverage has no routing counts, so the number is a rank fraction rather than a weighted hit-rate estimate.
- The local tool's multi-format support would have to be split and its local JSON schema dropped or specified separately.

## Validation

NOT RUN. Read-only audit; no build, test, or GPU command was run.
