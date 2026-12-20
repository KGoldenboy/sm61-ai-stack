# [Docs] Fix contributor and benchmark links to PolyStrata

## Problem and result

Contributors who follow the PolyStrata contribution and benchmark docs are sent to `Niko1221/Strata` for PolyStrata issues, pull requests, issue forms and reports. The bot comment posted by `.github/scripts/item-check.js` also links its `CONTRIBUTING.md` reference to `Niko1221/Strata`.

After this patch, those contributor-facing links point to `simplexai-labs/PolyStrata`. The intentional upstream-core routing text in `.github/CONTRIBUTING.md` that says to send Strata core fixes to `Niko1221/Strata` first is unchanged. No engine or core file changes.

## Related discussion

None. This is an audit follow-up; the wrong-repo links were recorded in the PolyStrata audit. The separate benchmark report draft does not duplicate this fix.

## Approach

Replace the wrong repository URLs and copy-pasted wording in docs, issue forms and the item-check bot:

- `.github/CONTRIBUTING.md`: issue search, pull-request search and issue-form links.
- `.github/ISSUE_TEMPLATE/{benchmark,bug_report,config,feature_request,question}.yml`: contributor, benchmark, troubleshooting and issue links.
- `.github/scripts/item-check.js`: `CONTRIB` URL used in bot comments.
- `docs/COMMUNITY_BENCHMARKS.md`: fork/submit links and report-template `Strata commit` wording.
- `docs/BENCHMARK_PROTOCOL.md`: results-only PR target.
- `docs/MCP_SERVER.md` and `docs/STRIX_HALO.md`: `git clone` URL for the PolyStrata repository.

Intentional `Niko1221/Strata` references remain for upstream Strata core routing, project credit, release/feed hosting and historical benchmark provenance.

## Validation

**Passed:**
- `git apply --check 02-fix-wrong-repo-links.patch` at mirror HEAD `5f617bd2f6d64e2955c0dd748e4341b4f580cb02`: clean apply.
- On the patched tree: `python3 tools/check_links.py` -> `link check: 222 current pages, all local links resolve`.
- On the patched tree: `python3 -W ignore -m unittest tools/test_check_links.py -q` -> 4 tests, OK.
- On the patched tree: `node --test .github/scripts/item-check.test.js` -> 17 tests, 17 pass, 0 fail.

**Failed:**
none observed.

**Not run:**
CUDA, HIP, SYCL and Metal builds. This is a docs and bot-text change and touches no engine or core files. The 0-byte diff on the Strata project's core files is preserved.

## Limits

Release/feed URLs and upstream core routing that intentionally use `Niko1221/Strata` are left as-is. A maintainer should confirm no other hosted-doc link was meant to move in this pass.

Proposed commit title: `[Docs] fix contributor and benchmark links to PolyStrata`
