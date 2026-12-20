# PR Draft: Deterministically canonicalize `tools` when list order already matches

- Target repo: `lotar/dunno-engine`
- Base SHA: `6323823d8fd3c90dbba56d0841fc599a3bcc8aa0` (`main`)
- Disposition: `PR_DIRECT` (P1)
- Inventory ID: `SM61-085`
- Patch file: `upstream-prs-v2/dunno-engine/01-canonicalize-tools-key-order.patch`
- Submission mode: human-only submission (no automated upstream write actions).

## Problem

`canonicalize_request()` builds a recursively key-sorted copy of `tools` with
`_canon_obj()` and sorts the tool list by function name. At base HEAD,
`proxy/dunno_proxy.py:2063-2066` only assigns that canonical copy when:

```python
if canon_tools != tools:
    body = dict(body)
    body["tools"] = canon_tools
    changed = True
```

Python dict equality ignores key order. If `tools` is already sorted by
function name but any nested dict (for example `function.parameters`) has keys
inserted out of order, `canon_tools == tools` is true. The canonical copy is
then skipped, and `json.dumps` preserves insertion order. Two requests that
differ only in nested key order therefore serialize to different request
bodies and can tokenize differently. That breaks KV-prefix reuse and causes
unnecessary prompt-cache misses.

## Minimal change

Always copy the request body and assign the canonical tool list. Set the
`changed` flag only when the canonical list is semantically different. The
sole caller `run_chat_resilient` at `proxy/dunno_proxy.py:9434` does
`body, _ = canonicalize_request(body)` and uses the returned `body` for all
downstream handlers regardless of `changed`, so key-order-only fixes
propagate even when `changed` stays `False` (verified at base HEAD).

```diff
@@ -2063,4 +2063,4 @@ def canonicalize_request(body: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
-        if canon_tools != tools:
-            body = dict(body)
-            body["tools"] = canon_tools
-            changed = True
+        body = dict(body)
+        body["tools"] = canon_tools
+        if canon_tools != tools:
+            changed = True
```

Files touched:

- `proxy/dunno_proxy.py`: lines 2063-2066 at base HEAD.
- `proxy/test_dunno_proxy.py`: add `TestKVPrefixInvariance.test_151_canonicalize_tools_key_order_when_list_order_matches` after `test_17_canonicalize_tools_and_historical_tool_args_and_json_repair` (line 583).

## Unit test

The new test uses tools already in sorted function-name order (`a_tool`,
`z_tool`) with out-of-order nested `parameters` keys (`b,a` and `y,x`). It
asserts:

- `changed` is `False` (no semantic change to the request).
- Tool function-name order is preserved.
- `parameters` dict key order is sorted (`a,b` and `x,y`).
- `json.dumps` yields `{"a": 2, "b": 1}` and `{"x": 2, "y": 1}`.

The test fails on the unpatched code because the original `parameters`
insertion order is retained.

## Validation

Environment: stdlib-only Python 3.14 on Linux. The patch was applied to a
temporary working copy of the shallow mirror at base SHA and then restored.

Commands and exact results on the patched tree:

```sh
cd "$STACK/.upstream-cache/dunno-engine"
python3 -B -I proxy/test_dunno_proxy.py TestKVPrefixInvariance.test_151_canonicalize_tools_key_order_when_list_order_matches
```

```text
Ran 1 test in 0.000s

OK
```

```sh
python3 -B -I proxy/test_dunno_proxy.py TestKVPrefixInvariance.test_17_canonicalize_tools_and_historical_tool_args_and_json_repair
```

```text
Ran 1 test in 0.000s

OK
```

```sh
python3 -B -I proxy/test_dunno_proxy.py
```

```text
Ran 140 tests in 12.373s

OK
```

Patch apply check on the clean mirror:

```sh
git -C "$STACK/.upstream-cache/dunno-engine" apply --check "$STACK/upstream-prs-v2/dunno-engine/01-canonicalize-tools-key-order.patch"
```

Result: exit code 0. Mirror status after restore: clean.

Not run: live engine/proxy hardware runs, GPU inference, and live KV-prefix
hit measurements. This change only affects deterministic request
canonicalization and is covered by the stdlib proxy tests above.

## Scope and dropped local changes

This PR contains only the `tools` canonicalization fix and its unit test.
No local wrapper scripts, bootstrap scripts, presets, or `SM61_*` environment
variables are included.

Minimal-mode `LOOP_GUARD` is intentionally not proposed upstream. Upstream
`handle_minimal_request` at `proxy/dunno_proxy.py:9228-9239` deliberately
disables the proxy-side loop guard and hardcodes `allow_loop_guard=False`
at lines 9288 and 9305. Open PR #11 (`proxy: live SSE delta passthrough in
minimal mode`) gates live delta passthrough on `not allow_loop_guard`, so
enabling the proxy loop guard in minimal mode would conflict with that PR.
Keep the local opt-in sidecar `--loop-guard` patch local.

The upstream engine answer-phase loop guard is a different layer. It lives in
the Zig engine and Metal patches and stops generation at the token-stream
level. It does not supersede the Python SSE proxy guard, and it does not
change the decision above.

## Submission notes

- No `CONTRIBUTING.md` or `AGENTS.md` exists at base HEAD.
- License notice: the repository has dual license files. `LICENSE` is
  Apache-2.0 for existing upstream components. `LICENSE-MITNC` is
  MITNC-1.0 (MIT + NO CLAUDE) for new original contributions from
  2026-12-19. Record this mixed license notice in the PR description and
  keep the licensing terms of both files intact.
- Commit footer rule: standard. Do not add AI co-author trailers. The human
  submitter is the sole responsible author.
- Caller propagation check: `run_chat_resilient` (`proxy/dunno_proxy.py:9434`)
  assigns `body, _ = canonicalize_request(body)` and passes the returned
  object to direct/minimal/agent handlers, so the canonicalized tools are
  used even when `changed == False`.
- Deduplication: live checks found no existing PR or issue for this fix.
  Open PR #11 touches adjacent minimal-mode hunks in the same file, so rebase
  this patch if PR #11 merges first. Hunk conflict watch applies.
