# DUNNO Engine Audit — Scope B (`SM61-085`)

Live mirror: `.upstream-cache/dunno-engine` at HEAD `6323823d8fd3c90dbba56d0841fc599a3bcc8aa0` (`main`, shallow single commit `Add MITNC-1.0 license notice for new original contributions`). License: Apache-2.0 (`LICENSE`) plus MITNC-1.0 (`LICENSE-MITNC`, new original contributions from 2026-12-19). `CONTRIBUTING.md` = `NONE_AT_HEAD`; `AGENTS.md` = `NONE_AT_HEAD`.

`gh` live status: **LIVE_OK** on 2026-12-20 (authenticated `KGoldenboy`; PR/issue/search queries succeeded, no API error/rate limit). Open PR #11 (`proxy: live SSE delta passthrough in minimal mode`, base `2f7bcb8`) touches adjacent `handle_minimal_request`/`allow_loop_guard` hunks and gates live delta passthrough on `not allow_loop_guard`; it does not touch `canonicalize_request` lines 2063-2066. No matching PR/issue for tools canonicalization (`gh search prs/issues canonicalization` empty). Other PRs/issues unrelated.

## Local sidecar patches in `addons/dunno-proxy/scripts/prepare_sidecar.py`

| Patch | Local definition | HEAD evidence | Verdict |
|---|---|---|---|
| (a) deterministic `tools` JSON canonicalization | `CANON_OLD`/`CANON_NEW` at `prepare_sidecar.py:19-26`; applied unconditionally (`:52`) | `proxy/dunno_proxy.py:2063-2066` has `if canon_tools != tools: body = dict(body); body["tools"] = canon_tools; changed = True`. Python dict `==` ignores key order, so a tool list already sorted by function name but with unsorted nested keys (e.g., `parameters`) compares equal and the canonical copy is skipped; `json.dumps` preserves insertion order => KV prefix bust. | **PR_DIRECT** minimal upstream bugfix + unit test |
| (b) opt-in `LOOP_GUARD` in minimal mode | `LOOP_OLD = "allow_loop_guard=False,"` -> `LOOP_NEW = "allow_loop_guard=cfg.loop_guard,"` (`:28-29`), applied only with `--loop-guard` (`:54-56`) | `handle_minimal_request` docstring `proxy/dunno_proxy.py:9235-9239` explicitly disables proxy-side loop guard; calls at `:9288` and `:9305` hardcode `allow_loop_guard=False`. Config default `loop_guard=True` at `:912`, env `LOOP_GUARD` at `:1174`. | **DROP from upstream** (keep local sidecar opt-in) |

### Upstream engine guard vs proxy guard

- Engine answer-phase loop guard: `patches/0084-pgmd-and-answer-loop-guard.patch` (Zig `zig/src/core/lanes/long_loop.zig`, `stream.zig`; thresholds `answer_short_min_run=512`, `answer_warm_in=64`, `answer_long_min_repeat=1024`; stops generation with `s.reason = .stop`) and Metal `patches/metal/0003-...`. It operates at the engine token stream layer and does **not** supersede the Python SSE proxy loop guard (`upstream_stream_collect`, guards at `proxy/dunno_proxy.py:3683-3735,3852-3863`, retry at `:4006-4056`). But upstream minimal mode deliberately disables proxy intervention, and enabling `allow_loop_guard=cfg.loop_guard` (default true) conflicts with open PR #11's `live = on_delta if (on_delta is not None and not allow_loop_guard) else None`. So (b) is not an upstream bugfix; keep local.
- `MIN_P_BV_GUARD=1` is already upstream: config `:853-854` (`min_p_bv_guard: bool = True`, `bv_safe_top_k: int = 64`), env `:1117-1118`, `_guard_bv_sampling` `:5832-5901`, call in minimal handler `:9278`, health fields `:9570`, tests `test_dunno_proxy.py:5074-5138`. No local patch needed.
- Existing canonicalization test `test_17_canonicalize_tools_and_historical_tool_args_and_json_repair` (`proxy/test_dunno_proxy.py:583-599`) uses unsorted tool list order, so list sort changes `canon_tools != tools` and passes without covering the key-order-only equal-dict bug. Existing loop guard tests (`test_47`, `test_84`, `test_100`, `test_102`, `test_109`) are non-minimal config; minimal passthrough test `test_119` (`:4240-4322`) does not assert loop guard.

## Routing table

| ID | Target Repo | patch_target | disposition | Proposed PR/Issue slug | Priority | Dedup status | Blocker |
|---|---|---|---|---|---|---|---|
| `SM61-085` (a) canonicalization | `lotar/dunno-engine` | root | `PR_DIRECT` (one minimal PR: `proxy/dunno_proxy.py` + `proxy/test_dunno_proxy.py`) | `dunno-proxy-canonicalize-tools-key-order` | P1 | PASS: live `gh` PR #1-#11, issues #1-#10 + searches; no duplicate. PR #11 touches adjacent minimal-mode hunks only | Human submission only; no `CONTRIBUTING.md`/`AGENTS.md`; dual license notice Apache-2.0 + MITNC-1.0; rebase if PR #11 merges (same file, different hunk); local pin `2f7bcb8` shares identical target lines |
| `SM61-085` (b) minimal `LOOP_GUARD` | `lotar/dunno-engine` | root | `KEEP_LOCAL` (drop from upstream) | none | n/a | PASS (no duplicate); conflicts with open PR #11 live-delta gate | Upstream minimal mode intentionally disables proxy loop guard (`:9237-9239,9288,9305`); engine guard `0084`/Metal `0003` is a different layer; do not propose upstream |

Explicit exclusion: `SM61-086` (`run_with_dunno.sh`, `bootstrap.sh`, `run.sh`, local presets, smoke/wrapper scripts) stays `KEEP_LOCAL`; zero `sm61` wrapper paths or `SM61_*` env names in upstream PR.

## Minimal patch and test plan

Production diff in `proxy/dunno_proxy.py`:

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

Unit test in `proxy/test_dunno_proxy.py` after `test_17` (next free number `test_151`, avoiding PR #11's `test_139`-`test_150`): construct tools already sorted by function name `a_tool`, `z_tool` whose `parameters` dicts have keys inserted out of order (`b,a` and `y,x`); call `dp.canonicalize_request(body)`; assert `changed` is false, keys are sorted (`a,b` and `x,y`), `json.dumps` yields `{"a": 2, "b": 1}` / `{"x": 2, "y": 1}`, and function name order preserved. Fails pre-patch (`b,a` / `y,x`), passes post-patch.

Verification commands (stdlib only, run on patched mirror then `git checkout -- .` restore):

```sh
cd $STACK/.upstream-cache/dunno-engine
python3 -B -I proxy/test_dunno_proxy.py TestKVPrefixInvariance.test_151_canonicalize_tools_key_order_when_list_order_matches
python3 -B -I proxy/test_dunno_proxy.py TestKVPrefixInvariance.test_17_canonicalize_tools_and_historical_tool_args_and_json_repair
python3 -B -I proxy/test_dunno_proxy.py
```

No compiled artifacts, no GPU dependency. Submission note: record dual license Apache-2.0 + MITNC-1.0 and keep the human submitter responsible; no upstream write actions performed.
