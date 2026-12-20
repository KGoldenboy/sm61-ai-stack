# Bench Plan: KV Prefix Hit Comparison for Reordered Nested Tool Keys

Goal: show that two requests with the same tools sorted by function name but
different nested key insertion order now produce identical serialized request
bytes, so they map to the same KV prefix. No measurements are claimed here.

## Offline stdlib check

This check runs on the patched mirror and needs no GPU or model.

Commands:

```sh
cd "$STACK/.upstream-cache/dunno-engine"
python3 -B -I proxy/test_dunno_proxy.py TestKVPrefixInvariance.test_151_canonicalize_tools_key_order_when_list_order_matches
python3 -B -I proxy/test_dunno_proxy.py TestKVPrefixInvariance.test_17_canonicalize_tools_and_historical_tool_args_and_json_repair
python3 -B -I proxy/test_dunno_proxy.py
```

Expected result: all tests pass. The new test confirms that a key-order-only
tools payload returns `changed == False` and that the canonical `parameters`
dicts serialize with sorted keys.

Direct byte comparison:

```sh
python3 -B -I - <<'PY'
import importlib.util, json, pathlib
spec = importlib.util.spec_from_file_location("dp", pathlib.Path("proxy/dunno_proxy.py"))
dp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dp)
a = {"model": "m", "tools": [
    {"type": "function", "function": {"name": "a_tool", "parameters": {"b": 1, "a": 2}}},
    {"type": "function", "function": {"name": "z_tool", "parameters": {"y": 1, "x": 2}}},
]}
b = {"model": "m", "tools": [
    {"type": "function", "function": {"name": "a_tool", "parameters": {"a": 2, "b": 1}}},
    {"type": "function", "function": {"name": "z_tool", "parameters": {"x": 2, "y": 1}}},
]}
ca, cha = dp.canonicalize_request(a)
cb, chb = dp.canonicalize_request(b)
sa = json.dumps(ca, separators=(",", ":"))
sb = json.dumps(cb, separators=(",", ":"))
print("changed", cha, chb)
print("equal", sa == sb)
assert sa == sb
PY
```

Expected result: both requests serialize to the same string and have the
same prompt token/KV prefix. The pre-patch code keeps the original nested
key order, so `sa != sb`.

## Live proxy plan

1. Start the DUNNO proxy in minimal mode against the local engine with a
   fixed `tools` list already sorted by function name.
2. Send request A with nested `parameters` keys in `b,a` / `y,x` order.
3. Send request B with the same content and nested keys in `a,b` / `x,y`
   order, reusing the same session.
4. Compare the proxy logs/health counters and engine telemetry for both
   requests. Expected: identical serialized upstream request bytes, equal
   prompt token counts, and a KV prefix hit for request B instead of a full
   prefill.
5. Record the exact proxy version, engine build, command lines, and counters
   from the live run separately. Do not invent numbers in the PR description.

Full live hardware and engine KV-cache checks are not run in this pack.
