#!/usr/bin/env python3
"""Minimal live smoke test for the optional DUNNO proxy (stdlib only).

Run the proxy with a small context for the compaction check:
  SM61_CTX=4096 SM61_COMPACT_LIMIT=2200 ./run.sh
Then:
  PROXY_URL=http://127.0.0.1:18891 MODEL_NAME=ornith python3 smoke.py

Checks:
  1. /health reports the generic minimal profile and the configured limit
  2. a tiny chat completion passes through
  3. reordered tool schemas produce the same prompt token count
  4. a 4K/2200 transcript compacts, then a second turn keeps the watermark
     and reuses the KV prefix (cached_tokens, timings.cache_n, or a clear
     wall-time drop when the backend does not report cache hits).
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

PROXY_URL = os.environ.get("PROXY_URL", "http://127.0.0.1:18891").rstrip("/")
MODEL = os.environ.get("MODEL_NAME", "ornith")
TIMEOUT = float(os.environ.get("SMOKE_TIMEOUT", "240"))
FAILS: list[str] = []


def call(path: str, payload: dict | None = None) -> tuple[int, dict, float]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        PROXY_URL + path,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            raw = resp.read()
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        status = exc.code
    except Exception as exc:  # noqa: BLE001 - report the actual transport error
        raise SystemExit(f"cannot reach {PROXY_URL}{path}: {exc}") from exc
    elapsed = time.monotonic() - t0
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        body = {"_raw": raw.decode("utf-8", "replace")}
    return status, body, elapsed


def check(name: str, ok: bool, detail: str = "") -> None:
    if ok:
        print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))
        FAILS.append(name)


def chat(messages: list[dict], **extra) -> tuple[int, dict, float]:
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 32,
        **extra,
    }
    return call("/v1/chat/completions", payload)


def main() -> int:
    print(f"[smoke] proxy={PROXY_URL} model={MODEL}")

    # 1. health
    status, health, _ = call("/health")
    check("health HTTP 200", status == 200, f"status={status}")
    if status != 200:
        return 1
    check("health service", health.get("service") == "dunno-proxy", str(health.get("service")))
    check(
        "health model profile",
        health.get("model_profile") in {"generic", "qwen4_moe", "inkling2"},
        str(health.get("model_profile")),
    )
    check("health minimal mode", bool(health.get("proxy_minimal_mode")) is True, str(health.get("proxy_minimal_mode")))
    compact_limit = int(health.get("context_compact_token_limit") or 0)
    print(f"[info] compact_limit={compact_limit} profile={health.get('profile')}")

    # 2. pass-through
    status, resp, _ = chat(
        [{"role": "user", "content": "Reply with the single word OK."}],
        max_tokens=64,
    )
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    content = msg.get("content") or msg.get("reasoning_content") or ""
    check("chat HTTP 200", status == 200, f"status={status}")
    check("chat non-empty content/reasoning", bool(content.strip()), repr(content[:80]))

    # 3. deterministic tool canonicalization: reordered schemas -> same prompt tokens
    tools_a = [
        {"type": "function", "function": {"name": "z_fn", "parameters": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "a_fn", "parameters": {"type": "object", "properties": {"y": {"type": "string"}, "x": {"type": "string"}}}}},
    ]
    tools_b = [
        {"type": "function", "function": {"name": "a_fn", "parameters": {"type": "object", "properties": {"x": {"type": "string"}, "y": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "z_fn", "parameters": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}}},
    ]
    ptoks = []
    for tools in (tools_a, tools_b):
        status, resp, _ = chat(
            [{"role": "user", "content": "Say OK without calling any tool."}],
            tools=tools,
            max_tokens=16,
        )
        check("tools HTTP 200", status == 200, f"status={status}")
        ptoks.append(int((resp.get("usage") or {}).get("prompt_tokens") or 0))
    check(
        "tools canonicalized (same prompt tokens)",
        ptoks[0] > 0 and ptoks[0] == ptoks[1],
        f"prompt_tokens={ptoks}",
    )

    # 4. compaction + watermark reuse
    if compact_limit <= 0 or compact_limit > 4000:
        print(
            f"[SKIP] compaction: compact_limit={compact_limit} > 4000; "
            "restart with SM61_CTX=4096 SM61_COMPACT_LIMIT=2200"
        )
    else:
        msgs: list[dict] = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Task: keep the canary token canary_9182."},
        ]
        # The proxy keeps the last 8 messages verbatim.  Keep those small so
        # the 4K/2200 test can actually fall below the limit; the older turns
        # are large and are the ones compaction is allowed to strip.
        for i in range(9):
            large = i < 5
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "R" * (1200 if large else 200),
                    "tool_calls": [
                        {
                            "id": f"c{i}",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command":"ls"}'},
                        }
                    ],
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": f"c{i}",
                    "content": f"LOG_{i}_" + ("X" * (3500 if large else 400)),
                }
            )
        msgs.append({"role": "user", "content": "Reply ONLY with the word READY."})

        status, r1, t1 = chat(msgs, max_tokens=32)
        meta1 = r1.get("dunno_meta") or {}
        pt1 = int((r1.get("usage") or {}).get("prompt_tokens") or 0)
        check("compaction turn1 HTTP 200", status == 200, f"status={status}")
        check("compaction turn1 compacted", meta1.get("compacted") is True, str(meta1))
        check(
            "compaction turn1 within tail allowance",
            pt1 > 0 and pt1 <= compact_limit + 512,
            f"prompt_tokens={pt1} limit={compact_limit}",
        )

        answer = ((r1.get("choices") or [{}])[0].get("message") or {}).get("content") or "READY"
        msgs2 = msgs + [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": "Reply ONLY with the word READY again."},
        ]
        status, r2, t2 = chat(msgs2, max_tokens=32)
        meta2 = r2.get("dunno_meta") or {}
        pt2 = int((r2.get("usage") or {}).get("prompt_tokens") or 0)
        usage2 = r2.get("usage") or {}
        cached = int((usage2.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        timings = r2.get("timings") or {}
        cache_n = int(timings.get("cache_n") or 0)
        check("compaction turn2 HTTP 200", status == 200, f"status={status}")
        check("compaction turn2 compacted", meta2.get("compacted") is True, str(meta2))
        check(
            "compaction watermark stable",
            pt2 > 0 and abs(pt2 - pt1) < 256,
            f"turn1={pt1} turn2={pt2}",
        )
        check(
            "KV prefix reused",
            cached > 0 or cache_n > 0 or t2 < 0.6 * t1,
            f"cached_tokens={cached} cache_n={cache_n} wall1={t1:.2f}s wall2={t2:.2f}s",
        )

    if FAILS:
        print(f"\n{len(FAILS)} smoke check(s) failed: {', '.join(FAILS)}")
        return 1
    print("\nALL SMOKE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
