#!/usr/bin/env python3
"""
bench_stage2_spec.py — single-arm Stage 2A micro-benchmark for sm61-ai-stack.
Pure Python 3 stdlib. Outputs sanitized metrics only: no prompts, no generated
text, no local paths, no PIDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import threading
import time
import urllib.request
from typing import Any


def build_code_refactor_prompt() -> str:
    """Deterministic ~1.4K-token realistic code-edit prompt (high verbatim reuse)."""
    funcs = []
    for i in range(1, 13):
        funcs.append(
            f"def process_record_{i:02d}(payload, strict=True):\n"
            f"    \"\"\"Validate and normalize telemetry record batch {i:02d}.\"\"\"\n"
            f"    if not isinstance(payload, dict):\n"
            f"        raise TypeError('payload must be a dict')\n"
            f"    out = {{'batch': {i}, 'status': 'ok', 'items': []}}\n"
            f"    for idx, entry in enumerate(payload.get('rows', [])):\n"
            f"        val = entry.get('value', 0.0)\n"
            f"        if strict and val < 0:\n"
            f"            raise ValueError(f'negative value at row {{idx}}')\n"
            f"        out['items'].append({{'idx': idx, 'scaled': round(float(val) * 1.25, 4)}})\n"
            f"    return out\n"
        )
    source = "\n".join(funcs)
    return (
        "Refactor ONLY functions process_record_01 through process_record_04 from the code below.\n"
        "Requirements:\n"
        "1. Keep exact function names, docstrings, keys, and logic.\n"
        "2. Add Python 3.11 type annotations (payload: dict[str, object], strict: bool = True) -> dict[str, object].\n"
        "3. Change the scale factor from 1.25 to 1.50.\n"
        "Output ONLY the refactored Python code for those 4 functions, no commentary.\n\n"
        f"```python\n{source}```"
    )


def build_fresh_prose_prompt() -> str:
    """Short non-repetitive technical prompt to check zero regression on fresh decode."""
    return (
        "Explain in 6 concise numbered bullet points how PCIe Gen3 x16 host-to-device DMA, "
        "GDDR5X decode bandwidth, and INT8 dp4a tensor-free quantization interact when "
        "running sparse Mixture-of-Experts models on an 8 GB Pascal GPU. Be precise and avoid fluff."
    )


PROMPTS: dict[str, str] = {
    "code_refactor": build_code_refactor_prompt(),
    "fresh_prose": build_fresh_prose_prompt(),
}


def query_gpu_sample() -> dict[str, int] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "temp_c": int(float(parts[0])),
            "sm_mhz": int(float(parts[1])),
            "vram_mib": int(float(parts[2])),
            "power_w": int(round(float(parts[3]))),
        }
    except Exception:
        return None


def wait_server_ready(base_url: str, timeout_s: int = 120) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = base_url.rstrip("/") + "/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Backend not ready at {health_url} within {timeout_s}s")


def run_streaming_prompt(
    base_url: str, model: str, prompt_text: str, max_tokens: int
) -> dict[str, Any]:
    payload = {
        "model": model,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": "Follow instructions concisely and accurately."},
            {"role": "user", "content": prompt_text},
        ],
    }

    samples: list[dict[str, int]] = []
    stop_evt = threading.Event()

    def sampler() -> None:
        while not stop_evt.is_set():
            s = query_gpu_sample()
            if s:
                samples.append(s)
            stop_evt.wait(0.25)

    t_thr = threading.Thread(target=sampler, daemon=True)
    t_thr.start()

    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    chunks: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    t0 = time.perf_counter()
    ttft_s: float | None = None

    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                if isinstance(ev.get("timings"), dict) and ev["timings"]:
                    timings = ev["timings"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if piece:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        chunks.append(piece)
    finally:
        stop_evt.set()
        t_thr.join(timeout=1.0)

    wall_s = time.perf_counter() - t0
    full_text = "".join(chunks)
    out_sha12 = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:12]

    comp_tok = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    prompt_tok = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    decode_s = max(wall_s - (ttft_s or 0.0), 1e-6)
    wall_tok_s = round(comp_tok / decode_s, 2) if comp_tok > 0 else 0.0

    pred_tps = round(float(timings["predicted_per_second"]), 2) if "predicted_per_second" in timings else wall_tok_s
    prompt_tps = round(float(timings["prompt_per_second"]), 1) if "prompt_per_second" in timings else None
    draft_n = timings.get("draft_n")
    draft_acc = timings.get("draft_n_accepted")
    draft_rate = (
        round(float(draft_acc) / float(draft_n), 3)
        if (isinstance(draft_n, (int, float)) and draft_n > 0 and isinstance(draft_acc, (int, float)))
        else None
    )

    gpu_summary = {}
    if samples:
        gpu_summary = {
            "start_temp_c": samples[0]["temp_c"],
            "peak_temp_c": max(s["temp_c"] for s in samples),
            "min_sm_mhz": min(s["sm_mhz"] for s in samples),
            "max_sm_mhz": max(s["sm_mhz"] for s in samples),
            "peak_vram_mib": max(s["vram_mib"] for s in samples),
            "peak_power_w": max(s["power_w"] for s in samples),
        }

    return {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "ttft_s": round(ttft_s, 3) if ttft_s is not None else None,
        "wall_s": round(wall_s, 3),
        "decode_tok_s": pred_tps,
        "wall_decode_tok_s": wall_tok_s,
        "prompt_tok_s": prompt_tps,
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_accept_rate": draft_rate,
        "output_sha256_12": out_sha12,
        "gpu": gpu_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2A speculation micro-bench (sanitized JSON)")
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default="ornith")
    ap.add_argument("--arm", required=True, help="Arm label: dflash | ngram | nodraft | ngram32k")
    ap.add_argument("--run-idx", type=int, required=True)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--prompts", default="code_refactor,fresh_prose")
    ap.add_argument("--out", required=True, help="Output JSON file path")
    args = ap.parse_args()

    wait_server_ready(args.base_url)

    # Tiny warmup to settle CUDA contexts and clock boost cleanly.
    _ = run_streaming_prompt(args.base_url, args.model, "Reply ONLY with OK.", max_tokens=8)

    results: dict[str, Any] = {
        "arm": args.arm,
        "run_idx": args.run_idx,
        "model": args.model,
        "ctx": args.ctx,
        "prompts": {},
    }

    for pname in [p.strip() for p in args.prompts.split(",") if p.strip()]:
        if pname not in PROMPTS:
            raise ValueError(f"Unknown prompt key: {pname}")
        m = run_streaming_prompt(args.base_url, args.model, PROMPTS[pname], args.max_tokens)
        results["prompts"][pname] = m
        print(
            f"[stage2A] run={args.run_idx} arm={args.arm:<8} prompt={pname:<13} "
            f"decode={m['decode_tok_s']:>5.1f} tok/s | ttft={m['ttft_s']}s | "
            f"draft_acc={m['draft_accept_rate']} | vram={m['gpu'].get('peak_vram_mib')}MiB | "
            f"T={m['gpu'].get('start_temp_c')}->{m['gpu'].get('peak_temp_c')}C | sha={m['output_sha256_12']}",
            flush=True,
        )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
