#!/usr/bin/env python3
"""Summarize KV trace JSONL logs as Markdown tables (stdlib only)."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict

MISS_REASONS = {
    "cold_session",
    "model_switched",
    "system_mutated",
    "tools_changed",
    "hit",
    "history_truncated",
    "middle_edited",
    "passthrough",
}


def load_records(paths: list[str]) -> list[dict] | None:
    records = []
    for path in paths:
        try:
            handle = open(path, encoding="utf-8")
        except OSError as exc:
            print(f"kv-trace-report: cannot read {path}: {exc}", file=sys.stderr)
            return None
        with handle:
            for line_number, line in enumerate(handle, 1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except ValueError as exc:
                    print(f"kv-trace-report: {path}:{line_number}: invalid JSON: {exc}", file=sys.stderr)
                    return None
                if not isinstance(record, dict):
                    print(f"kv-trace-report: {path}:{line_number}: record is not a JSON object", file=sys.stderr)
                    return None
                reason = record.get("memory_miss_reason")
                if not isinstance(reason, str) or reason not in MISS_REASONS:
                    print(
                        f"kv-trace-report: {path}:{line_number}: missing or invalid memory_miss_reason",
                        file=sys.stderr,
                    )
                    return None
                records.append(record)
    if not records:
        print("kv-trace-report: no records found", file=sys.stderr)
        return None
    return records


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def numeric_values(records: list[dict], key: str) -> list[float]:
    return [float(record[key]) for record in records if is_number(record.get(key))]


def format_mean(values: list[float], digits: int = 2) -> str:
    return f"{(sum(values) / len(values)):.{digits}f}"


def summarize(records: list[dict]) -> str:
    total = len(records)
    hit_count = sum(1 for record in records if record.get("memory_miss_reason") == "hit")
    hit_rate = f"{(hit_count / total * 100.0):.2f}%" if total else "n/a"

    lines = ["# KV Trace Report", "", "## Summary", "", "| Metric | Value |", "| --- | --- |"]
    lines.append(f"| Total requests | {total} |")
    lines.append(f"| Hit count | {hit_count} |")
    lines.append(f"| Hit rate | {hit_rate} |")

    ratios = numeric_values(records, "prefix_hit_ratio")
    if ratios:
        lines.append(f"| Mean prefix_hit_ratio | {format_mean(ratios, 4)} |")

    latencies = numeric_values(records, "latency_ms")
    if latencies:
        lines.append(f"| Mean latency_ms | {format_mean(latencies, 2)} |")
        lines.append(f"| Max latency_ms | {max(latencies):.2f} |")

    cached = numeric_values(records, "cached_tokens")
    lines.append(f"| Records with cached_tokens | {len(cached)} |")

    prompt_ms = numeric_values(records, "prompt_ms")
    if prompt_ms:
        lines.append(f"| Mean prompt_ms | {format_mean(prompt_ms, 2)} |")

    predicted = numeric_values(records, "predicted_per_second")
    if predicted:
        lines.append(f"| Mean predicted_per_second | {format_mean(predicted, 2)} |")

    reason_counts = Counter(record.get("memory_miss_reason") for record in records)
    lines.extend(["", "## memory_miss_reason counts", "", "| memory_miss_reason | Count |", "| --- | --- |"])
    for reason, count in sorted(reason_counts.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {reason} | {count} |")

    by_model = defaultdict(list)
    for record in records:
        model = record.get("model")
        if not isinstance(model, str) or not model:
            model = "(none)"
        by_model[model].append(record)
    lines.extend(
        [
            "",
            "## Models",
            "",
            "| Model | Requests | Hits | Mean prefix_hit_ratio |",
            "| --- | --- | --- | --- |",
        ]
    )
    for model, rows in sorted(by_model.items(), key=lambda item: (-len(item[1]), item[0])):
        model_hits = sum(1 for row in rows if row.get("memory_miss_reason") == "hit")
        model_ratios = numeric_values(rows, "prefix_hit_ratio")
        ratio_text = format_mean(model_ratios, 4) if model_ratios else "n/a"
        lines.append(f"| {model} | {len(rows)} | {model_hits} | {ratio_text} |")

    by_session = defaultdict(list)
    for record in records:
        session = record.get("session_id")
        if not isinstance(session, str) or not session:
            session = "(none)"
        by_session[session].append(record)
    lines.extend(
        [
            "",
            "## Sessions",
            "",
            "| Session | Requests | Hits | Miss reasons |",
            "| --- | --- | --- | --- |",
        ]
    )
    for session, rows in sorted(by_session.items()):
        session_hits = sum(1 for row in rows if row.get("memory_miss_reason") == "hit")
        miss_counts = Counter(
            row.get("memory_miss_reason") for row in rows if row.get("memory_miss_reason") != "hit"
        )
        if miss_counts:
            miss_text = ", ".join(
                f"{reason}={count}" for reason, count in sorted(miss_counts.items(), key=lambda item: (-item[1], item[0]))
            )
        else:
            miss_text = "-"
        lines.append(f"| {session} | {len(rows)} | {session_hits} | {miss_text} |")

    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Summarize KV trace JSONL logs")
    parser.add_argument("logs", nargs="+", metavar="LOG", help="JSONL trace log path(s)")
    args = parser.parse_args(argv)
    records = load_records(args.logs)
    if records is None:
        return 1
    sys.stdout.write(summarize(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
