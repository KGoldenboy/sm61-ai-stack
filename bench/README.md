# Benchmarks

| File | Contents |
|---|---|
| `results.metrics.jsonl` | historical LLM runs, metrics only (182 rows before the 2026-12-10 sync) |
| `bench.py` / `vision.py` | optional harnesses, not required to run the stack |

The curated tables are in [`../All_benchmarks.md`](../All_benchmarks.md).
Method and x16 tagging: [`../docs/BENCH_METHOD.md`](../docs/BENCH_METHOD.md).

`results.metrics.jsonl` is a metrics whitelist: no generated text, prompts,
PIDs, raw logs, or personal paths. `$HOME`/`$LUKS_MOUNT` remain as placeholders.
The JSONL includes legacy engines (`pascallama`, `ringloop`, `prism`, old
`kobold`) that are no longer part of the current stack.

Run the optional harness:

```bash
python3 bench/bench.py --help 2>/dev/null || python3 bench/bench.py
python3 bench/vision.py --help 2>/dev/null || python3 bench/vision.py
```

The harnesses are not the source of truth and are not run automatically. Do not
commit `bench/last.log` or a raw `results.jsonl`; both are gitignored.
