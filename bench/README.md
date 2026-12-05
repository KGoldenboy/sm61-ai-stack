# Benchmarks

Two files, two purposes:

| File | Contents |
|---|---|
| `results.metrics.jsonl` | 182 historical LLM runs, **metrics only** |
| `bench.py` / `vision.py` | optional harnesses, not required to run the stack |

## `results.metrics.jsonl`

Fields are a whitelist: `name`, `engine`, `model`, `args`/`cmd`, load time,
VRAM/RAM, prompt/gen tokens, prefill/decode tok/s, acceptance, timings.
All generated text, reasoning, CJK text, PIDs, raw logs and absolute personal
paths were removed. `$HOME` / `$LUKS_MOUNT` remain as placeholders.

The current, curated per-profile numbers are in
[`../All_benchmarks.md`](../All_benchmarks.md). The JSONL is the raw history
and includes legacy engines (`pascallama`, `ringloop`, `prism`, old `kobold`)
that are no longer part of the current stack.

## Running the optional harness

```bash
# LLM (legacy harness; expects llama-server/prism/kobold paths under $HOME/apps)
python3 bench/bench.py --help 2>/dev/null || python3 bench/bench.py

# Vision smoke test
python3 bench/vision.py --help 2>/dev/null || python3 bench/vision.py
```

The harnesses are not the source of truth and are not run automatically.
Do not commit `bench/last.log` or a raw `results.jsonl`; both are gitignored.
