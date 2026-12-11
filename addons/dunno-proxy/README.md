# DUNNO proxy add-on (optional)

A small, CPU-only sidecar that puts the upstream
[DUNNO Engine](https://github.com/lotar/dunno-engine) minimal proxy in front of
one OpenAI-compatible backend. It is designed for the 8 GB GTX 1080
(`sm_61`) stack, where long agent sessions are dominated by prefill and KV
cache invalidation.

- **KV-prefix-preserving context compaction** at a fixed watermark, with live
  `usage.prompt_tokens` calibration.
- **Deterministic tool canonicalization** and tool-call JSON repair.
- **`<think>` splitting** when the backend does not return reasoning
  separately.
- **Optional SSE loop guard** (patched minimal mode, opt-in only).
- **No GPU memory**: the proxy is a Python process; the model stays in the
  existing engine.

The add-on always runs a **local sidecar copy** of the pinned proxy with one
deterministic-canonicalization fix: upstream skips replacing `tools` when the
input already compares equal as a dict, so two key orders could tokenize
differently and bust the KV prefix. The fix always installs the sorted copy.
The loop guard is a second, opt-in patch. The vendored upstream source is never
modified.

The proxy does not start, stop, or reconfigure any model. It reads the
existing OpenAI API and forwards requests to it.

## Requirements

- Python 3.10+ (stdlib only; no pip install).
- `git` and `curl`.
- One OpenAI-compatible backend, for example:
  - `./scripts/run_llama.sh ornith --port 18080 --ctx 16384`
  - or `llama-swap` on `127.0.0.1:8000`.
- About 50 MB of disk for the pinned upstream clone.

## Quick start (Stage 1 target: `ornith`)

From the repository root:

```bash
./scripts/run_llama.sh ornith --port 18080 --ctx 16384
```

In a second terminal:

```bash
cd addons/dunno-proxy
./bootstrap.sh                 # clone + pin DUNNO
cp env.example .env            # optional; defaults already target ornith
./run.sh                       # minimal mode on 127.0.0.1:18891
```

In a third terminal:

```bash
cd addons/dunno-proxy
python3 smoke.py
```

For the compaction check, restart the proxy with a deliberately small window:

```bash
SM61_CTX=4096 SM61_COMPACT_LIMIT=2200 ./run.sh
python3 smoke.py
```

Then use `http://127.0.0.1:18891/v1` as the OpenAI base URL.

## Modes

| Mode | Port | What it does |
|---|---:|---|
| `SM61_MODE=minimal` (default) | 18891 | one stream, compaction, tool/JSON repair, `<think>` split; upstream loop guard off |
| `SM61_MODE=consensus` | 18892 | serial `N=2`, sandboxed `run_python`, anti-repeat escape; doubles latency on a 1080 |
| `SM61_LOOP_GUARD=1` | same | patched minimal copy with the SSE loop guard enabled; opt-in |

`--profile mac-metal` is used as a **serial 1-slot profile**: it prevents the
proxy from opening multiple concurrent streams, which is what an 8 GB card
needs. It is not a statement about the host hardware.

## Configuration

Copy `env.example` to `.env` and edit only what you need:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PROFILE` | `ornith` | `run_llama.sh` profile to start manually |
| `MODEL_NAME` | `ornith` | label sent to the proxy |
| `BACKEND_PORT` | `18080` | direct `llama-server` port |
| `SM61_PROXY_PORT_MINIMAL` | `18891` | minimal proxy port |
| `SM61_PROXY_PORT_CONSENSUS` | `18892` | consensus proxy port |
| `SM61_CTX` | `16384` | must match the backend `-c` |
| `SM61_COMPACT_LIMIT` | `12000` | compaction trigger; leave ~4K for generation |
| `SM61_BACKEND_MODEL` | empty | empty forwards the client `model`; set only for a fixed backend |
| `SM61_EFFORT_OVERRIDE` | `strip` | prevents `reasoning_effort` injection on llama-server |

## Stage 1.5: one proxy in front of `llama-swap`

The upstream proxy forwards the client's `model` field when `--backend-model`
is omitted (see `handle_minimal_request`: `req["model"] = cfg.backend_model or
base_model`). This add-on keeps `SM61_BACKEND_MODEL` empty by default, so it
can front `llama-swap` on `127.0.0.1:8000` and let the router pick the
model.

Set `BACKEND_PORT=8000` and keep `SM61_BACKEND_MODEL` empty. The compaction
window is still a single value: it must be conservative enough for the
smallest model in the router, or run a separate proxy per long-context engine.
For a direct Strata/Extensa endpoint, set `BACKEND_PORT` accordingly and use
`--model-profile qwen4_moe` (not exposed by `run.sh` yet; add it only after
the direct `llama-server` path is measured).

Live-tested on 2026-12-11: proxy on `:18894` in front of `llama-swap` on
`:8000`, with `--backend-name ornith` and `SM61_BACKEND_MODEL` empty. A request
with `model: minicpm5` made the router load `minicpm5`, proving that the
client's model field is forwarded rather than pinned to the proxy label.

## What this add-on does not do

- It does not modify `scripts/run_llama.sh`, `configs/llama-swap.yaml.in`, or
  any engine source.
- It does not make the three C++ headers from the original DUNNO analysis.
  `suffix_lookup` is unnecessary for `llama-server` because native
  `--spec-type ngram-mod` already exists; `nvme_kv_io` and
  `adaptive_think` need engine-specific integration and are deferred.
- It does not guarantee `cached_tokens` in `usage`. Some `llama-server`
  builds report the hit in `timings.cache_n` instead; `smoke.py` accepts
  either, or a clear wall-time drop.

## Local validation (2026-12-11)

GTX 1080 8 GB, driver 580, `ornith` (Qwen3.5 9B IQ4_XS + DFlash), 16K
`q8_0` KV, one slot. This is a local smoke run, not a published benchmark.

| Check | Result |
|---|---|
| Direct vs proxy, same 5,369-token prompt, 64 tokens | median **1.252 s vs 1.251 s** (~0 % overhead, warm prefix) |
| First cold prefill (direct) | **9.03 s** for 5,369 prompt tokens |
| 4K/2200 compaction, 9-pair transcript | turn 1 **2,292** prompt tokens, turn 2 **2,315**; `compacted=true` both turns |
| KV prefix reuse | `cached_tokens=2,288`; wall **3.69 s -> 0.76 s** |
| Upstream unit tests (4 selected) | **4/4 pass** in 0.12 s |
| Patched loop guard | proxy starts, full smoke passes; loop-abort stress not run |
| `llama-swap` forwarding | `model: minicpm5` loaded `minicpm5` while proxy label stayed `ornith` |

The 2.3K floor is expected: the proxy deliberately keeps the system/task
messages and the last 8 messages verbatim, so this is not a hard 2200-token
cap. The watermark is stable across turns, which is the property the KV cache
needs.

## Verification

```bash
cd addons/dunno-proxy
./bootstrap.sh --dry-run
bash -n bootstrap.sh run.sh
python3 -m py_compile smoke.py scripts/prepare_sidecar.py
python3 smoke.py
```

The add-on is intentionally outside `scripts/verify.sh`; it is opt-in and
must not start a model during a normal stack check.

## Upstream pin and license

- Source: `https://github.com/lotar/dunno-engine`
- Pin: `dab1208b3d517b212a08603a6dc5857da0615461`
- Sidecar patches: `scripts/prepare_sidecar.py` (tools canonicalization
  always; minimal loop guard with `--loop-guard`)
- License: Apache-2.0 (see the upstream `LICENSE`; the root `NOTICE` has the
  attribution).
- No upstream source is committed. `vendor/` and `.runtime/` are ignored.

## Cleanup

```bash
rm -rf vendor .runtime .env
```
