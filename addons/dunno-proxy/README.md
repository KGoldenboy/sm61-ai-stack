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

## Integrated mode under `llama-swap` (recommended)

`scripts/run_with_dunno.sh` wraps one backend plus the DUNNO proxy as a single
`llama-swap` model process. It waits for the backend `/health` (or `/v1/models`)
to return HTTP 200 before starting the proxy, so the router only sees the model
as ready once the weights are loaded, and it cleans up both process groups on
`SIGTERM` to avoid orphan VRAM. It sets `SM61_IGNORE_DOTENV=1` so a local
`.env` cannot override the per-model context/window passed by the router.

The rendered `configs/llama-swap.yaml` exposes four ready-to-use profiles on
the single `:8000` router (real `GET /v1/models` and `/ui` from `llama-swap`):

| Model ID | Backend | Context / compact | Profile |
|---|---|---|---|
| `ornith-32k-dunno` | `ornith-32k` | 32768 / 26000 | `generic` |
| `ornith-64k-dunno` | `ornith-64k` | 65536 / 54000 | `generic` |
| `strata-dunno` | Strata 32K | 32768 / 26000 | `qwen4_moe` |
| `extensa-dunno` | Extensa 128K | 131072 / 108000 | `qwen4_moe` |

All four enable `SM61_LOOP_GUARD=1`. Start them with `./sm61 serve`, check
`./sm61 models`, or call `./sm61 chat ornith-64k-dunno "..."`. Keep the direct
entries without `-dunno` for raw benchmarks and for the Anthropic
`/v1/messages` endpoint.

Manual invocation example:

```bash
SM61_IGNORE_DOTENV=1 ./addons/dunno-proxy/run.sh --dry-run
./addons/dunno-proxy/scripts/run_with_dunno.sh \
  --proxy-port 18895 --ctx 65536 --compact-limit 54000 \
  --model-profile generic --model-name ornith-64k-dunno --loop-guard 1 \
  -- ./scripts/run_llama.sh ornith-64k --port __BACKEND_PORT__
```

## Modes

| Mode | Port | What it does |
|---|---:|---|
| `SM61_MODE=minimal` (default) | 18891 | one stream, compaction, tool/JSON repair, `<think>` split; upstream loop guard off |
| `SM61_MODE=consensus` | 18892 | serial `N=2`, sandboxed `run_python`, anti-repeat escape; doubles latency on a 1080 |
| `SM61_LOOP_GUARD=1` | same | patched minimal copy with the SSE loop guard enabled; opt-in |

`--profile mac-metal` is used as a **serial 1-slot profile**: it prevents the
proxy from opening multiple concurrent streams, which is what an 8 GB card
needs. It is not a statement about the host hardware.

## Presets

`SM61_PRESET` selects the safe context window and port without editing
`.env`:

| Preset | Port | `SM61_CTX` | `SM61_COMPACT_LIMIT` | Use |
|---|---:|---:|---:|---|
| `router16k` | 18891 | 16384 | 12000 | router with `ornith`/`twil`/`nanbeige` |
| `router32k` | 18891 | 32768 | 26000 | router with only >=32K models |
| `long64k` | 18895 | 65536 | 54000 | `ornith-64k` + Extensa 64K |
| `long128k` | 18895 | 131072 | 108000 | `ornith-128k` / Extensa 128K |

```bash
SM61_PRESET=router32k ./run.sh
SM61_PRESET=long64k MODEL_NAME=ornith-64k BACKEND_PORT=18080 ./run.sh
SM61_PRESET=long128k SM61_MODEL_PROFILE=qwen4_moe \
  MODEL_NAME=qwen4-35b-a3b BACKEND_PORT=8084 ./run.sh
```

A preset overrides `.env`/`env.example` for context, port and loop guard. It
does **not** set `SM61_MODEL_PROFILE`; choose `generic` for Ornith and
`qwen4_moe` for Strata/Extensa.

## Configuration

Copy `env.example` to `.env` and edit only what you need:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PROFILE` | `ornith` | `run_llama.sh` profile to start manually |
| `MODEL_NAME` | `ornith` | label sent to the proxy |
| `SM61_MODEL_PROFILE` | `generic` | `generic`, `qwen4_moe`, or `inkling2` |
| `BACKEND_PORT` | `18080` | direct `llama-server` port |
| `PROXY_HOST` | `127.0.0.1` | proxy bind address |
| `PROXY_PORT` | empty | optional alias overriding the selected mode's port |
| `SM61_PROXY_PORT_MINIMAL` | `18891` | minimal proxy port |
| `SM61_PROXY_PORT_CONSENSUS` | `18892` | consensus proxy port |
| `SM61_CTX` | `16384` | must match the backend `-c` |
| `SM61_COMPACT_LIMIT` | `12000` | compaction trigger; leave ~4K for generation |
| `SM61_BACKEND_MODEL` | empty | empty forwards the client `model`; set only for a fixed backend |
| `SM61_EFFORT_OVERRIDE` | `strip` | prevents `reasoning_effort` injection on llama-server |
| `SM61_IGNORE_DOTENV` | `0` | set to `1` to ignore `.env` and use only `env.example` + caller env (used under `llama-swap`) |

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

Note: `GET /v1/models` on the proxy returns its own synthetic list (the
`--backend-name` label), not the router's full model list. Clients that
auto-discover models should read `:8000/v1/models` directly or set model IDs
manually.

## Stage 2 benchmark

The speculative-decoding comparison is opt-in and sequential (one GPU engine at
a time):

```bash
cd addons/dunno-proxy
./bench/run_stage2.sh
```

It runs `ornith` in the symmetric order `dflash -> ngram -> nodraft -> nodraft
-> ngram -> dflash`, then a 32K `ngram` VRAM probe. Results are sanitized JSON
under `.runtime/stage2_*` (gitignored): no prompts, generated text, local
paths, or PIDs. The thermal gate is `<= 50 C` at start and `nvidia-fan-set 75`
when available; `scripts/check_gpu_free.sh` still enforces one heavy engine.

For a Qwen4 smoke, start one engine (Strata `:8080` or Extensa `:8084`) and:

```bash
SM61_MODEL_PROFILE=qwen4_moe MODEL_NAME=Qwen4-35B-A3B-uncensored-IQ4_XS \
BACKEND_PORT=8080 SM61_CTX=4096 SM61_COMPACT_LIMIT=2200 PROXY_PORT=18893 ./run.sh
PROXY_URL=http://127.0.0.1:18893 MODEL_NAME=Qwen4-35B-A3B-uncensored-IQ4_XS python3 smoke.py
```

## What this add-on does not do

- It does not modify `scripts/run_llama.sh` or any engine source; it only adds
  opt-in `*-dunno` profiles to the `llama-swap` template.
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

## Stage 2 results (2026-12-11, one-run provisional)

Thermal A/B/C/C/B/A on `ornith`, 16K, `temperature=0`, `top_k=1`, `seed=42`,
`enable_thinking=false`, starts <= 50 C, fan 75 %. Values are medians of the
two symmetric runs; no raw prompts or generated text are stored.

| Arm | `code_refactor` decode | `fresh_prose` decode | Draft accept | Peak VRAM |
|---|---:|---:|---:|---:|
| `dflash` (default, 731 MiB file) | **72.29 tok/s** | **37.16 tok/s** | 0.979 | 7,253 MiB |
| `ngram-mod` (no drafter) | **85.69 tok/s** | 35.98 tok/s | 0.749 | 5,045 MiB |
| `nodraft` (floor) | 35.42 tok/s | 36.19 tok/s | - | 5,045 MiB |
| `ngram-mod`, 32K probe | **86.67 tok/s** | - | 0.749 | **5,397 MiB** |

Reading:

- `ngram-mod` is **+18.5 %** on the copy-heavy code edit and **2.42x** the
  no-draft floor, with **0 MiB** of drafter.
- It is **-3.2 %** on fresh prose. That is small but not a free win, so
  `ornith` keeps DFlash as the default; `ornith-32k` is now an opt-in profile.
- The 32K probe stays at **5,397 MiB**. Dropping the drafter frees **2,208 MiB**
  of measured VRAM at 16K (`7,253 -> 5,045 MiB`), not just the 731 MiB file
  (the rest is its KV/scratch), which is what unlocks 32K on the 8 GB card.
- SHA-256 of the emitted text matched across `dflash`, `ngram` and `nodraft`
  for `code_refactor` (`0e1f10c6bb72`), and `ngram`/`nodraft` matched for
  `fresh_prose` (`9c75695a0398`). `dflash` differed on prose
  (`efcb0d5c2003`), which is expected from floating-point reordering in the
  batched verify path.

### Stage 2A long-context probe

Same `ornith` + `ngram-mod`, no drafter, `code_refactor`, one run per context:

| Context | Decode | TTFT | Peak VRAM |
|---:|---:|---:|---:|
| 64K | **86.8 tok/s** | 2.666 s | **6,101 MiB** |
| 128K | **86.8 tok/s** | 2.665 s | **7,509 MiB** (~683 MiB margin) |

Both fit in 8 GiB. Profiles `ornith-64k` and `ornith-128k` are now in
`run_llama.sh` and the `llama-swap` template. The 128K profile is opt-in and
should be treated as the tighter one under a desktop compositor. Re-run the
probe with `bench/probe_ornith_longctx.sh`.

### Stage 2B — Qwen4 Strata smoke

`SM61_MODEL_PROFILE=qwen4_moe` in front of Strata `:8080`
(`Qwen4-35B-A3B-uncensored-IQ4_XS`), 4K/2200:

| Check | Result |
|---|---|
| Compaction turns | prompt **2,255 -> 2,276** tokens, `compacted=true` both |
| KV reuse | `cached_tokens=2,251`; wall **5.48 s -> 1.48 s** |
| Smoke | all checks pass (profile assertion accepts `qwen4_moe`) |

### Stage 2C — Extensa smoke (32K and 128K)

`SM61_MODEL_PROFILE=qwen4_moe` in front of Extensa `:8084`, model
`qwen4-35b-a3b`, proxy 4K/2200. Validated at backend **32K** and at backend
**128K** (`CTX=131072`); the 128K run is a context/startup smoke, not a full
108K compaction run.

| Backend ctx | Compaction turns | KV reuse | Wall |
|---:|---|---|---|
| 32K | **2,255 -> 2,276** | `cached_tokens=2,255` | **12.33 s -> 2.05 s** |
| 128K | **2,255 -> 2,276** | `cached_tokens=2,255` | **12.10 s -> 1.79 s** |

All smoke checks pass in both cases.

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
- Pin: `2f7bcb8de6b3625740947993c08d28fb73c8cdc4` (`v1.0.2` + upstream PRs `#7`/`#9`)
- Sidecar patches: `scripts/prepare_sidecar.py` (tools canonicalization
  always; minimal loop guard with `--loop-guard`)
- License: Apache-2.0 (see the upstream `LICENSE`; the root `NOTICE` has the
  attribution).
- No upstream source is committed. `vendor/` and `.runtime/` are ignored.

## Cleanup

```bash
rm -rf vendor .runtime .env
```
