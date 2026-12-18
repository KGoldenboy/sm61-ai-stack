# DS4 Gems Integration Guide (sm_61)

Four selected MIT-licensed ideas from `antirez/ds4` were ported as
stdlib-only tools and opt-in assets. No model weights were moved or changed,
and no existing engine or router behavior was changed by default.

Related files:

- `docs/DS4_PORT_CONTRACTS.md` - frozen schemas, CLI contracts, Wave 1 audit evidence
- `docs/DS4_PR1411_PR1421_SM61_AUDIT.md` - CUDA graph and Pascal audit
- `scripts/ds4_common.py` - shared constants and helpers (`NVCC_SM61`, path constants, JSONL append, VRAM helper)

Hardware invariants: GTX 1080 8 GB (`sm_61`), CUDA 12.8 at
`/home/arco/cuda-12.8/bin/nvcc` (never CUDA 13.x), i7-6700K 4C/4T, 31 GiB RAM.
Never run `stage_models_nvme.sh` unchanged; keep at least 40 GiB free on
`/mnt/ssd`.

## 1. Dir steering / control vectors

Files:

- `configs/steering/prompts_concise.json` - 30 concise vs verbose engineering pairs
- `configs/steering/prompts_direct.json` - 30 direct vs hedging pairs
- `scripts/steering-build-pairs.py` - strict JSON schema validation and one-line prompt emitter
- `scripts/run-steering-vector.sh` - `llama-cvector-generator` and `llama-server` wrapper

Usage:

```bash
# Validate pairs and emit prompt files
python3 scripts/steering-build-pairs.py \
  --in configs/steering/prompts_concise.json \
  --out-pos /tmp/pos.txt --out-neg /tmp/neg.txt

# Preview exact generator command and llama-server flags
bash scripts/run-steering-vector.sh \
  --model "$HOME/apps/koboldcpp/models/Aurum-2B-Q8_0.gguf" \
  --pairs configs/steering/prompts_concise.json \
  --out /tmp/concise.cvec.gguf --layers 10:30 --scale 0.5 --dry-run

# Real generation (requires a built llama-cvector-generator binary)
bash scripts/run-steering-vector.sh \
  --model <model.gguf> --pairs configs/steering/prompts_direct.json \
  --out /tmp/direct.cvec.gguf --layers 10:30 --scale 0.5
```

The wrapper resolves `llama-cvector-generator` from
`LLAMA_CVECTOR_GENERATOR`, then
`/home/arco/apps/llama.cpp-stock/build/bin/llama-cvector-generator`, then
`/home/arco/apps/llama-qwen4/build/bin/llama-cvector-generator`. It uses
`--method mean` for a deterministic sign and prints the colon-form flag
`--control-vector-scaled OUT.cvec.gguf:SCALE` plus
`--control-vector-layer-range A B`. Output paths inside the repository or
containing `:`/`,` are rejected; generated `.gguf` files stay out of Git.

Known limits (from local source audit):

- `llama-cvector-generator` captures only `l_out` tensors and aborts on
  qwen4exp models, which emit `ffn_out`/`l_last`. Qwen4 steering vectors cannot
  be generated with this tool.
- `--control-vector*` is parsed but has no effect in `llama-qwen4` (missing
  upstream PR #33786 `build_cvec` in qwen4exp). It works for qwen4exp only in
  `llama.cpp-stock` (`src/models/qwen4exp.cpp:568`).
- llama.cpp applies additive `y += scale * direction`; ds4 uses a projection
  update. Results are not expected to match ds4 verbosity sweeps.
- Current `llama-swap` routes for `qwen4`, `qwen4-128k`, and `extensa` launch
  Strata, PolyStrata, and Extensa, not llama-server. The steering flags apply
  only to llama-server launches.

In `--dry-run`, generated prompt files stay under `$TMPDIR` and the script
prints their directory, so the quoted generator command is directly runnable.
No model load and no `.gguf` output occur.

Live check status: `--dry-run` was verified with
`$HOME/apps/koboldcpp/models/Aurum-2B-Q8_0.gguf`. No generator binary is built
locally, so no vector was generated and no live steering A/B was run.

## 2. PLE page-cache audit and expert hotlists

Files:

- `scripts/ple-pagecache-audit.py` - Linux `mmap` + `mincore` residency probe
- `scripts/expert-hotlist-tool.py` - STRP, PolyStrata text, and EXWP0001 parser and hotlist exporter

Usage:

```bash
python3 scripts/ple-pagecache-audit.py \
  --file /mnt/ssd/qwen4-nvme/qwen4-engram-ple-iq4.gguf --json
python3 scripts/ple-pagecache-audit.py --file <path> --watch-sec 5

python3 scripts/expert-hotlist-tool.py \
  --profile /mnt/ssd/qwen4-nvme/obliteratus/expert-profile.bin \
  --format auto --vram-slots 2315

python3 scripts/expert-hotlist-tool.py \
  --profile /mnt/ssd/qwen4-nvme/obliteratus/poly-expert-profile.bin \
  --format auto --vram-slots 3233 --out-hotlist /tmp/poly-hotlist.json
```

`ple-pagecache-audit.py` maps chunks read-only and calls `mincore` without
reading mapped bytes, so it does not fault pages into RAM. It reports
`resident_mib`, `total_mib`, `resident_pct`, `MemAvailable`/`Cached` MiB, and
sets `warn=true` with `warning_reason=PAGE_CACHE_PRESSURE_WARN` when a PLE
file exceeds 2048 MiB resident.

`expert-hotlist-tool.py` auto-detects by bytes:

- `STRP` -> `strata`: little-endian header `magic/version/n_layers/n_expert/slots/n_ranked`, ranked `{uint16 layer, uint16 expert}` pairs, optional trailing `int32` inverse rank table. STRP has no routing counts, so coverage is rank-only `K/n_ranked`.
- `EXWP0001` -> `extensa`: 40,980-byte little-endian warm cache, `n_exp=10240`, `total_samples`, 10,240 float scores indexed `layer*256+expert`. Coverage is sum top-K positive scores over total positive scores.
- Plain ASCII 3-integer lines -> `polystrata`: `layer expert count`, layer 0..40, expert 0..255. Coverage is sum top-K counts over total counts. Layer 40 (MTP/draft) is included with a stderr warning.

`--out-hotlist FILE` writes atomic JSON
`{"format", "profile", "vram_slots", "layers"}`. This is the local schema; the
native ds4 loader consumes line-oriented text (`layer expert hits weight`),
not JSON. Profiles are read-only inputs: PolyStrata and Extensa rewrite their
profile files during serve/exit, so snapshot or expect changing values.

Live check results (2026-12-18):

- PLE file `qwen4-engram-ple-iq4.gguf`: total 10,986.57 MiB, resident 0.0 MiB
  (0.0 %), `MemAvailable` 23,524.14 MiB, `Cached` 17,549.00 MiB, `warn=false`.
- Pareto coverage at 2,315 / 3,233 slots:
  - Strata STRP (rank-only): 22.61 % / 31.57 %
  - PolyStrata (counts, 10,465 entries): 67.30 % / 75.96 %
  - Extensa (scores, 10,222 nonzero entries): 66.64 % / 77.04 %

## 3. KV prefix-cache trace proxy and report

Files:

- `scripts/kv-trace-proxy.py` - streaming stdlib reverse proxy with JSONL cache-decision logging
- `scripts/kv-trace-report.py` - Markdown summary from trace JSONL

Usage:

```bash
python3 scripts/kv-trace-proxy.py \
  --listen 127.0.0.1:8009 \
  --upstream http://127.0.0.1:8000 \
  --log /tmp/kv-trace.jsonl

python3 scripts/kv-trace-report.py /tmp/kv-trace.jsonl
```

Optional `--append-concise-suffix TAG` appends `TAG` to outgoing chat model
names when not already present. The proxy supports OpenAI
`/v1/chat/completions` and Anthropic `/v1/messages`, streaming and
non-streaming, and transparent pass-through for other paths such as
`/v1/models` and `/health`. SSE bytes are forwarded chunk-by-chunk with
immediate flush; the proxy only incrementally parses metrics from the stream.
It extracts backend `cached_tokens` (`usage.prompt_tokens_details.cached_tokens`,
Anthropic `cache_read_input_tokens`), `timings.prompt_ms`, and
`timings.predicted_per_second` when present.

Session key order: `x-session-id`, `x-conversation-id`, then first
`x-forwarded-for` address or peer address (`ip:...`). Traced
`memory_miss_reason` values: `cold_session`, `model_switched`,
`system_mutated`, `tools_changed`, `hit`, `history_truncated`,
`middle_edited`, `passthrough`. The proxy is opt-in: port 8009 is free and no
`llama-swap` config was modified.

Incoming chunked request bodies are decoded and forwarded with
`Content-Length`; unsupported transfer codings return HTTP 400. Metrics are
read only from top-level `usage`, top-level `timings`, and Anthropic
`message.usage` (no arbitrary nested recursion). Session state advances only
after a 2xx upstream response is fully delivered without a client disconnect
or stream read error, so retries after an upstream failure or disconnect
remain misses. Current `llama-swap.yaml.in` has no model suffix keys, so adding
a suffix requires corresponding route entries or a separate router.

Live smoke result: 3 sequential turns through a local mock upstream on
`127.0.0.1:8009` produced `cold_session=1`, `hit=1`, `system_mutated=1`.
33 Python unit tests (including upstream failure, chunked request, metric path,
and steering dry-run retention cases) and 25/25 PTX self-tests passed. No live
GPU engine or `llama-swap` was started.

## 4. sm_61 CUDA audit, PTX checker, and PR #1411 patch

Files:

- `docs/DS4_PR1411_PR1421_SM61_AUDIT.md` - full static audit
- `scripts/check-sm61-ptx.sh` - lexical preprocessor checker and PTX compile gate
- `tests/test_check_sm61_ptx.sh` - self-tests
- `patches/ds4-sm61/pr1411-gdn-cudagraph-mtp.patch` - opt-in Extensa patch artifact

Usage:

```bash
# Scan CUDA sources for unguarded Pascal-incompatible constructs
bash scripts/check-sm61-ptx.sh path/to/file.cu
bash scripts/check-sm61-ptx.sh path/to/dir

# Compile one translation unit to sm_61 PTX and reject forbidden tokens
bash scripts/check-sm61-ptx.sh --compile-ptx path/to/file.cu

# Validate the Extensa patch without modifying the engine tree
git -C /home/arco/apps/extensa apply --check \
  /home/arco/apps/sm61-ai-stack/patches/ds4-sm61/pr1411-gdn-cudagraph-mtp.patch
```

The checker requires CUDA 12.8 (`/home/arco/cuda-12.8/bin/nvcc` or an override
reporting release 12.8) and rejects CUDA 13.x. Scan mode reports unguarded
`cp.async`, `mma.sync`, `wmma::`, `__nv_bfloat16`, `L2::256B`, and
`ld.global.nc.L1::no_allocate`. `--compile-ptx` fails on nvcc errors or on
`.target sm_80`, `cp.async`, or `mma.sync` in generated PTX.

Checker limits: it does not expand Makefile macros such as
`DS4_CUDA_HAVE_MXF4`, so macro-gated MXFP4 `mma.sync`/`cp.async` lines in
`ds4_cuda.cu` are expected hits on an arch-limited sm_61 build. It also cannot
see C++ host selectors that launch arch-guarded empty kernels (the WMMA
indexer launch paths). Pair it with the full audit matrix, capability gates,
and a real CUDA 12.8 `sm_61` build.

PR #1411 adds no kernels and reuses existing Qwen4 decode graph capture; local
PolyStrata poly13/poly14 and Strata q4lite/split/q36 already capture GDN
layers under MTP verify. Extensa was the only gap: its GDN verify sub-block
in `Qwen4Engine::forward_chunk` runs eagerly while DFlash2 drafting is graphed.
The patch wraps only that sub-block with opt-in
`EXTENSA_MTP_GDN_GRAPH=1` (alias `SM61_MTP_GDN_GRAPH=1`), keyed by
`(gdn_idx, batch, branch_split)`, capped at 512 graph entries, with eager warm
pass, capture/replay, eager fallback, and graph cleanup in `release()`. Only
non-tree verify (`branch_split == 0`) is captured; tree Branch-B shapes stay
eager to bound cache cardinality and VRAM. The patch includes `<cstdlib>` for
`std::getenv` and stores `void*` matching `cuda_graph_exec_destroy(void*)`.
Default behavior is unchanged. Diagnostic env
`EXTENSA_MTP_GDN_GRAPH_PARITY=1` compares each newly captured graph against
eager on identical inputs bit-for-bit.

Built on 2026-12-18 with CUDA 12.8 `sm_61`: compile OK, unit suite 82 PASS /
3 SKIP. Live 4K/32K A/B (`--temp 0 --seed 42`, 256 tokens) ran with zero graph
fallbacks; graph-vs-eager GDN sub-block parity was 240/0 and 210/0 mismatches.
End-to-end greedy token streams still vary across separate runs because
Extensa's existing MoE `atomicAdd` accumulation order varies; baseline-vs-
baseline hashes differ, so end-to-end bit-exactness is blocked by pre-existing
engine nondeterminism, not graph replay. Mean decode tok/s was 37.06 -> 39.85
at 4K (+7.5 %, noisy) and 29.71 -> 28.02 at 32K (-5.7 %, noisy), prefill
neutral (-0.1 % / -0.3 %), peak VRAM 8,047 -> 8,085/8,087 MiB, resident
slots unchanged at 3,420/10,240. No clear speedup; keep opt-in/off by default.

PR #1421 findings: the new `ds4_mistral5_cuda.cuh` (Shortcut MoE, MXFP4, GDP)
is scalar FP32/FP4 compatible on sm_61; `ds4_mmq.cu` and `ds4_rocm.cu` scan
clean. `ds4_cuda.cu` has 7 checker hits: MXFP4-gated `mma.sync`/`cp.async`
(lines 14525, 14539, 14544, 14548, excluded when `DS4_CUDA_HAVE_MXF4` is not
defined for sm_61) and GPU BF16 cuBLAS path `__nv_bfloat16` uses (lines
29800, 29907, 29908). Runtime selectors for WMMA indexer kernels
(`ds4_cuda.cu:15812-15868`, `32837-32868`) need a capability gate or scalar
fallback before adopting Mistral 5 on Pascal. Synthetic PTX checks confirm
`__nv_bfloat16` conversion and `__syncwarp()` compile on sm_61, which does not
make BF16 cuBLAS GEMM work.

Status: Extensa compiled and passed unit tests, live graph activation, and
graph-vs-eager bitwise GDN sub-block parity. End-to-end `--temp 0 --seed 42`
cross-run parity is not achievable while Extensa's existing MoE `atomicAdd`
order varies between runs; performance A/B was CPU-noise dominated with no
clear gain and +38-40 MiB peak VRAM. Keep the patch opt-in/off by default
until a clean idle benchmark shows a benefit.

## 5. Verification and safety checks

- `python3 -m unittest discover -s tests -p "test_*.py" -v`: 33 tests passed.
- `bash tests/test_check_sm61_ptx.sh`: `PASS=25 FAIL=0`.
- `py_compile` and `bash -n` passed for all added scripts.
- `/mnt/ssd`: 167 GiB used, 50 GiB free; `/`: 496 GiB free.
- `/home/arco/apps/TTI/models`: 39 symlinks, 0 broken.
- GPU idle at 3 MiB VRAM.
- No model weights or `/mnt/ssd/qwen4-nvme` files were modified; no `.gguf`,
  `.bin`, or trace logs were created inside the repository.
