# DS4 -> sm61 Port Contracts

Frozen contracts shared by Wave 2 scopes. Implementations must match these
schemas exactly; never read or write model weights.

## Hardware invariants

- GPU: NVIDIA GTX 1080 8 GB, `sm_61` Pascal. No Tensor Cores, no BF16, no
  `cp.async`, no WMMA, no `sm_80+` instructions.
- CUDA compiler: `/home/arco/cuda-12.8/bin/nvcc` only (`V12.8.61`). Never use
  `/opt/cuda` (CUDA 13.1 dropped `sm_61`).
- CPU: Intel i7-6700K, 4 cores / 4 threads, AVX2, no AVX-512, 31 GiB RAM.
- `/mnt/ssd` is non-LUKS and must keep at least 40 GiB free.
- `/mnt/ssd/qwen4-nvme/qwen4-engram-ple-iq4.gguf` is the shared PLE table.
- `scripts/ds4_common.py` is the only shared Python helper module. Scope
  scripts use Python 3 stdlib only.

## Gem #1: dir-steering contracts

`configs/steering/prompts_concise.json` and
`configs/steering/prompts_direct.json` use:

```json
{
  "name": "concise",
  "description": "short text",
  "recommended_layers": [10, 30],
  "pairs": [{"pos": "positive completion", "neg": "negative completion"}]
}
```

Rules:
- `pairs` is a non-empty list with equal positive and negative counts (one
  positive and one negative per pair object).
- Every `pos` and `neg` is non-empty after whitespace stripping.
- Each file has 24 to 32 pairs; duplicate pair content is rejected.
- `steering-build-pairs.py --in FILE --out-pos FILE --out-neg FILE` validates
  the schema and writes one prompt per line. It emits no comments, blank lines,
  or literal newlines (single-line prompts; reject or reject literal newline).
  It exits non-zero on bad input.
- `run-steering-vector.sh --model GGUF --pairs JSON --out OUT.cvec.gguf
  [--layers A:B] [--scale S] [--dry-run]` prints the exact
  `llama-cvector-generator` command and exact `llama-server
  --control-vector-scaled <vec.gguf>:<scale>` launch flags (colon form, plus
  optional `--control-vector-layer-range A B`). Use `--method mean` for a
  deterministic sign. Resolve the generator binary from
  `/home/arco/apps/llama.cpp-stock/build/bin/llama-cvector-generator` or
  `/home/arco/apps/llama-qwen4/build/bin/llama-cvector-generator` (neither is
  built yet), allow env override, and fail clearly when missing outside
  `--dry-run`. `--dry-run` performs no model load and writes no `.gguf`.
- Known upstream limits: `llama-cvector-generator` only captures `l_out`
  tensors and aborts on qwen4exp (emits `ffn_out`/`l_last`); `--control-vector*`
  has no effect in `llama-qwen4` (missing PR #33786) but works for qwen4exp in
  `llama.cpp-stock` (`src/models/qwen4exp.cpp:568`). llama.cpp applies additive
  `y += scale * direction`, not ds4's projection.
- Generated `.gguf` control vectors never enter Git.

## Gem #2: PLE page-cache audit and expert hotlist contracts

`scripts/ple-pagecache-audit.py --file PATH [--watch-sec N] [--json]`:
- Measures Linux page-cache residency with `mmap` + `mincore`; never reads
  mapped bytes.
- JSON output includes `file`, `resident_mib`, `total_mib`, `resident_pct`,
  `mem_available_mib`, `mem_cached_mib`, `warn` (bool), and
  `warning_reason` (`PAGE_CACHE_PRESSURE_WARN` when a PLE file is resident
  above 2048 MiB, else null).
- Human output prints the same values and the warning marker on stdout.

`scripts/expert-hotlist-tool.py --profile BIN
[--format {auto,strata,polystrata,extensa}] --vram-slots N
[--out-hotlist FILE]`:
- Auto-detects by bytes: `STRP` -> `strata`, `EXWP0001` -> `extensa`, strict
  ASCII three-integer text -> `polystrata`. Explicit `--format` must match.
- Parses the layouts in the Wave 1 findings below. Reject malformed files with
  a clear error and non-zero exit; never write to the profile.
- Reports selected expert IDs per layer and coverage. For `strata` STRP there
  are no routing counts, so coverage is rank-only (`K / n_ranked`). For
  `polystrata` and `extensa`, coverage is sum(top-K weights)/sum(positive
  weights) sorted by count/score desc, tie layer asc, expert asc.
- `--out-hotlist FILE` writes static hotlist JSON:
  `{"format": str, "profile": str, "vram_slots": int, "layers": {"<layer>": [int, ...]}}`.
- Note: native ds4 hotlist files are line-oriented text (`layer expert hits
  weight`), not JSON. The JSON file is this stack's local schema.

## Gem #3: KV prefix-cache trace proxy contracts

`scripts/kv-trace-proxy.py --listen HOST:PORT --upstream URL --log FILE
[--append-concise-suffix TAG]`:
- Forwards OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`,
  streaming and non-streaming. Other paths pass through unchanged.
- Incoming `Transfer-Encoding: chunked` request bodies are decoded and
  forwarded with `Content-Length`; other transfer codings return HTTP 400.
- SSE responses stream chunk-by-chunk with no full-body buffering. Backend
  metrics are read only from top-level `usage`, top-level `timings`, and
  Anthropic `message.usage`.
- Session state commits only after a 2xx upstream response is fully delivered
  without client disconnect or stream read error.
- `--append-concise-suffix TAG` appends `TAG` to the model name on outgoing
  requests when the client did not already target that suffix.

Trace JSONL record (one object per request line):

```json
{
  "ts": 0.0,
  "session_id": "string",
  "endpoint": "/v1/chat/completions",
  "model": "string",
  "stream": true,
  "total_tokens": 0,
  "live_tokens_before": 0,
  "live_prompt_common": 0,
  "prefix_hit_ratio": 0.0,
  "memory_miss_reason": "cold_session",
  "cached_tokens": null,
  "prompt_ms": null,
  "predicted_per_second": null,
  "upstream_status": 200,
  "latency_ms": 0.0
}
```

`memory_miss_reason` enum: `cold_session`, `model_switched`, `system_mutated`,
`tools_changed`, `hit`, `history_truncated`, `middle_edited`, `passthrough`.

`scripts/kv-trace-report.py LOG [LOG ...]` reads JSONL records and prints a
Markdown table with request count, hit rate, miss reasons, and measured
upstream timing fields only when present.

## Gem #4: sm_61 audit and PTX checker contracts

`scripts/check-sm61-ptx.sh <file.cu|dir>`:
- Requires `NVCC=/home/arco/cuda-12.8/bin/nvcc`; exits non-zero on CUDA 13.x.
- Scans `.cu`/`.cuh` files for unguarded Pascal-incompatible constructs:
  `cp.async`, `mma.sync`, `wmma::`, `__nv_bfloat16`, `L2::256B`,
  `ld.global.nc.L1::no_allocate`.
- `--compile-ptx <file.cu>` compiles `-ptx -arch=sm_61` to `/tmp`, asserts
  exit code 0 and absence of `.target sm_80`, `cp.async`, and `mma.sync` in
  generated PTX.

`patches/ds4-sm61/pr1411-gdn-cudagraph-mtp.patch` is a `git diff`-format
patch for the single best local engine identified in the Wave 1 audit. Any
runtime behavior change is opt-in via environment variables.

## Wave 1 audit findings (filled at Wave 1 gate)

### Scope A: dir-steering

- Upstream `/tmp/ds4-ref/dir-steering/examples/{succinct,verbose}.txt` has 100
  paired one-prompt-per-line entries; `build_direction.py` captures `ffn_out`
  last-token rows, computes normalized `good_mean - bad_mean`, orthogonalizes
  against control mean, and writes metadata JSON plus raw `.f32`. Runtime is
  projection `y = y - scale * dot(dir, y) * dir`.
- Local `llama-cvector-generator` source exists in both
  `/home/arco/apps/llama-qwen4` and `/home/arco/apps/llama.cpp-stock` but no
  binary is built. Flags: `-m`, `--positive-file`, `--negative-file`,
  `--method {pca,mean}` (default `pca` random sign; use `mean`),
  `-o/--output`. Inputs must have equal non-empty line counts; generator skips
  only empty lines and processes `\n`-style escapes, so emit single-line pairs.
- `--control-vector FNAME` / `--control-vector-scaled FNAME:SCALE` and
  `--control-vector-layer-range START END` exist in both trees
  (`common/arg.cpp:2988-3017`). Layer 0 is rejected; effective layers are
  `1..n_layer-1`. Applied as additive `y += scale * direction` via
  `src/llama-adapter.cpp:24-30`.
- qwen4exp support for PR #33786 (`build_cvec`) is present only in
  `llama.cpp-stock` (`src/models/qwen4exp.cpp:568`), absent in `llama-qwen4`
  (`src/models/qwen4exp.cpp:557-562`). Neither tree's generator emits a usable
  vector for qwen4exp because it captures only `l_out` and aborts on zero layers.
- Current `llama-swap` routes (`qwen4`, `qwen4-128k`, `extensa`) launch
  Strata/PolyStrata/Extensa, not llama-server; steering flags apply only to
  llama-server launches.

### Scope B: PLE direct and profile formats

- `expert-profile.bin` (`STRP`, little-endian): `magic[4]="STRP"`, `uint32
  version=1`, `uint32 n_layers`, `uint32 n_expert`, `uint32 slots`, `uint32
  n_ranked`, then `n_ranked` records `{uint16 layer, uint16 expert}` in rank
  order, then optional/standard `int32 table[n_layers*n_expert]` (index
  `layer*n_expert+expert`, value rank or -1). Full size `24 + 4*n_ranked +
  4*n_layers*n_expert`. Source `strata-qwen4/engine/src/core/expert_cache.cpp`.
  Observed file: 81,944 bytes, `(1,40,256,10240,10240)`, unique pairs.
- `poly-expert-profile.bin` is plain ASCII text, not binary: one line
  `layer expert count\n` per entry (`%d %d %lld`), count > 0, layer 0..40
  (40 = MTP/draft layer when loaded), expert 0..255. Source
  `polystrata-poly14/engine/src/poly/engine.cpp:962-971`. Observed: 10,465
  unique pairs, sum 176,885,912. Engines rewrite this file on exit/serve.
- `.extensa-warm-cache.bin` (`EXWP0001`, host LE): `char magic[8]="EXWP0001"`,
  `uint32 n_exp=10240`, `uint64 total_samples`, `float32
  scores[10240]` indexed `layer*256+expert`. Fixed size 40,980 bytes. Source
  `extensa/src/models/qwen4_moe/engine.cpp:1074-1160,1407-1464`. Observed
  `qwen4-35b-a3b-nvfp4` total_samples 281,851,200, max 66,867.0 at `(19,138)`.
- Strata PLE: `--ple-gguf PATH`, `--ple-io direct|mmap|ram` (default direct),
  `--ple-row-cache N`, `--ple-inflight N`; direct mode opens O_DIRECT pread
  pool (`Strata/engine/src/kernels/ngram.cpp` + `ple_reader.cpp`). Existing
  startup probe logs `PLE direct read probe`; no PLE mincore audit exists.
- PolyStrata poly14: `--ple-direct`, `--ple-mmap`, `--ple-gguf PATH`; default
  mmap, `STRATA_PLE_DIRECT=auto` can pick direct when RAM is tight. Poly13:
  `--ple-direct`, `--ple-gguf` only. PLE reads via `PleReader` O_DIRECT pread.
  No PLE mincore audit exists.
- ds4 native hotlist format is text (`layer expert hits weight`, hits parsed
  as priority, weight ignored); loader `ds4.c:24017-24102`, 3- or 4-column
  lines accepted, zero hits skipped. Built-in arrays exist for pro/flash/glm52
  only, none for Qwen4.

### Scope C: KV trace and routing

- `ds4_server.c` `--trace FILE` writes request blocks with
  `--- cache decision ---` lines: `live_tokens_before`, `prompt_tokens`,
  `live_prompt_common`, `memory_token_reusable`, `memory_miss_reason`
  (`no-live-checkpoint`, `live-prefix-rewind`, `token-mismatch`,
  `incoming-prompt-shorter-than-live-checkpoint`, `live-prefix-match`),
  `tool_replay`, `cache_source`, `cached_tokens`, `disk_cached_tokens`, and
  optional `disk_cache_file` (`ds4_server.c:11995-12018`). `prefix_hit_ratio`
  is not emitted upstream; our proxy contract computes it.
- OpenAI request fields: `messages` (`system`/`developer` system role),
  `tools`, `model`, `stream`, `stream_options.include_usage`. Anthropic:
  top-level `system` (string or text block array), `messages`, `tools`, `model`,
  `stream`, with cache usage fields in `message_start`/final message object.
- Backend usage fields:
  - Extensa OpenAI: `usage.prompt_tokens_details.cached_tokens`; Anthropic:
    `cache_read_input_tokens`/`cache_creation_input_tokens`; no `timings`.
  - PolyStrata/Strata OpenAI: `usage` `cached_tokens` plus top-level `timings`
    (`prompt_ms`, `prompt_n`, `cache_n`, `predicted_per_second`, ...) on final
    chunk/non-stream; Anthropic usage fields in `message_delta` (no `timings`).
  - llama-server OpenAI: `usage.cached_tokens` + `timings` attached to final
    chunk/non-stream; Anthropic `timings` on `message_delta`.
  - Extensa defaults `include_stream_usage` true; llama-server defaults false.
- Port `:8009` is currently free (`ss -ltn 'sport = :8009'` empty). Current
  `llama-swap.yaml.in` has no `kv-trace` or model-suffix keys; opt-in proxy only.

### Scope D: CUDA PRs on sm_61

- PR #1411 branch `pr-1411` tip `983e465`, base `812770d`, 1 file `ds4.c`
  +17/-5. Captures Qwen4 GDN/recurrent layers in decode CUDA graph cache keyed
  by `{il,island,variant,cur_hc,after_attn_hc,after_ffn_hc,attn_norm}`; variant
  separates T=1 decode, T=2 MTP verify, and snapshotting verify
  (`ds4.c:62049-62148`, `ds4_cuda.cu:1001-1234`, `ds4.c:61355-61395`). Eager
  warm pass before capture; replay bit-identical; fallback eager on failure;
  rollback env `DS4_CUDA_DECODE_GRAPHS=0`. No sm61-specific blocker.
- Local engine GDN-under-MTP status:
  - PolyStrata `polystrata-poly13` and `polystrata-poly14`: already capture GDN
    layers inside graphs for MTP/verify windows (`engine.cpp` replay condition
    includes `windowed_`; `qwen4.cpp` GDN kernels in head).
  - Strata `strata-qwen4-0177`: already captures GDN window/commit/tree graphs
    under verify (`q4_engine.cu` `body_verify`, `gdn_window`, `gdn_window_tree`).
  - Strata `strata-qwen4` split/q36 checkouts: already capture verify graphs
    containing GDN kernels (`engine_common.cu`, `q36_engine.cu`).
  - Extensa: only DFlash2 draft is graphed (`dflash2.cpp:808-972`); MTP verify
    `forward_chunk` runs GDN eagerly (`engine.cpp:2726-2782`). Whole verify
    graph is blocked by host syncs (`engine.cpp:2034-2038,2110,2897-2898`), so
    the single best opt-in patch target is the Extensa GDN verify sub-block.
- PR #1421 branch `pr-1421` tip `aca9133` (kernel commit `0254f93`), merge-base
  `f9d70f7`, 33 commits, 31 files +15205/-351; new
  `ds4_mistral5_cuda.cuh` (Shortcut MoE/MXFP4/GDP) is scalar FP32/FP4 and has
  no sm80/WMMA/cp.async/BF16 blockers. Compile guards cover most `ds4_cuda.cu`
  WMMA/cp.async/ldmatrix (`>=800`), and MXFP4 MMA is arch-gated in Makefile.
  Runtime blockers/risks: `indexer_scores_launch` (`ds4_cuda.cu:15812-15868`)
  and `glm_indexer_scores_launch` (`:32837-32868`) select WMMA kernels on
  sm61 without a capability gate (empty kernels -> wrong scores); BF16
  `cublasGemmEx` path (`:29907-29929`) unsupported on sm61 must stay on
  uint16/F32 matvec; `__syncwarp()` usages need ptxas sm61 check. No
  `L2::256B`/`no_allocate`/`ld.global.nc` constructs in PR #1421.
- Patch artifact target: Extensa `Qwen4Engine::forward_chunk` GDN verify block
  (`engine.cpp:2726-2782`) with opt-in `EXTENSA_MTP_GDN_GRAPH=1`, graph cache
  keyed by `(gdn_idx, batch, branch_split)`, capped at 512 entries, capturing
  non-tree verify (`branch_split == 0`) only, reuse `memory.cu:398-425`,
  fallback eager on failure, destroy graphs in destructor/release, no kernel
  changes. Diagnostic `EXTENSA_MTP_GDN_GRAPH_PARITY=1` compares each captured
  graph with eager bit-for-bit. Patch is a plain git diff kept in
  `patches/ds4-sm61/pr1411-gdn-cudagraph-mtp.patch` (not committed to the
  Extensa engine source by the stack repo). Later validation: Extensa built
  with CUDA 12.8 `sm_61`, unit suite 82 PASS / 3 SKIP, 240/240 and 210/210
  graph bitwise parity checks, zero fallbacks, but no clear A/B tok/s gain and
  +38-40 MiB peak VRAM; keep opt-in off.
