# DS4 PR #1411 and PR #1421 sm_61 Audit

Scope D audit for the ds4 -> sm_61 port. Initial inspection of the ds4
reference branches, local engine checkouts, and synthetic PTX checks with
`/home/arco/cuda-12.8/bin/nvcc` (`V12.8.61`) was static and read-only. The
Verification subsection in Section 4 records the subsequent CUDA 12.8 `sm_61`
Extensa compile, unit suite, and A/B run. No model weights were modified;
PR #1421 was not built.

## 1. Method and revisions

Reference tree: `/tmp/ds4-ref` (read-only). Local engines were inspected in
place and never modified.

| Item | Revision observed | Notes |
|---|---|---|
| `pr-1411` tip | `983e4653a31389a94bf4813f466f0ab8287a62a3` | `perf: replay Qwen4 recurrent layers as CUDA graphs under MTP` |
| `pr-1411` merge-base with `main` | `812770d85a35bcaa402cfd99bc2f35589131f011` | 1 file changed, `ds4.c` +17/-5 |
| `pr-1421` tip | `aca9133bd80141c68833b51a3a642e89000814b4` | merge commit for PR #15 `sifr/ds4-cuda-kernels` |
| `pr-1421` kernel commit | `0254f9396433e840893e47a5b2909f2d2cf03520` | `perf: optimize Mistral 5 CUDA kernels`, +373/-6 in `ds4_mistral5_cuda.cuh` |
| `pr-1421` merge-base with `main` | `f9d70f7b2b962523c4d93624d1ff1651153031df` | 33 commits, 31 files changed, +15205/-351 |
| `extensa` local checkout | `6e01452a7278c10291b4a7d64e1c98c61e109d02` | P5A `sm61-opt-v2` checkout; `run_extensa.sh` locally modified, engine sources clean at HEAD |
| `polystrata-poly13` local checkout | `7c055a769` | `v0.2.20-poly.13` checkout |
| `polystrata-poly14` local checkout | `f145c0a` | current local checkout observed |
| `strata-qwen4-0177` local checkout | `3f72fa282` | q4lite checkout |
| `strata-qwen4` local checkout | `65e47aa35` | split and q36 sources present in `engine/src` |

Line references below are to these revisions. This is a static audit plus tiny
synthetic PTX compiles; it is not a full `nvcc`/`ptxas` compile of ds4 or of
Extensa.

## 2. PR #1411 mechanism

PR #1411 changes only `ds4.c` and reuses the existing CUDA decode graph cache
and state machine in `ds4_cuda.cu`.

### Capture condition and graph key

- `ds4.c:62049-62058` defines capture eligibility:
  - `T == 1` decode with `!g->snap_after_first`, or
  - `T == 2` MTP verify with `g->mtp_R && !g->snap_after_second`.
  - Capture is also gated by model variant `DS4_VARIANT_QWEN4_35B`, no staged
    inputs, no SSD streaming, no dump-prompt rows, no steering dirs, no
    `snap_after_second`, no timing, and `ds4_gpu_decode_graphs_supported()`.
- The variant word is
  `DS4_VARIANT_QWEN4_35B | (T << 8) | (snap_after_first ? 1u << 16 : 0u)`
  (`ds4.c:62058`), so single-token decode, 2-row MTP verify, and snapshotting
  verify each get distinct entries.
- The graph key is `ds4_decode_graph_key` (`ds4_gpu.h:3624-3633`) with
  `{il, island, variant, cur_hc, after_attn_hc, after_ffn_hc, attn_norm}`.
  `ds4.c:62091-62093` fills `island = 0`, `variant = replay_variant`,
  `cur_hc = snap_after_first ? snap_lin_state[il] : g`, `after_attn_hc = g->R`,
  `after_ffn_hc = g->inj`, `attn_norm = layer_lin_state[il]`. The snapshot
  pointer is part of the key because rejection restores swap live and snapshot
  state/history slots.
- `ds4.c:62085-62096` only considers linear (GDN) layers with BF16 HC inject.
  It calls `ds4_gpu_decode_graph_begin(&replay_key)`; on replay (`1`) it skips
  the layer encode with `goto qwen_layer_done`. On `0` (capture), encode runs;
  on capture failure the code aborts/retries eagerly (`ds4.c:62139-62148`).
- `qwen4_graph_linear` (`ds4.c:61355-61397`) is the captured GDN island:
  QKV/gate GEMV, conv, preprocess, `gdn_scan`, `gdn_out`, and output GEMV.

### Cache, state machine, replay, fallback, rollback

- The cache is a fixed table of 64 layers x 3 islands x 4 variants of
  `cuda_decode_graph_entry` (`ds4_cuda.cu:1001-1003,1023-1032`). Entry states
  are `0` empty, `1` warmed, `2` ready, `3` dead (`ds4_cuda.cu:1026`).
- `cuda_decode_graph_find` (`ds4_cuda.cu:1119-1136`) matches exact key bytes
  and reuses a free variant slot; if all variants are busy it returns NULL and
  the caller stays eager.
- State machine (`ds4_cuda.cu:1138-1234`):
  - Empty (`0`) first sight returns `-1` and lets the caller encode eagerly
    once, warming lazy allocators such as tmp scratch and cuBLAS workspaces
    (`ds4_cuda.cu:1143-1148`).
  - Warmed (`1`) captures: `cudaStreamBeginCapture` on a graph stream
    (`1143-1183`), redirects cuBLAS to that stream during capture
    (`1171-1176`), then ends/instantiates and launches the new graph
    (`1185-1234`). Failure prints a message, destroys any graph, marks the
    entry dead (`state = 3`), and returns `-1` so the caller re-encodes the
    layer eagerly (`1192-1199,1207-1213,1217-1223`).
  - Ready (`2`) replays with `cudaGraphLaunch` and increments hit/replay
    counters (`1149-1161`). A failed replay logs, kills the entry, and returns
    `-1` so the caller encodes eagerly (`1150-1157`).
  - Abort after an encode error inside capture ends capture, restores the
    cuBLAS stream, and kills the entry (`ds4_cuda.cu:1363-1377`).
- Commit message and code state that replay runs the captured kernels
  unchanged, so output is bit-identical to eager encode
  (`ds4.c:62049-62052`, `ds4_cuda.cu:996-998`). This is a design claim for
  the same kernels and arguments, not a new benchmark result.
- Rollback is `DS4_CUDA_DECODE_GRAPHS=0` (also `off`, `no`, `false`; case
  variants handled), checked in `ds4_gpu_decode_graphs_supported`
  (`ds4_cuda.cu:1038-1057`), which also requires a single GPU.
- sm_61 assessment: PR #1411 adds no kernels and no arch-specific PTX. It
  reuses stream capture and existing Qwen4 kernels. No sm_61-specific static
  blocker was found; the local Extensa port was compiled and run later
  (Section 4), while upstream ds4 itself was not rebuilt.

## 3. Local engine matrix: GDN under MTP verify

| Local engine | Existing graph path and exact evidence | GDN under MTP verify? |
|---|---|---|
| PolyStrata `polystrata-poly13` (`7c055a769`) | Replay condition includes `windowed_`: `engine/src/poly/engine.cpp:13974-13975` (`opt_.graphs && can_record(n) && n <= opt_.window && (windowed_ || block_pass_ || n == 1)`). Window mode sets `windowed_ = true` at `engine/src/poly/engine.cpp:16340`. GDN layer computation is in `engine/src/poly/qwen4.cpp:2937-2980` (`Qwen4::gdn`, including `q4_gdn_decode_fused_seqs` at `2955-2976` and fused path at `2978-2980`). | Yes, already captured in window graphs. |
| PolyStrata `polystrata-poly14` (`f145c0a`) | Same replay condition at `engine/src/poly/engine.cpp:17593-17594`; `windowed_ = true` at `engine/src/poly/engine.cpp:20036` and `21075`. GDN in `engine/src/poly/qwen4.cpp:3896-3968` (`q4_gdn_decode_fused_seqs` at `3936-3938`, `q4_gdn_decode_fused_ro_tree` at `3945-3948`, `q4_gdn_decode_fused` at `3964-3968`); `qwen4.cpp:4161-4169` contains GDN MMA / `gdn_step_sigmoid`. | Yes, already captured in window graphs. |
| Strata q4lite `strata-qwen4-0177` (`3f72fa282`) | Verify graph body `body_verify` at `engine/src/q4lite/q4_engine.cu:1806-1838` calls `gdn_window` at `1818`; tree verify path calls `gdn_window_tree` at `engine/src/q4lite/q4_engine.cu:1646-1648`. Capture via `capture_graph` (`1845-1854`), state machine and launches at `1856-1893` (`I.gwin*[N]`). Implementations: `engine/src/q4lite/q4_mixers_fn.cu:766-...` (`gdn_window`) and `882-...` (`gdn_window_tree`). | Yes, already captured in window/verify graphs. |
| Strata split and q36 `strata-qwen4` (`65e47aa35`) | Split: verify window graph key includes row counts at `engine/src/split/src/engine_common.cu:1149-1153`; capture starts at `1199`, `enqueue_rows` runs inside capture at `1201`, EndCapture/install at `1206-1209`. GDN kernels are enqueued from `engine/src/split/src/engine.cu:1136` (`enqueue_rows`), using `gdn_core_lanes` at `1089-1091` and `gdn_core_segs` at `1170-1175`. q36: `layer` runs GDN kernels `k_gdn_ab`, `k_conv_seq`, `k_gdn_seq` at `engine/src/qwen35/q36_engine.cu:2726-2757`; `graph_run` captures/replays at `3612-3634`; `run_graph_key` at `3762-3766`; verify graph key at `3801`; commit graph includes `k_conv_seq`/`k_gdn_seq` at `3832-3841`; MTP decode graph at `4006`. | Yes, already captured in verify/window graphs. |
| Extensa `extensa` (`6e01452a`) | Only DFlash2 draft graphs exist (`src/models/qwen4_moe/dflash2.cpp:808-972`; destruction `272-275`). MTP verify runs GDN eagerly in `src/models/qwen4_moe/engine.cpp:2726-2782`. Whole verify chunk capture is blocked by host D2H/sync work (`engine.cpp:2034-2038,2110,2897-2898`). | No. Gap targeted by the opt-in patch. |

## 4. Extensa audit and opt-in GDN verify graph patch

### Extensa verify block details

`Qwen4Engine::forward_chunk` is declared with `verify_mode` and `branch_split`
(`src/models/qwen4_moe/engine.cpp:2535-2547`); verify mode requires a drafter
and `batch <= kMaxVerifyWindow` (`2559-2561`). The non-QSA GDN block is
`2726-2782`:

- `gdn_conv_in` selects the verify pre-conv buffer slice
  `d_verify_gdn_conv_in_ + gdn_idx * kMaxVerifyWindow * kGdnQkvDim` in
  verify mode, else `d_b_tmp8192_` (`2729-2731`).
- `q6_proj` is defined at `2600-2613`; it calls `ops::gemv_q6_batch` in
  chunks of at most 8 rows.
- The block runs: `q6_proj(gdn_qkv)` and `q6_proj(gdn_z)`, a chunked
  `ops::gemv_bf16_pair_batch` loop (`2732-2743`), buffer selection for
  `qkv_base`, `gate_base`, `beta_base` (`2747-2755`), then
  `kernels::gdn_conv_silu_window` (`2757-2762`),
  `kernels::gdn_preprocess_window` (`2763-2769`),
  `kernels::gdn_recurrent_window` (`2773-2779`), and
  `q6_proj(gdn_out)` (`2780`).
- All GDN kernels launch on `stream_`; there is no host copy or sync inside
  this block. Profiling events wrap it (`prof_start` at `2728`, `prof_end` at
  `2781`); with `profile_ && verify_mode`, `prof_end` calls
  `cuda_event_elapsed_ms`, which synchronizes events. Graphs are therefore
  disabled while `profile_` is true.
- One lazy allocation hazard exists before capture: `ops::gemv_q6_batch`
  uses `sm61_q8_scratch`, which does `cudaMalloc` on first use
  (`src/ops/gemv.cu:7102-7117`). Capture cannot run `cudaMalloc`, so the
  patch does an eager warm pass on first sight before capturing on a later
  call.
- Host sync blockers for the whole verify chunk remain in
  `resolve_and_run_moe_batch`: D2H copies of router ids/weights and mixed
  activations (`engine.cpp:2034-2038`), `cuda_event_sync(ev_router_)`
  (`2110`), and `flush_round_promotions` (`2897-2898`). This is why the patch
  targets only the GDN verify sub-block.
- Reusable graph helpers already exist: `cuda_stream_begin_capture`,
  `cuda_stream_end_capture_instantiate`, `cuda_graph_launch`, and
  `cuda_graph_exec_destroy` (`src/core/memory.cu:398-425`;
  declarations at `include/extensa/core/memory.hpp:132-135`). DFlash2 is the
  local precedent for capture/cache/destroy (`dflash2.cpp:808-972,272-275`).

### Patch design

Artifact: `patches/ds4-sm61/pr1411-gdn-cudagraph-mtp.patch`. It is a plain
`git diff` against Extensa HEAD `6e01452a` and changes two files (`2 files
changed, 208 insertions(+), 44 deletions(-)`):

- `include/extensa/models/qwen4_moe/engine.hpp` (+17): private
  `GdnVerifyGraphEntry { gdn_idx, batch, branch_split, warmed, exec }`,
  `std::vector<GdnVerifyGraphEntry> gdn_verify_graphs_`,
  `bool gdn_graph_dead_{false}`, and capture/replay/fallback/parity counters.
- `src/models/qwen4_moe/engine.cpp`: `<cstdlib>` include for `std::getenv`,
  env helpers, release cleanup/diagnostics, and GDN verify block wrapping in
  `run_gdn_ops` with the graph state machine. `cuda_graph_exec_destroy` takes
  `void*` (`include/extensa/core/memory.hpp:135`), matching stored `exec`.
- Kernel code is unchanged: the patch only wraps the existing `q6_proj`,
  `ops::gemv_bf16_pair_batch`, and `kernels::gdn_*_window` calls in a lambda
  and schedules them through the existing graph helpers.

Opt-in and default behavior:

- Primary env: `EXTENSA_MTP_GDN_GRAPH=1`. Alias accepted:
  `SM61_MTP_GDN_GRAPH=1`. The helper accepts `1`, `true`, `TRUE`, `yes`.
- When unset or not enabled, or when `profile_` is true, or when
  `gdn_graph_dead_` is true, none of the graph blocks execute. The same GDN
  lambda runs eagerly as before, so default behavior and allocation are
  unchanged.
- Graph eligibility is limited to `branch_split == 0` (non-tree verify).
  Tree Branch-B shapes (`branch_split > 0`) stay eager to bound cache
  cardinality and VRAM; non-tree shapes key by `(gdn_idx, batch)`, also
  including `branch_split` in the stored key. The cache is capped at 512
  entries.
- State machine per key:
  - First sight allocates an entry, runs `run_gdn_ops()` eagerly, and marks
    `warmed = true`. This also forces one-time lazy scratch allocation
    outside capture.
  - Second sight synchronizes `stream_`, calls `cuda_stream_begin_capture`,
    runs `run_gdn_ops()`, calls `cuda_stream_end_capture_instantiate`,
    stores `exec` on success, then launches the new graph. Suspicious
    wrapper failure in the body still ends capture and destroys any graph.
  - Later sights call `cuda_graph_launch` directly.
  - Any capture or launch failure sets `gdn_graph_dead_ = true`; the entry is
    not reused and the code falls back to eager `run_gdn_ops()` for the
    current and later calls.
- Diagnostic env `EXTENSA_MTP_GDN_GRAPH_PARITY=1` (alias
  `SM61_MTP_GDN_GRAPH_PARITY=1`) runs `run_gdn_ops()` eagerly once at capture
  time, compares `d_b_block_out_` bit-for-bit (`memcmp`) against the graph
  launch on the same inputs, and reports counters at `release()`.
- Cleanup: `Qwen4Engine::release()` prints graph counters, destroys every
  stored graph exec, clears the vector, and resets dead/counter state.
  `init()` calls `release()` first, so re-init with new weights/streams cannot
  reuse stale graphs.

### Verification, parity, and measured results (2026-12-18)

- Built `/home/arco/apps/extensa` at `6e01452` with
  `/home/arco/cuda-12.8/bin/nvcc` (`V12.8.61`, `-gencode
  arch=compute_61,code=sm_61`) and `/usr/bin/ninja`: build succeeded
  (`build/extensa`, `build/extensa-test`).
- `build/extensa-test`: **82 PASS, 3 SKIP, ALL EXTENSA UNIT TESTS PASSED**.
- Live runs: model `/mnt/ssd/qwen4-nvme/extensa/qwen4-35b-a3b-nvfp4` +
  DFlash2 drafter, `EXTENSA_CPU_THREADS=4 EXTENSA_DISABLE_THP_PIN=1`,
  `--temp 0 --seed 42 --max-tokens 256`, fresh copy of the warm profile per
  run, prompts 3,751 tokens (`--ctx 4096`) and 32,237 tokens (`--ctx 32768`).
- Graph activation (env=1): entries 210-270, captures 210-240, replays
  1,290-1,650 per run, **fallbacks=0** in all runs.
- Bitwise graph-vs-eager GDN sub-block parity: **240 checks / 0 mismatches**
  at 4K and **210 checks / 0 mismatches** at 32K (separate parity-enabled
  runs, same binary and seed/temp flags).
- End-to-end greedy output parity across processes is **not reproducible in
  current Extensa even baseline-vs-baseline**: e.g. 4K baseline hashes differ
  after 304 chars and 32K baseline hashes differ after 222 chars. Root cause
  is pre-existing non-deterministic FP32 `atomicAdd` ordering in grouped MoE
  down accumulation (`src/ops/gemv.cu:2475-2476` and sibling accum kernels),
  outside this patch. Same-process graph parity proves the captured GDN
  kernels reproduce eager bits; full token-stream determinism needs a
  separate deterministic MoE accumulation change.
- ABBA tok/s and VRAM (mean of two runs per arm; desktop load average
  ~2.5-3.8 caused high CPU-arm noise, `miss_cpu` 2.2-6.6 s):

| Context | Arm | Prefill tok/s | Decode tok/s | Peak VRAM | Slots (warm) | Prefill hit | Decode hit |
|---|---|---:|---:|---:|---|---:|---:|
| 4K (ctx 4096) | env=0 | 475.4 / 470.0 | 38.15 / 35.96 | 8,047 MiB | 3,420/10,240 (3,420) | 74.5 % | 79.0 / 80.5 % |
| 4K (ctx 4096) | env=1 | 472.0 / 472.8 | 32.66 / 47.04 | 8,085 MiB | 3,420/10,240 (3,420) | 74.5 % | 78.4 / 77.2 % |
| 32K (ctx 32768) | env=0 | 455.3 / 453.2 | 23.86 / 35.56 | 8,047 MiB | 3,420/10,240 (3,420) | 70.5 % | 84.5 / 84.6 % |
| 32K (ctx 32768) | env=1 | 452.6 / 452.8 | 26.37 / 29.66 | 8,087 MiB | 3,420/10,240 (3,420) | 70.5 % | 84.2 / 84.4 % |

- Means: 4K decode 37.06 -> 39.85 tok/s (+7.5 %, inside noise), 32K decode
  29.71 -> 28.02 tok/s (-5.7 %, inside noise); prefill -0.1 % / -0.3 %.
  Peak VRAM +38-40 MiB (8,047 -> 8,085/8,087 MiB; ~105 MiB left under 8,192),
  no slot loss or eviction signal (resident/warm slots 3,420 identical,
  prefill hit identical, decode hit within 0.2-1.6 pts of different
  nondeterministic token trajectories). No clear speedup is demonstrated;
  keep the patch opt-in/off by default.
- Remaining risks: 512-entry cache can grow VRAM by ~60-80 MiB for many
  batch shapes; `cuda_stream_sync` stalls once per new key; graph keys assume
  fixed engine-owned pointers per key; `profile_` disables capture.

## 5. PR #1421 audit for sm_61

### Diff and commits

- Branch tip `aca9133`, merge-base `f9d70f7`, 33 commits, 31 files changed,
  +15205/-351 (`git diff --stat f9d70f7 pr-1421`).
- Kernel commit `0254f93` added `ds4_mistral5_cuda.cuh` work (+373/-6) on top
  of the 1753-line file. PR changed CUDA files include `ds4_cuda.cu` (+24/-10),
  `ds4_mistral5_cuda.cuh` (new, 1753 lines), `cuda/mmq/ds4_mmq.cu`
  (+255/-12), `cuda/mmq/ds4_mmq.h` (+17/-0), and `Makefile` (+23/-4) for arch
  gating and build rules.
- `ds4_qwen4_cuda.cuh` is not modified by the PR diff from `f9d70f7`.

### sm_61 blocker matrix

| Area | Exact evidence | Classification for sm_61 | Replacement or gate |
|---|---|---|---|
| MXFP4 MMA/cp.async | `ds4_cuda.cu:14525` `mma.sync...kind::mxf4...`; `14539,14544,14548` `cp.async`; whole block is under `#ifdef DS4_CUDA_HAVE_MXF4` starting at `14450` and ending near `14737` | Build-gated, not a compile blocker under the Makefile: `Makefile:41-49` defines `DS4_CUDA_HAVE_MXF4=1` only for `sm_120/sm_120a/sm_121/sm_121a`; `CUDA_ARCH=sm_61` takes `-arch=sm_61` without the macro. Scanner flags these lines because it tracks `__CUDA_ARCH__`, not make macros. | Keep `DS4_CUDA_HAVE_MXF4` undefined for sm_61, or add explicit `#if __CUDA_ARCH__ >= 1200` around the MXFP4 implementation for direct nvcc use. |
| Guarded WMMA/mma/ldmatrix/cp.async helpers | `ds4_cuda.cu:6781` (`mma.sync` s8 `#if __CUDA_ARCH__ >= 800`); `11623,11634,11645,11671,11706,11722,11738,11746,11771` (`ldmatrix`/`cp.async` `>=800`); `14396` (`indexer_scores_rows16` `>=800`); `25032` (`mma16` `>=800`); WMMA kernel bodies `13922,14030,14146,14262,32665,32774` use `#if __CUDA_ARCH__ >= 700` or `>=800` | Compile-safe on sm_61: bodies become empty/stub on sm_61. Runtime-unsafe if host dispatch launches them without an arch gate (next row). | Do not treat compilation success as correctness; add sm_61 dispatch gates. |
| Runtime-wrong host selector: indexer WMMA | `ds4_cuda.cu:15776-15876` (`indexer_scores_launch`); at `15812-15867`, when `!g_quality_mode && head_dim==128 && n_head==64` and env opt-outs are unset, it launches `indexer_scores_wmma128/64/32/base` kernels with no capability check. Their bodies are `__CUDA_ARCH__ >= 700/800` guarded (`13922,14146,14262,14396`), so sm_61 launches empty kernels and produces wrong/unwritten scores. `indexer_scores_mxf4_try` at `14773-14787` returns 0 when MXF4 macro is absent, falling through to these selectors. | Compile-safe but runtime-wrong on sm_61. | Add an sm_61 capability check or pass a scalar-only flag to skip WMMA paths; on sm_61 run existing scalar `indexer_scores_kernel` at `15869-15876`. The existing `DS4_CUDA_NO_INDEXER_WMMA*` env flags are manual rollbacks, not automatic. |
| Runtime-wrong host selector: GLM indexer WMMA | `ds4_cuda.cu:32811-32868` (`glm_indexer_scores_launch`); one-token Spark path at `32837-32849` is Spark-gated, but the general path `if (!g_quality_mode)` at `32850-32868` launches `glm_indexer_scores_wmma128_kernel<__half/float>` with no arch check. Kernel guard at `32665` is `__CUDA_ARCH__ >= 700`, so sm_61 gets an empty kernel. | Compile-safe but runtime-wrong on sm_61. | Gate WMMA dispatch by device capability / sm_61 and use scalar `glm_indexer_scores_f32_kernel<__half/float>` at `32871-32880` on sm_61. |
| BF16 cuBLAS GEMM | `ds4_cuda.cu:29869-29930` (`ds4_gpu_glm53_matmul_bf16`): `n_rows <= 8` uses scalar `glm53_matvec_bf16_f32_kernel` at `29898-29905`; `n_rows > 8` allocates `__nv_bfloat16` (`29907-29910`), converts (`29911-29917`), and calls `cublasGemmEx(... CUDA_R_16BF, ..., CUDA_R_32F)` at `29920-29930`. | No BF16 tensor core / BF16 GEMM on sm_61; this path is unsupported on Pascal. Scanner also reports `__nv_bfloat16` at `29800,29907,29908` per contract policy. Note a synthetic `__nv_bfloat16` scalar conversion does compile to sm_61 PTX via software emulation in V12.8.61, so this is specifically a cuBLAS BF16 GEMM blocker, not a proof that every scalar BF16 header use fails. | Force `ds4_gpu_glm53_matmul_bf16` on sm_61 to scalar uint16/F32 matvec for all row counts, or convert to F32 and call FP32 SGEMM; never call BF16 `cublasGemmEx` on sm_61. |
| `ds4_mistral5_cuda.cuh` (Shortcut MoE/MXFP4/GDP) | New 1753-line file. Scalar FP32/FP4 paths: MXFP4 LUT `m5_mxfp4_lut` at `55-58`, `mxfp4_dot2` at `1052-1080` uses `float2` + `fmaf` LUT, `moe_up_sqrelu_mxfp4_kernel` / `moe_down_accum_mxfp4_kernel` at `1106,1130`; router warp reduction `__shfl_down_sync` at `973-981`; GDP scan kernels at `315-500`; no WMMA/`mma.sync`/`cp.async`/`__syncwarp`/`__nv_bfloat16`. Scanner result: 0 hits. | No static sm_61 kernel-construction blocker. `__shfl_down_sync` synthetic sm_61 PTX uses `shfl.sync.down` and ptxas accepts it. Full file was not compiled. Runtime note: `m5_use_mxfp4_mmq()` delegates to `cuda_use_mxfp4_mmq()` (`ds4_cuda.cu:1286-1311`), which returns true when `ds4_mmq_init` succeeds and is not itself arch-gated; PR #1421 also adds `ds4_mmq_q8_0_dense_vec` dispatch (`ds4_cuda.cu:16428-16435`) and MXFP4 MMQ paths. Those need sm_61 parity validation. | Keep scalar `moe_up_sqrelu_mxfp4_kernel`/`moe_down_accum_mxfp4_kernel` (or `__dp4a`/FP32) path available on sm_61 and verify `cuda_use_mxfp4_mmq`/MMQ dispatch does not choose an unsupported fast path on sm_61. |
| `__syncwarp()` risk | Uses in `cuda/mmq/ds4_mmq.cu:650,668,697,806,4032,4039`; `ds4_cuda.cu:12756,13693,14415,32799,32804`; `ds4_qwen4_cuda.cuh:38,64`. | Static risk listed by contract. Synthetic compile with `/home/arco/cuda-12.8/bin/nvcc -ptx -arch=sm_61` emitted `bar.warp.sync`/`shfl.sync.down` and `ptxas -arch=sm_61` accepted it. This does not prove the full PR translation units compile. | Run real `nvcc`/`ptxas` sm_61 compile in Wave 2; if a site fails, replace with predicated/scalar or explicit warp-uniform code. |
| `cuda/mmq/ds4_mmq.cu` and `cuda/mmq/ds4_mmq.h` | PR adds +267 lines; scanner on extracted PR file reports 0 hits for the six contract constructs; new Q8 short-batch dp4a/MMQ paths use `ggml_cuda_dp4a` and `__syncwarp`; includes Q8_1 scratch allocation in `ds4_mmq_init` (`ds4_mmq.cu:361-412`). | No pattern blocker; `__syncwarp` compile check and runtime Q8 parity needed. | Validate sm_61 build and compare Q8 dense short-batch outputs against existing warp scalar path; `__dp4a` is supported on sm_61. |
| Absent contract constructs | `git grep -E` on `pr-1421` for `L2::256B`, `ld.global.nc.L1::no_allocate`, and `ld.global.nc` returns 0 matches in CUDA/C/C++ sources. `ds4_cuda.cu` scanner finds no L2/no_allocate hits. `ds4_qwen4_cuda.cuh:364` has one `__nv_bfloat16` read in a pre-existing template `TYPE == 30` branch, unchanged by PR #1421 (scanner reports it conservatively). | No new cache-hint patterns in PR #1421. | No action beyond checking whether BF16 model formats are exposed on sm_61; scalar reader is only compiled where template instantiations use it. |

### Replacement strategy summary

1. Host selectors: add an explicit sm_61 check (or compile-time capability
   gate) around WMMA dispatches in `indexer_scores_launch` and
   `glm_indexer_scores_launch`; route sm_61 to the existing scalar FP32
   kernels.
2. BF16 matmul: on sm_61, route `ds4_gpu_glm53_matmul_bf16` through scalar
   uint16-weight/F32-activation matvec for every row count (or FP32 SGEMM
   fallback after conversion); do not invoke BF16 `cublasGemmEx`.
3. MXFP4: keep `DS4_CUDA_HAVE_MXF4` undefined on sm_61 (Makefile already does
   this), and ensure runtime `m5_use_mxfp4_mmq`/MMQ probes do not dispatch
   architectures not built for Pascal; use scalar FP4 LUT or `__dp4a`/FP32
   fallback.
4. Q8 short-batch and MMQ: validate `ggml_cuda_dp4a` scalar path on sm_61 and
   compare against the pre-PR Q8 path before enabling.
5. WMMA/mma/cp.async/ldmatrix: keep existing `__CUDA_ARCH__` guards and never
   let a host selector launch an empty guarded kernel on sm_61.

## 6. PTX checker and verification results

Script: `scripts/check-sm61-ptx.sh` (bash, executable).

Usage:

```bash
scripts/check-sm61-ptx.sh <file.cu|file.cuh|dir>
scripts/check-sm61-ptx.sh --compile-ptx <file.cu>
scripts/check-sm61-ptx.sh --help
```

Behavior:

- Requires `NVCC=/home/arco/cuda-12.8/bin/nvcc` by default and rejects a
  binary whose `--version` does not contain `release 12.8`. An `NVCC` env
  override is accepted only if it exists and reports release 12.8; CUDA 13.x
  (`/opt/cuda/bin/nvcc`, V13.1.115 on this host) is rejected with nonzero
  exit.
- Scan mode recursively scans `.cu`/`.cuh` files in a directory (sorted) or
  accepts one explicit file. It strips `//` and `/* */` comments, blanks
  ordinary string literals while preserving inline `asm` strings, and tracks
  `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif` with a tri-state
  `__CUDA_ARCH__ = 610` evaluator. It reports unguarded `cp.async`,
  `mma.sync`, `wmma::`, `__nv_bfloat16`, `L2::256B`, and
  `ld.global.nc.L1::no_allocate` as `file:line: pattern: text` on stderr and
  exits nonzero. Guards such as `#if __CUDA_ARCH__ >= 800` (and higher),
  compound `defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800`, and guards
  `>= 700` that exclude sm_61 are treated as protecting; `#else` branches are
  evaluated as inverse. Empty directories and missing paths fail clearly.
  This is a conservative lexical policy gate, not a compiler.
- `--compile-ptx <file.cu>` compiles with
  `/home/arco/cuda-12.8/bin/nvcc -ptx -arch=sm_61` in a temp dir under
  `/tmp` (cleaned on exit), fails on nvcc error, and fails if generated PTX
  contains `.target sm_80`, `cp.async`, or `mma.sync`. On this host it passes
  `-ccbin` to the installed conda g++ 14 because nvcc 12.8 rejects system g++
  16; if that compiler is absent it uses `-allow-unsupported-compiler`.

Observed verification results (this workspace):

- `bash -n scripts/check-sm61-ptx.sh tests/test_check_sm61_ptx.sh`: passed.
- `bash tests/test_check_sm61_ptx.sh`: `PASS=25 FAIL=0`. Coverage includes
  guarded >=800 pass, `#elif >=1000`, unguarded hits for all six patterns,
  `#else` inverse behavior, comment/ordinary-string ignore, inline asm string
  detection, directory recursion, empty directory failure, valid
  `--compile-ptx` compile with CUDA 12.8, compile failure nonzero, CUDA
  13.1/fake/missing NVCC rejection, and help/error exits.
- `scripts/check-sm61-ptx.sh /tmp/pr1421_ds4_cuda.cu` (extracted from
  `pr-1421`): 7 hits, nonzero exit:
  - `14525: mma.sync` (MXFP4 macro-gated)
  - `14539,14544,14548: cp.async` (MXFP4 macro-gated)
  - `29800,29907,29908: __nv_bfloat16` (BF16 cuBLAS path)
- `scripts/check-sm61-ptx.sh /tmp/pr1421_ds4_mistral5_cuda.cuh`: 0 hits.
- `scripts/check-sm61-ptx.sh /tmp/pr1421_ds4_mmq.cu`: 0 hits.
- `scripts/check-sm61-ptx.sh /tmp/pr1421_ds4_qwen4_cuda.cuh`: 1 hit at
  line 364 (`__nv_bfloat16`, pre-existing file not changed by PR #1421).
- Synthetic compile checks with `/home/arco/cuda-12.8/bin/nvcc`
  (`V12.8.61`):
  - plain `add_one` kernel compiles to `.target sm_61` and passes
    `--compile-ptx`;
  - trivial `__nv_bfloat16` scalar conversion emits software u16 stores in
    sm_61 PTX and passes `ptxas -arch=sm_61` (does not mean BF16 cuBLAS GEMM
    works on Pascal);
  - `__syncwarp()` + `__shfl_down_sync` emits `bar.warp.sync` /
    `shfl.sync.down` and passes `ptxas -arch=sm_61`.
- `git -C /home/arco/apps/extensa apply --check
  patches/ds4-sm61/pr1411-gdn-cudagraph-mtp.patch`: passed.

### Static audit versus actual compile

The checker/preprocessor findings remain static inspection plus tiny synthetic
PTX tests; PR #1421 was not compiled or GPU-tested. Extensa was subsequently
compiled, unit-tested, and A/B run as recorded under Section 4. The checker's
preprocessor tracker does not expand macros (`DS4_CUDA_HAVE_MXF4`, includes,
templates), so it produces policy hits for macro-gated code and cannot prove a
translation unit compiles; a real CUDA 12.8 `sm_61` build and parity tests are
still required for any adopted PR #1421 pieces.
