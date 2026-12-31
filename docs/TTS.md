# TTS — Reverb on `sm_61`

Two engines share the same voice assets:

1. **`audiocpp_server` (audio.cpp, GGML Q8_0, CUDA)** — the production path.
   Warmed once, HTTP/1.1 keep-alive, ~1 s startup, 3 MiB VRAM when stopped.
2. **`reverb_sm61` (standalone W8A8 CUDA)** — the fast batch engine.
   `REVERB_ENGINE=sm61`; `auto` selects it for ≥2 files / multi-segment work.

## Results

| Workload | Baseline | Current |
|---|---:|---:|
| End-to-end VO (single file) | ~2.6× RT | **7.9–10.8× RT** (server), 8.8× @ steps 6 |
| Single long `.md` (`Neville-EN.md`, 339 s) | 19.38 s (`17.5× RT` server) | **8.56 s (`39.7× RT` warm) / 9.50 s cold E2E** (`sm61` `B=4`) |
| 16-sentence batch / 80–83 s | ~31 s serial | **1.69 s (47.4× RT gen)** `sm61`, 6.7 s server |
| C4 batch | 2.76 s (29.9× RT) first light | **47.4× RT** (`42.7×` pre-`_Snake1d`) |
| C2 single 6.8 s take | 259 ms (26.4× RT) | **164.2 ms** (`180.8 ms` pre-`_Snake1d`; `Higgs` `61.4 → 46.2 ms`) |
| Cold init | 7,012 ms | **~480–500 ms** fast cache (`bytearray` + `frombuffer` + GPU emb) |
| Idle VRAM | 549–569 MiB | **3 MiB** after exit |

Wave 3 first light was **29.9× RT**, followed by **42.1–42.7× RT** (SGEMM attention + fast cache), and **47.4× RT** (2026-12-15 pass: fused CUDA `_Snake1d`, FP32 sampler `expf`, vectorized SwiGLU, templated softmax, `dec_stream.wait_event` overlap). Use **47.4×** for current `reverb_sm61` tables.

## Wave 1 — routing and assets (no CUDA)

- Warm `audiocpp_server` with auto-start/stop; one persistent HTTP connection.
- `verbalis` pre-pass on the server path; markdown link fix.
- One batched `phonon_captions` pass instead of one process per episode.
- Async ffmpeg mastering (`ThreadPoolExecutor(2)`) and a cached `room_tone()`.
- Trimmed 7 s references; `REVERB_STEPS=6` passed the blind gate 9/10.

## Wave 2 — `audio.cpp` sampler surgery

Patch: `patches/audio.cpp/0001-reverb-wave2.patch` (commit `d96163e`).

- Removed the all-zero main mask; kept the bias mask only on polish passes.
- Head-sliced projections: main rows 0–2049, polish 2050–8199 / 4100–8199.
- Polish-1 raw argmax (equivalent to argmax of log-softmax); 4-thread `log_probs`.
- Stage timers: `passes_ms`, `d2h_ms`, `sampling_ms`, `build_target_ms`.

Measured: logits D2H 55.8 → 18 MB (−68 %), `d2h_ms` 17–24 → 5–9 ms, sampling
~100 → ~50 ms, warm 6.8 s take 610 → 545 ms. Seed-42 WAV is byte-identical
(`f224ec3a…`).

## Wave 3 — `reverb_sm61`

`tts/reverb_sm61/` is a single-TU, 17-kernel W8A8 engine:

- Per-channel INT8 weights + per-token INT8 activations, `cublasGemmEx`
  (`CUDA_R_8I`, `CUBLAS_COMPUTE_32I`), fused rescale+bias epilogue.
- GQA-packed SGEMM attention (`REVERB_SM61_ATTN=sgemm` default; `=flash`
  rolls back), in-place warp softmax with exact-0 mask + polish bias.
- GPU sampler/polish; no logits D2H, no Polish-2 host bounce.
- `ptxas` gate: **20 kernels (incl. `snake1d_f32_{kernel,vec4}`), 0 stack / 0 spill**.

### 2026-12-15 Wave 3b — Higgs `_Snake1d`, FP32 sampler, `B=4` single-doc routing

- **Fused `_Snake1d` (`__sinf` vec4/scalar in `reverb_sm61.cu` + `higgs_decoder.py`):**
  replaces 240 PyTorch elementwise launches in Higgs DAC decode (`61.4 → 46.2 ms`,
  **−24.8 %**; `max_abs_diff = 2.55e-6`, `rms_diff = 1.30e-7`). Exact `sinf` failed the
  `ptxas` 32 B stack gate; `__sinf` passes `0 stack / 0 spill`. Opt-out:
  `REVERB_SM61_SNAKE=0`.
- **Generator kernels (`reverb_sm61.cu`):** switched sampler LSE from FP64 `exp` to
  FP32 `__expf` (`0 / 6464` code mismatches vs prod), vectorized `swiglu_quant_i8_2048`
  (`int4`/`char4`), and templated `softmax_gqa_inplace_kernel<8|16|32>` (21/29/48 regs).
- **Host / routing (`reverb_sm61_engine.py`, `tts/tts_batch.py`):** single-read
  `bytearray` + `torch.frombuffer` cache load, GPU-resident `_Int8EmbModule`/`_FactEmbModule`,
  `dec_stream.wait_event()` overlap in `generate_many()`, `SM61Adapter` raised to
  `max_B=4, batch_size=4`, and `ENGINE=auto` now selects `sm61` on single files
  `>= 600` cleaned chars (`Neville-EN.md` 339 s: `19.38 s` server → **`8.56 s` warm /
  `9.50 s` cold E2E**, **−55.8 %**).

Gates: C1 PASS (layer-0 rel 1e-7), C3 B=4 variable-length 0 mismatches, C3b
strict 0, poison-tail PASS, C4 42.1× RT, WER content-exact. Fast cache:
`~/.cache/reverb_sm61/v1` (310 MB blob + 87 MB decoder-only Higgs), init 500 ms
vs 7,012 ms, codes/PCM bit-identical.

## Build and run

```bash
./scripts/render-configs.sh
./tts/reverb_sm61/build.sh          # needs the reverb venv + CUDA 12.8
REVERB_ENGINE=sm61 python3 tts/tts_batch.py -l fr docs/
```

`tts_batch.py` re-execs into `$REVERB_HOME/.venv-reverb/bin/python` when present.
`REVERB_HOME` defaults to `~/apps/TTS/newModels/tts`; `REVERB_SERVER_BIN`,
`REVERB_SERVER_CONFIG`, and `REVERB_PY` override it.

## Phonon FR fallback (validated 2026-12-11, updated 2026-12-15)

`scripts/tts-phonon.sh` route `gradium_phonon` 40m-fr (prepends `$CUDA_HOME/lib64`
to `LD_LIBRARY_PATH`):

- **CUDA** if ≥250 MiB free (`--mode offline`, A/B/B/A 12.08 s FR sentence, seed 42):
  **0.792 s** (**15.2× RT**, `0.000 %` clip) vs `--mode streaming` **1.133 s**
  (`10.6× RT`, **−30.1 %**). Opt-out: `PHONON_CUDA_MODE=streaming`.
  `gradium_phonon.use_full_mimi=true` is neutral (`0.801 s`) — kept off.
- **CPU streaming** otherwise (`--threads 4`): **21.3 s** (0.31× RT) on full test,
  or **1.550 s** (`2.32× RT`) on a 3.60 s clip; `--threads 8` is slower (**1.862 s**,
  `+20.1 %`).
- CPU `offline` is slower on this i7-6700K: **30.0 s** (0.22× RT); keep streaming on CPU.

Use it as a parallel/low-VRAM TTS fallback to `reverb_sm61`; it shares the
`audio.cpp` custom build `build-gradium-cohere/bin/audiocpp_cli`.

## NeuTTS Mini 1 comparison (validated 2026-12-22)

NeuTTS Mini 1 (`neutts==2.0.0`, `libneutts.so` + ggml) is a **CPU-only**
runtime: no PyTorch, no CUDA link, no GPU backend. CUDA 12.8 compatibility is
therefore trivial, but it cannot use the GTX 1080. Installed in
`~/apps/TTS/newModels/neutts` (venv + 122 MB CPU/cloning model files; 0.14 s
load). Voice cloning costs ~2–4 s once per reference, then `.mtv` reuse.

Same-day A/B on cloned `nico_en_7s` / `nico_fr_7s`, `seed=42`, step 6 for
Reverb, default threads for NeuTTS; long doc split into 19 chunks of ≤300
chars (NeuTTS max 30 s per call). Desktop load average was 5–7 on the
4C/4T i7-6700K, so CPU times carry ±30–50 % noise.

| Workload | Reverb `sm61` | NeuTTS Mini 1 CPU |
|---|---:|---:|
| Load / clone init | ~0.5 s fast cache | 0.14 s load, 1.9–4.7 s clone |
| EN single (6.8 s audio) | **187 ms** (`36.3× RT`) | 776 ms med / 632 ms min (`8.7×`) |
| FR single (7.4 s audio) | **182 ms** (`36.3× RT`) | 842 ms med / 771 ms min (`8.8×`) |
| C4 16 sentences (73 vs 83 s) | **1.959 s** (`42.2× RT`) | 8.03 s med (`9.1× RT`) |
| `Neville-EN.md` (329 vs 347 s) | **7.33 s** (`47.4× RT`) | 43.2 s best / ~54.5 s med (`6.0×`) |
| Streaming TTFA EN | not measured | **64 ms** med |
| Peak memory | 658 MiB GPU alloc / 890 MiB reserved | **446 MiB RSS, 0 VRAM** |

Reverb is 4–6.5× faster on every complete clip and batch. NeuTTS's advantage is
its ~64 ms first chunk, low memory, and CPU-only execution. Short EN/FR samples
from both engines transcribe correctly with Fluid-Q8. Samples live outside git:
`~/apps/TTS/newModels/neutts/bench_out/` and `.../reverb_bench_out/`. Benchmark
script: `~/apps/TTS/newModels/neutts/bench.py`.

## Caveats

- The `audiocpp_server` and `reverb_sm61` live in the external TTS tree; this
  repo ships the patches, engine, and tools, not the weights.
- `server.json.in` has empty `voice_presets`; add your own references. No
  personal voice WAVs or transcripts are included.
- `REVERB_SM61_GEMM_ALGO=1` is rejected (shared handle); per-shape ALGO1 only
  gives ~4 %.
- `cudnn.benchmark=True` causes a 9.5 s first-run stall; keep it `False`.
- Post-x16 replication: **identical** 259 ms / 2.76 s — the engine is
  compute-bound, transfer width does not move it.
