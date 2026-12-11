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
| 16-sentence batch / 82.6 s | ~31 s serial | **4.4 s (46× RT gen)** sm61, 6.7 s server |
| C4 batch | 2.76 s (29.9× RT) first light | **42.1× RT** after SGEMM attention |
| C2 single 6.8 s take | 259 ms (26.4× RT) | **35.6× RT** |
| Cold init | 7,012 ms | **500 ms** fast cache |
| Idle VRAM | 549–569 MiB | **3 MiB** after exit |

Wave 3 first light was **29.9× RT**; the final SGEMM-attention + fast-cache
sprint superseded it. Use 42.1× / 35.6× / 46× in current tables.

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
- `ptxas` gate: **17 kernels, 0 stack / 0 spill**; max 64 regs.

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

## Phonon FR fallback (validated 2026-12-11)

`scripts/tts-phonon.sh` route `gradium_phonon` 40m-fr:

- **CUDA** if ≥250 MiB free: **0.486 s** for 6.48 s audio (**13.3× RT**), 121 MiB.
- **CPU streaming** otherwise: **21.3 s** (0.31× RT), 0 VRAM.
- CPU `offline` is slower on this i7-6700K: **30.0 s** (0.22× RT); keep streaming.

Use it as a parallel/low-VRAM TTS fallback to `reverb_sm61`; it shares the
`audio.cpp` custom build `build-gradium-cohere/bin/audiocpp_cli`.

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
