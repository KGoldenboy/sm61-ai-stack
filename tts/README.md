# TTS — Reverb

See [`../docs/TTS.md`](../docs/TTS.md) for the full Wave 1–3 report.

- `reverb_sm61/` — standalone W8A8 CUDA engine (`build.sh`, tests, fast cache).
- `gguf_reverb/` — `audiocpp_server` tools, A/B harnesses, `server.json.in`.
- `tts_batch.py` — batch CLI; `auto` selects `sm61` for ≥2 files.

Build `audio.cpp` with `patches/audio.cpp/0001-reverb-wave2.patch`; build
`reverb_sm61` with `tts/reverb_sm61/build.sh`. No weights or voice references are
included; `server.json.in` ships with empty `voice_presets`.
