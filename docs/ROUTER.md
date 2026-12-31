# Router — one OpenAI endpoint for the whole stack

`llama-swap` v280 sits on `127.0.0.1:8000` and starts/stops the heavy engines on
demand. Nothing is loaded at startup; the GPU stays at 3 MiB until the first
request.

## Quick start

```bash
./scripts/render-configs.sh      # renders configs/llama-swap.yaml + tts/gguf_reverb/server.json
./scripts/run-router.sh          # http://127.0.0.1:8000/v1
```

`run-router.sh` accepts `LLAMA_SWAP`, `ROUTER_CONFIG`, and `ROUTER_LISTEN`
overrides. The rendered `configs/llama-swap.yaml` and `tts/gguf_reverb/server.json`
are gitignored; only the `.in` templates are committed.

## Model IDs

| Group | IDs | Engine |
|---|---|---|
| Qwen4 35B | `qwen4`, `qwen4-128k`, `extensa` | Strata, PolyStrata, Extensa |
| llama.cpp | `spark`, `minicpm5`, `lfm25`, `aurum`, `nemotron-bolt`, `ministral3`, `aion`, `ornith`, `ornith-vl`, `twil`, `twil-hermes`, `voltron-1.4`, `occ-4b`, `minicpm5-15b`, `qwythos-9b`, `lfm3-atomic` | `run_llama.sh` |
| OCR | `ocr-paddle`, `ocr-lighton` | `llama-server` + mmproj |
| TTS | `reverb` | `audiocpp_server` |
| ASR | `parakeet` | `parakeet-server` (WAV) |
| TTI | `tti-klein2`, `tti-z`, `tti-z-nsfw`, `tti-z-ctrl`, `tti-turbo`, `tti-edit`, `tti-klein`, `tti-anima`, `tti-sdxl-nsfw`, `tti-base` | `run-tti.sh serve` |
| TTV | `ttv` | stock `sd-server`, `/upstream/ttv/sdcpp/v1/vid_gen` |

### CLI fallbacks (not llama-swap entries)

- **Phonon FR TTS** : `scripts/tts-phonon.sh out.wav "texte"` — `--backend cuda`
  si ≥250 MiB VRAM libres, sinon `--backend cpu --mode streaming` (0 VRAM).
- **Cohere ASR** : `scripts/asr-cohere.sh audio.wav [prefixe]` — Nano Q8_0 par
  défaut, `COHERE_MODEL=2b` pour le full, `COHERE_BACKEND=cpu` si le GPU est pris.

## Behaviour

- **300 s TTL** (`globalTTL: 300`); a request after that reloads the engine.
- `scripts/gpu-run.sh` waits up to 15 s for the previous engine to release VRAM,
  then runs the launcher. `check_gpu_free` still enforces the 500/6,500 MiB rules.
- `stop-tti.sh` kills the TTI process group and releases the fan if the helper is
  installed; it also clears `/tmp/sd-server.pid`.
- `PARAKEET_NO_GPU_TDT=1` is the opt-out for the cooperative TDT decoder; GPU TDT
  is **on by default** (the old `PARAKEET_GPU_TDT=1` flag no longer exists).

## Caveats

- TTV still uses the **stock** `sd.cpp/build-cuda` build; it does not use the
  `sm_61` INT8 kernels. Do not compare TTV numbers to TTI `--i8` numbers.
- The TTS entry expects an `audio.cpp` build and a rendered `server.json`.
  `server.json.in` ships with empty `voice_presets`; add your own references.
- OCR entries expect `OCR/models-paddle-18/` and `OCR/models-lighton/`.
- The router is a convenience, not a scheduler: one heavy engine at a time is
  still the rule.
