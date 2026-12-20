# Reverb Wave 2 benchmark and validation plan (SM61-050)

This plan validates `01-reverb-wave2-head-slices.patch` against unpatched `0xShug0/audio.cpp` HEAD `d6a633d1fdc0c5f88f9df385750b305dadf95528`. No model run, build, GPU test, or benchmark was executed while preparing this pack. Every result cell below is **Not run** until a human runs the exact commands on a host with checkpoints and the target backend. Do not paste expected figures, prior local notes, or numbers from another tree as measured results.

Use only public or synthetic inputs: synthetic sentences from `tests/reverb/check_quality.py`, the checked-in public fixture `assets/resources/b.wav`, and the public synthetic 103-word paragraph in section 5. Do not use personal recordings, private voice clones, or contributor-specific home paths. Keep every generated WAV, JSON, log, and time series under `/tmp/opencode/audio-cpp-wave2`; do not commit outputs, weights, or logs.

Baseline and patched builds must use the same commit, compiler, flags, model files, quant, backend, device, and thread count. The only difference is `git apply` of the patch in the patched worktree.

## 1. Environment record

Record before running any workload:

```sh
date -u
uname -a
lscpu | head -30
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version \
  --format=csv,noheader 2>/dev/null || true
git rev-parse HEAD
git status --short
sha256sum "$STACK/upstream-prs-v2/audio-cpp/01-reverb-wave2-head-slices.patch"
```

Record CPU backend threads, CUDA/Vulkan device, driver/compiler versions, and whether CPU, CUDA, or Vulkan builds were used. Metal is not available on the Linux host; mark Metal **Not run**.

## 2. Clean baseline and patched builds

Prepare two checkouts from HEAD `d6a633d1fdc0c5f88f9df385750b305dadf95528`; do not build both from the same dirty tree.

```sh
mkdir -p /tmp/opencode/audio-cpp-wave2
git worktree add /tmp/opencode/audio-cpp-wave2/base HEAD
git worktree add /tmp/opencode/audio-cpp-wave2/patched HEAD
git -C /tmp/opencode/audio-cpp-wave2/patched apply \
  "$STACK/upstream-prs-v2/audio-cpp/01-reverb-wave2-head-slices.patch"
```

CPU build (replace `-DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_VULKAN=OFF` with the backend under test on separate build directories):

```sh
cmake -S /tmp/opencode/audio-cpp-wave2/base -B /tmp/opencode/audio-cpp-wave2/build-base-cpu \
  -DCMAKE_BUILD_TYPE=Release -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=reverb \
  -DENGINE_BUILD_TESTS=ON -DENGINE_BUILD_MODEL_TESTS=ON \
  -DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_VULKAN=OFF
cmake --build /tmp/opencode/audio-cpp-wave2/build-base-cpu --target audiocpp_cli audiocpp_server audiocpp_gguf \
  reverb_rules_test reverb_frontend_probe -j 8
cmake -S /tmp/opencode/audio-cpp-wave2/patched -B /tmp/opencode/audio-cpp-wave2/build-patched-cpu \
  -DCMAKE_BUILD_TYPE=Release -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=reverb \
  -DENGINE_BUILD_TESTS=ON -DENGINE_BUILD_MODEL_TESTS=ON \
  -DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_VULKAN=OFF
cmake --build /tmp/opencode/audio-cpp-wave2/build-patched-cpu --target audiocpp_cli audiocpp_server audiocpp_gguf \
  reverb_rules_test reverb_frontend_probe -j 8
```

Run model-independent checks:

```sh
ctest --test-dir /tmp/opencode/audio-cpp-wave2/build-patched-cpu -R reverb_rules_test --output-on-failure
python3 tools/check_loader_catalog_sync.py
```

Gate result: **Not run**. Both baseline and patched must pass; record exact exit codes and compiler warnings.

Use public package and model paths (relative to checkout or rooted under `$HOME`):

- `Reverb-TTS` (`software-mansion/Reverb-TTS`, revision `v1.0.0`)
- `higgs-audio-v2-tokenizer` (`eustlb/higgs-audio-v2-tokenizer`, revision `0e3a9177c2991016b8e5e17d23aa474ee665bef2`)
- `Reverb-TTS-package` (output of `tools/gguf/reverb_convert.py`)
- `Reverb-TTS-GGUF/reverb-tts-q8_0.gguf` and/or `reverb-tts-f16.gguf` (`JRufer/Reverb-TTS-GGUF`)
- `whisper-small.en` (`openai/whisper-small.en`)

## 3. Path, parity, and quality gates

Run on baseline and patched with the same package and backend:

```sh
python3 tests/reverb/check_frontend.py /tmp/opencode/audio-cpp-wave2/build-patched-cpu/bin/reverb_frontend_probe
python3 tests/reverb/check_parity.py --cli /tmp/opencode/audio-cpp-wave2/build-patched-cpu/bin/audiocpp_cli \
  --package Reverb-TTS-package --reverb Reverb-TTS --codec higgs-audio-v2-tokenizer
python3 tests/reverb/check_quality.py --cli /tmp/opencode/audio-cpp-wave2/build-patched-cpu/bin/audiocpp_cli \
  --whisper whisper-small.en --model Reverb-TTS-GGUF/reverb-tts-q8_0.gguf \
  --reverb Reverb-TTS --codec higgs-audio-v2-tokenizer
```

Record frontend failure count, parity sample counts and correlation (expect > 0.9999, ideally 1.00000000), and WER for both packages/backends. Gate result: **Not run**.

## 4. Seed-42 same-backend byte parity

Write artifacts only under `/tmp/opencode/audio-cpp-wave2`. Use the same model, quant, backend, device, threads, text, and options for baseline and patched. Run once on CPU and repeat on each GPU backend under test.

Preset path:

```sh
for arm in base patched; do
  /tmp/opencode/audio-cpp-wave2/build-${arm}-cpu/bin/audiocpp_cli --task tts --family reverb \
    --model Reverb-TTS-GGUF/reverb-tts-q8_0.gguf --backend cpu --threads 4 \
    --text "Hello from Reverb." --request-option voice_id=en_male_narrator_1 \
    --request-option seed=42 \
    --out /tmp/opencode/audio-cpp-wave2/${arm}-seed42.wav --log \
    > /tmp/opencode/audio-cpp-wave2/${arm}-seed42.log
done
sha256sum /tmp/opencode/audio-cpp-wave2/base-seed42.wav /tmp/opencode/audio-cpp-wave2/patched-seed42.wav
cmp /tmp/opencode/audio-cpp-wave2/base-seed42.wav /tmp/opencode/audio-cpp-wave2/patched-seed42.wav
```

Clone path using the checked-in public fixture and its public transcript:

```sh
REF_TEXT="Some call me nature. Others call me Mother Nature. I've been here for over four point five billion years. twenty-two thousand five hundred times longer than you."
for arm in base patched; do
  /tmp/opencode/audio-cpp-wave2/build-${arm}-cpu/bin/audiocpp_cli --task clon --family reverb \
    --model Reverb-TTS-GGUF/reverb-tts-q8_0.gguf --backend cpu --threads 4 \
    --text "The final render is ready for review." --voice-ref assets/resources/b.wav \
    --request-option "reference_text=${REF_TEXT}" --request-option language=en \
    --request-option seed=42 \
    --out /tmp/opencode/audio-cpp-wave2/${arm}-clone-seed42.wav --log \
    > /tmp/opencode/audio-cpp-wave2/${arm}-clone-seed42.log
done
sha256sum /tmp/opencode/audio-cpp-wave2/base-clone-seed42.wav /tmp/opencode/audio-cpp-wave2/patched-clone-seed42.wav
cmp /tmp/opencode/audio-cpp-wave2/base-clone-seed42.wav /tmp/opencode/audio-cpp-wave2/patched-clone-seed42.wav
```

Expected same-backend result: identical SHA-256 and `cmp` exit 0 for baseline and patched. Do not compare different backends or different thread counts for byte identity. Gate result: **Not run**.

## 5. Long-form chunker request

Use this 103-word synthetic paragraph (public sentences, no personal voice data). Write it to `/tmp/opencode/audio-cpp-wave2/longform.txt`:

```text
Please remind me to call the dentist tomorrow morning before work. The quick brown fox jumps over the lazy dog near the riverbank. Voice control on Linux should feel fast, private and dependable. She opened the window and let the cool evening air into the room. Our team will review the proposal and send feedback by Friday. If the build fails again, check the logs before you restart the server. The morning train arrived on time while rain tapped softly on the station roof. We packed the samples and labeled every box before the courier arrived. The final render is ready for review.
```

Run baseline and patched on the same backend:

```sh
for arm in base patched; do
  /usr/bin/time -v /tmp/opencode/audio-cpp-wave2/build-${arm}-cpu/bin/audiocpp_cli \
    --task tts --family reverb --model Reverb-TTS-GGUF/reverb-tts-q8_0.gguf \
    --backend cpu --threads 4 --text "$(cat /tmp/opencode/audio-cpp-wave2/longform.txt)" \
    --request-option voice_id=en_female_narrator --request-option seed=42 \
    --out /tmp/opencode/audio-cpp-wave2/${arm}-longform.wav --log \
    > /tmp/opencode/audio-cpp-wave2/${arm}-longform.log \
    2> /tmp/opencode/audio-cpp-wave2/${arm}-longform.time
done
```

Record whether the framework chunker split the request, number of chunks, per-chunk seeds, graph rebuild/reuse lines, and timing. Gate result: **Not run**.

## 6. Long-lived 12-request session

Create `/tmp/opencode/audio-cpp-wave2/requests.json` using only generic prompts and `assets/resources/b.wav`:

```sh
python3 - <<'PY'
import json
from pathlib import Path

texts = [
    "The quick brown fox jumps over the lazy dog near the riverbank.",
    "Please remind me to call the dentist tomorrow morning before work.",
    "Voice control on Linux should feel fast, private and dependable.",
    "She opened the window and let the cool evening air into the room.",
    "Our team will review the proposal and send feedback by Friday.",
    "If the build fails again, check the logs before you restart the server.",
]
ref_text = ("Some call me nature. Others call me Mother Nature. I've been here for over four point five "
            "billion years. twenty-two thousand five hundred times longer than you.")
requests = []
for i, text in enumerate(texts):
    requests.append({"id": f"preset_{i}", "text": text, "seed": i,
                     "voice_id": "en_female_narrator"})
    requests.append({"id": f"clone_{i}", "text": text, "seed": i,
                     "voice_ref": "assets/resources/b.wav",
                     "reference_text": ref_text, "language": "en"})
Path("/tmp/opencode/audio-cpp-wave2/requests.json").write_text(json.dumps({"requests": requests}, indent=2))
PY

for arm in base patched; do
  /usr/bin/time -v /tmp/opencode/audio-cpp-wave2/build-${arm}-cpu/bin/audiocpp_cli \
    --task tts --family reverb --model Reverb-TTS-GGUF/reverb-tts-q8_0.gguf \
    --backend cpu --threads 4 --request-sequence /tmp/opencode/audio-cpp-wave2/requests.json \
    --out-dir /tmp/opencode/audio-cpp-wave2/${arm}-session --log \
    > /tmp/opencode/audio-cpp-wave2/${arm}-session.log \
    2> /tmp/opencode/audio-cpp-wave2/${arm}-session.time
done
```

Confirm 12 WAV outputs per arm, graph/cache reuse across requests, no graph rebuild on same-length requests, and peak VRAM under repeated requests. Gate result: **Not run**.

## 7. Timing breakdown and RSS/VRAM comparison

Use the logs above plus at least 3 warm runs per arm on the same backend/model/threads (alternate baseline and patched runs to limit drift; record every run, median, and range). Extract the timing scalars:

```sh
grep -E "reverb\.(generate_ms|prefix_ms|passes_ms|d2h_ms|sampling_ms|build_target_ms|decode_ms)|reverb\.target|session\.wall_ms" \
  /tmp/opencode/audio-cpp-wave2/patched-seed42.log | head -80
grep -E "reverb\.(generate_ms|prefix_ms|passes_ms|d2h_ms|sampling_ms|build_target_ms|decode_ms)|reverb\.target|session\.wall_ms" \
  /tmp/opencode/audio-cpp-wave2/base-seed42.log | head -80
```

Report a before/after table with these rows, all **Not run** until filled:

| Metric | Baseline | Patched | Notes |
|---|---:|---:|---|
| `reverb.passes_ms` | Not run | Not run | Includes mask/ID upload + graph compute + sync |
| `reverb.d2h_ms` | Not run | Not run | Logits GPU-to-host only |
| `reverb.sampling_ms` | Not run | Not run | Main + polish host sampling |
| `reverb.build_target_ms` | Not run | Not run | Both target graphs on frames change |
| `reverb.prefix_ms` | Not run | Not run | Existing window; overlaps target build on frames change |
| `reverb.generate_ms` | Not run | Not run | End-to-end generator |
| Process peak RSS | Not run | Not run | From `/usr/bin/time -v` |
| GPU peak VRAM above idle | Not run | Not run | From `nvidia-smi` sampling or backend log |
| Logits D2H bytes | Not run | Not run | Derive from buffer logs or row count |

For GPU runs, sample VRAM around the workload (for example every 0.5 s) with:

```sh
while sleep 0.5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done \
  > /tmp/opencode/audio-cpp-wave2/gpu-mem.log &
# run one workload; stop the sampler and record idle, peak, and post-run values
```

Do not report the expected 55.8 MB to 18 MB logits traffic reduction as measured. Calculate the expected reduction from row counts (80 to 26 row-frames, about 67.5%) and report measured bytes only after logging actual buffer sizes.

## 8. Explicit Not run gates and reporting rules

- Build, ctest, `check_loader_catalog_sync.py`: **Not run**.
- `check_frontend.py`, `check_parity.py`, `check_quality.py`: **Not run**.
- Seed-42 same-backend byte-identical WAV hash check (preset and clone): **Not run**.
- Long-form 103-word chunker request: **Not run**.
- Long-lived 12-request session and graph reuse confirmation: **Not run**.
- Timing breakdown, RSS, VRAM, and logits byte counts: **Not run**.
- CPU, CUDA, Vulkan, Metal backends: **Not run**. Metal is untested for Reverb at HEAD.

Report only actual command outputs and artifacts stored under `/tmp/opencode/audio-cpp-wave2`. Include exact commands, commit SHA, patch SHA-256, backend/device/threads, package path, model quant, every warm run value, and any failed or skipped run. A successful patch check is not runtime evidence.
