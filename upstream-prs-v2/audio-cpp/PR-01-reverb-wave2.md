# reverb: slice target head outputs and upload polish mask once

## Focus

One focused community-model PR for `reverb` (`0xShug0/audio.cpp`). It changes only three existing Reverb files and does not touch framework, backend, GGML, docs, tools, or tests:

- `include/engine/community_models/reverb/generator.h`: adds `d2h_ms` and `build_target_ms` timing counters and clarifies timing comments.
- `src/community_models/reverb/generator.cpp`: splits the target graph into main and polish graphs, projects only the head row slices each pass reads, omits the zero main mask, uploads the polish mask once, and threads the independent host `log_softmax` rows.
- `src/community_models/reverb/session.cpp`: logs `reverb.passes_ms`, `reverb.d2h_ms`, `reverb.sampling_ms`, and `reverb.build_target_ms`.

No new files. No standalone `reverb_sm61` engine files. No personal voice data or private assets. Open-PR limit respected: keep no more than 3 PRs open at once, including draft PRs.

## What changes

- **Target graph split:** `target_graph` becomes `target_main` and `target_polish`; both are built on a frames change and timed by `build_target_ms`. The main graph has no mask (attends to all keys), and the polish graph carries the mask with `polish_bias`.
- **Head row slices:** the main graph computes head rows `0..2*codes`; the polish graph computes rows `2*codes..8*codes` and `4*codes..8*codes`. Outputs are standard `ggml_view_2d` views passed to `ggml_mul_mat`.
- **Single polish mask upload:** the zero main mask is removed. The polish mask is uploaded once, before the first polish pass.
- **Host sampling:** `log_probs` reads the relevant head slice from host memory and runs independent rows on up to 4 threads. Polish-1 codebooks 2-3 use raw `argmax` on the first polish slice. Guidance offsets are aligned with `(c * F + f) * K`.
- **Timing:** `passes_ms` covers upload + graph compute + sync; `d2h_ms` measures logits GPU-to-host copies separately; `sampling_ms` includes main and polish host sampling; `build_target_ms` covers both target graph builds when frames change.

## Expected traffic reduction

The head geometry is unchanged; only the requested output rows are copied to the host. With 8 codebooks and 10 target passes, the baseline copies 80 row-frames of logits. The patched path copies 8 main passes x 2 rows + 1 polish pass x 6 rows + 1 polish pass x 4 rows = 26 row-frames, so the expected logits D2H reduction is about 67.5% (26/80 of baseline bytes).

Prior local notes recorded about 55.8 MB of logits D2H traffic shrinking to about 18 MB. That is an expected design figure from the row counts and prior local measurements; it was not re-measured at HEAD `d6a633d1fdc0c5f88f9df385750b305dadf95528` while preparing this draft.

Tradeoff: two target graphs use more persistent graph storage and workspace than one, and both are rebuilt on every frames change. The polish graph computes both polish slices on every polish pass (rows 2-7 and 4-7) because a third graph costs more on each sentence-level frames change than it saves on short takes. This tradeoff must be measured for RSS and VRAM per backend before merge.

## Build and validation commands

Run from the audio.cpp checkout root. Keep baseline and patched builds in separate directories on the same commit/flags so the only difference is the patch.

### Baseline build

```sh
# Unpatched HEAD d6a633d1fdc0c5f88f9df385750b305dadf95528 in a clean worktree
cmake -S . -B build-base -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=reverb \
  -DENGINE_BUILD_TESTS=ON -DENGINE_BUILD_MODEL_TESTS=ON \
  -DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_VULKAN=OFF
cmake --build build-base --target audiocpp_cli audiocpp_server audiocpp_gguf \
  reverb_rules_test reverb_frontend_probe -j 8
```

### Patched build (CPU)

```sh
git apply --check "$STACK/upstream-prs-v2/audio-cpp/01-reverb-wave2-head-slices.patch"
git apply "$STACK/upstream-prs-v2/audio-cpp/01-reverb-wave2-head-slices.patch"
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=reverb \
  -DENGINE_BUILD_TESTS=ON -DENGINE_BUILD_MODEL_TESTS=ON \
  -DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_VULKAN=OFF
cmake --build build-cpu --target audiocpp_cli audiocpp_server audiocpp_gguf \
  reverb_rules_test reverb_frontend_probe -j 8
```

### CUDA and Vulkan builds

Use the same model/tests flags with `-DENGINE_ENABLE_CUDA=ON` or `-DENGINE_ENABLE_VULKAN=ON` and the same build targets. Record the exact backend device and flags.

### Model-independent rules test and catalog sync

```sh
ctest --test-dir build-cpu -R reverb_rules_test --output-on-failure
python3 tools/check_loader_catalog_sync.py
```

`reverb_rules_test` is registered under the model category but needs no checkpoints. It must pass before and after the patch.

### Model package paths

Use public upstream or local package paths. No personal voice data or private recordings are included.

- Upstream weights snapshot: `software-mansion/Reverb-TTS` revision `v1.0.0`, placed at `Reverb-TTS` (or `$HOME/models/Reverb-TTS`).
- Codec snapshot: `eustlb/higgs-audio-v2-tokenizer` revision `0e3a9177c2991016b8e5e17d23aa474ee665bef2`, placed at `higgs-audio-v2-tokenizer` (or `$HOME/models/higgs-audio-v2-tokenizer`).
- Package output of `tools/gguf/reverb_convert.py`: `Reverb-TTS-package` (or `$HOME/models/Reverb-TTS-package`).
- GGUF model: `Reverb-TTS-GGUF/reverb-tts-q8_0.gguf` or `Reverb-TTS-GGUF/reverb-tts-f16.gguf` (from `JRufer/Reverb-TTS-GGUF`, or generated by `tools/gguf/reverb_convert.py`).
- Checked-in reference fixture for cloning: `assets/resources/b.wav` (public repository asset).
- ASR scorer snapshot for quality runs: `openai/whisper-small.en`, placed at `whisper-small.en` (or `$HOME/models/whisper-small.en`).

Generate a package:

```sh
python3 tools/gguf/reverb_convert.py --reverb Reverb-TTS --codec higgs-audio-v2-tokenizer \
  --output Reverb-TTS-package \
  --audiocpp-gguf build-cpu/bin/audiocpp_gguf --gguf Reverb-TTS-GGUF/reverb-tts-q8_0.gguf --type q8_0
```

### Frontend path and parity checks

```sh
python3 tests/reverb/check_frontend.py build-cpu/bin/reverb_frontend_probe
python3 tests/reverb/check_parity.py --cli build-cpu/bin/audiocpp_cli \
  --package Reverb-TTS-package --reverb Reverb-TTS --codec higgs-audio-v2-tokenizer
```

Expected: frontend probe reports 0 failures; parity gives equal sample counts and waveform correlation above 0.9999 (ideally 1.00000000). This PR does not change codebook sampling math, so the parity expectation is unchanged.

### Intelligibility check

```sh
python3 tests/reverb/check_quality.py --cli build-cpu/bin/audiocpp_cli \
  --whisper whisper-small.en --model Reverb-TTS-GGUF/reverb-tts-q8_0.gguf \
  --reverb Reverb-TTS --codec higgs-audio-v2-tokenizer
```

Expected: no WER regression versus the same package on baseline; record actual WER for each package and backend.

### Seed-42 same-backend byte parity

Use identical model, quant, backend, threads, and request options for baseline and patched runs. Write only to an ignored output directory such as `/tmp/opencode/reverb-wave2`.

```sh
mkdir -p /tmp/opencode/reverb-wave2
build-base/bin/audiocpp_cli --task tts --family reverb \
  --model Reverb-TTS-GGUF/reverb-tts-q8_0.gguf --backend cpu --threads 4 \
  --text "Hello from Reverb." --request-option voice_id=en_male_narrator_1 \
  --request-option seed=42 --out /tmp/opencode/reverb-wave2/baseline-seed42.wav \
  --log > /tmp/opencode/reverb-wave2/baseline-seed42.log
build-cpu/bin/audiocpp_cli --task tts --family reverb \
  --model Reverb-TTS-GGUF/reverb-tts-q8_0.gguf --backend cpu --threads 4 \
  --text "Hello from Reverb." --request-option voice_id=en_male_narrator_1 \
  --request-option seed=42 --out /tmp/opencode/reverb-wave2/patched-seed42.wav \
  --log > /tmp/opencode/reverb-wave2/patched-seed42.log
sha256sum /tmp/opencode/reverb-wave2/baseline-seed42.wav \
  /tmp/opencode/reverb-wave2/patched-seed42.wav
cmp /tmp/opencode/reverb-wave2/baseline-seed42.wav \
  /tmp/opencode/reverb-wave2/patched-seed42.wav
```

Repeat with the clone path using `--task clon --voice-ref assets/resources/b.wav` and the public fixture transcript from `tests/reverb/check_quality.py` (`REFERENCE_TEXT`), plus the same seeded deterministic options. The patched and baseline WAV hashes are expected to be byte-identical on the same backend because RNG, sampler code, and row ordering are unchanged; the prior local hash prefix `f224ec3a` must be re-measured at HEAD before submission and must not be pasted as current evidence.

### Long-lived session and long-form chunker

Run one 12-request `--request-sequence` session (6 preset, 6 cloned from `assets/resources/b.wav`) and a 103-word synthetic long-form request through the framework text chunker on both baseline and patched builds. Use `--log` and compare graph build/reuse lines, timing scalars, RSS, and peak VRAM. Keep logs and WAVs under `/tmp/opencode/reverb-wave2`; do not commit them. Detail commands and JSON layout are in `bench-plan.md`.

## Verification and validation status

- Patch application: verified locally with `git apply --check` against HEAD `d6a633d1fdc0c5f88f9df385750b305dadf95528`; exits 0.
- Runtime build, tests, parity, quality, seed-42 byte parity, long-lived session, long-form chunker, RSS, and VRAM measurements: **Not run** while preparing this draft (no checkpoint weights, built binaries, or GPU on the drafting host).
- Backends tested: **Not run** for CPU, CUDA, Vulkan, or Metal.
- Backends not tested: CPU, CUDA, Vulkan, and Metal all remain to be run on the validation host. Metal is untested for Reverb at HEAD per `docs/models/reverb.md` and is not claimed here.

The PR must not be submitted until the commands above are run and actual outputs are recorded. Do not report expected figures as measured results.

## Timing, RSS, and VRAM notes to report after running

Record these from `--log` for baseline and patched, same model/backend/threads, at least 3 warm runs:

- `reverb.prefix_ms`, `reverb.passes_ms`, `reverb.d2h_ms`, `reverb.sampling_ms`, `reverb.build_target_ms`, `reverb.generate_ms`, `reverb.decode_ms`, and wall time.
- Per-backend buffer/graph allocation logs for `reverb.target.main` and `reverb.target.polish` versus the baseline `reverb.target`.
- Process peak RSS via `/usr/bin/time -v` and GPU memory above idle via `nvidia-smi` sampling or backend logs.
- Long-lived 12-request session graph reuse lines and peak VRAM under repeated requests.
- Long-form chunker run: split pieces, per-piece timing, and total wall time.

Expected qualitative changes to confirm or reject with measurements: fewer D2H bytes and lower `d2h_ms`; lower host sampling time; higher persistent graph memory and a `build_target_ms` cost when frames change; `passes_ms` includes uploads, and `sampling_ms` includes polish work. Prior local measurements in `docs/TTS.md` came from a different tree and commit; treat them as unverified until repeated at HEAD.

## Known limitations and risks

- Two target graphs raise persistent graph/workspace memory and rebuild both graphs when frames change; measure RSS and VRAM on CPU, CUDA, and Vulkan.
- Timing semantics changed/added in additive fields: `passes_ms` includes mask/ID uploads and graph sync; `d2h_ms` covers only logits host copies; `sampling_ms` includes main and polish sampling; `build_target_ms` covers both graph builds and overlaps the existing `prefix_ms` window on frames-change requests.
- Polish-1 codebooks 2-3 use raw `argmax(z)` instead of `argmax(log_softmax(z))`. The two agree mathematically; an exact fp32 tie could break differently due to rounding, though ties are an edge case.
- The polish graph computes both polish head slices on every polish pass; this is deliberate to avoid a third graph build cost on short requests.
- Vulkan/Metal row-view alignment and backend behavior for the new head slices were not tested here. Metal remains untested for Reverb at HEAD.
- Cross-backend bitwise output identity is not guaranteed; byte parity is expected only for the same backend, model, threads, and request options.
- No Verbalis normalization, no streaming, and no personal voice data are part of this PR.
