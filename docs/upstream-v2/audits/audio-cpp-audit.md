# audio.cpp Audit — Scope E (`SM61-050`)

Live mirror: `.upstream-cache/audio.cpp` at HEAD `d6a633d1fdc0c5f88f9df385750b305dadf95528` (`main`, Apache-2.0). `CONTRIBUTING.md` exists; `AGENTS.md` = `NONE_AT_HEAD`. Local patch: `patches/audio.cpp/0001-reverb-wave2.patch` (base `5b1cd7d` inventory; patch pre-image blobs match HEAD exactly: `generator.h` `c11510e`, `generator.cpp` `097fa98`, `session.cpp` `9216557`). `git apply --check` at HEAD exits 0 — no rebase needed.

`gh` live status: **LIVE_OK** on 2026-12-20 (read-only PR/issue/search succeeded; no API error/limit). #1401 merged 2026-11-30 (`Add Reverb-TTS community model`), #1786 and #1693 merged (prompt normalization), issue #1785 closed. No open Reverb PR/issue found; open PR list contains no Reverb follow-up. Dedup PASS; re-check before human submission.

## Hunk-by-hunk comparison against HEAD

All hunks apply cleanly at HEAD:

| File / hunk | Patch lines | HEAD target | Change |
|---|---|---|---|
| `include/engine/community_models/reverb/generator.h` `@@ -42,8 +42,10 @@` | 5-16 | `ReverbGeneratorStats` `:43-48` | Adds `double d2h_ms`, `double build_target_ms` and comments; additive only |
| `src/community_models/reverb/generator.cpp` `@@ -24,6 +24,7 @@` | 22-28 | include block `:19-27` | Adds `#include <thread>` |
| `src/community_models/reverb/generator.cpp` `@@ -118,8 +119,11 @@` | 30-42 | `TargetGraph` `:117-124` | `logits` tensor pointer becomes `std::vector<ggml_tensor *> logits` for head slices; mask comment |
| `src/community_models/reverb/generator.cpp` `@@ -136,7 +140,8 @@` | 44-50 | cache/prefix target `:135-139` | Replaces single `target_graph` with `target_main` + `target_polish` |
| `src/community_models/reverb/generator.cpp` `@@ -239,7 +244,8 @@` | 54-63 | `build_prefix` `:239-243` | Resets both target graphs |
| `src/community_models/reverb/generator.cpp` `@@ -309,27 +315,48 @@` | 68-119 | `build_target` `:312-338` | Signature `build_target(frames, polish)`; labels `reverb.target.main`/`reverb.target.polish`; polish mask only; `head_view` row slices create outputs in `t->logits` |
| `src/community_models/reverb/generator.cpp` `@@ -441,16 +468,18 @@` | 124-145 | `generate` build/reuse `:444-458` | Builds `target_main` then `target_polish`; records `build_target_ms`; removes `plain` mask; builds only `polish` mask |
| `src/community_models/reverb/generator.cpp` `@@ -458,14 +487,17 @@` | 148-185 | pass lambda/timing `:460-494` | Host vectors `host_main`/`host_polish1`/`host_polish2`; `pass(use_polish, host, out)` selects graph and uploads polish mask once; splits `passes_ms`/`d2h_ms`; `log_probs(slice_base, first_codebook, count, src)` threaded up to 4 independent rows |
| `src/community_models/reverb/generator.cpp` `@@ -515,9 +578,9 @@` | 235-240 | step loop `:515-523` | Main steps call `pass(false, host_main, impl.target_main->logits[0])`, `log_probs(0,0,2,host_main)` |
| `src/community_models/reverb/generator.cpp` `@@ -573,27 +636,34 @@` | 247-283 | polish path `:575-596` | Polish-1 raw `argmax` on `host_polish1` for codebooks 2-3; `log_probs(2,4,4,host_polish1)`; `pass(true, host_polish2, impl.target_polish->logits[1])`; `log_probs(4,4,4,host_polish2)`; corrected offset `(c * F + f) * K`; adds `sampling_ms` |
| `src/community_models/reverb/session.cpp` `@@ -283,7 +283,12 @@` | 290-302 | timing logs `:284-287` | Adds `reverb.passes_ms`, `reverb.d2h_ms`, `reverb.sampling_ms`, `reverb.build_target_ms` |

## Backend neutrality / parity

- **Target graph split:** `core::PreparedGraph(*execution, ...)` on same `execution` backend (`generator.cpp:316-318`) — backend-neutral. Cost: two target graphs persistent storage/workspace; both built on frames change (recorded by `build_target_ms`), must measure RSS/VRAM.
- **Head row slices (~67.5% D2H reduction, ~75% codebook rows):** main graph `head_view(0, 2*a.codes)`, polish-1 `head_view(2*a.codes, 6*a.codes)`, polish-2 `head_view(4*a.codes, 4*a.codes)` (`a.codes=1025` = `V`); 10 passes x 8 rows = 80 row-frames -> 8x2 + 6 + 4 = 26 row-frames. Standard `ggml_view_2d` + `ggml_mul_mat`, same pattern used in `src/models/breeze_tts/generator.cpp:741,1079`, `pocket_tts/graph_common.h:31-39`, `demucs/pipeline.cpp:414,440`, `community_models/edda_asr/runtime.cpp:424`. Vulkan/Metal row alignment untested (Metal untested for Reverb at HEAD per `docs/models/reverb.md:18-20`).
- **Single mask upload:** main graph `mask=nullptr`; `ggml_soft_max_ext` accepts null mask (same as `src/framework/conditioners/musiccoca_runtime.cpp:243`). `mask_is_polish` starts false; polish mask uploaded once on first polish pass; polish bias behavior preserved (`generator.cpp:451-458`).
- **Timing stats:** host `steady_clock`/`elapsed_ms`; `passes_ms` includes mask/ID uploads though header comment says excluded (low-severity comment mismatch to fix or note); `sampling_ms` now includes polish sampling; `d2h_ms` wraps `ggml_backend_tensor_get`; `build_target_ms` on frames change only. Session adds timing log scalars only.
- **Seed-42 / parity:** RNG untouched (`std::mt19937 rng(seed)` at `generator.cpp:505-546`); codebook row bases aligned (`0,0,2`; `2,4,4`; `4,4,4`), guidance offset corrected to `(c*F+f)*K`. Polish-1 raw `argmax(z) == argmax(log_softmax(z))` mathematically; fp32 tie rounding is the only edge difference. Threaded rows write disjoint slices, no shared mutation/order dependency; `<thread>` portable, `Threads::Threads` linked. Same-backend seed-42 WAV hash expected byte-identical; cross-backend bitwise identity not guaranteed. Local prior result `f224ec3a...` must be re-measured at HEAD before PR.

## Routing table

| ID | Target Repo | patch_target | disposition | Proposed PR/Issue slug | Priority | Dedup status | Blocker |
|---|---|---|---|---|---|---|---|
| `SM61-050` | `0xShug0/audio.cpp` | root (`generator.h`, `generator.cpp`, `session.cpp`) | `PR_DIRECT` — one focused PR | `audio-cpp-reverb-target-graph-slices` | P1 | PASS: `gh` live 2026-12-20, #1401 merged, no open Reverb PR/issue | Needs reproducible runtime validation on CPU/CUDA/Vulkan (Metal untested), before/after timing + RSS/VRAM, seed-42 parity; max 3 open PRs including drafts; human submit only |

Explicit exclusions: `SM61-051`..`SM61-055` (`reverb_sm61` standalone CUDA engine, local Python/bench/config/report artifacts, `docs/TTS.md`) stay local and are NOT part of the PR. Zero personal voice data; use existing `assets/resources/b.wav` or synthetic prompts; outputs to ignored/`/tmp` paths; no committed checkpoints/WAV/build dirs/logs.

## Minimal single-PR split

One PR, three files, no framework/GGML/backend changes:
- `include/engine/community_models/reverb/generator.h`: additive `d2h_ms`, `build_target_ms` stats.
- `src/community_models/reverb/generator.cpp`: split main/polish target graphs, head row slices, single polish mask upload, host sampling parallelism, timing.
- `src/community_models/reverb/session.cpp`: timing log scalars.

Hunks are coupled; do not split timing into a separate PR unless maintainers request. Fix/clarify `passes_ms` comment before submission.

## Validation plan (`CONTRIBUTING.md` community-model rules)

Runtime validation is mandatory and cannot be code inspection only. Include exact build commands, run commands, package/model paths, output artifact paths, parity/path results, backend tested, timing/RTF/RSS/VRAM notes, known limitations, long-lived multi-request session, long-form chunker request, cache/graph reuse logs, peak VRAM under repeated requests.

Build (separate patches baseline vs patched):
```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=reverb \
  -DENGINE_BUILD_TESTS=ON -DENGINE_BUILD_MODEL_TESTS=ON \
  -DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_VULKAN=OFF
cmake --build build-cpu --target audiocpp_cli audiocpp_server audiocpp_gguf \
  reverb_rules_test reverb_frontend_probe -j 8
ctest --test-dir build-cpu -R reverb_rules_test --output-on-failure
python tools/check_loader_catalog_sync.py
```
CUDA/Vulkan builds per `-DENGINE_ENABLE_CUDA=ON` / `-DENGINE_ENABLE_VULKAN=ON` (same model set/tests flags). Unpatched HEAD baseline in a separate worktree/build dir.

Model package paths (from `tests/reverb/README.md`): `Reverb-TTS` (`software-mansion/Reverb-TTS` v1.0.0), `higgs-audio-v2-tokenizer` revision `0e3a9177c2991016b8e5e17d23aa474ee665bef2`, `Reverb-TTS-package` from `tools/gguf/reverb_convert.py`, GGUF q8_0/f16; fixture `assets/resources/b.wav`.

Parity/quality:
```sh
python tests/reverb/check_frontend.py build-cpu/bin/reverb_frontend_probe
python tests/reverb/check_parity.py --cli build-cpu/bin/audiocpp_cli \
  --package Reverb-TTS-package --reverb Reverb-TTS --codec higgs-audio-v2-tokenizer
python tests/reverb/check_quality.py --cli build-cpu/bin/audiocpp_cli \
  --whisper whisper-small.en --model Reverb-TTS-GGUF/reverb-tts-q8_0.gguf
```
Expect equal sample count and waveform correlation > 0.9999 (ideally 1.00000000), WER 0 or no regression; record exact package/precision/backend/threads. Seed parity: run baseline vs patched same model/backend/options with `--request-option seed=42`, compare WAV SHA-256 (`f224ec3a...` local prior, rerun at HEAD), plus cloned path with `assets/resources/b.wav`.

Timing/RSS/VRAM: warm runs >=3, same backend/model/threads, `--log` capturing `reverb.generate_ms`, `prefix_ms`, `passes_ms`, `d2h_ms`, `sampling_ms`, `build_target_ms`, `reverb.target.main.*` / `reverb.target.polish.*` buffers vs baseline single graph; `/usr/bin/time -v` RSS and GPU peak VRAM; long-lived `--request-sequence` 12 preset/clone requests confirming graph reuse and peak VRAM; long-form request (103-word paragraph from `tests/reverb/validation.md:63-64`) through chunker. Report honest residual risks: two-graph memory/build cost, `sampling_ms` includes polish, `passes_ms` includes uploads, polish-1 argmax tie edge, Metal untested if not run.
