# Benchmark and validation plan — parakeet.cpp SM61 pack

Use relative paths from `$STACK` (the workspace root) or a clean upstream checkout. Do not commit raw logs, model weights, generated audio/transcripts, secrets, or private absolute paths into patches or PR drafts. All fixtures must be public or synthetic; do not use personal voice recordings.

## 1. WER and RTF A/B protocol

Run the A/B comparison on French audio and LibriSpeech fixtures. Use the same converted GGUF models, sample rate, thread count, backend, and options for every arm. Record raw per-run WER, RTF, wall time, peak RSS, and peak VRAM (when available); do not report only averages.

### Datasets and fixtures

- LibriSpeech public fixtures, including `tests/fixtures/speech.wav` and `tests/fixtures/clip.wav` as used by the existing tests; longer public LibriSpeech clips if available.
- French-language public or synthetic clips for the multilingual/parakeet French path. Keep the clip list and checksums in the local report, not in the patch.
- No personal data, private voice samples, or user-provided recordings.

### Arms and controls

For the parent fused conformer patch (`SM61-043`):

- `A` = CUDA default (fused conv/attention and Q8 prep enabled when the backend is CUDA).
- `B` = unfused CUDA with `PARAKEET_NO_FUSED_CONV=1 PARAKEET_NO_FUSED_ATTN=1 PARAKEET_NO_Q8_PWCONV=1 PARAKEET_NO_Q8_TDT=1`.
- Run interleaved `A/B/B/A`; include a warm second run and report every run.
- Required parity: WER must match the unfused/CPU baseline on the same model and audio set (no regression), and the reference transcript must match on `tests/fixtures/speech.wav`:
  `Well, I don't wish to see it any more, observed Phoebe, turning away her eyes. It is certainly very like the old portrait.`
- Report RTF for each arm. A speedup is not accepted if WER regresses or a non-CUDA fallback breaks.

For the parent cooperative TDT batch patch (`SM61-044`):

- `A` = CUDA cooperative TDT batch path.
- `B` = `PARAKEET_NO_GPU_TDT=1` (host/upstream baseline) and CPU oracle.
- Test batch sizes `B=1, 2, 4, 8, 16`, including the `kMaxSlice=4` boundaries.
- Required parity: bit-identical/acceptable GPU parity per the documented batching contract, same token/word output versus CPU or upstream generic batch within the documented tolerance, and no WER regression on French/LibriSpeech sets.
- Verify fallback when packed Q8 weights are absent and on CPU/Metal/Vulkan/ROCm.

For the kernel patches (`SM61-041`/`SM61-042`), validate through the parent arms above and include direct synthetic parity output for attention/TDT up to the documented tolerance.

## 2. ptxas 0-stack / 0-spill gate

For each CUDA architecture, build the ggml CUDA sources (through the parakeet build) with ptxas verbose output and inspect the new kernel resource reports. Required architectures:

- `sm_61`
- `sm_70`
- `sm_75`
- `sm_80`
- `sm_86`
- `sm_89`
- `sm_90`
- `sm_120a`

Gate: each new kernel must report **0 bytes stack frame** and **0 bytes spill stores/loads** (0 stack / 0 spill). Record the exact arch list, compiler/CUDA version, and ptxas lines in the PR description outside the patch.

Example architecture guard build (repeat per arch; use `$STACK` or the checkout root):

```sh
cmake -S . -B build-cuda-50v61 \
  -DPARAKEET_BUILD_TESTS=ON -DGGML_NATIVE=OFF \
  -DPARAKEET_GGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="50-virtual;61-real"
cmake --build build-cuda-50v61 -j
```

Also build a real-architecture sweep with `-DCMAKE_CUDA_ARCHITECTURES="61-real"`, then `"70-real;75-real;80-real;86-real;89-real;90-real;120a-real"`. Confirm the `50-virtual` pass compiles through the scalar fallback for the TDT byte-dot helper and does not emit unsupported direct instructions. `Not run` unless actually executed.

## 3. Model-independent and model-dependent ctest

Model-independent checks on CPU:

```sh
cmake -S . -B build -DPARAKEET_BUILD_TESTS=ON -DGGML_NATIVE=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure -LE model
```

Model-dependent checks use environment variables and skip with exit code 77 when models are absent:

```sh
export PARAKEET_TEST_GGUF=/tmp/parakeet.gguf
export PARAKEET_TEST_BASELINE=/tmp/baseline.gguf
export PARAKEET_TEST_BASELINE_SPEECH=/tmp/baseline_speech.gguf
ctest --test-dir build --output-on-failure
```

Relevant batching/TDT and conformer tests include the existing transducer, exact-batch, C-API batch, transcript, streaming, and reference transcript checks. Also run the CLI transcript check on `tests/fixtures/speech.wav` and compare to the reference transcript above. Use only temporary paths under `/tmp/opencode` or a disposable build directory; do not encode personal paths in the pack.

## 4. CPU / Metal / Vulkan / HIP compile gates

Every parent and submodule candidate must compile in the following configurations (record exact result or explicit `Not run`):

- CPU-only: `cmake -S . -B build-cpu -DPARAKEET_BUILD_TESTS=ON -DGGML_NATIVE=OFF && cmake --build build-cpu -j`
- CUDA default multi-arch (`50-virtual;61-real`) and real sm_61 (`61-real`) as above.
- Vulkan: configure with `-DPARAKEET_GGML_VULKAN=ON` (or the equivalent project option) and build.
- Metal/macOS: configure/build on macOS with the project's Metal option.
- HIP/ROCm: configure/build with the project's HIP option and verify the scalar/HIP wrapper path and CUDA-only parent guards leave existing behavior intact.

For CPU/Metal/Vulkan/HIP, confirm custom ops are not emitted, the explicit CUDA predicate returns false, and the existing unfused/host paths run. `Not run` for any configuration not executed.

## 5. Zero profiler pollution gate

After generating patches and drafts, run the pack guard grep against all files under `upstream-prs-v2/parakeet/` using the stripped debug profiler identifier list from `docs/upstream-v2/audits/parakeet-audit.md` (keep the literal list outside this pack). The gate must print no matches. Do not paste debug macro/environment names into the pack. Also check runtime stderr from CPU/CUDA smoke tests for profiler stage lines; output must be clean.

## 6. Local evidence policy

- Clearly label any prior measurements as prior and not rerun during pack generation.
- State `Not run` for every build, ptxas inspection, GPU runtime, model test, WER/RTF measurement, and reference transcript check not executed in the current session.
- Save raw logs only locally; never commit raw benchmark logs, model files, generated audio, or private paths.
