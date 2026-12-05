# Build — pinned versions and commands

Tested with CUDA 12.8 on `sm_61` (GTX 1080). `scripts/build-all.sh` implements
the same commands.

## Prerequisites

- Linux x86-64, NVIDIA driver + CUDA 12.8 (`nvcc`)
- `git`, `cmake`, `ninja`/`make`, `gcc`/`g++`, `python3`, `uv` (recommended)
- `huggingface_hub` CLI (`hf` or `huggingface-cli`)
- Optional: `ccache`, `ffmpeg`

If `nvcc` rejects the host compiler, set:

```bash
export CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14
```

The current machine was built with a conda GCC toolchain; the repo uses the
system compiler by default. Either works if CUDA accepts it.

## Pinned sources

| Component | Upstream | Pin | Patch |
|---|---|---|---|
| llama.cpp | `ggml-org/llama.cpp` | `patches/llama-qwen4/BASE_COMMIT.txt` | `0001-spark-dspark-aion.patch` |
| Strata | `Niko1221/Strata` | `patches/strata-qwen4/BASE_COMMIT.txt` | `qwen4-sm61.patch` |
| PolyStrata | `simplexai-labs/PolyStrata` | `patches/polystrata/BASE_COMMIT.txt` | `0001-ple-gguf-shard.patch` |
| Kindi | `ahtx/kindi` | `patches/kindi/BASE_COMMIT.txt` | `pascal-v0.9.patch` + `0001-run-kindi-16k.patch` |
| stable-diffusion.cpp | `leejet/stable-diffusion.cpp` | `f036d77` | none |

Patches are plain diffs; apply with `git apply`.

## Build commands

### llama.cpp (Spark DSpark / Aion)

```bash
git clone https://github.com/ggml-org/llama.cpp "$HOME/apps/llama-qwen4"
cd "$HOME/apps/llama-qwen4"
git checkout "$(cat "$STACK_DIR/patches/llama-qwen4/BASE_COMMIT.txt")"
git apply "$STACK_DIR/patches/llama-qwen4/0001-spark-dspark-aion.patch"

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON -DGGML_CCACHE=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DLLAMA_CURL=OFF
cmake --build build --target llama-server llama-quantize -j"$(nproc)"
```

If `nvml.h` is missing, install the NVIDIA utility headers (`nvidia-utils`
on Arch) or add the include path with
`-DCMAKE_CUDA_FLAGS=-I/usr/include`. This is the issue that broke the old
incremental build when `a deleted custom include directory` vanished.

`llama-quantize` is used for the Nemotron DFlash `Q8_0` drafter.

### Strata q4_lite

```bash
git clone https://github.com/Niko1221/Strata "$HOME/apps/strata-qwen4"
cd "$HOME/apps/strata-qwen4"
git checkout "$(cat "$STACK_DIR/patches/strata-qwen4/BASE_COMMIT.txt")"
git apply "$STACK_DIR/patches/strata-qwen4/qwen4-sm61.patch"

cmake -S . -B build-q4lite \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build-q4lite -j"$(nproc)"
```

### PolyStrata sm_61

```bash
git clone https://github.com/simplexai-labs/PolyStrata.git "$HOME/apps/polystrata"
cd "$HOME/apps/polystrata"
git checkout "$(cat "$STACK_DIR/patches/polystrata/BASE_COMMIT.txt")"
git apply "$STACK_DIR/patches/polystrata/0001-ple-gguf-shard.patch"

cmake -S . -B build-sm61 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build-sm61 -j"$(nproc)"
```

Run with `LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64` (the launcher sets it
from `CUDA_HOME`).

### Kindi

```bash
git clone https://github.com/ahtx/kindi "$HOME/apps/kindi"
cd "$HOME/apps/kindi"
git checkout "$(cat "$STACK_DIR/patches/kindi/BASE_COMMIT.txt")"
git apply "$STACK_DIR/patches/kindi/pascal-v0.9.patch"
git apply "$STACK_DIR/patches/kindi/0001-run-kindi-16k.patch"

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r "$STACK_DIR/docs/requirements-kindi.txt"
```

`uv` is optional; a normal venv + `pip install -r` works. The launcher uses
`PYTHONPATH` to import the local Kindi tree.

### stable-diffusion.cpp (TTI / TTV)

```bash
mkdir -p "$HOME/apps/TTI"
git clone https://github.com/leejet/stable-diffusion.cpp "$HOME/apps/TTI/sd.cpp"
cd "$HOME/apps/TTI/sd.cpp"
git checkout f036d77

cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DSD_CUDA=ON -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real
cmake --build build-cuda --target sd-cli sd-server -j"$(nproc)"
```

## Tuning notes

- `CMAKE_CUDA_ARCHITECTURES=61` (or `61-real` for sd.cpp) is mandatory on
  Pascal; newer architectures will not run on the GTX 1080.
- Keep `-DGGML_CUDA_FA=ON` for llama; the Pascal FA path is used.
- `GGML_CCACHE=ON` is harmless if ccache is absent.
- Do not compile inside this repository; build trees live under `$APPS_ROOT`.
