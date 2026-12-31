# Build — pinned versions and commands

Tested with CUDA 12.8 on `sm_61` (GTX 1080). `scripts/build-all.sh` implements
the same commands. Use the `sdbuild` toolchain described in
[`docs/HARDWARE.md`](docs/HARDWARE.md): conda GCC 14.4 + CMake 4.4.3 + CUDA 12.8
NVCC. The system GCC 16 is rejected by nvcc, and `/opt/cuda` 13.1 drops `sm_61`.

## Pinned sources

| Component | Upstream | Pin | Patch |
|---|---|---|---|
| llama.cpp | `ggml-org/llama.cpp` | `patches/llama-qwen4/BASE_COMMIT.txt` | `0001-spark-dspark-aion.patch` |
| Strata | `Niko1221/Strata` | **`v0.2.29`** | **none** (sm_61 is upstream) |
| PolyStrata | `simplexai-labs/PolyStrata` | **`main` `3649b66fa`** | **none** (`--ple-gguf` is PR #496) |
| Extensa | `dialectmaterial/extensa` | **`main` ≥ `f69677e`** | none (sm_61 backend upstream) |
| Kindi | `ahtx/kindi` | optional | `pascal-v0.9.patch` + `0001-run-kindi-16k.patch` |
| stable-diffusion.cpp | `leejet/stable-diffusion.cpp` | `f036d77` | `patches/sd.cpp/ttv-cumulative.patch` + `ttv-ggml-cumulative.patch` |
| parakeet.cpp | `mudler/parakeet.cpp` | `2eac2e7` | `patches/parakeet/0000..0003` |
| audio.cpp | `0xShug0/audio.cpp` | `5b1cd7d` + local | `patches/audio.cpp/0001-reverb-wave2.patch` |
| AmaFloat (optional, BF16 reference) | `AmaLS367/AmaFloat` | `e0a1452` (`v0.3.0`) | none; `AMAF_PTX_ARCH=60` |

> The old `patches/historical/strata-qwen4` and `poly-gguf` patches are
> rollback-only. Do not apply them to current builds.

## llama.cpp (Spark DSpark / Aion)

```bash
git clone https://github.com/ggml-org/llama.cpp "$HOME/apps/llama-qwen4"
cd "$HOME/apps/llama-qwen4"
git checkout "$(cat "$STACK_DIR/patches/llama-qwen4/BASE_COMMIT.txt")"
git apply "$STACK_DIR/patches/llama-qwen4/0001-spark-dspark-aion.patch"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON -DGGML_CCACHE=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DLLAMA_CURL=OFF
cmake --build build --target llama-server llama-quantize -j"$(nproc)"
```

## Strata v0.2.29

```bash
git clone https://github.com/Niko1221/Strata "$HOME/apps/strata-qwen4"
cd "$HOME/apps/strata-qwen4"
git checkout v0.2.29
cmake -S . -B build-q4lite -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build-q4lite -j"$(nproc)"
```

## PolyStrata main + MMQ

```bash
git clone https://github.com/simplexai-labs/PolyStrata.git "$HOME/apps/polystrata"
cd "$HOME/apps/polystrata"
git checkout 3649b66fa
cmake -S . -B build-sm61-mmq -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_POLY_MMQ=ON -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build-sm61-mmq -j"$(nproc)"
```

Run with `LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64` (the launcher sets it).

## Extensa

```bash
git clone https://github.com/dialectmaterial/extensa.git "$HOME/apps/extensa"
cd "$HOME/apps/extensa"
git checkout f69677e        # or current main
python3 configure.py --cuda-arch=61
cmake --build build -j"$(nproc)"
```

The old `KGoldenboy/extensa` tag `sm61-dp4a-v1` is for reproducing the PR #7
numbers, not for current builds.

## stable-diffusion.cpp (TTI)

```bash
git clone https://github.com/leejet/stable-diffusion.cpp "$HOME/apps/TTI/sd.cpp-sm61"
cd "$HOME/apps/TTI/sd.cpp-sm61"
git checkout f036d77
git submodule update --init ggml
git apply "$STACK_DIR/patches/sd.cpp/ttv-cumulative.patch"
git -C ggml apply "$STACK_DIR/patches/sd.cpp/ttv-ggml-cumulative.patch"

cmake -S . -B build-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real
cmake --build build-sm61 --target sd-cli sd-server -j"$(nproc)"
```

TTV still uses the stock `f036d77` build (`sd.cpp/build-cuda`); see
[`docs/TTI_SM61.md`](docs/TTI_SM61.md).

## parakeet.cpp (ASR)

```bash
git clone https://github.com/mudler/parakeet.cpp "$HOME/apps/ASR/parakeet.cpp"
cd "$HOME/apps/ASR/parakeet.cpp"
git checkout 2eac2e7
git -C third_party/ggml apply "$STACK_DIR/patches/parakeet/0000-ggml-cuda-dispatch-profile.patch"
git apply "$STACK_DIR/patches/parakeet/0001-fused-conformer.patch"
git apply "$STACK_DIR/patches/parakeet/0002-coop-tdt-batch.patch"
git apply "$STACK_DIR/patches/parakeet/0003-bench-tests.patch"
"$STACK_DIR/asr/build-sm61.sh"
```

## audio.cpp (TTS)

```bash
git clone https://github.com/0xShug0/audio.cpp "$HOME/apps/TTS/newModels/tts/audio.cpp"
cd "$HOME/apps/TTS/newModels/tts/audio.cpp"
git checkout 5b1cd7d
git apply "$STACK_DIR/patches/audio.cpp/0001-reverb-wave2.patch"
cmake -S . -B build-cuda-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build-cuda-sm61 --target audiocpp_server audiocpp_cli -j"$(nproc)"
```

`reverb_sm61` is built separately: `tts/reverb_sm61/build.sh`.

## AmaFloat (optional — BF16 reference/archive)

```bash
git clone https://github.com/AmaLS367/AmaFloat "$HOME/apps/amafloat"
cd "$HOME/apps/amafloat"
git checkout e0a1452
# ~/cuda-12.8 is stripped of libnvrtc/libcurand; keep CUDA 12 pip links project-local
mkdir -p "$HOME/apps/amafloat/.cuda12-libs"
ln -sf ~/.local/lib/python3.13/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12 ~/apps/amafloat/.cuda12-libs/libnvrtc.so
ln -sf ~/.local/lib/python3.13/site-packages/nvidia/curand/lib/libcurand.so.10 ~/apps/amafloat/.cuda12-libs/libcurand.so
export RUSTFLAGS="-L native=$HOME/apps/amafloat/.cuda12-libs"
export CUDA_ROOT=$HOME/cuda-12.8 CUDA_PATH=$HOME/cuda-12.8
export AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12080
export CC=$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-gcc
export CXX=$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-g++
export NVCC_CCBIN=$CXX
export PATH=$CUDA_ROOT/bin:$HOME/.conda/envs/sdbuild/bin:$PATH
cargo build --release -p amafloat-cli -p amafloat-engine
```

Runtime needs `LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64:$HOME/.local/lib/python3.13/site-packages/nvidia/cuda_nvrtc/lib:$HOME/.local/lib/python3.13/site-packages/nvidia/curand/lib`.
Results and caveats: [`docs/AMAFLOAT.md`](docs/AMAFLOAT.md).

## OCR

See [`ocr/BUILD.md`](ocr/BUILD.md) and [`docs/OCR.md`](docs/OCR.md). The server is a
`llama.cpp` build with `0002-fattn-d72-sm61.patch`, `GGML_CUDA_FORCE_MMQ=ON`,
arch 61, and the `nvml.h` stub.

## Tuning notes

- `CMAKE_CUDA_ARCHITECTURES=61` (`61-real` for sd.cpp) is mandatory.
- Keep `-DGGML_CUDA_FA=ON` for llama; the Pascal FA path is used.
- `GGML_CCACHE=ON` is harmless if ccache is absent.
- Do not compile inside this repository; build trees live under `$APPS_ROOT`.
