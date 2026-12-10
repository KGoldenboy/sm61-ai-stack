#!/usr/bin/env bash
# Build parakeet.cpp for sm_61 (GTX 1080) with the W3/Wave-2 kernels applied.
# The CUDA patches in patches/parakeet/ must be applied first (see asr/README.md).
set -euo pipefail

SRC="${PARAKEET_SRC:-$HOME/apps/ASR/parakeet.cpp}"
BUILD="${PARAKEET_BUILD:-$SRC/build}"
CUDA_HOME="${CUDA_HOME:-$HOME/cuda-12.8}"
CMAKE="${CMAKE:-$HOME/.conda/envs/sdbuild/bin/cmake}"
CC="${CC:-$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-gcc}"
CXX="${CXX:-$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-g++}"
[[ -x "$CMAKE" ]] || CMAKE=cmake
[[ -x "$CC" ]] || CC=gcc-14
[[ -x "$CXX" ]] || CXX=g++-14

cmake_args=(
  -S "$SRC" -B "$BUILD" -G Ninja
  -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja
  -DCMAKE_BUILD_TYPE=Release
  -DGGML_CUDA=ON -DPARAKEET_GGML_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=61
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"
  -DCMAKE_C_COMPILER="$CC"
  -DCMAKE_CXX_COMPILER="$CXX"
  -DCMAKE_CUDA_HOST_COMPILER="$CXX"
  -DGGML_CUDA_NO_VMM=ON
  -DGGML_CUDA_GRAPHS=ON
  -DGGML_NATIVE=OFF
  -DPARAKEET_SHARED=ON
)

"$CMAKE" "${cmake_args[@]}"
"$CMAKE" --build "$BUILD" -j"$(nproc)"
echo "[parakeet] built $BUILD/libparakeet.so"
