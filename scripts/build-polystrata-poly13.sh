#!/usr/bin/env bash
# Build PolyStrata v0.2.20-poly.13 for sm_61 with the same flags as build-sm61-mmq.
# Does not run the engine and does not benchmark. Run from anywhere.
set -euo pipefail
export PATH="$HOME/cuda-12.8/bin:$PATH"

SRC="${POLY13_SRC:-$HOME/apps/polystrata-poly13/engine}"
BUILD="${POLY13_BUILD:-$HOME/apps/polystrata-poly13/build-sm61-mmq}"
CMAKE="${CMAKE_BIN:-$HOME/.conda/envs/sdbuild/bin/cmake}"
NINJA="${NINJA_BIN:-/usr/bin/ninja}"
NINJA_JOBS="${NINJA_JOBS:-3}"
CXX="${CMAKE_CUDA_HOST_COMPILER:-$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-g++}"
CC="${CMAKE_C_COMPILER:-$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-gcc}"
NVCC="${CMAKE_CUDA_COMPILER:-$HOME/cuda-12.8/bin/nvcc}"
GGML="${STRATA_GGML_DIR:-$SRC/third_party/strata-llama}"

test -d "$SRC" || { echo "missing PolyStrata source: $SRC" >&2; exit 1; }
test -x "$CMAKE" || { echo "missing cmake: $CMAKE" >&2; exit 1; }
test -x "$NINJA" || { echo "missing ninja: $NINJA" >&2; exit 1; }
test -x "$NVCC" || { echo "missing CUDA 12.8 nvcc: $NVCC" >&2; exit 1; }

"$CMAKE" -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" \
  -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_CUDA_COMPILER="$NVCC" \
  -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_POLY_MMQ=ON \
  -DSTRATA_GGML_DIR="$GGML"

nice -n 10 "$NINJA" -C "$BUILD" -j "$NINJA_JOBS" strata-poly
echo "built: $BUILD/strata-poly"
