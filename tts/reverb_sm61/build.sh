#!/usr/bin/env bash
# Builds libreverb_sm61.so against the CUDA runtime/cuBLAS that .venv-reverb's
# torch already loads (one CUDA context, zero dual-context VRAM overhead) and
# enforces the 0 stack / 0 spill ptxas gate.
set -euo pipefail
cd "$(dirname "$0")"

CUDA_HOME="${CUDA_HOME:-$HOME/cuda-12.8}"
NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
CXX="${CXX:-$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-g++}"
VENV_PY="${VENV_PY:-$HOME/apps/TTS/newModels/tts/.venv-reverb/bin/python}"
VENV_SITE="$("$VENV_PY" -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).resolve().parents[1])')"
TORCH_CUBLAS_DIR="$VENV_SITE/nvidia/cublas/lib"
TORCH_CUDART_DIR="$VENV_SITE/nvidia/cuda_runtime/lib"

echo "Building libreverb_sm61.so with $NVCC (host compiler: $CXX)..."
"$NVCC" -ccbin "$CXX" -arch=sm_61 -O3 -std=c++17 \
  --ptxas-options=-v -cudart shared \
  -shared -Xcompiler -fPIC \
  reverb_sm61.cu -o libreverb_sm61.so \
  -L"$TORCH_CUBLAS_DIR" -L"$TORCH_CUDART_DIR" -L"$CUDA_HOME/lib64" \
  -Xlinker -rpath -Xlinker "$TORCH_CUBLAS_DIR:$TORCH_CUDART_DIR:$CUDA_HOME/lib64" \
  -lcublas -lcudart 2>&1 | tee build_ptxas.log

# Hard gate: fail the build if ANY kernel has a local stack frame or register spill
if grep -E "[1-9][0-9]* bytes (stack frame|spill)" build_ptxas.log; then
  echo "ERROR: non-zero stack/spill detected in ptxas output!" >&2
  exit 1
fi
echo "OK: 0 stack frame, 0 spill across all sm_61 kernels."
