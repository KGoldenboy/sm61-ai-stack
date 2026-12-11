#!/usr/bin/env bash
# Build the upstream ec6aa0a Extensa (Phase 8C/9C/9D) for sm_61.
# Does not run the engine and does not benchmark.
set -euo pipefail

EXT="${EXTENSA_EC6AA0A_DIR:-$HOME/apps/extensa-ec6aa0a}"
export PATH="$HOME/.conda/envs/sdbuild/bin:$HOME/cuda-12.8/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-$HOME/cuda-12.8}"
export NVCC_PREPEND_FLAGS="-ccbin $HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-g++ ${NVCC_PREPEND_FLAGS:-}"
JOBS="${NINJA_JOBS:-3}"

test -f "$EXT/configure.py" || { echo "missing Extensa ec6aa0a checkout: $EXT" >&2; exit 1; }
cd "$EXT"
python3 configure.py --models=qwen4_moe --cuda-arch 61 --cuda-path "$CUDA_HOME"
nice -n 10 /usr/bin/ninja -j "$JOBS"
echo "built: $EXT/build/extensa"
