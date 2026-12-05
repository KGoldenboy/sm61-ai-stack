#!/usr/bin/env bash
# Clone/patch/build the four CUDA engines and Kindi. Idempotent: existing
# clones are fetched, existing build dirs are reused.
set -euo pipefail

STACK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APPS_ROOT="${APPS_ROOT:-$HOME/apps}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
JOBS="${JOBS:-$(nproc)}"
PATCH_DIR="$STACK_DIR/patches"

export PATH="$CUDA_HOME/bin:$PATH"
export CUDACXX="${CUDACXX:-$CUDA_HOME/bin/nvcc}"

clone_at() {
  local url="$1" dir="$2" ref="$3"
  if [[ -d "$dir/.git" ]]; then
    git -C "$dir" fetch --tags --all
  else
    git clone "$url" "$dir"
  fi
  git -C "$dir" checkout "$ref"
}

apply_patch() {
  local dir="$1" patch="$2"
  if git -C "$dir" apply --check "$patch"; then
    git -C "$dir" apply "$patch"
    echo "[patch] $(basename "$patch")"
  else
    echo "[patch] SKIP (does not apply): $patch" >&2
  fi
}

# --- llama.cpp (Spark DSpark / Aion fork) ---
LLAMA_DIR="$APPS_ROOT/llama-qwen4"
clone_at https://github.com/ggml-org/llama.cpp "$LLAMA_DIR" "$(cat "$PATCH_DIR/llama-qwen4/BASE_COMMIT.txt")"
apply_patch "$LLAMA_DIR" "$PATCH_DIR/llama-qwen4/0001-spark-dspark-aion.patch"
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON -DGGML_CCACHE=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DLLAMA_CURL=OFF
cmake --build "$LLAMA_DIR/build" --target llama-server llama-quantize -j "$JOBS"

# --- Strata Qwen4 q4_lite ---
STRATA_DIR="$APPS_ROOT/strata-qwen4"
clone_at https://github.com/Niko1221/Strata "$STRATA_DIR" "$(cat "$PATCH_DIR/strata-qwen4/BASE_COMMIT.txt")"
apply_patch "$STRATA_DIR" "$PATCH_DIR/strata-qwen4/qwen4-sm61.patch"
cmake -S "$STRATA_DIR" -B "$STRATA_DIR/build-q4lite" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build "$STRATA_DIR/build-q4lite" -j "$JOBS"

# --- PolyStrata Qwen4 sm_61 ---
POLY_DIR="$APPS_ROOT/polystrata"
clone_at https://github.com/simplexai-labs/PolyStrata.git "$POLY_DIR" "$(cat "$PATCH_DIR/polystrata/BASE_COMMIT.txt")"
apply_patch "$POLY_DIR" "$PATCH_DIR/polystrata/0001-ple-gguf-shard.patch"
cmake -S "$POLY_DIR" -B "$POLY_DIR/build-sm61" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build "$POLY_DIR/build-sm61" -j "$JOBS"

# --- Kindi (Python/CUDA package) ---
KINDI_DIR="$APPS_ROOT/kindi"
clone_at https://github.com/ahtx/kindi "$KINDI_DIR" "$(cat "$PATCH_DIR/kindi/BASE_COMMIT.txt")"
apply_patch "$KINDI_DIR" "$PATCH_DIR/kindi/pascal-v0.9.patch"
apply_patch "$KINDI_DIR" "$PATCH_DIR/kindi/0001-run-kindi-16k.patch"
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 "$KINDI_DIR/.venv"
  uv pip install --python "$KINDI_DIR/.venv/bin/python" -r "$STACK_DIR/docs/requirements-kindi.txt"
else
  python3 -m venv "$KINDI_DIR/.venv"
  "$KINDI_DIR/.venv/bin/pip" install -r "$STACK_DIR/docs/requirements-kindi.txt"
fi

# --- stable-diffusion.cpp (TTI / TTV) ---
SD_DIR="$APPS_ROOT/TTI/sd.cpp"
clone_at https://github.com/leejet/stable-diffusion.cpp "$SD_DIR" f036d77
cmake -S "$SD_DIR" -B "$SD_DIR/build-cuda" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSD_CUDA=ON -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real
cmake --build "$SD_DIR/build-cuda" --target sd-cli sd-server -j "$JOBS"

echo "[build] done"
