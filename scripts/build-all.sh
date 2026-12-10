#!/usr/bin/env bash
# Clone/patch/build the CUDA engines. Idempotent: existing clones are fetched,
# existing build dirs are reused. Kindi and Extensa are opt-in.
set -euo pipefail

STACK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APPS_ROOT="${APPS_ROOT:-$HOME/apps}"
CUDA_HOME="${CUDA_HOME:-$HOME/cuda-12.8}"
JOBS="${JOBS:-$(nproc)}"
PATCH_DIR="$STACK_DIR/patches"
CMAKE="${CMAKE:-cmake}"
WITH_KINDI="${WITH_KINDI:-0}"
WITH_EXTENSA="${WITH_EXTENSA:-1}"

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
"$CMAKE" -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON -DGGML_CCACHE=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DLLAMA_CURL=OFF
"$CMAKE" --build "$LLAMA_DIR/build" --target llama-server llama-quantize -j "$JOBS"

# --- Strata v0.2.29 (sm_61 support is upstream; no patch) ---
STRATA_DIR="$APPS_ROOT/strata-qwen4"
clone_at https://github.com/Niko1221/Strata "$STRATA_DIR" v0.2.29
"$CMAKE" -S "$STRATA_DIR" -B "$STRATA_DIR/build-q4lite" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61
"$CMAKE" --build "$STRATA_DIR/build-q4lite" -j "$JOBS"

# --- PolyStrata main (native --ple-gguf, PR #496) + MMQ ---
POLY_DIR="$APPS_ROOT/polystrata"
clone_at https://github.com/simplexai-labs/PolyStrata.git "$POLY_DIR" "${POLY_REF:-3649b66fa}"
"$CMAKE" -S "$POLY_DIR" -B "$POLY_DIR/build-sm61-mmq" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_POLY_MMQ=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61
"$CMAKE" --build "$POLY_DIR/build-sm61-mmq" -j "$JOBS"

# --- Extensa upstream main (sm_61 dp4a backend is upstream since f69677e) ---
if [[ "$WITH_EXTENSA" == 1 ]]; then
  EXT_DIR="$APPS_ROOT/extensa"
  clone_at https://github.com/dialectmaterial/extensa.git "$EXT_DIR" "${EXTENSA_REF:-f69677e}"
  ( cd "$EXT_DIR" && python3 configure.py --cuda-arch=61 && \
    "$CMAKE" --build build -j "$JOBS" )
fi

# --- Kindi (optional; ~27 GB of packs, not built by default) ---
if [[ "$WITH_KINDI" == 1 ]]; then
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
fi

# --- stable-diffusion.cpp + sm_61 patch series (TTI) ---
SD_DIR="$APPS_ROOT/TTI/sd.cpp-sm61"
clone_at https://github.com/leejet/stable-diffusion.cpp "$SD_DIR" "${SD_REF:-f036d77}"
apply_patch "$SD_DIR" "$PATCH_DIR/sd.cpp/0001-sm61-int8-dp4a-gemm.patch"
apply_patch "$SD_DIR" "$PATCH_DIR/sd.cpp/0002-bk64-loader.patch"
git -C "$SD_DIR" submodule update --init ggml
apply_patch "$SD_DIR/ggml" "$PATCH_DIR/sd.cpp/0004-ggml-pascal-graphs.patch"
"$CMAKE" -S "$SD_DIR" -B "$SD_DIR/build-sm61" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSD_CUDA=ON -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real
"$CMAKE" --build "$SD_DIR/build-sm61" --target sd-cli sd-server -j "$JOBS"

# TTV still uses the stock build; build it too if the models need it.
SD_STOCK="$APPS_ROOT/TTI/sd.cpp"
clone_at https://github.com/leejet/stable-diffusion.cpp "$SD_STOCK" f036d77
"$CMAKE" -S "$SD_STOCK" -B "$SD_STOCK/build-cuda" \
  -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real
"$CMAKE" --build "$SD_STOCK/build-cuda" --target sd-cli sd-server -j "$JOBS"

echo "[build] done — ASR/TTS/OCR builds are documented in asr/, tts/, ocr/."
