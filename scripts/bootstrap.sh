#!/usr/bin/env bash
# Main setup: directories -> build -> models -> rendered configs -> verify.
# Usage:
#   ./scripts/bootstrap.sh [--lite] [--apps-root DIR] [--skip-build] [--with-models] [--dry-run]
set -euo pipefail

STACK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APPS_ROOT="${APPS_ROOT:-$HOME/apps}"
SKIP_BUILD=0
SKIP_MODELS=1
DRY=0
LITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lite) LITE=1; shift ;;
    --apps-root) APPS_ROOT="${2:?value required}"; shift 2 ;;
    --apps-root=*) APPS_ROOT="${1#*=}"; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    --with-models) SKIP_MODELS=0; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

export APPS_ROOT
mkdir -p "$APPS_ROOT" "$APPS_ROOT/TTI/models" "$APPS_ROOT/qwen4-nvme/obliteratus"

run() {
  printf '[bootstrap] '; printf '%q ' "$@"; echo
  (( DRY )) || "$@"
}

for cmd in git cmake nvidia-smi python3; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "missing: $cmd" >&2; exit 1; }
done
if [[ -z "${CUDA_HOME:-}" ]]; then
  for c in /usr/local/cuda-12.8 /usr/local/cuda "$HOME/cuda-12.8" "$HOME/cuda"; do
    [[ -x "$c/bin/nvcc" ]] && { export CUDA_HOME="$c"; break; }
  done
fi
[[ -n "${CUDA_HOME:-}" ]] || { echo "CUDA_HOME not found; install CUDA 12.8 or set CUDA_HOME" >&2; exit 1; }

build_llama_qwen4_lite() {
  local llama_dir="$APPS_ROOT/llama-qwen4"
  local patch="$STACK_DIR/patches/llama-qwen4/0001-spark-dspark-aion.patch"
  local base
  base="$(cat "$STACK_DIR/patches/llama-qwen4/BASE_COMMIT.txt")"
  if [[ ! -d "$llama_dir/.git" ]]; then
    run git clone https://github.com/ggml-org/llama.cpp "$llama_dir"
  fi
  run git -C "$llama_dir" fetch --tags --all
  run git -C "$llama_dir" checkout "$base"
  if run git -C "$llama_dir" apply --check "$patch"; then
    run git -C "$llama_dir" apply "$patch"
  else
    echo "[bootstrap] patch already applied or skipped: $(basename "$patch")" >&2
  fi
  run "${CMAKE:-cmake}" -S "$llama_dir" -B "$llama_dir/build" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_CUDA=ON -DGGML_CCACHE=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
    -DLLAMA_CURL=OFF
  run "${CMAKE:-cmake}" --build "$llama_dir/build" --target llama-server -j "$(nproc)"
}

ensure_llama_swap_lite() {
  local dst="$HOME/.local/bin/llama-swap"
  if [[ -x "$dst" ]] || command -v llama-swap >/dev/null 2>&1; then
    echo "[bootstrap] llama-swap already installed"
    return 0
  fi
  command -v go >/dev/null 2>&1 || { echo "missing: go (needed to install llama-swap)" >&2; return 1; }
  run mkdir -p "$(dirname "$dst")"
  run env GOBIN="$(dirname "$dst")" go install github.com/mostlygeek/llama-swap@v280
}

if (( LITE )); then
  if (( ! SKIP_BUILD )); then
    export PATH="$CUDA_HOME/bin:$PATH"
    export CUDACXX="${CUDACXX:-$CUDA_HOME/bin/nvcc}"
    build_llama_qwen4_lite
  fi
  ensure_llama_swap_lite
  DUNNO_ARGS=()
  if (( DRY )); then DUNNO_ARGS+=(--dry-run); fi
  run "$STACK_DIR/addons/dunno-proxy/bootstrap.sh" "${DUNNO_ARGS[@]}"
  run "$STACK_DIR/scripts/render-configs.sh"
  if (( ! SKIP_MODELS )); then
    run "$STACK_DIR/scripts/download-models.sh"
  fi
  echo "[bootstrap] lite done. Start with:"
  echo "  ./sm61 pull --only llama/ornith   # downloads the ornith-64k base model"
  echo "  ./sm61 serve"
  exit 0
fi

if (( ! SKIP_BUILD )); then
  run "$STACK_DIR/scripts/build-all.sh"
fi
run "$STACK_DIR/scripts/render-configs.sh"
if (( ! SKIP_MODELS )); then
  run "$STACK_DIR/scripts/download-models.sh"
fi
run "$STACK_DIR/scripts/verify.sh"
echo "[bootstrap] done"
