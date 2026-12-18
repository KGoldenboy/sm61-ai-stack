#!/usr/bin/env bash
# Build a llama.cpp control-vector GGUF from paired steering prompts and print
# the matching llama-server flags.
#
# Usage:
#   run-steering-vector.sh --model GGUF --pairs JSON --out OUT.cvec.gguf \
#     [--layers A:B] [--scale S] [--dry-run]
#
# Defaults: --layers 10:30 (mapped to --control-vector-layer-range 10 30),
# --scale 0.5 (mapped to --control-vector-scaled OUT.cvec.gguf:0.5).
# Layer 0 is rejected by llama.cpp; effective layers are 1..(n_layer-1).
#
# Generator flags match tools/cvector-generator: -m, --positive-file,
# --negative-file, --method mean, -o. --method mean is required for a
# deterministic sign.
#
# Known upstream limits (do not assume steering works for every model):
#   - llama-cvector-generator captures only l_out tensors and aborts on
#     qwen4exp models (which emit ffn_out/l_last), so qwen4exp vectors are not
#     buildable with this generator.
#   - --control-vector* has no effect in llama-qwen4 (missing PR #33786); it
#     works for qwen4exp in llama.cpp-stock.
#   - llama.cpp applies additive y += scale * direction, not ds4's projection.
#
# Output .gguf files are local artifacts: out paths inside this repository and
# paths containing ':' or ',' (which break --control-vector-scaled parsing)
# are rejected.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_PAIRS="$SCRIPT_DIR/steering-build-pairs.py"
STOCK_GENERATOR="/home/arco/apps/llama.cpp-stock/build/bin/llama-cvector-generator"
QWEN4_GENERATOR="/home/arco/apps/llama-qwen4/build/bin/llama-cvector-generator"

usage() {
  cat <<'EOF'
Usage:
  run-steering-vector.sh --model GGUF --pairs JSON --out OUT.cvec.gguf
    [--layers A:B] [--scale S] [--dry-run]

Options:
  --model GGUF    model GGUF used by llama-cvector-generator
  --pairs JSON    steering pair JSON (24-32 validated pairs)
  --out FILE      output control-vector GGUF (never inside this repository;
                  must not contain ':' or ',')
  --layers A:B    inclusive layer range, default 10:30 (A >= 1, A < B)
  --scale S       control-vector scale, default 0.5
  --dry-run       validate inputs and print commands; no model load, no
                  generator run, no .gguf written
  -h, --help      show this help

Environment:
  LLAMA_CVECTOR_GENERATOR   override generator binary path

Generator resolution:
  $LLAMA_CVECTOR_GENERATOR, else
  /home/arco/apps/llama.cpp-stock/build/bin/llama-cvector-generator, else
  /home/arco/apps/llama-qwen4/build/bin/llama-cvector-generator

Known limits:
  - llama-cvector-generator captures only l_out and aborts on qwen4exp, which
    emits ffn_out/l_last; do not assume it produces a usable qwen4exp vector.
  - --control-vector* has no effect in llama-qwen4; it works for qwen4exp in
    llama.cpp-stock.
  - llama.cpp applies additive steering, not ds4 projection.
EOF
}

die() {
  printf 'run-steering-vector.sh: error: %s\n' "$*" >&2
  exit 1
}

MODEL=""
PAIRS=""
OUT=""
LAYERS="10:30"
SCALE="0.5"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      [[ $# -ge 2 ]] || die "--model requires a value"
      MODEL="$2"
      shift 2
      ;;
    --pairs)
      [[ $# -ge 2 ]] || die "--pairs requires a value"
      PAIRS="$2"
      shift 2
      ;;
    --out)
      [[ $# -ge 2 ]] || die "--out requires a value"
      OUT="$2"
      shift 2
      ;;
    --layers)
      [[ $# -ge 2 ]] || die "--layers requires a value"
      LAYERS="$2"
      shift 2
      ;;
    --scale)
      [[ $# -ge 2 ]] || die "--scale requires a value"
      SCALE="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1 (try --help)"
      ;;
  esac
done

[[ -n "$MODEL" ]] || die "--model is required"
[[ -n "$PAIRS" ]] || die "--pairs is required"
[[ -n "$OUT" ]] || die "--out is required"
[[ -r "$PAIRS" && -f "$PAIRS" ]] || die "pairs JSON not found or unreadable: $PAIRS"

if [[ ! "$LAYERS" =~ ^[0-9]+:[0-9]+$ ]]; then
  die "--layers must be A:B with two positive integers (got: $LAYERS)"
fi
LAYER_A=$((10#${LAYERS%%:*}))
LAYER_B=$((10#${LAYERS##*:}))
if (( LAYER_A < 1 || LAYER_B < 1 || LAYER_A >= LAYER_B )); then
  die "--layers must satisfy 1 <= A < B (got: $LAYERS; layer 0 is rejected by llama.cpp)"
fi

if [[ ! "$SCALE" =~ ^-?([0-9]+(\.[0-9]*)?|\.[0-9]+)$ ]]; then
  die "--scale must be a finite decimal number (got: $SCALE)"
fi

if [[ "$OUT" == *:* || "$OUT" == *,* ]]; then
  die "--out path must not contain ':' or ',' (breaks --control-vector-scaled parsing): $OUT"
fi

ABS_OUT="$(realpath -m -- "$OUT" 2>/dev/null || printf '%s' "$OUT")"
case "$ABS_OUT" in
  "$REPO_ROOT"/*)
    die "--out must not be inside the repository ($REPO_ROOT): $OUT"
    ;;
esac

if [[ -n "${LLAMA_CVECTOR_GENERATOR:-}" ]]; then
  GENERATOR="$LLAMA_CVECTOR_GENERATOR"
elif [[ -x "$STOCK_GENERATOR" ]]; then
  GENERATOR="$STOCK_GENERATOR"
elif [[ -x "$QWEN4_GENERATOR" ]]; then
  GENERATOR="$QWEN4_GENERATOR"
else
  GENERATOR="$STOCK_GENERATOR"
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/run-steering-vector.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT
POS_FILE="$TMP_DIR/pos.txt"
NEG_FILE="$TMP_DIR/neg.txt"

if ! python3 "$BUILD_PAIRS" --in "$PAIRS" --out-pos "$POS_FILE" --out-neg "$NEG_FILE"; then
  die "invalid pairs JSON: $PAIRS"
fi

print_generator_cmd() {
  printf '%q ' "$GENERATOR" -m "$MODEL" \
    --positive-file "$POS_FILE" --negative-file "$NEG_FILE" \
    --method mean -o "$OUT"
  printf '\n'
}

print_server_flags() {
  printf 'llama-server -m %q --control-vector-scaled %q --control-vector-layer-range %s %s\n' \
    "$MODEL" "${OUT}:${SCALE}" "$LAYER_A" "$LAYER_B"
}

if (( DRY_RUN == 1 )); then
  trap - EXIT
  if [[ ! -f "$MODEL" ]]; then
    printf 'warning: model file not found (dry run): %s\n' "$MODEL" >&2
  fi
  if [[ ! -x "$GENERATOR" ]]; then
    printf 'warning: generator not found or not executable (dry run): %s\n' "$GENERATOR" >&2
  fi
  printf 'generator command (dry run, not executed):\n'
  print_generator_cmd
  printf 'llama-server flags:\n'
  print_server_flags
  printf 'dry-run prompt files kept for command replay: %s\n' "$TMP_DIR"
  exit 0
fi

[[ -x "$GENERATOR" ]] || die "llama-cvector-generator not found or not executable: $GENERATOR (build it or set LLAMA_CVECTOR_GENERATOR)"
[[ -f "$MODEL" ]] || die "model file not found: $MODEL"

mkdir -p "$(dirname "$OUT")"
printf 'generator command:\n'
print_generator_cmd
if ! "$GENERATOR" -m "$MODEL" \
  --positive-file "$POS_FILE" --negative-file "$NEG_FILE" \
  --method mean -o "$OUT"; then
  die "llama-cvector-generator failed"
fi
printf 'llama-server flags:\n'
print_server_flags
