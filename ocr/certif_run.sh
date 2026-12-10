#!/usr/bin/env bash
# Certification 42 pages — chaîne GTX 1080 finale (certif42e).
# VL 39 pages + gaps, puis mur adaptatif PP-OCRv6, puis score externe optionnel.
#
# Required environment:
#   OCR_BENCH_DIR  directory containing docs/<doc>/<level>-pN.jpg and ref.txt
#   OCR_PY         python from the PaddleOCR-VL environment
# Optional:
#   OCR_HOME       OCR working tree (default ~/apps/OCR)
#   OCR_SCORER     word-recall scorer; if unset, scoring is skipped
#   OCR_OUT        output directory name (default certif42e)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

OCR_HOME="${OCR_HOME:-$HOME/apps/OCR}"
OCR_BENCH_DIR="${OCR_BENCH_DIR:-$HOME/ocr-bench}"
OCR_PY="${OCR_PY:-python3}"
OUT="${OCR_OUT:-$OCR_HOME/certif42e}"
export OCR_HOME OCR_BENCH_DIR
export FLAGS_allocator_strategy=auto_growth FLAGS_gpu_memory_limit_mb=2500
export GGML_FA_D72_SM61=1

# Wait for an optional GPU process to finish (PID as $1), max 3 h.
WAIT_PID="${1:-}"
if [[ -n "$WAIT_PID" ]]; then
  echo "attente de la fin du PID $WAIT_PID ..."
  for _ in $(seq 1 1080); do kill -0 "$WAIT_PID" 2>/dev/null || break; sleep 10; done
fi

# GPU must be free.
"$OCR_PY" -c "import sys; sys.path.insert(0, '$SCRIPT_DIR'); from bench_paddle_blocks import assert_gpu_free; assert_gpu_free()" \
  || { echo "ABANDON: GPU occupé"; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT"

echo "=== VL 39 pages + gaps (build-fa72, 800k4320, dp4a) ==="
"$OCR_PY" "$SCRIPT_DIR/certify_fast.py" --all --skip mur-de-texte-monospace \
  --np 6 --out "$OUT" 2>&1 | tee "$OUT/vl.log" || exit 1

echo "=== mur : PP-OCRv6 adaptatif 12 bandes x2 ==="
"$OCR_PY" "$SCRIPT_DIR/mur_ppocrv6.py" --out "$OUT" --bands 12 --upscale 2.0 \
  --overlap 32 2>&1 | tee "$OUT/mur.log" || exit 1

if [[ -n "${OCR_SCORER:-}" ]]; then
  echo "=== score ==="
  python3 "$OCR_SCORER" "$OUT/transcriptions" | tee "$OUT/score.txt"
else
  echo "=== score ignoré : exporte OCR_SCORER vers ton scorer de rappel de mots ==="
fi

VL_TOTAL="$(awk '/^TOTAL/{print $4}' "$OUT/vl.log" | tail -1)"
MUR_PRED="$(awk -F'\t' '$1=="mur-de-texte-monospace"{s+=$3} END{printf "%.1f", s}' "$OUT/times.tsv")"
TOTAL="$(awk -v a="${VL_TOTAL:-0}" -v b="${MUR_PRED:-0}" 'BEGIN{printf "%.1f", a+b}')"
echo "=== total ==="
echo "VL+gaps=${VL_TOTAL}s  mur=${MUR_PRED}s  total_comparable=${TOTAL}s"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo CERTIF_DONE
