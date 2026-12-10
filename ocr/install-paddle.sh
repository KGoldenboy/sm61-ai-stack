#!/usr/bin/env bash
# Create the PaddleOCR-VL python environment used by the OCR runners.
set -euo pipefail
CONDA_ENV="${CONDA_ENV:-paddle-ocr}"
CONDA="${CONDA:-conda}"
PY="${PY:-$HOME/.conda/envs/$CONDA_ENV/bin/python}"

"$CONDA" create -y -n "$CONDA_ENV" python=3.12 || true
"$PY" -m pip install -U pip
"$PY" -m pip install paddlepaddle-gpu==3.3.0 \
  -i https://www.paddlepaddle.org.cn/packages/stable/cu118/
"$PY" -m pip install "paddleocr[doc-parser]==3.8.0" "paddlex==3.8.0" \
  pyparsing fonttools tomli
"$PY" -c "import paddle; print('paddle', paddle.__version__, 'cuda:', paddle.is_compiled_with_cuda()); print(paddle.get_device())"
echo INSTALL_DONE
