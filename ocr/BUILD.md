# OCR build — `build-fa72` + Paddle env

## 1. llama.cpp with the sm_61 attention kernel

Use **CUDA 12.8** (`nvcc 12.8`); CUDA 13 no longer compiles `sm_61`.

```bash
export OCR_HOME="${OCR_HOME:-$HOME/apps/OCR}"
export STACK_DIR="${STACK_DIR:-$HOME/apps/sm61-ai-stack}"
mkdir -p "$OCR_HOME"
git clone https://github.com/ggml-org/llama.cpp "$HOME/apps/llama-qwen4"
cd "$HOME/apps/llama-qwen4"
git checkout "$(cat "$STACK_DIR/patches/llama-qwen4/BASE_COMMIT.txt")"
git apply "$STACK_DIR/patches/llama-qwen4/0001-spark-dspark-aion.patch"
git apply "$STACK_DIR/patches/llama-qwen4/0002-fattn-d72-sm61.patch"

cmake -S . -B "$OCR_HOME/build-fa72" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_NO_VMM=OFF -DGGML_NATIVE=ON \
  -DCMAKE_CUDA_HOST_COMPILER="$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_FLAGS="-I$STACK_DIR/ocr/nvml_inc" \
  -DLLAMA_CURL=OFF
cmake --build "$OCR_HOME/build-fa72" --target llama-server llama-quantize -j"$(nproc)"
```

The `nvml.h` stub in `ocr/nvml_inc/` covers toolkits that do not ship it; the
`-DCMAKE_CUDA_FLAGS` above points to it. ggml only `dlopen`s `libnvidia-ml.so`.

Run with `GGML_FA_D72_SM61=1` to enable the d72 kernel.

## 2. mmproj 800k4320

The final vision encoder is a padded Q8_0 mmproj:

```bash
export OCR_HOME=$HOME/apps/OCR
export GGUF_PY=$HOME/apps/llama-qwen4/gguf-py
export OCR_MAX_PIXELS=800000
python3 ocr/pad_mmproj_4320.py
# then quantize the padded BF16 output to Q8_0 with llama-quantize
```

Set `OCR_MMPROJ_SRC` / `OCR_MMPROJ_DST` if your paths differ. The model card
source is in `MODELS.md`.

## 3. PaddleOCR-VL environment

```bash
CONDA_ENV=paddle-ocr ./ocr/install-paddle.sh
```

This installs `paddlepaddle-gpu==3.3.0` (cu118, sm_61 kernels) and
`paddleocr[doc-parser]>=3.8.0`. If `pyparsing`, `fonttools`, or `tomli` are
missing after install, add them with pip.

## 4. Corpus

The 42-page corpus is **not** included. It expects:

```text
$OCR_BENCH_DIR/docs/<doc>/<level>-pN.jpg
$OCR_BENCH_DIR/docs/<doc>/ref.txt
```

Then:

```bash
export OCR_HOME=$HOME/apps/OCR
export OCR_BENCH_DIR=$HOME/ocr-bench
export OCR_PY=$HOME/.conda/envs/paddle-ocr/bin/python
export OCR_SERVER=$OCR_HOME/build-fa72/bin/llama-server
export OCR_SCORER=/path/to/word-recall-scorer.py   # optional
./ocr/certif_run.sh
```

The certified run used `certify_fast.py` (VL 39 pages + gaps) then
`mur_ppocrv6.py` (12 bands x2), with `-np 6`, f16 KV and `GGML_FA_D72_SM61=1`.

## 5. Quantize the padded mmproj

`pad_mmproj_4320.py` writes BF16, not Q8_0. Finish with:

```bash
BF16=$OCR_HOME/models-paddle-18/PaddleOCR-VL-1.8.mmproj-bf16-800k4320.gguf
Q8=$OCR_HOME/models-paddle-18/PaddleOCR-VL-1.8.mmproj-q8_0-800k4320.gguf
llama-quantize "$BF16" "$Q8" q8_0
```

Verify the result: `feed_forward_length=4320`, `image_min_pixels=112896`,
`image_max_pixels=800000`, tensor type `Q8_0`.
