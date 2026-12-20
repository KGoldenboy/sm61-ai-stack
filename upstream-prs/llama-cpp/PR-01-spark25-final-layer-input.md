## Overview

Record the final pre-output-norm hidden state in `src/models/spark2-5.cpp` when the target layer list includes `n_layer`. This lets DFlash and DSpark drafts with `target_layer_ids` containing `n_layer` read the final target layer input, matching the pattern already used by nemotron-h, mimo2, and mistral-large4.

The local patch adds `extract_final_inp`, skips the last-layer output-row crop when that flag is true, and stores `res->t_layer_inp[n_layer]` before `output_norm`. The intermediate `res->t_layer_inp[il]` assignment is already present at HEAD line 70, so the patch only adds the final-layer tap. When `cparams.embeddings_layer_inp[n_layer]` is false, graph execution and the existing last-layer crop are unchanged.

Proposed commit message:

```text
spark2-5: capture final layer input for target_layer_ids

Add the final pre-output-norm layer input tap for Spark2.5 graphs so
DFlash and DSpark drafts can request n_layer via embeddings_layer_inp.

Assisted-by: DeepSeek
```

## Additional information

Related: #31295 only adds `res->t_layer_inp[il]` for intermediate layers, which is already upstream at `src/models/spark2-5.cpp:70`; it does not add `t_layer_inp[n_layer]`. No matching issue or PR for the Spark2.5 final-layer tap was found as of the 2026-12-20 audit. Base commit: `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7`.

Hardware and build matrix from the audit (build and runtime checks were not run for this draft): GTX 1080 8 GiB GP104 `sm_61` (20 SM, 130 W cap, PCIe Gen3 x16), Intel i7-6700K 4C/4T, 31 GiB DDR4, driver 580.196.11, kernel 7.3.7-arch1-1, CUDA 12.8.61, conda GCC 14.4.0, CMake 4.4.3, Ninja, `-DCMAKE_CUDA_ARCHITECTURES=61`.

Not tested: this draft has no CUDA build, no graph test, and no speculative decoding run. The local Spark GGUFs use `target_layer_ids=[3,11,19,26,34]` with `n_layer=36`, so they do not exercise the `n_layer` branch. No performance claim is made.

Test needed before merge: build with the matrix above, then test a Spark2.5 target with a Spark DSpark draft whose `target_layer_ids` includes the target `n_layer` (for example 36 for a 36-layer target). The current local GGUFs do not meet this condition, so a model or test fixture with that target list is required. At the API level, enable `llama_set_embeddings_layer_inp(ctx_tgt, n_layer, true)`, decode, and confirm `llama_get_embeddings_layer_inp(ctx_tgt, n_layer)` is non-null and contains the final pre-norm rows. At the server level, use a fixed prompt and confirm speculative decoding starts without a missing layer-input abort, and that a baseline run with `n_layer` absent from `target_layer_ids` is unchanged.

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON -DGGML_CCACHE=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DLLAMA_CURL=OFF
cmake --build build --target llama-server -j"$(nproc)"

./build/bin/llama-server \
  -m /path/to/spark2-5-target.gguf \
  -md /path/to/spark-dspark-draft.gguf \
  --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-p-min 0.75 \
  -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 \
  -c 65536 -np 1 -t 4 --host 127.0.0.1 --port 8099 --jinja
```

## Requirements

- [x] I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES - DeepSeek helped inspect the model graph code and prepare the patch and this draft. The human submitter must review every line, run the tests on real hardware, and remain responsible for the submission.

_Written with DeepSeek_
