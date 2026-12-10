# OCR architecture — GTX 1080 (`sm_61`)

```text
PDF / images
   │  (external corpus: docs/<doc>/<level>-pN.jpg + ref.txt)
   ▼
PaddleOCR-VL 1.8 (llama-server build-fa72, Q8_0 + mmproj-800k4320)
   │  use_queues=True, -np 6, f16 KV, ctx 24576
   │  39 pages + 22 gap crops on 19 pages
   ▼
PP-OCRv6 wall fallback (12 bands x2, medium_rec / small_rec)
   │  only for mur-de-texte-monospace
   ▼
transcriptions/<doc>/<page>.md + times.tsv
   │
   ▼
external word-recall scorer (not included)
```

## Models

| Piece | File | Notes |
|---|---|---|
| VL LLM | `PaddleOCR-VL-1.8.Q8_0.gguf` | 476 MB, PaddleOCR-VL 1.8 |
| Vision encoder | `PaddleOCR-VL-1.8.mmproj-q8_0-800k4320.gguf` | 452 MB; `ffn_up/down` padded 4304→4320, `min_pixels=112896`, `max_pixels=800000` |
| Wall OCR | PP-OCRv6 `medium_rec` / `small_rec` | PaddleOCR GPU, cu118 build |
| Server | `build-fa72/bin/llama-server` | custom `fattn-d72-sm61.cuh` |

## Kernel

`fattn-d72-sm61.cuh` is an sm_61 attention path for the ViT encoder:

- `K·Q` in INT8 `__dp4a`; softmax and `P·V` in FP32.
- `BQ=64`, `BK=32`, 28 ViT blocks.
- `ptxas`: 128 registers, 23,936 B smem, **0 spill**, 4 blocks/SM (25 % occupancy).
- Enabled at runtime with `GGML_FA_D72_SM61=1`; patched by
  `patches/llama-qwen4/0002-fattn-d72-sm61.patch`.

## Why this shape

- Full-page VL beats the 20-block PaddleX pipeline on hard pages, but it needs
  enough pixels for small text. 6.29 Mpx was too slow; 800k4320 is the sweet
  spot (452 MB, 800k pixels).
- `use_queues` keeps the server busy across pages; `-np 6` is the plateau.
- The text wall is unreadable by the VL (3.5 pt); PP-OCRv6 on inverted bands is
  the only path that returns >90 % clean.
- Gaps are read by the same VL, reusing `layout_det_res` boxes — no second
  layout model.

## Resources

| Metric | Value |
|---|---:|
| Peak VRAM | 3,085 MiB |
| Power cap | 130 W |
| Average power under load | 106.2 W |
| Transient peak | 166.7 W |
| GPU utilization | 76.1 % avg, 100 % peak |
| Idle after run | 3 MiB |

## What is not included

- The 42-page corpus, `ref.txt`, and reference transcriptions.
- The external scorer.
- PaddleOCR / llama.cpp binaries and model weights.
