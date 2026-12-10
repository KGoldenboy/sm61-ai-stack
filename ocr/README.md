# OCR — GTX 1080 (`sm_61`) chain

Our OCR workbench: PaddleOCR-VL 1.8 for full pages, a PP-OCRv6 band fallback for
the dark/3.5 pt text wall, and a small sm_61 `dp4a` attention kernel in
`llama.cpp`. The 42-page corpus and the reference transcriptions are **not**
included; point `OCR_BENCH_DIR` at your own copy.

## Final certified result (2026-12-10, `certif42e`)

| Level | Pages | Recall | Without wall | Wall only |
|---|---:|---:|---:|---:|
| clean | 14 | **99.1 %** | 99.0 % | 99.6 % |
| light | 14 | **98.6 %** | 98.8 % | 96.6 % |
| medium | 14 | **96.4 %** | 98.7 % | 73.8 % |
| **global** | **42** | **98.03 %** | **98.83 %** | 90.0 % |

| Time | Value |
|---|---:|
| VL 39 pages (yield) | 145.3 s |
| Gaps (22 crops / 19 pages) | 24.0 s |
| **VL + gaps** | **169.3 s** |
| Wall (12 bands x2, adaptive) | 46.7 s |
| **Comparable total** | **216.0 s** |
| Real wall (server + warmups) | 245 s |

Peak VRAM **3,085 MiB**; 130 W cap, **106.2 W** average, 166.7 W transient.
Full report: [`RESULTS-GTX1080.md`](RESULTS-GTX1080.md) · per-document TSV:
[`resultats-gtx1080.tsv`](resultats-gtx1080.tsv).

## Configuration

- **VL**: PaddleOCR-VL-1.8 `Q8_0` + `mmproj-q8_0-800k4320.gguf`
  (`min_pixels=112896`, `max_pixels=800000`), KV f16, `-np 6`.
- **Server**: `build-fa72/bin/llama-server` with `fattn-d72-sm61.cuh`
  (`K·Q` in INT8 `__dp4a`, softmax/PV in FP32, `GGML_FA_D72_SM61=1`).
- **Layout/gaps**: PP-DocLayoutV4, `layout_det_res` boxes, ink filter,
  conditional table tail, global crop pool.
- **Wall**: PP-OCRv6 `medium_rec` on clean pages, `small_rec` on damaged ones,
  12 bands x2, overlap 32/64, adaptive background normalization.

## Files

| File | Role |
|---|---|
| `certify_fast.py` | VL 39 pages + gap crops; starts/stops the server |
| `certif_run.sh` | full certification sequence (VL + wall + optional score) |
| `mur_ppocrv6.py` | PP-OCRv6 12-band wall fallback |
| `pad_mmproj_4320.py` | pad mmproj `ffn_up/down` 4304→4320 and set crop metadata |
| `bench_paddle_blocks.py`, `bench_paddle_hybrid.py` | layout/OCR/VL experiments |
| `NOTES.md` | full experiment log and final certification section |
| `BUILD.md` | llama.cpp `build-fa72` + Paddle env recipe |
| `ARCHITECTURE.md` | data flow and model details |

## Quick start

```bash
export OCR_HOME=$HOME/apps/OCR
export OCR_BENCH_DIR=$HOME/ocr-bench          # docs/<doc>/<level>-pN.jpg + ref.txt
export OCR_PY=$HOME/.conda/envs/paddle-ocr/bin/python
export OCR_SERVER=$OCR_HOME/build-fa72/bin/llama-server
export OCR_SCORER=/path/to/your/word-recall-scorer.py   # optional
./ocr/certif_run.sh
```

`certif_run.sh` does not include a scorer; the certified numbers used a
word-recall scorer over `ref.txt` (excess text not penalized). The raw score
before the `€` typographic fix was 97.5 %; the fix and the raw archive are
documented in `RESULTS-GTX1080.md`.

## Limits

- `use_queues` returns the 39 VL pages as a block: only the total VL time is
  reliable, not per-page VL timing.
- References are per document, not per page; the TSV is per document/level.
- The wall is the hard case (medium 73.8 %); the VL is 98.7 % without it.
- The corpus is synthetic but not redistributed here.
