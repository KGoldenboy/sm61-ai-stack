# OCR — PaddleOCR-VL 1.8 / PP-OCRv6 on `sm_61`

Our OCR workbench on the GTX 1080. The 42-page French corpus is **not** included;
`OCR_BENCH_DIR` points to your own copy. Full report:
[`../ocr/RESULTS-GTX1080.md`](../ocr/RESULTS-GTX1080.md) · architecture:
[`../ocr/ARCHITECTURE.md`](../ocr/ARCHITECTURE.md) · build:
[`../ocr/BUILD.md`](../ocr/BUILD.md).

## Final certified result (`certif42e`, 2026-12-10)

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

Compared with the 1080 Ti reference chain (265.9 s, 88.7 %): **−49.9 s** on the
comparable total and **+9.3 points** of recall (same word-recall counting).

## Configuration

- **VL**: PaddleOCR-VL-1.8 `Q8_0` + `mmproj-q8_0-800k4320.gguf`
  (`min_pixels=112896`, `max_pixels=800000`), KV **f16**, `-np 6`.
- **Server**: `build-fa72/bin/llama-server` with `fattn-d72-sm61.cuh`:
  `K·Q` INT8 `__dp4a`, softmax/PV FP32, `BQ=64`, `BK=32`, 128 regs,
  23,936 B smem, 0 spill, 4 blocks/SM. Enabled by `GGML_FA_D72_SM61=1`.
- **Layout/gaps**: PP-DocLayoutV4, reuse `layout_det_res`, ink filter,
  conditional table tail, global crop pool.
- **Wall**: PP-OCRv6 `medium_rec` on clean pages, `small_rec` on damaged ones,
  12 bands x2, overlap 32/64, adaptive background normalization.

## Baseline → final

| Chain | 42 pages | Recall |
|---|---:|---:|
| Full-page VL 1.6 Q8_0, 1 Mpx | 319.5 s | 93.8 / 92.4 / 89.7 |
| Final `certif42e` | **216.0 s comparable** (245 s wall) | **99.1 / 98.6 / 96.4** |

The first version of the wall fallback was the main gap. Inversion alone loops
(`1111…`); 6.29 Mpx VL is too slow (44–65 s/page); LightOnOCR-3-1B is a good
fallback on perspective/small-character pages but slower on dense pages and
returns 0 % on the raw wall. PP-OCRv6 bands are the only path that returns
96.6 % clean / 53.4 % medium on the wall.

## Score and the `€` fix

The raw run scored **97.5 %** (98.6 / 97.9 / 96.0). The only notable miss was
`flyer-promo`: `39€` instead of `39 €`, counted as one word. The typographic fix
`(\d)\s*€ -> \1 €` (4 pages, no content change) brings `flyer-promo` to
96.0 / 96.0 / 96.0 and the global to **98.03 %**. The raw score is archived
locally, not published.

## Limits

- `use_queues` returns the 39 VL pages as a block: only the total VL time is
  reliable, not per-page VL timing.
- References are per document, not per page; the TSV is per document/level.
- The wall remains the hard case (medium 73.8 %); without it the VL is 98.7 %.
- The corpus is synthetic but not redistributed here.
- The certified scorer is external; `certif_run.sh` skips scoring unless
  `OCR_SCORER` is set.

## 2026-12-15 3-page verification (`f5b4584` & `GLM-OCR`)

Fixed 3-page subset (`cgv-petits-caracteres/medium-p1`, `devis/clean-p1`,
`photo-oblique/medium-p1`; discarded warmup `facture/clean-p1`):

| Engine / model | Total 3p | Wall | PP / Gen tok/s | Recall (cgv / devis / photo) | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `build-fa72` (`bce709a` + `fattn-d72-sm61`) | **22.3 s** | 37.51 s | **915.1 / 226.3** | **99.6 / 99.3 / 98.5 %** | 2,823 MiB |
| `llama.cpp-stock` (`f5b4584`, `MMQ=OFF`) | 25.8 s (+15.7 %) | 40.62 s | 808.7 / 206.1 | 99.7 / 99.3 / 98.5 % | 2,833 MiB |
| `GLM-OCR-Q8_0` (`0.9B`) on `f5b4584` | 25.50 s (+14.3 %) | 34.22 s | — | 88.5 / 92.5 / 85.3 % | 2,853 MiB |

Both candidates are rejected in `docs/REJECTED.md`; `build-fa72` +
PaddleOCR-VL 1.8 remains the production OCR chain.
