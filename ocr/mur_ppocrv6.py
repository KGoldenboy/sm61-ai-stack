#!/usr/bin/env python3
"""Mur de texte : inversion + 12 bandes x2 -> PP-OCRv6 GPU (det_limit 3500).

Reco adaptative : medium_rec sur page propre (bg_std <= 8), small_rec sur
light/medium (plus robuste au bruit, accents FR verifies).
Ecrit dans le meme dossier de sortie que la certification VL (transcriptions/ + times.tsv).
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

BASE = Path(os.environ.get("OCR_HOME", Path.home() / "apps/OCR"))
DOCS = Path(os.environ.get("OCR_BENCH_DIR", Path.home() / "ocr-bench")) / "docs"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_paddle_blocks import assert_gpu_free  # noqa: E402

from paddleocr import PaddleOCR  # noqa: E402


def bg_std_of(path: Path) -> float:
    g = np.array(ImageOps.invert(Image.open(path).convert("RGB")).convert("L"))
    return float(cv2.GaussianBlur(g, (0, 0), 35).std())


def bands(path: Path, n: int, upscale: float, ov: int = 32) -> tuple[list[np.ndarray], float]:
    img = ImageOps.invert(Image.open(path).convert("RGB"))
    # normalisation de fond seulement si le fond est inegal (medium) : bg_std > 12
    arr = np.array(img)
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    bg_std = float(cv2.GaussianBlur(g, (0, 0), 35).std())
    if bg_std > 12:
        bg = cv2.GaussianBlur(g, (0, 0), 15)
        arr = cv2.cvtColor(cv2.divide(g, bg, scale=255), cv2.COLOR_GRAY2RGB)
    img = Image.fromarray(arr)
    w, h = img.size
    out = []
    for i in range(n):
        y0 = max(0, h * i // n - (ov if i else 0))
        y1 = min(h, h * (i + 1) // n + (ov if i < n - 1 else 0))
        crop = img.crop((0, y0, w, y1))
        crop = crop.resize((round(crop.width * upscale), round(crop.height * upscale)),
                           Image.LANCZOS)
        out.append(np.array(crop))
    return out, bg_std


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bands", type=int, default=12)
    ap.add_argument("--upscale", type=float, default=2.0)
    ap.add_argument("--overlap", type=int, default=32,
                    help="px de recouvrement de chaque cote, avant upscale")
    ap.add_argument("--warmup", default=None, metavar="NIVEAU-PN")
    a = ap.parse_args()

    out = BASE / a.out
    docdir = out / "transcriptions/mur-de-texte-monospace"
    docdir.mkdir(parents=True, exist_ok=True)

    assert_gpu_free()
    common = dict(ocr_version="PP-OCRv6", lang="fr", device="gpu:0",
                  text_detection_model_name="PP-OCRv6_small_det",
                  text_det_limit_side_len=3500, text_recognition_batch_size=6,
                  use_doc_orientation_classify=False, use_doc_unwarping=False,
                  use_textline_orientation=False)
    ocr_med = PaddleOCR(text_recognition_model_name="PP-OCRv6_medium_rec", **common)
    ocr_small = PaddleOCR(text_recognition_model_name="PP-OCRv6_small_rec", **common)
    # autotune Paddle sur une bande pour les deux modeles
    warm = bands(DOCS / "mur-de-texte-monospace" / "clean-p1.jpg",
                 a.bands, a.upscale, a.overlap)[0][0]
    ocr_med.predict(warm)
    ocr_small.predict(warm)

    def run(page: str) -> tuple[str, float]:
        path = DOCS / "mur-de-texte-monospace" / f"{page}.jpg"
        bg_std = bg_std_of(path)
        ov = a.overlap if bg_std <= 8 else a.overlap * 2
        imgs, _ = bands(path, a.bands, a.upscale, ov)
        ocr = ocr_med if bg_std <= 8 else ocr_small
        t0 = time.time()
        lines = []
        for im in imgs:
            for r in ocr.predict(im):
                j = r.json["res"] if r.json else {}
                lines.extend(j.get("rec_texts", []))
        return "\n".join(lines), time.time() - t0

    if a.warmup:
        print(f"[chauffe] mur/{a.warmup} jetee", flush=True)
        run(a.warmup)

    pages = ["clean-p1", "light-p1", "medium-p1"]
    with (out / "times.tsv").open("a", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        for page in pages:
            text, dt = run(page)
            (docdir / f"{page}.md").write_text(text, encoding="utf-8")
            w.writerow(["mur-de-texte-monospace", page, f"{dt:.2f}"]); f.flush()
            print(f"[mur/{page}] {dt:.1f} s, {len(text)} car.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
