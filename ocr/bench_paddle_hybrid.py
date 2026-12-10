#!/usr/bin/env python3
"""Routeur hybride : PP-DocLayoutV4 -> PP-OCRv6 GPU, escalade VL-1.8 si besoin.

- layout PP-DocLayoutV4 (GPU, tous labels, ordre natif D2RO)
- blocs texte/titre/header/footer : PP-OCRv6 GPU (lang fr, batch 64)
  escalade vers PaddleOCR-VL-1.8 (llama-server) si confiance moyenne < seuil ou vide
- blocs table/formula/chart : PaddleOCR-VL-1.8 avec le prompt dedie
- assemblage markdown dans l'ordre de lecture

A lancer avec le python de l'env conda paddle-ocr.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import subprocess
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

BASE = Path(os.environ.get("OCR_HOME", Path.home() / "apps/OCR"))
DOCS = Path(os.environ.get("OCR_BENCH_DIR", Path.home() / "ocr-bench")) / "docs"
SERVER = Path(os.environ.get("OCR_SERVER", BASE / "build-mmq/bin/llama-server"))
PORT = 18080
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
VL_PROMPT = {"table": "Table Recognition:", "formula": "Formula Recognition:",
             "chart": "Chart Recognition:", "seal": "Seal Recognition:"}
TEXT_LABELS = {"text", "title", "header", "footer", "paragraph_title",
               "doc_title", "abstract", "content", "reference", "footnote",
               "figure_title", "table_title", "list", "vertical_text"}


def start_server(model: Path, mmproj: Path, np_slots: int, ctx: int) -> subprocess.Popen:
    cmd = [str(SERVER), "-m", str(model), "--mmproj", str(mmproj),
           "--host", "127.0.0.1", "--port", str(PORT), "--temp", "0",
           "-c", str(ctx), "-np", str(np_slots), "--alias", "paddle-vl-18"]
    log = open(BASE / "server-hybrid.log", "ab")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError("llama-server mort, voir server-hybrid.log")
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).ok:
                return proc
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError("llama-server ne repond pas")


def vl_ocr(img: Image.Image, prompt: str, max_tokens: int = 4096) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode()
    payload = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
        {"type": "text", "text": prompt}]}],
        "temperature": 0, "max_tokens": max_tokens, "stream": False}
    r = requests.post(URL, json=payload, timeout=300)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", nargs="+", required=True, metavar="DOC/NIVEAU-PN")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.90, help="seuil d'escalade PP-OCRv6 -> VL")
    ap.add_argument("--np", type=int, default=3, dest="np_slots")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--lang", default="fr")
    ap.add_argument("--no-vl", action="store_true", help="PP-OCRv6 seul (diagnostic)")
    a = ap.parse_args()

    model = BASE / "models-paddle-18/PaddleOCR-VL-1.8.Q8_0.gguf"
    mmproj = BASE / "models-paddle-18/PaddleOCR-VL-1.8.mmproj-q8_0.gguf"
    out = BASE / a.out
    (out / "transcriptions").mkdir(parents=True, exist_ok=True)

    from paddleocr import LayoutDetection, PaddleOCR

    layout = LayoutDetection(model_name="PP-DocLayoutV4", device="gpu:0")
    ocr = PaddleOCR(ocr_version="PP-OCRv6", lang=a.lang, device="gpu:0",
                    text_recognition_batch_size=64, text_det_limit_side_len=2000,
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False)
    proc = None if a.no_vl else start_server(model, mmproj, a.np_slots, a.ctx)
    stats = []
    try:
        with (out / "times.tsv").open("w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["doc", "page", "total_s", "layout_s", "ocr_s", "vl_s",
                        "n_blocks", "n_vl"])
            for t in a.pages:
                doc, page = t.split("/")
                dest = out / "transcriptions" / doc / f"{page}.md"
                dest.parent.mkdir(parents=True, exist_ok=True)
                img = Image.open(DOCS / doc / f"{page}.jpg").convert("RGB")
                t_layout = t_ocr = t_vl = 0.0
                t0 = time.time()
                res = layout.predict(str(DOCS / doc / f"{page}.jpg"))[0]
                t_layout = time.time() - t0
                boxes = res.json["res"]["boxes"]
                boxes = [b for b in boxes if b["label"] != "image"]
                boxes.sort(key=lambda b: (b["order"] is None, b["order"] if b["order"] is not None else 0,
                                          b["coordinate"][1], b["coordinate"][0]))
                parts, n_vl = [], 0
                # 1 seul passage PP-OCRv6 sur la page entiere
                s = time.time()
                rr = ocr.predict(np.array(img))[0]
                t_ocr += time.time() - s
                j = rr.json["res"] if rr.json else {}
                ocr_texts = j.get("rec_texts", [])
                ocr_scores = j.get("rec_scores", [])
                ocr_boxes = j.get("rec_boxes", [])
                # affecte chaque ligne au bloc layout qui la contient
                assigned: set[int] = set()
                for b in boxes:
                    x0, y0, x1, y1 = (int(v) for v in b["coordinate"])
                    if x1 - x0 < 8 or y1 - y0 < 8:
                        continue
                    label = b["label"]
                    if label in VL_PROMPT:  # tableaux/formules/charts -> VL dedie
                        s = time.time(); text = vl_ocr(img.crop((x0, y0, x1, y1)),
                                                       VL_PROMPT[label])
                        t_vl += time.time() - s; n_vl += 1
                        parts.append(text)
                        continue
                    mine = []
                    for idx, (txt, sc, bb) in enumerate(zip(ocr_texts, ocr_scores, ocr_boxes)):
                        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
                        if x0 <= cx <= x1 and y0 <= cy <= y1:
                            mine.append((txt, sc)); assigned.add(idx)
                    conf = float(np.mean([m[1] for m in mine])) if mine else 0.0
                    text = "\n".join(m[0] for m in mine)
                    if not a.no_vl and (not mine or conf < a.conf):
                        s = time.time()
                        text = vl_ocr(img.crop((x0, y0, x1, y1)), "OCR:")
                        t_vl += time.time() - s; n_vl += 1
                    if text:
                        parts.append(text)
                leftover = [t for i, t in enumerate(ocr_texts) if i not in assigned]
                if leftover:
                    parts.append("\n".join(leftover))
                if not parts:
                    # page sans bloc exploitable : repli VL pleine page
                    s = time.time(); parts = [vl_ocr(img, "OCR:")]
                    t_vl += time.time() - s; n_vl += 1
                dt = time.time() - t0
                dest.write_text("\n\n".join(parts), encoding="utf-8")
                w.writerow([doc, page, f"{dt:.2f}", f"{t_layout:.2f}", f"{t_ocr:.2f}",
                            f"{t_vl:.2f}", len(boxes), n_vl]); f.flush()
                stats.append((t, dt, n_vl))
                print(f"[{doc}/{page}] {dt:.1f} s (layout {t_layout:.2f} / ocr {t_ocr:.2f} / "
                      f"vl {t_vl:.2f}, {len(boxes)} blocs, {n_vl} au VL)", flush=True)
    finally:
        if proc:
            proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
