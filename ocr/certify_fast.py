#!/usr/bin/env python3
"""Certification rapide : pipeline PaddleOCR-VL (use_queues) + remplissage des trous.

- pages traitees en flux par le pipeline officiel (use_queues=True, concurrence VL 6)
- pour chaque page, les zones non couvertes par le layout (ex. totaux de facture)
  sont lues par le VL et ajoutees en fin de page
- post-traitement leger : espace apres € / % colle a un chiffre (flyer)
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image

BASE = Path(os.environ.get("OCR_HOME", Path.home() / "apps/OCR"))
DOCS = Path(os.environ.get("OCR_BENCH_DIR", Path.home() / "ocr-bench")) / "docs"
SERVER = Path(os.environ.get("OCR_SERVER", BASE / "build-fa72/bin/llama-server"))
PORT = 18080
MODEL = Path(os.environ.get("OCR_MODEL", BASE / "models-paddle-18/PaddleOCR-VL-1.8.Q8_0.gguf"))
MMPROJ = Path(os.environ.get("OCR_MMPROJ", BASE / "models-paddle-18/PaddleOCR-VL-1.8.mmproj-q8_0-800k4320.gguf"))


def assert_gpu_free(max_mib: int = 500) -> None:
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                               "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())
    if apps or used > max_mib:
        raise SystemExit(f"GPU non libre ({used} Mio) :\n{apps}")


def start_server(np_slots: int, ctx: int, mmproj: str = str(MMPROJ),
                 server: str = str(SERVER), model: str = str(MODEL),
                 ctk: str = "", ctv: str = "") -> subprocess.Popen:
    cmd = [server, "-m", model, "--mmproj", mmproj,
           "--host", "127.0.0.1", "--port", str(PORT), "--temp", "0",
           "-c", str(ctx), "-np", str(np_slots), "--alias", "paddle-vl-18"]
    if ctk:
        cmd += ["-ctk", ctk]
    if ctv:
        cmd += ["-ctv", ctv]
    proc = subprocess.Popen(cmd, stdout=open(BASE / "server-certify-fast.log", "ab"),
                            stderr=subprocess.STDOUT)
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError("llama-server mort")
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).ok:
                return proc
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError("serveur muet")


def vl(img: Image.Image, prompt: str = "OCR:") -> str:
    import base64
    import io
    buf = io.BytesIO(); img.convert("RGB").save(buf, "JPEG", quality=92)
    payload = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                            + base64.b64encode(buf.getvalue()).decode()}},
        {"type": "text", "text": prompt}]}],
        "temperature": 0, "max_tokens": 2048, "stream": False}
    r = requests.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=payload, timeout=300)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def gaps_of(page: str, res, img: Image.Image | None = None,
             gap_min: int = 200) -> list[tuple[int, int, int, int]]:
    # boites du layout deja calcule par le pipeline VL (0 second modele)
    j = res.json.get("res", {}) if res.json else {}
    if img is None:
        img = Image.open(DOCS / f"{page}.jpg")
    # tableaux : queue du dernier tableau seulement si un petit trou le suit
    # (devis : totaux a cheval sur le bas du tableau, hors markdown)
    tables = [b for b in j.get("parsing_res_list", []) if b.get("block_label") == "table"]
    boxes = [b for b in j.get("layout_det_res", {}).get("boxes", [])
             if b.get("label") != "header_image"]
    if not boxes:
        return []
    gray = np.array(img.convert("L"))
    cover = sorted((int(b["coordinate"][1]), int(b["coordinate"][3])) for b in boxes)
    raw_gaps, y = [], 0
    for y0, y1 in cover:
        if y0 - y > gap_min:
            raw_gaps.append((y, y0))
        y = max(y, y1)
    if img.height - y > gap_min:
        raw_gaps.append((y, img.height))

    tails = []
    if tables:
        ty1 = max(int(b["block_bbox"][3]) for b in tables)
        after = [y0 for y0, _ in cover if y0 > ty1 + 8]
        if after and 20 < min(after) - ty1 < gap_min:
            tails.append((0, max(0, ty1 - 200), img.width, min(img.height, ty1 + 300)))

    valid = []
    margin = min(70, img.width // 10)
    for g0, g1 in raw_gaps:
        band = gray[g0:g1, margin:img.width - margin]
        if band.size == 0:
            continue
        # seuil relatif au papier local : immunise contre le fond gris light/medium
        bg = float(np.percentile(band, 85))
        ink = band < max(30.0, bg - 45.0)
        ratio = float(ink.mean())
        if ratio < 0.003 or ratio > 0.35:  # marge vide ou degradé plein cadre
            continue
        # de vraies lignes de texte ont des transitions horizontales
        if float(np.abs(np.diff(ink.astype(np.int8), axis=1)).mean()) < 0.004:
            continue
        ys = np.where(ink.any(axis=1))[0]
        xs = np.where(ink.any(axis=0))[0]
        if len(ys) == 0 or len(xs) == 0:
            continue
        x0 = max(0, margin + int(xs[0]) - 24)
        x1 = min(img.width, margin + int(xs[-1]) + 24)
        ny0 = max(0, g0 + int(ys[0]) - 48)
        ny1 = min(img.height, g0 + int(ys[-1]) + 16)
        if (x1 - x0) > 32 and (ny1 - ny0) > 20:
            valid.append((x0, ny0, x1, ny1))
    return tails + valid


def tidy(text: str) -> str:
    text = re.sub(r"(\d)\s*€", r"\1 €", text)
    return re.sub(r"([€%])(?=\d)", r"\1 ", text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--pages", nargs="+", default=[])
    ap.add_argument("--skip", nargs="*", default=["mur-de-texte-monospace"])
    ap.add_argument("--warmup", default="facture/clean-p1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--np", type=int, default=6, dest="np_slots")
    ap.add_argument("--ctx", type=int, default=24576)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--no-gaps", action="store_true")
    ap.add_argument("--ocr-image", action="store_true",
                    help="use_ocr_for_image_block=True (texte incruste dans les images)")
    ap.add_argument("--mmproj", default=str(MMPROJ))
    ap.add_argument("--server", default=str(SERVER))
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--ctk", default="")
    ap.add_argument("--ctv", default="")
    a = ap.parse_args()

    pages = a.pages or ([f"{d.name}/{p.stem}" for d in sorted(DOCS.iterdir())
                         if d.is_dir() and d.name not in a.skip
                         for p in sorted(d.glob("*.jpg"))] if a.all else [])
    if not pages:
        ap.error("--all ou --pages requis")

    docs_root = DOCS.resolve()
    for page in pages:
        target = (DOCS / f"{page}.jpg").resolve()
        if target != docs_root and docs_root not in target.parents:
            ap.error(f"--pages escapes OCR_BENCH_DIR: {page}")

    out = (BASE / a.out).resolve()
    base_root = BASE.resolve()
    if out != base_root and base_root not in out.parents:
        ap.error(f"--out must stay under OCR_HOME: {a.out}")
    (out / "transcriptions").mkdir(parents=True, exist_ok=True)
    assert_gpu_free()
    proc = start_server(a.np_slots, a.ctx, a.mmproj, a.server, a.model, a.ctk, a.ctv)
    try:
        from paddleocr import PaddleOCRVL
        pipe = PaddleOCRVL(pipeline_version="v1.8", vl_rec_backend="llama-cpp-server",
                           vl_rec_server_url=f"http://127.0.0.1:{PORT}/v1",
                           vl_rec_api_model_name="paddle-vl-18",
                           vl_rec_max_concurrency=a.concurrency,
                           use_queues=True, markdown_ignore_labels=[],
                           use_ocr_for_image_block=a.ocr_image,
                           use_chart_recognition=False, use_seal_recognition=False,
                           use_doc_orientation_classify=False)

        print(f"[chauffe] {a.warmup} jetee", flush=True)
        list(pipe.predict(str(DOCS / f"{a.warmup}.jpg")))

        paths = [str(DOCS / f"{p}.jpg") for p in pages]
        t_start = time.time()
        t_prev = t_start
        results = []
        for res in pipe.predict(paths):
            now = time.time()
            results.append((now - t_prev, res))
            t_prev = now

        import csv
        texts, dts = [], []
        tasks = []  # (index page, crop) de toutes les pages, pool global
        for idx, (page, (dt, res)) in enumerate(zip(pages, results)):
            mt = res.markdown["markdown_texts"]
            texts.append(mt if isinstance(mt, str) else "\n\n".join(mt))
            dts.append(dt)
            if not a.no_gaps:
                img = Image.open(DOCS / f"{page}.jpg").convert("RGB")
                gs = gaps_of(page, res, img)
                if gs:
                    print(f"    [gaps] {page}: {len(gs)} crop(s)", flush=True)
                    tasks += [(idx, img.crop(g)) for g in gs]

        extras: dict[int, list[str]] = {}
        if tasks:
            with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
                for idx, chunk in ex.map(lambda t: (t[0], vl(t[1])), tasks):
                    extras.setdefault(idx, []).append(chunk)

        with (out / "times.tsv").open("w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            for idx, (page, dt) in enumerate(zip(pages, dts)):
                doc, name = page.split("/")
                text = texts[idx]
                # dedoublonne les lignes deja presentes dans le markdown
                seen = {ln.strip() for ln in text.splitlines()}
                new = [ln for chunk in extras.get(idx, []) for ln in chunk.splitlines()
                       if ln.strip() and ln.strip() not in seen]
                if new:
                    text += "\n\n" + "\n".join(new)
                text = tidy(text)
                dest = out / "transcriptions" / doc / f"{name}.md"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text, encoding="utf-8")
                w.writerow([doc, name, f"{dt:.2f}"]); f.flush()
                print(f"[{page}] {dt:.1f} s", flush=True)
        print(f"TOTAL {len(pages)} pages: {time.time() - t_start:.1f} s", flush=True)
    finally:
        proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
