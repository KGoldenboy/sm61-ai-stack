#!/usr/bin/env python3
"""A/B pipeline PaddleOCR-VL officielle (PP-DocLayoutV4 + VL via llama-server).

Demarre le serveur MMQ (GGUF 1.8 choisi), fait tourner PaddleOCRVL v1.8
(vl_rec_backend=llama-cpp-server) sur les pages demandees, ecrit les
transcriptions au format du scorer externe + times.tsv.

A lancer avec le python de l'env conda paddle-ocr, ex. :
  FLAGS_allocator_strategy=auto_growth FLAGS_gpu_memory_limit_mb=1500 \
  python3 bench_paddle_blocks.py \
    --pages photo-oblique/clean-p1 cgv-petits-caracteres/medium-p1 \
    --quant Q8_0 --np 3 --ctx 24576 --deform
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import os
import sys
import time
from pathlib import Path

import requests

BASE = Path(os.environ.get("OCR_HOME", Path.home() / "apps/OCR"))
DOCS = Path(os.environ.get("OCR_BENCH_DIR", Path.home() / "ocr-bench")) / "docs"
SERVER = Path(os.environ.get("OCR_SERVER", BASE / "build-mmq/bin/llama-server"))
PORT = 18080


def assert_gpu_free(max_mib: int = 500) -> None:
    """Garde-fou : refuse de bencher si un autre process occupe le GPU."""
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
         "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    used = int(subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip())
    if out or used > max_mib:
        raise SystemExit(f"GPU non libre ({used} Mio utilises) :\n{out}\n"
                         "Libere la carte (autre process GPU) puis relance.")


def start_server(model: Path, mmproj: Path, np_slots: int, ctx: int) -> subprocess.Popen:
    cmd = [str(SERVER), "-m", str(model), "--mmproj", str(mmproj),
           "--host", "127.0.0.1", "--port", str(PORT), "--temp", "0",
           "-c", str(ctx), "-np", str(np_slots), "--alias", "paddle-vl-18"]
    print("+", " ".join(cmd), flush=True)
    log = open(BASE / "server-paddle18.log", "ab")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server mort, voir {BASE/'server-paddle18.log'}")
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).ok:
                return proc
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError("llama-server ne repond pas apres 120 s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", nargs="+", metavar="DOC/NIVEAU-PN")
    ap.add_argument("--all", action="store_true", help="toutes les pages du bench")
    ap.add_argument("--skip", nargs="*", default=[], metavar="DOC",
                    help="dossiers a exclure (ex. mur-de-texte-monospace)")
    ap.add_argument("--warmup", default=None, metavar="DOC/NIVEAU-PN",
                    help="page de chauffe jetee avant le chrono")
    ap.add_argument("--quant", choices=["Q8_0", "Q6_K", "Q4_K_M", "IQ4_XS"], default="Q8_0")
    ap.add_argument("--np", type=int, default=3, dest="np_slots")
    ap.add_argument("--ctx", type=int, default=24576)
    ap.add_argument("--deform", action="store_true", help="use_layout_deform=True")
    ap.add_argument("--orientation", action="store_true", help="use_doc_orientation_classify=True")
    ap.add_argument("--unwarp", action="store_true", help="use_doc_unwarping=True")
    ap.add_argument("--merge-blocks", action="store_true", help="merge_layout_blocks=True (fusion blocs texte)")
    ap.add_argument("--keep-all-labels", action="store_true", help="markdown_ignore_labels=[] (garder header/footer)")
    ap.add_argument("--vl-concurrency", type=int, default=None)
    ap.add_argument("--mmproj", default=str(BASE / "models-paddle-18/PaddleOCR-VL-1.8.mmproj-q8_0.gguf"))
    ap.add_argument("--model-file", default=None, help="GGUF LLM alternatif (ex. VL-1.6)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--probe", action="store_true", help="affiche dir() du 1er resultat puis sort")
    a = ap.parse_args()

    model = Path(a.model_file) if a.model_file else BASE / f"models-paddle-18/PaddleOCR-VL-1.8.{a.quant}.gguf"
    mmproj = Path(a.mmproj)
    out = BASE / a.out
    (out / "transcriptions").mkdir(parents=True, exist_ok=True)

    from paddleocr import PaddleOCRVL

    assert_gpu_free()
    proc = start_server(model, mmproj, a.np_slots, a.ctx)
    try:
        pipeline = PaddleOCRVL(
            pipeline_version="v1.8",
            vl_rec_backend="llama-cpp-server",
            vl_rec_server_url=f"http://127.0.0.1:{PORT}/v1",
            vl_rec_api_model_name="paddle-vl-18",
            use_layout_deform=a.deform,
            use_chart_recognition=False,
            use_seal_recognition=False,
            use_doc_orientation_classify=a.orientation,
            use_doc_unwarping=a.unwarp,
            merge_layout_blocks=a.merge_blocks,
            markdown_ignore_labels=[] if a.keep_all_labels else None,
            vl_rec_max_concurrency=a.vl_concurrency,
        )
        if a.all:
            a.pages = [f"{d.name}/{p.stem}" for d in sorted(DOCS.iterdir()) if d.is_dir()
                       and d.name not in a.skip for p in sorted(d.glob("*.jpg"))]
        if not a.pages:
            ap.error("--pages ou --all requis")

        def run_page(t) -> tuple[str, float, Path]:
            doc, page = t.split("/")
            t0 = time.time()
            results = pipeline.predict(str(DOCS / doc / f"{page}.jpg"))
            dt = time.time() - t0
            res = results[0] if isinstance(results, list) else results
            return doc, page, dt, res

        if a.warmup:
            print(f"[chauffe] {a.warmup} jetee", flush=True)
            run_page(a.warmup)

        with (out / "times.tsv").open("w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            for t in a.pages:
                doc, page = t.split("/")
                dest = out / "transcriptions" / doc / f"{page}.md"
                dest.parent.mkdir(parents=True, exist_ok=True)
                print(f"[{doc}/{page}] ...", flush=True)
                t0 = time.time()
                results = pipeline.predict(str(DOCS / doc / f"{page}.jpg"))
                dt = time.time() - t0
                res = results[0] if isinstance(results, list) else results
                if a.probe:
                    print("type:", type(res))
                    print([x for x in dir(res) if not x.startswith("_")])
                    print("markdown attr:", type(getattr(res, "markdown", None)))
                    md = getattr(res, "markdown", None)
                    if isinstance(md, dict):
                        print(md.keys())
                    return 0
                md = getattr(res, "markdown", None)
                if isinstance(md, dict) and md.get("markdown_texts"):
                    mt = md["markdown_texts"]  # chaine complete (pas une liste)
                    text = mt if isinstance(mt, str) else "\n\n".join(mt)
                else:
                    tmp = out / "_tmp_save"
                    res.save_to_markdown(save_path=str(tmp))
                    mds = sorted(tmp.rglob("*.md"))
                    text = mds[0].read_text(encoding="utf-8") if mds else str(res)
                dest.write_text(text, encoding="utf-8")
                w.writerow([doc, page, f"{dt:.2f}"]); f.flush()
                print(f"    {dt:.1f} s, {len(text)} car.")
    finally:
        proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
