#!/usr/bin/env python3
"""Transcribe audio with Fluid Speech Pro Q8 — directly, no web server.

The GGUF is loaded once into libparakeet.so via ctypes (see fluid_q8.py).
Long files are cut at silences (chunking.py); the model itself is 16 kHz mono.

    python transcribe_q8.py dictation.wav [--json report.json] [--no-correct]
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import chunking
from fluid_q8 import FluidQ8, MODEL

QUIET_RMS = 100.0      # ~-50 dBFS on a 16-bit full-scale (32768) scale

# Case-insensitive, whole-word fixes for recurring ASR mistakes.
CORRECTIONS = [
    (r"parak(?:id|it|ite)|para kit", "Parakeet"),
    (r"tr[iy]fik|traefic", "Traefik"),
    (r"dockeur", "Docker"),
]
CORRECTIONS = [(re.compile(r"\b(?:" + pat + r")\b", re.IGNORECASE), rep)
               for pat, rep in CORRECTIONS]


def is_voice_free(path):
    """True when the file is effectively digital silence (< -50 dBFS)."""
    data, _ = sf.read(str(path), always_2d=True)
    x = np.asarray(data, dtype=np.float64)
    if np.issubdtype(np.asarray(data).dtype, np.floating):
        x = x * 32768.0
    return np.sqrt(np.mean(x ** 2)) < QUIET_RMS


def correct(text):
    for pattern, replacement in CORRECTIONS:
        text = pattern.sub(replacement, text)
    return text


def transcribe_one(asr, path, do_correct):
    clips, offsets, duration_s, quiet = chunking.chunk_pcm(path)
    if quiet or not clips:
        return None
    t0 = time.perf_counter()
    texts = []
    words = []
    batch = max(1, int(os.environ.get("FLUID_BATCH", "4")))
    docs = []
    for k in range(0, len(clips), batch):
        docs.extend(asr.transcribe_pcm_batch_json(clips[k:k + batch]))
    for doc, offset in zip(docs, offsets):
        texts.append(doc.get("text", ""))
        for w in doc.get("words", []):
            token = (w.get("w") or "").strip()
            if token:
                words.append([token, round(offset + float(w["start"]), 3)])
    decode_s = time.perf_counter() - t0

    text = chunking.join_texts(texts)
    return {
        "file": str(path),
        "duration_s": round(duration_s, 3),
        "decode_s": round(decode_s, 3),
        "x_realtime": round(duration_s / decode_s, 2) if decode_s > 0 else 0.0,
        "spans": [[0.0, round(duration_s, 3)]],
        "text": correct(text) if do_correct else text,
        "words": words,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="audio files to transcribe")
    ap.add_argument("--model", default=MODEL, help="GGUF Q8_0 model path")
    ap.add_argument("--json", dest="json_out", default=None, help="write a JSON report here")
    ap.add_argument("--no-correct", action="store_true", help="disable the correction map")
    a = ap.parse_args()

    records = []
    with FluidQ8(a.model) as asr:
        for name in a.files:
            path = Path(name)
            if not path.is_file():
                print(f"{name}: missing file", file=sys.stderr)
                continue
            try:
                rec = transcribe_one(asr, path, not a.no_correct)
            except Exception as e:  # keep going through the batch
                print(f"{path.name}: FAILED ({type(e).__name__}: {e})", file=sys.stderr)
                continue
            if rec is None:
                print(f"{path.name}: silence, skipped")
                continue
            records.append(rec)
            print(f"{path.name}: {rec['duration_s']:.1f}s audio, "
                  f"decode {rec['decode_s']:.1f}s, {rec['x_realtime']:.2f}x realtime")

            if a.json_out is None:
                out = path.with_suffix(".txt")
                out.write_text(rec["text"] + "\n", encoding="utf-8")

    if a.json_out is not None:
        Path(a.json_out).write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
