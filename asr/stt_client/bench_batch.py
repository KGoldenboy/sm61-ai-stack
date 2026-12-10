#!/usr/bin/env python3
"""A/B: batched in-memory C-API vs the per-chunk temp-file path on a long file.

Both arms use the exact same chunk boundaries (chunking.chunk_wav), so any
transcript difference comes from batching alone.

    .venv_fluid_gpu/bin/python bench_batch.py FILE.wav [B ...]   # default B: 1 4 8 20

Arms:
  path    production path: one FluidQ8.transcribe_json per temp chunk file
  batch=B in-memory samples_concat, one C call per group of B chunks
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import chunking
from fluid_q8 import FluidQ8


def load_chunks(path):
    """The validated cut recipe, then PCM in memory; temp wavs removed at once."""
    parts = chunking.chunk_wav(path)
    clips, offsets = [], []
    for tmp, offset in parts:
        data, sr = sf.read(tmp, always_2d=True, dtype="float32")
        assert sr == chunking.SR, f"chunk not resampled: {sr}"
        clips.append(np.ascontiguousarray(data.mean(axis=1)))
        offsets.append(offset)
        os.unlink(tmp)
    return clips, offsets


def words_of(docs, offsets):
    """docs: list of JSON documents (one per clip); returns (text, [[word,start]])."""
    texts, words = [], []
    for doc, off in zip(docs, offsets):
        texts.append(doc.get("text", ""))
        for w in doc.get("words", []):
            tok = (w.get("w") or "").strip()
            if tok:
                words.append([tok, round(off + float(w["start"]), 3)])
    return chunking.join_texts(texts), words


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path = sys.argv[1]
    bs = [int(a) for a in sys.argv[2:]] or [1, 4, 8, 20]
    clips, offsets = load_chunks(path)
    total_audio = sum(len(c) for c in clips) / chunking.SR
    print(f"# {path}: {len(clips)} chunks, {total_audio:.0f}s audio")

    results = {}
    with FluidQ8() as asr:
        # arm 0: production per-chunk path (temp-file roundtrip, one call each)
        parts = chunking.chunk_wav(path)
        t0 = time.perf_counter()
        docs = [asr.transcribe_json(tmp) for tmp, _ in parts]
        t_path = time.perf_counter() - t0
        for tmp, _ in parts:
            os.unlink(tmp)
        results["path"] = words_of(docs, offsets)
        print(f"path  : decode {t_path:6.2f}s  ({total_audio / t_path:5.1f}x RT)  "
              f"{len(results['path'][1])} words")

        for b in bs:
            b = max(1, min(b, len(clips)))
            t0 = time.perf_counter()
            docs = []
            for i in range(0, len(clips), b):
                docs.extend(asr.transcribe_pcm_batch_json(clips[i:i + b]))
            t_b = time.perf_counter() - t0
            results[f"batch{b}"] = words_of(docs, offsets)
            print(f"batch={b:<3d}: decode {t_b:6.2f}s  ({total_audio / t_b:5.1f}x RT)  "
                  f"{len(results[f'batch{b}'][1])} words")

    # parity: every batch arm vs the per-chunk path arm
    ref_text = results["path"][0].split()
    ref_words = results["path"][1]
    from difflib import SequenceMatcher
    print("\n# parity vs path arm")
    for key, (text, words) in results.items():
        if key == "path":
            continue
        tr = SequenceMatcher(a=ref_text, b=text.split()).ratio()
        wr = SequenceMatcher(a=[w[0] for w in ref_words], b=[w[0] for w in words]).ratio()
        ts = max((abs(a[1] - b[1]) for a, b in zip(ref_words, words)), default=0.0) \
            if len(ref_words) == len(words) else -1
        print(f"{key:9s}: text {tr:.2%}  words {wr:.2%}  max word-time delta "
              f"{ts if ts < 0 else round(ts, 3)}s")


if __name__ == "__main__":
    main()
