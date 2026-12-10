#!/usr/bin/env python3
"""Create non-destructive ~7s trimmed voice references, verify transcript + F0 + speedup.

Run with .venv-reverb/bin/python trim_and_gate_refs.py               # inspect silence cuts
Run with .venv-reverb/bin/python trim_and_gate_refs.py --cut NAME START END "EXACT TRANSCRIPT"

Never overwrites originals: writes NAME_7s.wav + NAME_7s.txt (24 kHz mono, so the
server skips resample_kaiser_best on the first clone encode) and prints the A/B
preset snippet for server.json.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REF_DIR = Path(os.environ.get("REVERB_REF_DIR", Path(__file__).resolve().parent / "refs"))
REFS = {
    "voice_en": REF_DIR / "voice_en.wav",
    "voice_fr": REF_DIR / "voice_fr.wav",
}


def find_pauses(wav_path: Path, thresh_db: float = -38.0, min_ms: int = 180) -> list[tuple[float, float]]:
    """Return [(start_s, end_s), ...] of silence windows to find clean sentence boundaries."""
    x, sr = sf.read(wav_path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    hop = sr // 100  # 10 ms
    n_win = len(x) // hop
    rms = np.sqrt(np.mean(x[: n_win * hop].reshape(n_win, hop) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms / (np.max(rms) + 1e-12))
    silent = db < thresh_db
    pauses = []
    start = None
    for i, s in enumerate(silent):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if (i - start) * 10 >= min_ms:
                pauses.append((start * 0.01, i * 0.01))
            start = None
    if start is not None and (n_win - start) * 10 >= min_ms:
        pauses.append((start * 0.01, n_win * 0.01))
    print(f"\n[{wav_path.name}] total={len(x)/sr:.2f}s | silence gaps >= {min_ms}ms:")
    for a, b in pauses:
        print(f"  {a:6.2f}s .. {b:6.2f}s  (mid={(a+b)/2:6.2f}s, dur={(b-a)*1000:4.0f}ms)")
    return pauses


def slice_wav(src: Path, dst: Path, start_s: float, end_s: float) -> None:
    """Lossless slice with 15 ms cosine edge fades, 24 kHz mono PCM16 (no server-side resample)."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start_s:.3f}", "-to", f"{end_s:.3f}", "-i", str(src),
            "-ac", "1", "-ar", "24000",
            "-af", f"afade=t=in:d=0.015,afade=t=out:st={max(0.0, end_s - start_s - 0.015):.3f}:d=0.015",
            "-c:a", "pcm_s16le", str(dst),
        ],
        check=True,
    )


def median_f0_hz(wav_path: Path) -> float:
    """Fast autocorrelation median pitch (same estimator class as voice_candidates.py, zero deps)."""
    x, sr = sf.read(wav_path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    frame, hop = int(0.04 * sr), int(0.02 * sr)
    lo, hi = int(sr / 400), int(sr / 40)  # 40-400 Hz covers ~51 Hz male voices and ~200 Hz female
    vals = []
    for i in range(0, len(x) - frame, hop):
        seg = x[i : i + frame]
        if float(np.sqrt(np.mean(seg * seg))) < 0.02:
            continue
        s = seg - seg.mean()
        ac = np.correlate(s, s, "full")[frame - 1 :]
        if hi >= len(ac) or ac[0] <= 1e-9:
            continue
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] / ac[0] >= 0.35:
            vals.append(sr / k)
    return float(np.median(vals)) if vals else 0.0


def main() -> int:
    if len(sys.argv) == 1:
        print("Step 1: Inspecting silence boundaries in existing references...")
        for _, path in REFS.items():
            find_pauses(path)
        print(
            "\nNext, run with --cut NAME START END \"EXACT TRANSCRIPT\" to create *_7s.wav + .txt.\n"
            "Example:\n"
            "  .venv-reverb/bin/python trim_and_gate_refs.py --cut voice_en 8.10 15.00 "
            "\"Exact transcript of that slice.\""
        )
        return 0

    if sys.argv[1] == "--cut":
        name, t0, t1, transcript = sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
        src = REFS[name]
        dst_wav = src.with_name(f"{src.stem}_7s.wav")
        dst_txt = src.with_name(f"{src.stem}_7s.txt")
        slice_wav(src, dst_wav, t0, t1)
        dst_txt.write_text(transcript.strip() + "\n", encoding="utf-8")
        print(f"Wrote {dst_wav} ({t1 - t0:.2f}s, 24kHz mono) | F0: orig={median_f0_hz(src):.1f}Hz, "
              f"trim={median_f0_hz(dst_wav):.1f}Hz")
        print(f"Wrote {dst_txt}")
        print("\nAdd a test preset to gguf_reverb/server.json (e.g. "
              f"\"{name}_7s\": {json.dumps({'voice_ref': str(dst_wav), 'reference_text': transcript.strip()}, ensure_ascii=False)}"
              ")\nand A/B against the full preset before promoting.")
        return 0

    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
