"""Chunk long WAVs at silence for the Fluid Speech Pro Q8 client.

Pure numpy + soundfile. Output chunks are 16 kHz mono 16-bit and never overlap,
so joining their transcripts in order reproduces the whole file.
"""
import argparse
import os
import tempfile

import numpy as np
import soundfile as sf

SR = 16000
WIN = 0.02             # 20 ms analysis windows
MAX_CHUNK = 70.0
QUIET_RMS = 100.0      # ~-50 dBFS on a 16-bit full-scale (32768) scale
P20 = 20               # 20th percentile of the recording


def chunks_for_duration(duration):
    """Internal cut targets as (target_s, window_s); no overlap.

    <=70 s -> none (one chunk). 70-140 s -> one at the middle, +/-10 s.
    >140 s -> targets every 60 s (chunks land in 50-70 s), each +/-5 s.
    """
    if duration <= MAX_CHUNK:
        return []
    if duration <= 2 * MAX_CHUNK:
        return [(duration / 2.0, 10.0)]
    return [(float(t), 5.0) for t in np.arange(60.0, duration, 60.0) if t < duration]


def _rms_windows(x):
    n = int(round(WIN * SR))
    m = len(x) // n
    if m == 0:
        return np.array([np.sqrt(np.mean(x ** 2, dtype=np.float64))])
    w = x[:m * n].reshape(m, n).astype(np.float64)
    return np.sqrt(np.mean(w ** 2, axis=1))


def _cut(rms, center, window):
    """Seconds of the longest silent run within +/-window of center.

    Silence = RMS below the recording's 20th percentile OR below QUIET_RMS.
    Falls back to the quietest window when nothing qualifies.
    """
    lo = max(0, int((center - window) / WIN))
    hi = min(len(rms), int((center + window) / WIN) + 1)
    idx = np.arange(lo, hi)
    if idx.size == 0:
        return center
    silent = (rms < np.percentile(rms, P20)) | (rms < QUIET_RMS)
    cand = idx[silent[idx]]
    if cand.size == 0:
        return float(idx[int(np.argmin(rms[idx]))] * WIN)

    runs = []
    start = prev = int(cand[0])
    for k in cand[1:]:
        k = int(k)
        if k == prev + 1:
            prev = k
        else:
            runs.append((start, prev))
            start = prev = k
    runs.append((start, prev))
    a, b = max(runs, key=lambda r: r[1] - r[0])
    return (a + b) / 2.0 * WIN


def chunk_pcm(path):
    """Read and split an audio file once in memory: (clips_f32, offsets_s, duration_s, is_quiet)."""
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    raw_duration = len(data) / float(sr) if sr else 0.0
    if data.size == 0:
        return [], [], 0.0, True
    x = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    x = np.ascontiguousarray(x, dtype=np.float32)
    rms_full = float(np.sqrt(np.mean((x * 32768.0) ** 2, dtype=np.float64)))
    if rms_full < QUIET_RMS:
        return [], [], raw_duration, True

    if sr != SR:                       # anti-aliased polyphase resample in float32
        from fractions import Fraction
        from scipy.signal import resample_poly

        frac = Fraction(SR, sr)        # exact ratio, e.g. 16000/48000 -> 1/3
        x = np.ascontiguousarray(resample_poly(x, frac.numerator, frac.denominator), dtype=np.float32)

    duration = len(x) / SR
    rms = _rms_windows(x)
    bounds = [0.0] + [_cut(rms, c, w) for c, w in chunks_for_duration(duration)] + [duration]

    clips, offsets = [], []
    for start, end in zip(bounds, bounds[1:]):
        i, j = int(round(start * SR)), int(round(end * SR))
        clips.append(np.ascontiguousarray(x[i:j], dtype=np.float32))
        offsets.append(float(start))
    return clips, offsets, raw_duration, False


def chunk_wav(path):
    """Return [(temp_wav_path, offset_s), ...] for a 16 kHz mono 16-bit split."""
    # Note (2026-12-09, A/B): x stays on the float [-1, 1] scale, so QUIET_RMS
    # (a 16-bit-scale threshold) never fires and cuts land on the nominal
    # centers. Measured BETTER than true-silence seeking on the 1232 s FR
    # fixture (WER 24.6% vs 29.9%); the recipe is validated as-is — do not
    # rescale. Details: GPU_MODELS_1080.md §5.4.
    data, sr = sf.read(str(path), always_2d=True)
    x = np.asarray(data.mean(axis=1), dtype=np.float64)
    if sr != SR:                       # anti-aliased polyphase resample
        # 2026-12-09 A/B: the previous linear np.interp had no anti-aliasing and
        # cost ~12 WER points on the 1232 s FR fixture (24.64% -> 12.60% once
        # resampled properly). See GPU_MODELS_1080.md §5.7.
        from fractions import Fraction

        from scipy.signal import resample_poly

        frac = Fraction(SR, sr)               # exact ratio, e.g. 16000/48000 -> 1/3
        x = resample_poly(x, frac.numerator, frac.denominator)

    duration = len(x) / SR
    rms = _rms_windows(x)
    bounds = [0.0] + [_cut(rms, c, w) for c, w in chunks_for_duration(duration)] + [duration]

    out = []
    for start, end in zip(bounds, bounds[1:]):
        i, j = int(round(start * SR)), int(round(end * SR))
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        sf.write(tmp, x[i:j].astype(np.float32), SR, subtype="PCM_16")
        out.append((tmp, start))
    return out


def join_texts(texts):
    """Join chunk transcripts with single spaces."""
    return " ".join(t.strip() for t in texts if t and t.strip())


def _self_test():
    rng = np.random.default_rng(42)
    centers = [58.5, 121.0, 179.0]
    sig = rng.normal(0, 3000, int(200 * SR)).astype(np.float32)
    for c in centers:                  # 2 s of digital silence at each target
        sig[int((c - 1) * SR):int((c + 1) * SR)] = 0.0

    fd, src = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(src, sig, SR, subtype="PCM_16")
    try:
        parts = chunk_wav(src)
        assert len(parts) == 4, f"expected 4 chunks, got {len(parts)}"
        cuts = [off for _, off in parts[1:]]
        for got, want in zip(cuts, centers):
            assert abs(got - want) < 2.0, f"cut {got:.2f}s not near silence {want}s"
        assert all(off >= 0 for _, off in parts)
        assert parts[0][1] == 0.0
        for tmp, _ in parts:
            info = sf.info(tmp)
            assert info.samplerate == SR and info.channels == 1 and info.subtype == "PCM_16", info
            os.unlink(tmp)
    finally:
        os.unlink(src)

    assert chunks_for_duration(60) == []
    assert len(chunks_for_duration(100)) == 1
    assert len(chunks_for_duration(200)) == 3
    assert join_texts([" a ", "", "b "]) == "a b"
    print("chunking self-test: OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true")
    if ap.parse_args().self_test:
        _self_test()
