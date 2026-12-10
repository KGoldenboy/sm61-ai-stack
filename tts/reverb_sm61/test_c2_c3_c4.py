#!/usr/bin/env python3
"""Gates C2 (B=1 E2E), C3 (B=4 variable-length bit-exact code parity), C4 (60s VO + VRAM)."""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
OUT = HERE / "out_tests"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE))
from reverb_sm61_engine import ReverbSM61Engine, SR  # noqa: E402

VOICE_REF = Path(os.environ.get("REVERB_TEST_REF", HERE / "refs/my_voice_7s.wav"))
VOICE_TXT_FILE = Path(os.environ.get("REVERB_TEST_REF_TXT", VOICE_REF.with_suffix(".txt")))
if not VOICE_REF.is_file() or not VOICE_TXT_FILE.is_file():
    sys.exit(f"missing test voice reference: {VOICE_REF} / {VOICE_TXT_FILE}")
VOICE_TXT = VOICE_TXT_FILE.read_text(encoding="utf-8").strip()

SENTENCES_B4 = [
    "This is short.",
    "Your nervous system is not broken, it is doing its exact job.",
    "This is a local voice cloning benchmark, running on a GTX 1080 with eight gigabytes of VRAM.",
    "When you stop fighting the body's alarm signal and listen to what it is protecting, the entire loop begins to unwind.",
]

with ReverbSM61Engine(max_B=4, max_seq=768, max_F=512) as eng:
    voice = eng.load_clone_voice(VOICE_REF, VOICE_TXT, "en")

    # ---- GATE C2: warm B=1 timing ----
    for _ in range(2):
        _ = eng.generate_many([SENTENCES_B4[2]], voice, "en", steps=6, batch_size=1)
    t0 = time.perf_counter()
    pcm_b1 = eng.generate_many([SENTENCES_B4[2]], voice, "en", steps=6, batch_size=1)[0]
    dt_b1 = time.perf_counter() - t0
    dur_b1 = len(pcm_b1) / SR
    sf.write(OUT / "c2_ref_b1.wav", pcm_b1, SR)
    print(f"[C2 B=1] {dur_b1:.2f}s audio in {dt_b1 * 1000:.1f} ms ({dur_b1 / dt_b1:.1f}x RT) "
          f"| gen_stats={eng.last_stats()}")

    # ---- GATE C3: B=4 variable-length codes MUST be bit-identical to 4x B=1 ----
    seeds = [101, 202, 303, 404]
    ref_codes = []
    for s_txt, sd in zip(SENTENCES_B4, seeds):
        c1, f1 = eng.generate_codes_batch([s_txt], voice, "en", steps=6, seeds=[sd], sync_end=True)
        ref_codes.append(c1[0, :, :f1[0]].cpu())

    c4, f4 = eng.generate_codes_batch(SENTENCES_B4, voice, "en", steps=6, seeds=seeds, sync_end=True)
    for b in range(4):
        got = c4[b, :, :f4[b]].cpu()
        mismatch = int((got != ref_codes[b]).sum().item())
        print(f"[C3 item {b} F={f4[b]:3d}] mismatches vs B=1: {mismatch}")
        assert mismatch == 0, f"C3 FAILED on item {b}: {mismatch} code mismatches!"
    print("GATE C3 (B=4 variable-length bit-parity): PASS")

    # ---- GATE C3b: same-length B=4 (4x identical item, same seed) strict 0 mismatches ----
    same = [SENTENCES_B4[2]] * 4
    c_same, f_same = eng.generate_codes_batch(same, voice, "en", steps=6, seeds=[7] * 4, sync_end=True)
    c_ref, _ = eng.generate_codes_batch([SENTENCES_B4[2]], voice, "en", steps=6, seeds=[7], sync_end=True)
    for b in range(4):
        mm = int((c_same[b, :, :f_same[b]] != c_ref[0, :, :f_same[b]]).cpu().sum().item())
        print(f"[C3b item {b}] mismatches vs B=1 same-seed: {mm}")
        assert mm == 0, f"C3b FAILED on item {b}"
    assert int((c_same != c_same[:1]).sum().item()) == 0, "C3b FAILED: batch items differ from each other"
    print("GATE C3b (same-length B=4 strict parity): PASS")

    # ---- GATE C4: simulated 60 s VO (16 sentences, B=4 dual-stream overlap) ----
    vo_16 = SENTENCES_B4 * 4
    t0 = time.perf_counter()
    pcms = eng.generate_many(vo_16, voice, "en", steps=6, batch_size=4)
    dt_vo = time.perf_counter() - t0
    total_dur = sum(len(p) for p in pcms) / SR
    sf.write(OUT / "c4_vo60_preview.wav", np.concatenate(pcms), SR)
    print(f"[C4 16-sent VO, B=4] {total_dur:.1f}s audio in {dt_vo:.2f}s ({total_dur / dt_vo:.1f}x RT)")

# ---- VRAM hygiene: in-process this reads the torch CUDA context (~207 MiB);
# the real 3 MiB gate is external, after this process exits (see plan Step 3). ----
vram_mib = int(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())
print(f"[VRAM after close, in-process] {vram_mib} MiB (expect ~207; verify 3 MiB after exit externally)")
