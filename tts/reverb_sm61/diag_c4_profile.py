#!/usr/bin/env python3
"""Pinpoint where the C4 wall time went: prefix_emb vs generator stats vs cuDNN decode,
cold vs warm, cudnn.benchmark on/off."""
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reverb_sm61_engine import ReverbSM61Engine  # noqa: E402

VOICE_REF = Path(os.environ.get("REVERB_TEST_REF", HERE / "refs/my_voice_7s.wav"))
VOICE_TXT = Path(os.environ.get("REVERB_TEST_REF_TXT", VOICE_REF.with_suffix(".txt"))).read_text(encoding="utf-8").strip()

SENTENCES_B4 = [
    "This is short.",
    "Your nervous system is not broken, it is doing its exact job.",
    "This is a local voice cloning benchmark, running on a GTX 1080 with eight gigabytes of VRAM.",
    "When you stop fighting the body's alarm signal and listen to what it is protecting, the entire loop begins to unwind.",
]

for bench_flag in (True, False):
    print(f"\n================ cudnn.benchmark = {bench_flag} ================")
    with ReverbSM61Engine(max_B=4, max_seq=768, max_F=512) as eng:
        torch.backends.cudnn.benchmark = bench_flag
        voice = eng.load_clone_voice(VOICE_REF, VOICE_TXT, "en")
        for run_idx in (1, 2):
            t_gen_all, t_dec_all = 0.0, 0.0
            details = []
            t0_wall = time.perf_counter()
            for b_i, txt in enumerate(SENTENCES_B4):
                batch = [txt] * 4
                tg0 = time.perf_counter()
                codes, flens = eng.generate_codes_batch(batch, voice, "en", steps=6, sync_end=True)
                tg1 = time.perf_counter()
                st = eng.last_stats()
                td0 = time.perf_counter()
                eng._decode_exact_items(codes, flens)
                td1 = time.perf_counter()
                t_gen_all += tg1 - tg0
                t_dec_all += td1 - td0
                details.append(f"b{b_i}(F={flens[0]}): gen={(tg1-tg0)*1000:.0f}ms "
                               f"[pfx={st['prefix_ms']:.0f}, pass={st['passes_ms']:.0f}] | dec={(td1-td0)*1000:.0f}ms")
            wall = time.perf_counter() - t0_wall
            print(f"Run {run_idx}: wall={wall:.3f}s | sum_gen={t_gen_all:.3f}s | sum_dec={t_dec_all:.3f}s")
            for line in details:
                print("  ", line)
