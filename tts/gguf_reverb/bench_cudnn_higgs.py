#!/usr/bin/env python3
"""Wave-3 gate: how fast is PyTorch cuDNN Higgs decode vs GGML's ~104 ms (170 frames)?

    .venv-reverb/bin/python bench_cudnn_higgs.py
Decision rule: if B=4, F=170 lands at 10-22 ms/item, a Wave-3 engine can hand codes
straight to cuDNN and overlap decode on a second stream instead of porting the codec.
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tts-vl"))
from app.int8 import load_int8  # noqa: E402

tts, _ = load_int8("cuda", torch.float32)
torch.backends.cudnn.benchmark = True

for B in (1, 4):
    for F in (85, 170, 375):
        codes = torch.randint(0, 1024, (B, 8, F), device="cuda", dtype=torch.long)
        with torch.inference_mode():
            for _ in range(3):
                _ = tts.codec.decode(codes)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                _ = tts.codec.decode(codes)
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 100.0  # ms per call
        sec_audio = B * F / 25.0
        print(f"cuDNN Higgs B={B} F={F:3d} ({sec_audio:5.1f}s audio): "
              f"{ms:6.1f} ms/call | {ms/B:5.1f} ms/item | {sec_audio / (ms/1000):.1f}x RT")
torch.cuda.empty_cache()
