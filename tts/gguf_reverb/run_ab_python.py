"""Python int8 Reverb A/B jobs — same four takes as run_ab_cli.sh, for ear comparison + RTF.

    .venv-reverb/bin/python run_ab_python.py
"""
import os
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
REVERB_HOME = Path(os.environ.get(
    "REVERB_HOME", os.path.expanduser("~/apps/TTS/newModels/tts")))
sys.path.insert(0, str(REVERB_HOME / "tts-vl"))
from app.int8 import load_int8  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

JOBS = [
    # (label, task, text file, voice spec)
    ("en_preset", "preset", REVERB_HOME / "test.txt", "en_female_narrator"),
    ("fr_preset", "preset", REVERB_HOME / "test_fr.txt", "fr_female_standard"),
]

for label, text_file, env in (
    ("en_clone", REVERB_HOME / "test.txt", "REF_EN"),
    ("fr_clone", REVERB_HOME / "test_fr.txt", "REF_FR"),
):
    ref = os.environ.get(env)
    if ref:
        JOBS.append((label, "clone", text_file,
                     (ref, Path(ref).with_suffix(".txt").read_text(encoding="utf-8").strip())))

t0 = time.perf_counter()
tts, _ = load_int8("cuda", torch.float32)
print(f"[load] {time.perf_counter() - t0:.1f}s")

for label, task, text_file, voice_spec in JOBS:
    text = text_file.read_text(encoding="utf-8").strip()
    lang = "fr" if label.startswith("fr") else "en"
    t0 = time.perf_counter()
    if task == "preset":
        voice = tts.preset_voice(voice_spec)
    else:
        ref_wav, ref_txt = voice_spec
        voice = tts.voice(ref_wav, ref_txt, language=lang)
    torch.cuda.synchronize()
    enc_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    audio = tts.generate(text, voice, language=lang)
    torch.cuda.synchronize()
    gen_t = time.perf_counter() - t0

    wav = audio.detach().cpu().numpy() if hasattr(audio, "detach") else audio
    out = OUT / f"python_{label}.wav"
    sf.write(out, wav, tts.sample_rate)
    dur = len(wav) / tts.sample_rate
    print(f"[{label}] encode {enc_t:.2f}s | gen {gen_t:.2f}s | {dur:.2f}s audio "
          f"| RTF {gen_t / dur:.3f} ({dur / gen_t:.1f}x RT) | peak "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB")

torch.cuda.empty_cache()
import subprocess  # noqa: E402
free = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                      capture_output=True, text=True).stdout.strip()
print(f"rest VRAM after empty_cache: {free} MiB")
