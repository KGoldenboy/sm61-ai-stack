#!/usr/bin/env python3
"""Wave-3 Gate: simulate exact per-channel W8 x per-token A8 quantization on Reverb-TTS
before writing libreverb_sm61.so. Also inspects upstream int8a8/config.json if available.

Run: .venv-reverb/bin/python gate_w8a8_quality.py
"""
import json
import os
import sys
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "w8a8_gate"
OUT.mkdir(parents=True, exist_ok=True)

REVERB_HOME = Path(os.environ.get(
    "REVERB_HOME", os.path.expanduser("~/apps/TTS/newModels/tts")))
sys.path.insert(0, str(REVERB_HOME / "tts-vl"))
from app.int8 import Int8Linear, load_int8  # noqa: E402


class SimW8A8Linear(torch.nn.Module):
    """Bit-equivalent simulation of cublasGemmEx(CUDA_R_8I) + s_w * s_x dequant."""

    def __init__(self, orig: Int8Linear):
        super().__init__()
        self.codes = orig.codes          # int8 [M, K]
        self.scale = orig.scale          # fp32 [M, 1]
        self.bias = orig.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dynamic symmetric per-token int8 activation quantization
        # (same contract as the planned rmsnorm_quant_i8 kernel: multiply by 127/amax).
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
        inv_sx = 127.0 / amax
        x_q = torch.round(x * inv_sx).clamp(-127.0, 127.0)
        w_f = self.codes.to(torch.float32)  # int dot emulated in fp32 (exact to ~2^24)
        y = F.linear(x_q, w_f, None) * (amax / 127.0) * self.scale.transpose(0, 1)
        if self.bias is not None:
            y = y + self.bias
        return y


def inspect_upstream_int8a8() -> None:
    try:
        from huggingface_hub import hf_hub_download
        cfg_path = hf_hub_download("software-mansion/Reverb-TTS", "model/safetensors/int8a8/config.json")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        print("[int8a8/config.json] quantization =", json.dumps(cfg.get("quantization"), indent=2))
    except Exception as e:
        print(f"[int8a8/config.json] unavailable: {e}")


def swap_to_w8a8(net: torch.nn.Module) -> int:
    n = 0
    for name, mod in list(net.named_modules()):
        if isinstance(mod, Int8Linear):
            parent_name, _, attr = name.rpartition(".")
            parent = net.get_submodule(parent_name) if parent_name else net
            setattr(parent, attr, SimW8A8Linear(mod))
            n += 1
    return n


def main() -> None:
    inspect_upstream_int8a8()

    M = Path(os.environ.get("REVERB_REF_DIR", HERE / "refs"))
    prompts = [
        ("en_preset", "en", "en_female_narrator", None,
         "This is a local voice cloning benchmark, running on a GTX ten eighty with eight gigabytes of VRAM."),
        ("fr_preset", "fr", "fr_female_standard", None,
         "Ceci est un test de clonage de voix local, exécute sur une carte graphique avec huit gigaoctets de mémoire."),
    ]
    for label, lang, ref in (("en_clone", "en", M / "voice_en.wav"),
                             ("fr_clone", "fr", M / "voice_fr.wav")):
        if ref.is_file() and ref.with_suffix(".txt").is_file():
            prompts.append((label, lang, None,
                            (str(ref), ref.with_suffix(".txt").read_text().strip()),
                            "Exact transcript of the reference clip."))

    tts, _ = load_int8("cuda", torch.float32)

    states = {}
    for label, lang, preset, clone_spec, _ in prompts:
        if preset:
            states[label] = tts.preset_voice(preset)
        else:
            states[label] = tts.voice(clone_spec[0], clone_spec[1], language=lang)

    for label, lang, _, _, text in prompts:  # baseline W8A32, seed 42, steps 6
        wav = tts.generate(text, states[label], language=lang, seed=42, steps=6)
        pcm = wav.detach().cpu().numpy() if hasattr(wav, "detach") else wav
        sf.write(OUT / f"{label}_w8a32.wav", pcm, tts.sample_rate)
        print(f"w8a32 {label} done", flush=True)

    swapped = swap_to_w8a8(tts.network)
    print(f"Swapped {swapped} Int8Linear layers -> SimW8A8Linear", flush=True)
    for label, lang, _, _, text in prompts:  # simulated W8A8, same seed and steps
        wav = tts.generate(text, states[label], language=lang, seed=42, steps=6)
        pcm = wav.detach().cpu().numpy() if hasattr(wav, "detach") else wav
        sf.write(OUT / f"{label}_w8a8.wav", pcm, tts.sample_rate)
        print(f"w8a8 {label} done", flush=True)

    print(f"\nWrote 8 WAVs to {OUT}. Compare *_w8a32.wav vs *_w8a8.wav (FluidQ8 WER + ear).")


if __name__ == "__main__":
    main()
