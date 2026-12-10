#!/usr/bin/env python3
"""Pack the slow load_int8 model into ~/.cache/reverb_sm61/v1 for the fast loader.

Run once (slow path):  .venv-reverb/bin/python reverb_sm61/pack_fast_cache.py
Writes weights.bin (pre-concatenated generator tensors in engine set_layer order),
codec_decoder.pt (Higgs decoder-only state_dict), tokenizer.json, voices/*.json, manifest.json.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TTS_ROOT = HERE.parent
CACHE = Path.home() / ".cache/reverb_sm61/v1"
sys.path.insert(0, str(TTS_ROOT / "tts-vl"))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    import torch
    from app.int8 import load_int8

    CACHE.mkdir(parents=True, exist_ok=True)
    tts, _ = load_int8("cpu", torch.float32)
    net = tts.network

    tensors = []  # (name, tensor cpu contiguous)

    def add(name, t):
        tensors.append((name, t.detach().cpu().contiguous()))

    a_emb = net.audio_embeddings
    add("audio_emb_codes", a_emb.codes)
    add("audio_emb_scale", a_emb.scale.reshape(-1))
    add("audio_heads", net.audio_heads.weight.float())
    add("final_norm", net.llm.norm.weight.float())
    emb = net.llm.embed_tokens
    add("text_table_codes", emb.table.codes)
    add("text_table_scale", emb.table.scale.reshape(-1))
    add("text_project", emb.project.weight.float())
    for i, layer in enumerate(net.llm.layers):
        sa, mlp = layer.self_attn, layer.mlp
        p = f"layers.{i}."
        add(p + "in_norm", layer.input_layernorm.weight.float())
        add(p + "post_norm", layer.post_attention_layernorm.weight.float())
        add(p + "q_norm", sa.q_norm.weight.float())
        add(p + "k_norm", sa.k_norm.weight.float())
        add(p + "w_qkv", torch.cat([sa.q_proj.codes, sa.k_proj.codes, sa.v_proj.codes], dim=0))
        add(p + "s_qkv", torch.cat([sa.q_proj.scale, sa.k_proj.scale, sa.v_proj.scale], dim=0).reshape(-1))
        add(p + "w_o", sa.o_proj.codes)
        add(p + "s_o", sa.o_proj.scale.reshape(-1))
        add(p + "w_gu", torch.cat([mlp.gate_proj.codes, mlp.up_proj.codes], dim=0))
        add(p + "s_gu", torch.cat([mlp.gate_proj.scale, mlp.up_proj.scale], dim=0).reshape(-1))
        add(p + "w_dn", mlp.down_proj.codes)
        add(p + "s_dn", mlp.down_proj.scale.reshape(-1))

    # decoder-only codec state_dict (gpu_codec children kept by split_codec)
    codec_sd = {k: v.cpu() for k, v in tts.codec.state_dict().items()
                if k.split(".")[0] in ("quantizer", "fc2", "acoustic_decoder")}
    torch.save(codec_sd, CACHE / "codec_decoder.pt")
    codec_mb = sum(v.numel() * v.element_size() for v in codec_sd.values()) / 1e6

    # tokenizer + preset voices from the HF snapshot cache
    hub = Path.home() / ".cache/huggingface/hub/models--software-mansion--Reverb-TTS/snapshots"
    snap = next(hub.glob("72be*"))
    shutil.copy2(snap / "model/tokenizer.json", CACHE / "tokenizer.json")
    voices_src = next(hub.glob("9c0da*")) / "voices"
    (CACHE / "voices").mkdir(exist_ok=True)
    for jf in voices_src.glob("*.json"):
        shutil.copy2(jf, CACHE / "voices" / jf.name)

    rot = net.llm.rotary_emb
    inv = getattr(rot, "inv_freq", None)
    theta = float((inv[0] / inv[1]) ** 64) if inv is not None else 1.0e6

    blob_path = CACHE / "weights.bin"
    manifest_tensors = []
    offset = 0
    with blob_path.open("wb") as f:
        for name, t in tensors:
            raw = t.numpy().tobytes()
            f.write(raw)
            manifest_tensors.append({"name": name, "offset": offset, "bytes": len(raw),
                                     "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", "")})
            offset += len(raw)

    int8_file = snap / "model/safetensors/int8/model.safetensors"
    manifest = {
        "version": 1,
        "eps": float(net.llm.config.rms_norm_eps),
        "theta": theta,
        "blob_bytes": offset,
        "source": {"int8_safetensors_size": int8_file.stat().st_size,
                   "int8_safetensors_sha256": sha256(int8_file.resolve())},
        "codec_decoder_mb": round(codec_mb, 1),
        "tensors": manifest_tensors,
    }
    (CACHE / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"packed {len(tensors)} tensors, blob {offset/1e6:.0f} MB, codec {codec_mb:.0f} MB -> {CACHE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
