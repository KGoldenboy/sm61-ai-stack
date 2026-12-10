#!/usr/bin/env python3
"""Gate C1: libreverb_sm61 layer-0 parity vs PyTorch SimW8A8Linear.

L=1 exercises the whole layer with trivial attention -> strict parity (<2e-3).
L>1 cannot be strict: int8 activation quantization turns 1-ulp differences
(CUDA rsqrtf is approximate by design; FMA association) into a full int8 code
flip, which attention then spreads. The reference norms below emulate the
kernel's exact reduction order (thread partials -> warp butterfly -> sequential
warp sums), which brings L=16 to ~1e-6; the residual at L=170 is a few tokens
per seed (mean_rel ~1e-4). The structural gate (mean_rel < 1e-3, rel < 5e-2)
distinguishes that from a real bug, which would corrupt whole tokens
systematically. End-to-end WER is gate C2.
"""
import ctypes
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tts-vl"))
sys.path.insert(0, str(HERE.parent / "gguf_reverb"))
from app.int8 import load_int8
from gate_w8a8_quality import swap_to_w8a8

lib = ctypes.CDLL(str(HERE / "libreverb_sm61.so"))
lib.reverb_sm61_create.restype = ctypes.c_void_p
lib.reverb_sm61_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.reverb_sm61_destroy.argtypes = [ctypes.c_void_p]
lib.reverb_sm61_set_config.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
lib.reverb_sm61_set_layer.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 12
lib.reverb_sm61_test_layer0.restype = ctypes.c_int
lib.reverb_sm61_test_layer0.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
]

tts, _ = load_int8("cuda", torch.float32)
swap_to_w8a8(tts.network)
layer0 = tts.network.llm.layers[0]
cfg = tts.network.llm.config
rot = tts.network.llm.rotary_emb
eps = float(cfg.rms_norm_eps)


def _butterfly(s: torch.Tensor, warps: int, lanes: int) -> torch.Tensor:
    """The kernel's xor-shuffle reduction: every lane ends with the block sum."""
    w = s.reshape(-1, warps, lanes)
    for off in (16, 8, 4, 2, 1):
        idx = torch.arange(lanes, device=s.device) ^ off
        w = w + w[..., idx]
    return w[..., 0]


def _norm1024(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    shp = x.shape
    v = x.reshape(-1, 256, 4)
    s = v[..., 0] * v[..., 0]
    s = s + v[..., 1] * v[..., 1]
    s = s + v[..., 2] * v[..., 2]
    s = s + v[..., 3] * v[..., 3]
    ws = _butterfly(s, 8, 32)
    tot = ws[:, 0] + ws[:, 1] + ws[:, 2] + ws[:, 3] + ws[:, 4] + ws[:, 5] + ws[:, 6] + ws[:, 7]
    inv = torch.rsqrt(tot * (1.0 / 1024.0) + eps)
    return (v * (inv[:, None, None] * g.reshape(256, 4))).reshape(shp)


def _norm128(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    shp = x.shape
    x = x.reshape(-1, 128)
    a, b = x[..., :64], x[..., 64:]
    ws = _butterfly(a * a + b * b, 2, 32)
    inv = torch.rsqrt((ws[:, 0] + ws[:, 1]) * (1.0 / 128.0) + eps)
    return torch.cat([a * (inv[:, None] * g[:64]), b * (inv[:, None] * g[64:])], dim=-1).reshape(shp)


layer0.input_layernorm.forward = lambda x: _norm1024(x, layer0.input_layernorm.weight)
layer0.post_attention_layernorm.forward = lambda x: _norm1024(x, layer0.post_attention_layernorm.weight)
sa = layer0.self_attn
sa.q_norm.forward = lambda x: _norm128(x, sa.q_norm.weight)
sa.k_norm.forward = lambda x: _norm128(x, sa.k_norm.weight)

inv = getattr(rot, "inv_freq", None)
theta = float((inv[0] / inv[1]) ** 64) if inv is not None else 1.0e6
print(f"rope_theta from inv_freq: {theta:.1f}  (eps={eps})")

ctx = lib.reverb_sm61_create(1, 256, 64)  # C1 needs one layer at L<=213, not B=4 buffers
lib.reverb_sm61_set_config(ctx, eps, theta)

mlp = layer0.mlp
w_qkv = torch.cat([sa.q_proj.codes, sa.k_proj.codes, sa.v_proj.codes], dim=0).contiguous()
s_qkv = torch.cat([sa.q_proj.scale, sa.k_proj.scale, sa.v_proj.scale], dim=0).reshape(-1).contiguous()
w_gu = torch.cat([mlp.gate_proj.codes, mlp.up_proj.codes], dim=0).contiguous()
s_gu = torch.cat([mlp.gate_proj.scale, mlp.up_proj.scale], dim=0).reshape(-1).contiguous()
s_o = sa.o_proj.scale.reshape(-1).contiguous()
s_dn = mlp.down_proj.scale.reshape(-1).contiguous()
lib.reverb_sm61_set_layer(
    ctx, 0,
    layer0.input_layernorm.weight.data_ptr(), layer0.post_attention_layernorm.weight.data_ptr(),
    sa.q_norm.weight.data_ptr(), sa.k_norm.weight.data_ptr(),
    w_qkv.data_ptr(), s_qkv.data_ptr(),
    sa.o_proj.codes.data_ptr(), s_o.data_ptr(),
    w_gu.data_ptr(), s_gu.data_ptr(),
    mlp.down_proj.codes.data_ptr(), s_dn.data_ptr(),
)

for L, ref_beg, ref_end, bias, kind in [
    (1, 0, 0, 0.0, "strict"),
    (170, 0, 0, 0.0, "structural"),
    (213, 30, 150, 1.0, "structural"),
]:
    ok = True
    for seed in ((42,) if kind == "strict" else (42, 1)):
        torch.manual_seed(seed)
        x_in = torch.randn(1, L, 1024, device="cuda", dtype=torch.float32)
        x_cu = torch.empty(L, 1024, device="cuda", dtype=torch.float32)
        with torch.inference_mode():
            pos = torch.arange(L, device="cuda").unsqueeze(0)
            pe = rot(x_in, pos)
            # explicit zero mask = bidirectional attention (what the prefix graph runs)
            attn_mask = torch.zeros(1, 1, L, L, device="cuda", dtype=torch.float32)
            if bias != 0.0:
                attn_mask[:, :, :, ref_beg:ref_end] = bias
            y_ref = layer0(x_in, attention_mask=attn_mask, position_embeddings=pe)
            if isinstance(y_ref, tuple):
                y_ref = y_ref[0]
            y_ref = y_ref.squeeze(0)

        rc = lib.reverb_sm61_test_layer0(ctx, x_in.data_ptr(), x_cu.data_ptr(), L, ref_beg, ref_end, bias)
        assert rc == 0
        diff = (y_ref - x_cu).abs()
        max_diff = diff.max().item()
        rel_err = max_diff / y_ref.abs().max().item()
        mean_rel = (diff.mean() / y_ref.abs().mean()).item()
        print(f"[C1 L={L} bias={bias} seed={seed}] max={max_diff:.3e} rel={rel_err:.3e} mean_rel={mean_rel:.2e}")
        if kind == "strict":
            ok &= rel_err < 2e-3
        else:
            ok &= rel_err < 5e-2 and mean_rel < 1e-3
    assert ok, f"C1 {kind} FAILED"

lib.reverb_sm61_destroy(ctx)
print("GATE C1: PASS")
