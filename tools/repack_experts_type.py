"""tools/repack_experts_type.py - requantize the routed experts of a Qwen4Exp trunk GGUF in place.

    python tools/repack_experts_type.py <trunk.gguf> <out.gguf> [--roles gate,up] [--type Q3_K]
    python tools/iq_pack.py --gguf <out.gguf> --out <pack dir> --compat-bf16

The routed experts are served natively from the GGUF (tools/iq_pack.py's pack): one blob per expert, gate+up
in gu_type and down in d_type, so gate/up and down can be requantized independently.  A destination block that
is shorter than the source's (Q3_K 110 B vs IQ4_XS 136 / Q4_K 144 per 256 weights) is written INSIDE the
tensor's original span: every tensor keeps its absolute offset (the unread tail of a converted tensor's old
span stays), and only the tensor-info type u32 is patched.  An existing pack is NOT reusable - native_experts
records gu_type and blob_bytes - so regenerate it with iq_pack as above.

The Q3_K encoder is the exact inverse of strata_quants._q3_k: blocks decode bit-identically through both
in-tree dequantizers (strata_quants and gguf-py), and the sub-block scale is constrained for the asymmetric
[-4, +3] code range so a positive extreme is not clipped to 77 % of its value.
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths  # noqa: E402
import strata_quants as SQ  # noqa: E402

_gguf = _paths.gguf_lib()
GGUFReader, QT = _gguf.GGUFReader, _gguf.GGMLQuantizationType

_JJ, _KK = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
_QS_BYTE = ((_JJ // 8) * 32 + (_JJ % 2) * 16 + _KK).ravel()      # weight (j, k) -> qs byte, and
_QS_SLOT = ((_JJ % 8) // 2).ravel()                               # ... its 2-bit slot; hmask:
_HM_BYTE = ((_JJ % 2) * 16 + _KK).ravel()
_HM_BIT = (_JJ // 2).ravel()


def quantize_q3_k(x):
    """(n, 256) f32 -> (n, 110) uint8 Q3_K blocks: hmask[32] qs[64] sc[12] d(f16)."""
    n = x.shape[0]
    w = np.ascontiguousarray(x, dtype=np.float32).reshape(n, 16, 16)
    a = np.max(np.abs(w), axis=2)                                 # per sub-block amax (n, 16)
    A = a.max(axis=1)
    d16 = (A / 31.0).astype(np.float16)
    d32 = d16.astype(np.float32)
    dead = d32 == 0.0                                              # whole block ~0 (or f16 underflow)
    safe = np.where(dead, np.float32(1.0), d32)
    # s so d*s*4 ~ amax (resolution), constrained so the positive extreme fits d*s*3 and the
    # negative fits d*s*4 - Q3_K's codes are asymmetric [-4, +3] and an unconstrained scale
    # would clip a sub-block's max positive weight to 77 % of its value
    pos = np.maximum(w, 0.0).max(axis=2)
    neg = np.maximum(-w, 0.0).max(axis=2)
    need = np.maximum(np.where(pos > 0, np.ceil(pos / (3.0 * safe[:, None])), 0.0),
                      np.where(neg > 0, np.ceil(neg / (4.0 * safe[:, None])), 0.0))
    s = np.where(dead[:, None], 0,
                 np.clip(np.maximum(np.rint(a / (4.0 * safe[:, None])), need), 1, 31)).astype(np.int64)
    den = d32[:, None] * s
    act = (den > 0)[:, :, None]
    q = np.where(act, np.rint(w / np.where(act, den[:, :, None], np.float32(1.0))), np.float32(0.0))
    q = np.clip(q, -4, 3).astype(np.int8)
    ql = np.where(q >= 0, q, q + 4).astype(np.uint8)                # 2-bit payload
    hm = (q >= 0).astype(np.uint8)                                 # bit 1 = positive (q = ql)

    flat = np.zeros((n, 256), np.uint8)
    flat[:, _QS_BYTE * 4 + _QS_SLOT] = ql.reshape(n, 256)
    qs = flat[:, 0::4] | (flat[:, 1::4] << 2) | (flat[:, 2::4] << 4) | (flat[:, 3::4] << 6)

    hflat = np.zeros((n, 256), np.uint8)
    hflat[:, _HM_BYTE * 8 + _HM_BIT] = hm.reshape(n, 256)
    hmask = (hflat.reshape(n, 32, 8).astype(np.uint16)
             * (np.uint16(1) << np.arange(8, dtype=np.uint16))).sum(axis=2).astype(np.uint8)

    st = s + 32                                                    # 6-bit stored scale (read back as st - 32)
    scb = np.zeros((n, 12), np.uint8)
    for j in range(16):
        scb[:, j % 8] |= ((st[:, j] & 0xF).astype(np.uint8) << ((j // 8) * 4))
        scb[:, 8 + j % 4] |= ((st[:, j] >> 4).astype(np.uint8) << ((j // 4) * 2))
    db = d16.astype("<f2").view(np.uint8).reshape(n, 2)
    return np.concatenate([hmask, qs, scb, db], axis=1)


def is_role(name: str, roles) -> bool:
    if not (name.startswith("blk.") and name.endswith("_exps.weight")):
        return False
    return name.split(".ffn_")[1].split("_exps")[0] in roles


def jobs_of(r, roles, target):
    """The convertible expert tensors and where each one's type u32 sits in the tensor-info block."""
    jobs = []
    for t in r.tensors:
        if not is_role(t.name, roles) or int(t.tensor_type) == int(target):
            continue
        p = t.field.offset
        nlen = struct.unpack_from("<Q", r.data, p)[0]; p += 8
        assert bytes(r.data[p:p + nlen]).decode() == t.name; p += nlen
        ndim = struct.unpack_from("<I", r.data, p)[0]; p += 4 + 8 * ndim
        ttype, toff = struct.unpack_from("<IQ", r.data, p)
        assert ttype == int(t.tensor_type) and r.data_offset + toff == t.data_offset, t.name
        if int(t.shape[0]) % 256:
            print(f"  {t.name}: rows of {int(t.shape[0])} are not whole blocks, kept", flush=True)
            continue
        jobs.append((t, p))
    return jobs


def convert_tensor(t, target, dst_block, chunk=1 << 16):
    """The tensor's blocks requantized to `target`, plus (mean, max) |err| on a first-chunk sample."""
    ne0 = int(t.shape[0])
    rows = int(np.prod(t.shape[1:])) if len(t.shape) > 1 else 1
    nblocks = rows * (ne0 // 256)
    src_name = SQ._name(t.tensor_type)
    src_block = SQ.BLOCK[src_name][1]
    raw = np.frombuffer(r_data, dtype=np.uint8, count=nblocks * src_block,
                        offset=int(t.data_offset))
    out = np.empty((nblocks, dst_block), np.uint8)
    mean = maxe = None
    for i0 in range(0, nblocks, chunk):
        i1 = min(i0 + chunk, nblocks)
        f = SQ.dequantize(raw[i0 * src_block:i1 * src_block], t.tensor_type).reshape(-1, 256)
        q = quantize_q3_k(f)
        out[i0:i1] = q
        if mean is None:
            back = SQ.dequantize(q, target).reshape(-1, 256)
            err = np.abs(back.astype(np.float64) - f.astype(np.float64))
            mean, maxe = float(err.mean()), float(err.max())
    return out, (mean, maxe), src_name


r_data = None   # the mmap GGUFReader holds; set in main (numpy frombuffer needs the buffer alive)


def main() -> int:
    global r_data
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gguf", type=Path, help="the trunk GGUF (unsplit, or any shard)")
    ap.add_argument("out", type=Path, help="the converted copy (same size; blocks written in place)")
    ap.add_argument("--roles", default="gate,up", help="expert roles to convert (gate,up / gate,up,down)")
    ap.add_argument("--type", default="Q3_K", help="destination GGML type (must fit inside the source block)")
    a = ap.parse_args()
    roles = [r.strip() for r in a.roles.split(",")]
    target = QT[a.type]
    dst_elems, dst_block = SQ.BLOCK[a.type]
    if dst_elems != 256:
        sys.exit(f"{a.type}: this tool quantizes 256-weight blocks only")
    src, dst = a.gguf.resolve(), a.out.resolve()
    if dst == src:
        sys.exit("the output must be a different file")

    r = GGUFReader(src)
    r_data = r.data
    jobs = jobs_of(r, roles, target)
    if not jobs:
        sys.exit(f"no expert tensors in roles {roles} to convert")
    for t, _ in jobs:
        sb = SQ.BLOCK[SQ._name(t.tensor_type)][1]
        if dst_block > sb:
            sys.exit(f"{t.name}: {a.type} blocks ({dst_block} B) do not fit inside "
                     f"{SQ._name(t.tensor_type)} ({sb} B) - this tool only shrinks in place")
    print(f"{src.name}: {len(jobs)} expert tensors -> {a.type} (roles: {', '.join(roles)})", flush=True)

    t0 = time.time()
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    with open(tmp, "r+b") as fh:
        for t, p in jobs:
            out, (mean, maxe), src_name = convert_tensor(t, target, dst_block)
            fh.seek(t.data_offset)
            fh.write(out.tobytes())
            fh.seek(p)
            fh.write(struct.pack("<I", int(target)))
            print(f"  {t.name}: {src_name} -> {a.type}, mean|err| {mean:.2e}, max|err| {maxe:.2e}",
                  flush=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dst)

    v = GGUFReader(dst)                                            # types patched, offsets unchanged
    assert len(v.tensors) == len(r.tensors)
    orig = {t.name: t for t in r.tensors}
    conv = {t.name for t, _ in jobs}
    for t in v.tensors:
        assert t.data_offset == orig[t.name].data_offset, t.name
        want = int(target) if t.name in conv else int(orig[t.name].tensor_type)
        assert int(t.tensor_type) == want, t.name
    print(f"wrote {dst} ({os.path.getsize(dst) / 2**30:.2f} GiB) in {time.time() - t0:.0f} s: "
          f"{len(conv)} converted, {len(v.tensors) - len(conv)} untouched, offsets unchanged", flush=True)
    print("regenerate the pack:  python tools/iq_pack.py --gguf " + str(dst) + " --out <pack dir> --compat-bf16")
    return 0


if __name__ == "__main__":
    sys.exit(main())
