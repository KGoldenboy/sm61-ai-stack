#!/usr/bin/env python3
"""Pad mmproj BF16 ffn_up/down 4304 -> 4320 (zeros binaires, sans perte) + metadata crops.

Output is BF16; quantize it to Q8_0 afterwards with llama-quantize.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", str(Path.home() / "apps/llama-qwen4/gguf-py")))
import gguf  # noqa: E402

BASE = Path(os.environ.get("OCR_HOME", Path.home() / "apps/OCR"))
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--src", default=os.environ.get(
    "OCR_MMPROJ_SRC", str(BASE / "models-paddle-18/PaddleOCR-VL-1.8.mmproj-bf16.gguf")))
ap.add_argument("--dst", default=os.environ.get(
    "OCR_MMPROJ_DST", str(BASE / "models-paddle-18/PaddleOCR-VL-1.8.mmproj-bf16-800k4320.gguf")))
ap.add_argument("--max-pixels", type=int, default=int(os.environ.get("OCR_MAX_PIXELS", "800000")))
ap.add_argument("--min-pixels", type=int, default=int(os.environ.get("OCR_MIN_PIXELS", "112896")))
a = ap.parse_args()
SRC, DST = Path(a.src), Path(a.dst)
OLD_FF = 4304
NEW_FF = 4320

reader = gguf.GGUFReader(SRC)
arch = reader.get_field("general.architecture").contents()
writer = gguf.GGUFWriter(DST, arch=arch, endianess=reader.endianess)
alignment = reader.get_field(gguf.Keys.General.ALIGNMENT)
if alignment:
    writer.data_alignment = alignment.contents()

override = {
    "clip.vision.feed_forward_length": NEW_FF,
    "clip.vision.image_min_pixels": a.min_pixels,
    "clip.vision.image_max_pixels": a.max_pixels,
}
for field in reader.fields.values():
    if field.name == "general.architecture" or field.name.startswith("GGUF."):
        continue
    val = override.get(field.name, field.contents())
    sub = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
    writer.add_key_value(field.name, val, field.types[0], sub_type=sub)

infos = []
for t in reader.tensors:
    data = t.data
    if t.name.endswith("ffn_up.weight"):
        shape = (NEW_FF, data.shape[1])
        infos.append((t.name, shape, np.uint8, int(np.prod(shape)), gguf.GGMLQuantizationType.BF16))
    elif t.name.endswith("ffn_down.weight"):
        shape = (data.shape[0], data.shape[1] + (NEW_FF - OLD_FF) * 2)
        infos.append((t.name, shape, np.uint8, int(np.prod(shape)), gguf.GGMLQuantizationType.BF16))
    elif t.name.endswith("ffn_up.bias"):
        infos.append((t.name, (NEW_FF,), np.float32, NEW_FF * 4, None))
    else:
        infos.append((t.name, data.shape, data.dtype, data.nbytes, t.tensor_type))

for name, shape, dtype, nbytes, raw in infos:
    writer.add_tensor_info(name, shape, dtype, nbytes, raw_dtype=raw)

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()

old_ff = OLD_FF
for i, t in enumerate(reader.tensors):
    data = t.data
    if t.name.endswith("ffn_up.weight"):
        new = np.zeros((NEW_FF, data.shape[1]), dtype=np.uint8)
        new[:old_ff, :] = data
    elif t.name.endswith("ffn_down.weight"):
        new = np.zeros((data.shape[0], data.shape[1] + (NEW_FF - old_ff) * 2), dtype=np.uint8)
        new[:, :data.shape[1]] = data
    elif t.name.endswith("ffn_up.bias"):
        new = np.zeros(NEW_FF, dtype=np.float32)
        new[:old_ff] = data
    else:
        new = data
    writer.write_tensor_data(new, tensor_endianess=reader.endianess)
    if (i + 1) % 50 == 0:
        print(f"  {i + 1}/{len(reader.tensors)} tenseurs", flush=True)

writer.close()
print(f"OK {DST} ({DST.stat().st_size / 1e6:.1f} Mo)", flush=True)

# verification
r = gguf.GGUFReader(DST)
print("ff", r.get_field("clip.vision.feed_forward_length").contents())
print("min/max pixels", r.get_field("clip.vision.image_min_pixels").contents(),
      r.get_field("clip.vision.image_max_pixels").contents())
for t in r.tensors:
    if t.name in ("v.blk.0.ffn_up.weight", "v.blk.0.ffn_down.weight", "v.blk.0.ffn_up.bias"):
        print(t.name, t.shape, t.tensor_type)
