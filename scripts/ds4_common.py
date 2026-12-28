#!/usr/bin/env python3
"""Shared constants and stdlib helpers for the ds4 -> sm61 ports."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

NVCC_SM61 = str(Path.home() / "cuda-12.8/bin/nvcc")
QWEN4_NVME = "/mnt/ssd/qwen4-nvme"
PLE_IQ4_PATH = "/mnt/ssd/qwen4-nvme/qwen4-engram-ple-iq4.gguf"
LLAMA_SWAP_URL = "http://127.0.0.1:8000"


def approx_tokens(text: str) -> int:
    """Cheap tokenizer-free estimate used only for cache-prefix accounting."""
    if not text:
        return 0
    return (len(text) + 3) // 4


def read_gpu_vram_mib() -> int | None:
    """Return first GPU used VRAM in MiB, or None when nvidia-smi is absent."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            return int(line)
    return None


def append_jsonl(path: str | Path, record: dict) -> None:
    """Append one compact JSON object as a line, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
