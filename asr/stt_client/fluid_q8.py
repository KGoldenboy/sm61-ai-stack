"""Fluid Speech Pro Q8 directly in Python — no HTTP server.

Loads libparakeet.so (parakeet.cpp built for sm_61) via ctypes: the GGUF stays
loaded in one persistent context, exactly like a NeMo model, and transcriptions
are plain Python calls.

    from fluid_q8 import FluidQ8
    with FluidQ8() as asr:
        text = asr.transcribe("dictation.wav")
"""
import ctypes
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("PARAKEET_SUBSAMPLING_TILE", "250")

MODEL = os.environ.get(
    "PARAKEET_MODEL",
    os.path.expanduser("~/apps/ASR/models/fluid-speech-pro-q8_0.gguf"),
)
LIB = os.environ.get(
    "PARAKEET_LIB",
    os.path.expanduser("~/apps/ASR/parakeet.cpp/build/libparakeet.so"),
)


class FluidQ8:
    def __init__(self, model: str = MODEL, lib: str = LIB):
        if not Path(lib).is_file():
            raise FileNotFoundError(f"{lib} — rebuild parakeet.cpp with -DPARAKEET_SHARED=ON")
        if not Path(model).is_file():
            raise FileNotFoundError(model)
        # Preload the CUDA/ggml dependencies with absolute paths so projects can
        # just `import fluid_q8` — no LD_LIBRARY_PATH setup needed.
        build = Path(lib).parent
        ggml = build / "third_party/ggml/src"
        cuda = Path(os.environ.get("CUDA_HOME", os.path.expanduser("~/cuda-12.8"))) / "lib64"
        for dep in [f"{cuda}/libcudart.so.12", f"{cuda}/libcublas.so.12",
                    f"{cuda}/libcublasLt.so.12",
                    str(ggml / "libggml-base.so"), str(ggml / "libggml.so"),
                    str(ggml / "libggml-cpu.so"), str(ggml / "ggml-cuda/libggml-cuda.so")]:
            if Path(dep).is_file():
                ctypes.CDLL(dep, mode=ctypes.RTLD_GLOBAL)
        self.lib = ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        self.lib.parakeet_capi_load.argtypes = [ctypes.c_char_p]
        self.lib.parakeet_capi_load.restype = ctypes.c_void_p
        self.lib.parakeet_capi_transcribe_path.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.parakeet_capi_transcribe_path.restype = ctypes.c_void_p
        self.lib.parakeet_capi_transcribe_path_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.parakeet_capi_transcribe_path_json.restype = ctypes.c_void_p
        self.lib.parakeet_capi_transcribe_pcm_batch_json.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.parakeet_capi_transcribe_pcm_batch_json.restype = ctypes.c_void_p
        self.lib.parakeet_capi_load_error.argtypes = []
        self.lib.parakeet_capi_load_error.restype = ctypes.c_char_p
        self.lib.parakeet_capi_last_error.argtypes = [ctypes.c_void_p]
        self.lib.parakeet_capi_last_error.restype = ctypes.c_char_p
        self.lib.parakeet_capi_free_string.argtypes = [ctypes.c_void_p]
        self.lib.parakeet_capi_free_string.restype = None
        self.lib.parakeet_capi_free.argtypes = [ctypes.c_void_p]
        self.lib.parakeet_capi_free.restype = None
        # The C++ global GPU backend must be released while the CUDA driver is
        # alive; otherwise its static destructor aborts at process exit with
        # "driver shutting down". Not in the C header, but exported by the .so.
        self._shutdown = getattr(self.lib, "_ZN2pk16shutdown_backendEv", None)
        if self._shutdown is not None:
            self._shutdown.argtypes = []
            self._shutdown.restype = None
        self.ctx = self.lib.parakeet_capi_load(model.encode())
        if not self.ctx:
            raise RuntimeError(f"failed to load {model}: {self.lib.parakeet_capi_load_error()}")

    def _call_str(self, fn, wav: str) -> str:
        ptr = fn(self.ctx, str(wav).encode(), 0)
        if not ptr:
            raise RuntimeError(self.lib.parakeet_capi_last_error(self.ctx).decode(errors="replace"))
        try:
            return ctypes.string_at(ptr).decode("utf-8")
        finally:
            self.lib.parakeet_capi_free_string(ptr)

    def transcribe(self, wav: str) -> str:
        """Transcribe a 16 kHz mono WAV. decoder=0 → arch default (TDT for Fluid)."""
        return self._call_str(self.lib.parakeet_capi_transcribe_path, wav)

    def transcribe_json(self, wav: str) -> dict:
        """Transcribe a 16 kHz mono WAV and return parsed JSON with word timings."""
        return json.loads(self._call_str(self.lib.parakeet_capi_transcribe_path_json, wav))

    def transcribe_pcm_batch_json(self, clips, sample_rate=16000, decoder=0):
        """clips: list of float32 arrays (mono, resampled by the caller if the
        source is not 16 kHz). One C call for the whole list, one JSON document
        per clip, same shape as transcribe_json."""
        parts = [np.ascontiguousarray(c, dtype=np.float32) for c in clips]
        concat = np.concatenate(parts) if len(parts) > 1 else parts[0]
        n_samples = (ctypes.c_int * len(parts))(*[len(p) for p in parts])
        ptr = self.lib.parakeet_capi_transcribe_pcm_batch_json(
            self.ctx, concat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_samples, len(parts), sample_rate, decoder)
        if not ptr:
            raise RuntimeError(self.lib.parakeet_capi_last_error(self.ctx).decode(errors="replace"))
        try:
            return json.loads(ctypes.string_at(ptr).decode("utf-8"))
        finally:
            self.lib.parakeet_capi_free_string(ptr)

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.parakeet_capi_free(self.ctx)   # model buffers first
            self.ctx = None
        if self._shutdown is not None:
            self._shutdown()                        # then the global GPU backend

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
