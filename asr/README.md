# ASR — parakeet.cpp + stt_client

See [`../docs/ASR.md`](../docs/ASR.md) for measurements and caveats.

- `build-sm61.sh` — build parakeet.cpp with the W3/Wave-2 patches applied.
- `requirements-stt.txt` — client deps (`numpy`, `soundfile`, `scipy`).
- `stt_client/` — `fluid_q8.py` ctypes wrapper, `transcribe_q8.py`, `chunking.py`
  (`resample_poly` fix), `bench_batch.py`.

Apply `patches/parakeet/0000..0003` before building; `0000` goes inside
`third_party/ggml`. GPU TDT is on by default (`PARAKEET_NO_GPU_TDT=1` disables).
