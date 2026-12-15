# ASR — parakeet.cpp + stt_client on `sm_61`

Fluid Speech Pro (FastConformer + TDT, 0.6 B) on the GTX 1080. The client is a
small `ctypes` wrapper; the engine is a patched `parakeet.cpp`.

## Results (French fixtures)

| Workload | Baseline | Current | Net |
|---|---:|---:|---:|
| 68 s dictation, B=1 | 0.76–0.80 s (85–90× RT) | **0.377 s (180× RT)** | 2.05× |
| 1,232 s hard-speech file, B=4 | 12.85 s (96× RT) | **5.05 s (244× RT)** | 2.54× |
| 1,506 s Auberge, B=4, post-x16 | — | **6.2 s (243.8× RT)** | measured 2026-12-10 |
| 240 s Auberge 48 kHz, B=4 (in-mem PCM) | 942.0 ms (254.8× RT) | **853.5 ms (281.2× RT)** | **−9.4 %** (2026-12-15, SGEMM attn + glue) |
| 240 s Auberge 48 kHz E2E (`transcribe_q8.py`) | 3.457 s wall (`196.4×` B=1) | **2.934 s wall (`271.4×` B=4)** | **−15.1 % wall** / **+38.1 % decode** |
| same, B=1 | 12.85 s | **6.10 s (202× RT)** | 2.1× |
| 20.5 min WER | 24.64 % (`np.interp` bug) | **~12.8 %** (`scipy.resample_poly`) | −12 pts |
| 68 s WER | 6.22 % | **6.22 %** (byte-identical) | 0 |
| Encoder GPU | 393.9 ms | **219.3 ms** | −44 % |
| TDT greedy | ~184 ms | **61.3–61.9 ms** | ~3× |

The WER improvement is mostly the resampler fix in `stt_client/chunking.py`, not
the kernels. Kernel changes are gated on byte-identical transcripts and
bit-exact batch parity.

## Waves

| Wave | Change | Measured |
|---|---|---|
| W3.1 | 1×1 PW convs as Q8_0; BN pre-folded at load | ~27 → ~13 ms/pass; removes 96 DtoH + 48 HtoD per chunk |
| W3.3 | Fused `GLU→mask→DWConv→BN→SiLU` kernel | encoder 393.9 → 287.8 ms; IM2COL 72.3 → 0 ms; fused op 1.25 ms/24 layers |
| W3.4 | Fused exact-FP32 rel-pos attention | encoder 287.2 → 219.3 ms; removes 192 CONT, 24 PAD, 24 SOFT_MAX |
| W3.4b | XOR-swizzled attention, opt-in | 82.5 → 73.9 ms but WER 6.22 → 7.25 %; **not default** |
| Wave 2 | Persistent cooperative split-Q8_32 TDT | 104–107 ms vs 184–210 host; 68 s 0.505 → 0.416 s |
| Wave 2b | 16 B-aligned split-Q8 blobs, 4-gate LSTM in registers | `gpu_coop` 105 → 61.3 ms; B=4 = 4×B=1 exact; 68 s 0.377 s |
| W3.5 | Fused `pk_layernorm_f32` / `pk_bias_silu_f32` / `pk_bias_half_add_f32` (`conformer.cpp`) | B=4 240 s: `942.0 → 893.2 ms` (**−5.2 %**); 99.9886 % char / 99.86 % word parity (`729` words) |
| W3.6 | `cublasSgemmStridedBatched` RelPos attn (`pk_relpos_attn_sgemm`) + upstream `8a27154` `mel.cpp` fix | B=4 240 s: `893.2 → 853.5 ms` (**−9.4 % net vs prod**, `281.2× RT`); B=1 `296.9 → 274.1 ms`; exact text vs W3.5 (`cand_glue == cand_all`) |

## Patches

Apply in order:

```bash
git -C ~/apps/ASR/parakeet.cpp/third_party/ggml apply patches/parakeet/0000-ggml-cuda-dispatch-profile.patch
git -C ~/apps/ASR/parakeet.cpp apply patches/parakeet/0001-fused-conformer.patch
git -C ~/apps/ASR/parakeet.cpp apply patches/parakeet/0002-coop-tdt-batch.patch
git -C ~/apps/ASR/parakeet.cpp apply patches/parakeet/0003-bench-tests.patch
git -C ~/apps/ASR/parakeet.cpp apply patches/parakeet/0004-sm61-glue-sgemm-mel-fix.patch
```

`0000` installs the `pk-*-sm61` kernels (incl. W3.5 fused glue + W3.6 cuBLAS SGEMM relpos attention, all `0 stack / 0 spill`) and the `GGML_OP_CUSTOM`/`GGML_CUDA_OP_PROFILE` hooks inside the ggml submodule. `0001`–`0004` are the parent-repo changes, the three benchmark tests, and upstream `mel.cpp` window use-after-free fix (`8a27154`). **Do not** include `pad.cu`, `ggml-cpu.c`, or the Metal changes: they are unrelated pre-existing patches. Opt-outs: `PARAKEET_ATTN_SGEMM=0`, `PARAKEET_NO_FUSED_GLUE=1`.

## Build

```bash
./asr/build-sm61.sh
# or: PARAKEET_SRC=... PARAKEET_BUILD=... ./asr/build-sm61.sh
```

The working cache used `PARAKEET_SHARED=ON`, `GGML_CUDA_NO_VMM=ON`,
`GGML_CUDA_GRAPHS=ON`, `GGML_NATIVE=OFF`, arch `61`, CUDA 12.8, sdbuild GCC 14.4.

## Client

```bash
python3 -m pip install -r asr/requirements-stt.txt
PARAKEET_MODEL=~/apps/ASR/models/fluid-speech-pro-q8_0.gguf \
PARAKEET_LIB=~/apps/ASR/parakeet.cpp/build/libparakeet.so \
  python3 asr/stt_client/transcribe_q8.py file.wav --json out.json
```

`FLUID_BATCH=4` is now the default in `transcribe_q8.py` (+26 % vs `B=1`,
WER-neutral; `FLUID_BATCH=1` opts out) and `chunking.chunk_pcm()` performs a
single-read `float32` `scipy.signal.resample_poly` pass in memory with zero
temp WAV writes (**−15.1 % E2E wall** on 240 s 48 kHz WAV). GPU TDT is **on by
default**; `PARAKEET_NO_GPU_TDT=1` opts out. `chunking.py` keeps
`scipy.signal.resample_poly`; do not replace it with `np.interp`.

## audio.cpp `fluid_speech`

The quality engine uses `--session-option fluid_speech.offline_mode=long_form`
and 16 s windows:

| Recipe | Time (1,232 s) | WER |
|---|---:|---:|
| default 2 s step | 46.9 s (27× RT) | 11.61 % |
| `s16` (step 16, left 10, right 2) | **12.1 s (102× RT)** | 11.14 % |
| `s16L6` (left 6) | 13.1 s (94× RT) | **11.02 %** |

`perf_mode=flash_attention` is slower on sm_61 (13.38 s vs 13.1 s). Resolve the
`s16` vs `s16L6` attribution in the source docs before quoting one as the other.

## Cohere Transcribe 2.0 fallback (validated 2026-12-11)

`scripts/asr-cohere.sh` wraps `cohere_asr2` (Nano Q8_0 default, `COHERE_MODEL=2b`
for the full model). Use it after `parakeet.cpp` for noisy/far-field audio,
FR/EN code-switching, or word alignment:

- Nano Q8_0: **293 ms** for 6.56 s (22.4× RT), ~0.8 GiB.
- 2B Q8_0: **769 ms** (8.5× RT).
- Forced alignment: **500 ms**, 10 ms word timestamps.
- `COHERE_BACKEND=cpu` runs the Nano without VRAM (slower).

## Caveats

- Numbers are self-reported prose; no raw Dec 9 JSON/CSV survives.
- They predate the PCIe x16 move. A post-x16 re-run is tagged separately when
  available; treat untagged ASR numbers as pre-x16.
- `PARAKEET_GPU_TDT=1` is **dead**; use `PARAKEET_NO_GPU_TDT=1` to disable.
- The old docs say 40 CTAs in one place and 60 in another; the code caps at 80
  and expects 60 at 3 CTAs/SM.
- No personal audio is included. Use your own reference clips.
