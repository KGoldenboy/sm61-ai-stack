# Hardware & toolchain — GTX 1080 (`sm_61`) on Skylake

Measured on the machine used for every benchmark in this repository. Re-run
`scripts/probe.sh` after any hardware change.

## 1. The machine

| Part | Value | Why it matters |
|---|---|---|
| GPU | NVIDIA GTX 1080 8 GB, GP104, `10de:1b80` | 20 SMs / 2,560 cores, 2 MiB L2, 96 KiB SMEM/SM, **0 Tensor Cores** |
| Power | **130 W cap** (VBIOS default 180 W, max 217 W) | sustained clocks 1,493–1,860 MHz; 1024² wall time varies 57–90 s |
| CPU | Intel i7-6700K, 4C/4T, HT off, 4.2 GHz | AVX2/FMA/F16C, **no AVX-VNNI** |
| RAM | 31 GiB DDR4, **2666 MT/s** (BIOS; was 2133) | +36 % copy BW; Extensa expert-miss latency 0.136 → 0.084 ms |
| PCIe | **Gen3 x16** (current), Gen1 at idle = ASPM | H2D probe **12.6 GB/s**; x8 was 6.3 GB/s |
| Storage | 1.8 TB NVMe + optional 3.6 TB LUKS HDD | active models on NVMe; LUKS is ~137–190 MB/s |
| Driver | 580.196.11, kernel 7.3.7-arch1-1 | CUDA 12.8 userspace |

## 2. The PCIe x8 → x16 case (biggest free win)

**Symptom:** every engine was pinned at **PCIe Gen3 x8** (`LnkSta x8`, H2D
probe 6.1–6.3 GB/s). The GPU reported `LnkCap x16`, but the parent port
`00:01.0` also trained at x8.

**Cause:** an unused Samsung 960 EVO 250 GB on a PCIe→M.2 adapter in the
second CPU slot (`PCIEX16_2`) forced Skylake's CPU PCIe controller into
**x8/x8** bifurcation. The ASUS Z170 UEFI offers no override.

**Fix:** remove the unused NVMe from `PCIEX16_2` (or move it to the chipset
slot, max x4). No BIOS setting, no kernel parameter.

**Evidence:**

| Metric | x8 | x16 |
|---|---:|---:|
| H2D probe (Strata) | 6.1–6.3 GB/s | **12.6 GB/s** |
| Strata 4K prefill | 579.7 tok/s | **613.0 tok/s** (+5.7 %) |
| PolyStrata 4K prefill | 517.4 tok/s | **702.4 tok/s** (+35.8 %) |
| PolyStrata 64K prefill | — | **414.5 tok/s** |
| Load samples under prefill | x8 | **40/40 at x16** |

Idle link is **Gen1** because ASPM is enabled. Check under load, not at idle:

```bash
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv
# during a prefill: 3, 16
```

## 3. Build toolchain

The system compiler and the default CUDA toolkit both break `sm_61` builds.
Use this exact set:

| Tool | Path / version |
|---|---|
| CMake | `~/.conda/envs/sdbuild/bin/cmake` **4.4.3** |
| Ninja | `/usr/bin/ninja` **1.13.2** |
| C/C++ | `~/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-{gcc,g++}` **14.4.0** |
| NVCC | `~/cuda-12.8/bin/nvcc` **12.8.61** |
| Arch | `-DCMAKE_CUDA_ARCHITECTURES=61` (sd.cpp: `61-real`) |

Traps:

- System **GCC 16.2.1** is rejected by nvcc 12.8. Always set
  `CMAKE_CUDA_HOST_COMPILER` to the conda g++.
- `/opt/cuda` is **CUDA 13.1**: it dropped `sm_61` compilation and
  `cuobjdump -sass` (“SM61 is deprecated”). Use CUDA 12.8's `cuobjdump`.
- `~/.local/bin/cmake` and `~/.local/bin/ninja` are broken pip shims.
  Use the conda cmake and `/usr/bin/ninja`.
- `nsys` / CUPTI 13.x do not work on Pascal (`CUPTI_ERROR_INVALID_DEVICE`),
  even as root. `compute-sanitizer` 12.8 and `cuda-gdb` also fail.
- `nvml.h` is missing from the toolkit; a stub is enough because ggml only
  `dlopen`s `libnvidia-ml.so`.

What works instead of a profiler:

- `ptxas -v` + `cuobjdump --dump-resource-usage` → gate **`STACK:0` / `LOCAL:0`**.
- `cuobjdump --dump-ptx` → confirm `dp4a` vs `f16` instructions.
- In-engine timers: `GGML_CUDA_OP_PROFILE=1`, `PARAKEET_PROFILE=1`,
  `STRATA_VERIFY_PROFILE=1`, `EXTENSA --profile`, `SD_PROFILE_OPS=1`.

## 4. Pascal laws

- **FP16 arithmetic is 1:64 rate** (~0.14 TFLOPS). Never compute in `half`;
  use FP16 only as a compact load, then `__half2float`.
- **INT8 `__dp4a` is the fast path** (~35–37 TOPS at 1.8 GHz). Quantize
  activations per token, weights per row/channel; keep the INT32 accumulator
  in registers.
- **FP32 `cublasSgemm`** is the fallback for non-quantized GEMMs
  (8.9–9.2 TFLOPS), not emulated BF16/FP16.
- **48 KiB SMEM/CTA** is the practical limit (96 KiB/SM). Design tiles around it.
- **2 MiB L2** and ~250–270 GB/s GDDR5X: decode is bandwidth-bound; prefill is
  compute/attention-bound.

## 5. Thermal protocol

The card is power-capped and the fan is root-locked. The same 1024² workload
measured **57 s and 90 s** on different runs (1,493–1,860 MHz). Consequences:

- **Do not use 1024² wall time for A/B.** Use **512²** (stable ±0.1 s) or
  per-op event timings.
- Use A/B/B/A ordering, idle power, ≤50 °C start (`tools/bench/coolbench.sh`).
- The fan helper (`nvidia-fan-set`) raises the fan only during a generation and
  releases it on exit. 75 % keeps ~1,873 MHz at 77 °C.
- Raising the 130 W cap is not recommended on the original 2016 paste.

## 6. Probe

```bash
nvidia-smi --query-gpu=name,memory.total,memory.used,power.limit,power.draw,pcie.link.gen.current,pcie.link.width.current --format=csv
gcc --version | head -1
~/.conda/envs/sdbuild/bin/cmake --version | head -1
~/cuda-12.8/bin/nvcc --version | tail -2
```

`scripts/probe.sh` runs the same checks and prints the expected values.
