# Benchmark and compile plan — sd.cpp sm_61 pack

Use relative paths from `$STACK` (the workspace root) or a clean upstream checkout. Do not commit raw logs, model files, generated images/videos, secrets, or absolute local paths into PRs or patches.

## 1. 512² A/B/B/A thermal protocol

This is the required timing protocol for the TTI root patch (`01-sm61-i8-gemm.patch`). The timer compares the `i8` path against `TTI_DISABLE_I8=1`.

### Fixed conditions

- Resolution: 512x512 only. Never use 1024x1024 for A/B timing; the same 1024² workload varies 57-90 s with thermal state and cannot support a clean comparison. 1024² parity checks may be reported as non-timing control only.
- Seed: 42.
- Warm second run: the first run after model load or checkpoint staging pays cold load/requantization cost; report it separately and time the warm second run.
- GPU temperature: at or below 50 C at run start. Record start and end temperature for every run.
- Fan: fixed at the same duty cycle for every run (prior local runs used 75%); do not let automatic fan policy change between runs.
- Card state: same process isolation, same model files staged before timing, same backend/build flags, and same power cap for all runs.
- Interleaving: `A/B/B/A` where `A` = default i8 path and `B` = `TTI_DISABLE_I8=1`. Do not run all A runs then all B runs.
- Timing scope: record end-to-end wall time and the relevant per-stage or per-op timing if available. Do not mix TTI and TTV timing scopes.

### Per-run procedure

1. Confirm idle temperature is at or below 50 C; wait or cool if not.
2. Fix fan duty cycle and verify it did not change between runs.
3. Run the warm-up pass, discard its timing, and record its temperature.
4. Run the sequence `A`, `B`, `B`, `A` with the same prompt, seed 42, model profile, steps, and sampler.
5. For each run, save raw output image and raw timing record. Do not replace raw runs with averages in the evidence table.

### Raw per-run report fields

Report one row per run, not only aggregated means:

- Run index and order position (`A1`, `B1`, `B2`, `A2`), date/time, and machine/build identifier without local paths.
- Profile name, model, sampler/steps, resolution 512², seed 42.
- Start temperature C, end temperature C, fan duty percent, peak VRAM MiB, peak RSS MiB.
- Wall time seconds, optional per-stage seconds, and exit status.
- Variant flag (`i8` default vs `TTI_DISABLE_I8=1`) and exact env overrides used.
- Patch IDs/hashes and binary build configuration (CUDA arch list, CUTLASS enabled/disabled).
- Parity result: PSNR and SSIM of each output versus the paired baseline output. For determinism checking, compare `A1` vs `A2` and `B1` vs `B2` as well.

### Parity limits

Record PSNR/SSIM for every pair; timing speedups do not excuse a quality regression.

- INT8 GEMM parity (`SM61-056`): prior evidence is PSNR `inf`; require bit-exact or PSNR `inf`. If PSNR is finite, flag the run for review; do not mark the path ready if PSNR < 40 dB or SSIM < 0.99.
- Winograd Conv2D/Conv3D parity (`SM61-058`/`SM61-059`): require PSNR >= 45 dB and SSIM >= 0.99 versus the existing path. Prior local TTV Winograd evidence was PSNR 56.17 dB / SSIM 0.99950.
- FA2 Pascal INT8 (`SM61-060`): opt-in TTV check only; require PSNR >= 30 dB and SSIM >= 0.95 across the tested 33-frame and 49-frame clips. TTI keeps stock FA2 off by default because of 8-step accumulation artifacts.
- Any failed limit is a blocker to reporting the path as ready; include the failed raw values in the report.

## 2. TTV 640x384 protocol for Winograd and FA2

Use TTV at 640x384 with both 33 frames and 49 frames. This matches the local TTV shapes used for the VAE Winograd and FA2 checks.

- Record raw per-run timings for VAE decode / `Conv3D`, `flash_attn`, and total generation where available.
- Compare Winograd against `SD_DISABLE_SM61_WINOGRAD=1` or `SD_DISABLE_SM61_WINOGRAD2D=1` as appropriate.
- Compare FA2 against stock FA2 with `SD_SM61_FA2=1` opt-in and `SD_DISABLE_SM61_FA2=1` rollback.
- Use seed 42, fixed fan, and start temperature at or below 50 C; report per-run temperatures and timings.
- Prior local evidence to re-check, not to treat as rerun: Winograd VAE 33f 640x384 70.8 s -> 38.7 s, Conv3D 48.3 s -> 16.1 s, PSNR 56.17 dB / SSIM 0.99950; FA2 x2.10 on 49f and x2.50 on 33f, 121 regs / 0 spill at D=128.

## 3. Compile matrix

Run each applicable build on the PR candidate and record the exact command, compiler/CUDA/driver versions, and pass/fail in the draft PR verification section. `Not run` must be stated explicitly for anything not built.

### CUDA default multi-arch guard

This catches raw `__dp4a` and anonymous/namespace issues under CUDA 12 default virtual arch lists that include `50-virtual`.

```sh
cmake -S . -B build-cuda-guard -DSD_CUDA=ON -DSD_CUDA_CUTLASS_PATH="" \
  -DCMAKE_CUDA_ARCHITECTURES="50-virtual;61-real"
cmake --build build-cuda-guard --target sd-cli -j
```

### CUDA sm_61 real

```sh
cmake -S . -B build-cuda-sm61 -DSD_CUDA=ON -DSD_CUDA_CUTLASS_PATH="" \
  -DCMAKE_CUDA_ARCHITECTURES="61-real"
cmake --build build-cuda-sm61 --target sd-cli -j
```

### CPU-only

```sh
cmake -S . -B build-cpu -DSD_CUDA=OFF
cmake --build build-cpu --target sd-cli -j
```

### Vulkan

```sh
cmake -S . -B build-vulkan -DSD_VULKAN=ON
cmake --build build-vulkan --target sd-cli -j
```

### Metal / macOS

On macOS with Xcode command line tools:

```sh
cmake -S . -B build-metal
cmake --build build-metal --target sd-cli -j
```

### HIP / ROCm

```sh
cmake -S . -B build-hip -DSD_HIP=ON
cmake --build build-hip --target sd-cli -j
```

Verify the new CUDA `i8_gemm_sm61` code selects the vendor-guarded stub path under HIP and that `ggml` guards remain intact.

### MUSA

```sh
cmake -S . -B build-musa -DSD_MUSA=ON
cmake --build build-musa --target sd-cli -j
```

Verify the `SD_CUDA_VENDOR_MUSA` stub path and `GGML_USE_MUSA` guards remain intact.

### Windows MSVC

Configure from a VS developer shell with the same CUDA/Vulkan options as Linux, for example:

```powershell
cmake -S . -B build-win -DSD_CUDA=ON -DSD_CUDA_CUTLASS_PATH=""
cmake --build build-win --target sd-cli --config Release
```

## 4. Backend op tests for ggml patches

Run `test-backend-ops` for the relevant ops on `sm_61` and `sm_70` after applying the shared ggml patches in a coordinated fork:

- Conv3D (`SM61-058`): stride, dilation, padding, small convs, odd/even tile shapes, F16 and F32 weights; compare Winograd path against fallback with `SD_DISABLE_SM61_WINOGRAD=1`.
- Conv2D (`SM61-059`): stride, dilation, padding, pointwise 1x1, small convs, odd/even tiles, F16 and F32 weights; verify `ggml_cuda_i8_blas_available` only widens Pascal and compare against `SD_DISABLE_SM61_WINOGRAD2D=1`.
- FA2 (`SM61-060`): maskless non-causal D=64/128, F16/F32 KV, GQA divisibility, rejection of masks/sinks/`kv_rows`/`max_bias`/`logit_softcap`; compare opt-in path against stock path.

## 5. Reporting rules

- List exact commands and key outputs in the PR or issue draft; keep raw logs local.
- Label prior local measurements clearly as prior and not rerun.
- State `Not run` for every backend, hardware, or check that was not executed in the current session.
- Never include local absolute paths, personal paths, secrets, model weights, or generated output artifacts in the pack or PR text.
