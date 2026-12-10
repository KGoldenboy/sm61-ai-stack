# System — hardware, GPU and memory rules

## Hardware

- NVIDIA GTX 1080 8 GB, `sm_61` (Pascal), headless, **130 W cap**
- Intel i7-6700K 4C/4T (HT disabled)
- 31 GiB DDR4-2666, 16 GB swapfile, `vm.swappiness=10`
- **PCIe Gen3 x16** after removing the second NVMe that forced x8 (Gen1 idle = ASPM)
- NVMe for active models; optional LUKS/external disk for cold models
- CUDA 12.8 + conda `sdbuild` GCC 14.4; see [`docs/HARDWARE.md`](docs/HARDWARE.md)

The GPU is driven by the Intel iGPU for display, so the GTX 1080 should sit at
**3 MiB** when idle. Check with:

```bash
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
```

## One heavy engine at a time

`Strata`, `PolyStrata`, `Extensa`, `llama-server`, OCR, ASR, TTS, Kindi,
KoboldCpp and TTI `sd.cpp` compete for the same 8 GB. All launchers source
`scripts/check_gpu_free.sh`:

- LLM threshold: 500 MiB free
- TTI threshold: 6,500 MiB free
- `sd-server` active: block the launch; stop it with `scripts/run-tti.sh stop`

Override the threshold only if you know what you are doing:

```bash
check_gpu_free 400
```

## VRAM margins

| Engine | Context | Typical loaded/peak | Note |
|---|---:|---:|---|
| Strata | 32K | 7,897 MiB peak | `--vram-reserve-mib 256`; 24K validated |
| PolyStrata | 128K | 8,003–8,007 MiB | BasinKV; `--ram-experts-mib -1`; keep margin |
| Extensa | 128K | 7.81 GiB | `--idle-sleep 300` returns to 3 MiB |
| `llama-server` | 16K–128K | 2–8 GB | `ornith-vl` peaks at ~8.0 GiB |
| Kindi `lightning` | 16K | 8,039 MiB peak | 32K possible, 8,063 MiB peak |
| TTI `sd.cpp` | 1024² | fits under 8 GB | `sd-server` must be stopped before LLMs |

If decode suddenly collapses, free VRAM or lower the context/reserve. Do not
run two of these at once.

## Swap

`scripts/swap-16g.sh` creates `/swapfile` (16 GB), adds it to `/etc/fstab`, and
sets `vm.swappiness=10`. It needs root and is opt-in:

```bash
sudo ./scripts/swap-16g.sh
```

Strata and PolyStrata pin large host buffers; swap prevents a hard OOM but is
not a substitute for enough RAM.

## Hyper-Threading and microcode

HT is intentionally **off** on this i7-6700K. The CPU reports old microcode and
`MDS`/`L1TF` mitigations rely on `SMT disabled`; the LLM gain from HT is
marginal because the expert pool is already memory-bandwidth-bound. Do not
enable HT just for decoding.

## Storage

- Models are large; keep them outside Git.
- `MODELS.md`/`models.lock` list sources and destinations.
- LUKS mounts are optional. The launchers accept `LUKS_MOUNT` and only check
  symlinks that point into it.

## Logs

Runtime logs are not committed. Keep them under `/tmp` or a local
`logs/` directory (gitignored). Do not paste prompts or generated media into
the public repository.
