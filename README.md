# sm61-ai-stack

A reproducible local AI stack for a **GTX 1080 8 GB (Pascal `sm_61`)**:
LLM serving, long-context Qwen4, Kindi, KoboldCpp, text-to-image and
text/image-to-video. The repository contains the **recipes, configs,
launchers, patches and benchmark data** — not the model weights.

Tested on:

- NVIDIA GTX 1080 8 GB (`sm_61`), headless
- Intel i7-6700K 4C/4T, 32 GB RAM
- CUDA 12.8, Linux
- NVMe for models, optional LUKS/external disk for cold models

> **NSFW / 18+ content warning:** several linked models are
> uncensored/NSFW. They are listed only as links and recipes; no weights or
> generated media are in this repository.

## What is in the box

| Engine | Port | Role | Best current choice |
|---|---:|---|---|
| `llama-server` | `8082` | Fast dense/MoE GGUF, vision, LoRA | `lfm25` 118 tok/s · `nemotron-bolt` 60.9 · `ornith-vl` 55.0 vision |
| Kindi | `8093` | Small/ternary/long-context | `voltron` 139 · `lfm3` 107 · `lightning` 105 @16K · `bonsai` 28 @64K |
| Strata | `8080` | Qwen4 35B-A3B, 32K, NVMe experts | 354.6 prefill / 31.5–35.0 decode |
| PolyStrata | `8081` | Qwen4 35B-A3B, 128K BasinKV | 20.9–23.1 tok/s |
| Extensa | `8084` | Qwen4 35B-A3B NVFP4, 128K, `dp4a` MoE + DFlash2 | 74.95 decode / 45.67 @16K · 238.4 prefill |
| KoboldCpp | `5001` | Optional RP/story WebUI | `gemma` 23.1 · `aurum` 70.5 |
| TTI (`sd.cpp`) | CLI / `1234` | Text-to-image | `fast --tae --i8` 28.05 s · `klein2` 34.9 s |
| TTV/I2V (`sd.cpp`) | CLI | Text/image-to-video | `fast-tae` 16.17 s · `fast` 137.78 s |

Full tables: [`All_benchmarks.md`](All_benchmarks.md) · model/engine map:
[`architectures.md`](architectures.md) · Strata/PolyStrata/Kindi details:
[`strata_poly_kindi_configs.md`](strata_poly_kindi_configs.md) · Extensa
details: [`extensa/README.md`](extensa/README.md).

## Quick start

```bash
git clone https://github.com/<you>/sm61-ai-stack.git
cd sm61-ai-stack

# 1. Inspect what will be built/downloaded
./scripts/bootstrap.sh --dry-run

# 2. Install/build (CUDA toolkit + compilers required)
./scripts/bootstrap.sh

# 3. Download the models (large; HF token may be required)
./scripts/download-models.sh --list
./scripts/download-models.sh

# 4. Render local paths into configs
./scripts/render-configs.sh

# 5. Smoke test
./scripts/verify.sh
```

Then:

```bash
./scripts/run_llama.sh list
./scripts/run_llama.sh lfm25
./scripts/run_qwen4.sh
./scripts/run_polystrata_qwen4.sh
./scripts/run-kindi.sh list
```

## Repository layout

```text
All_benchmarks.md              current model/engine speed tables
architecture.md                detailed stack/storage/constraints
architectures.md               quick "best model per engine" map
strata_poly_kindi_configs.md   Strata/PolyStrata/Kindi flags + pitfalls
MODELS.md                      every current model + HF source/recipe
models.lock                    machine-readable download manifest
BUILD.md                       pinned commits, CUDA/toolchain, build flags
SYSTEM.md                      hardware, headless, swap, GPU rules
configs/                       templates; rendered by scripts/render-configs.sh
scripts/                       bootstrap, build, download, run, verify
patches/                       local patches for upstream engines
bench/                         harness + sanitized metrics JSONL
docs/                          pack generation, TTI/TTV, troubleshooting
extensa/                       Extensa engine: README, sm61 dp4a report, bench prompt + sweep
```

## What is intentionally not included

- model weights (`.gguf`, `.safetensors`, `.bin`, `.pth`)
- generated images/videos and TTI/TTV outputs
- HF cache, Kindi packs/caches, `.venv`, build directories
- chat logs, benchmark raw text, private prompts
- personal paths, SSH keys, API tokens, LUKS UUIDs

The model manifest links to upstream Hugging Face repositories; for custom
quants, `MODELS.md` gives the base model + conversion/derivation command.

`extensa/` holds the docs and bench harness for the Extensa engine itself
(README, full sm_61 dp4a report, fixed benchmark prompt, sweep script);
the engine runs from the external `KGoldenboy/extensa` fork — see
[`extensa/README.md`](extensa/README.md).

## Hardware rules

- One heavy GPU engine at a time: `Strata`, `PolyStrata`, `Extensa`,
  `llama-server`, Kindi, KoboldCpp or TTI `sd.cpp`.
- `scripts/check_gpu_free.sh` refuses to start under 500 MiB free (LLMs) or
  6,500 MiB (TTI), and blocks if `sd-server` is running.
- `run-llama.sh` uses `-np 1`; override with `-np 4` only if you need
  concurrent requests.
- Strata uses `--vram-reserve-mib 256`; `ornith-vl` peaks at ~8.0 GiB.
  See `strata_poly_kindi_configs.md` for the measured margins.

## Upstream projects

`llama.cpp`, `Strata`, `PolyStrata`, `Kindi`, `stable-diffusion.cpp`,
`KoboldCpp`. Extensa runs from the `KGoldenboy/extensa` fork (tag
`sm61-dp4a-v1`). See [`NOTICE`](NOTICE) and [`BUILD.md`](BUILD.md); model
licenses remain with their authors.

## License

Original scripts, configs and docs: MIT (see [`LICENSE`](LICENSE)).
Upstream code/patches and model weights keep their own licenses.
