# sm61-ai-stack

A reproducible local AI stack for a **GTX 1080 8 GB (Pascal `sm_61`)**:
LLM serving, long-context Qwen4, OCR, ASR, TTS, text-to-image and
text/image-to-video, behind one OpenAI-compatible router. The repository
contains the **recipes, configs, launchers, patches and benchmark data** — not
the model weights.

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
| `llama-server` | `8082` | Fast dense/MoE GGUF, vision, LoRA | `lfm25` 118 tok/s · `nemotron-bolt` 60.9 · `ornith-32k` 86.7 code @32K · `ornith-vl` 55.0 vision |
| Kindi | `8093` | Small/ternary/long-context (optional) | `voltron` 139 · `lfm3` 107 · `lightning` 105 @16K (unverified since 2026-12-08) |
| Strata | `8080` | Qwen4 35B-A3B, 32K, NVMe experts | **613 prefill / 46.4–47.5 decode @4K** · 46.8 @24K |
| PolyStrata | `8081` | Qwen4 35B-A3B, 128K BasinKV | **44.3 chat @32K · 41.9 @128K** (poly.13 MTP candidate) · 614 / 605 prefill |
| Extensa | `8084` | Qwen4 35B-A3B NVFP4, 128K, `dp4a` MoE + DFlash2 | **46.7 @16K / 49.0 @32K** with Inco DFlash2 · **332–338 prefill** (x16) |
| OCR | CLI / `8000` | PaddleOCR-VL 1.8 + PP-OCRv6 wall | **98.03 % global · 216 s comparable / 42 pages** |
| ASR | CLI / `8000` | Fluid Speech Pro Q8_0 | **180× RT** (68 s) · **244× RT** (1,232 s, B=4) |
| TTS | `8095` / `8000` | Reverb TTS (server + `reverb_sm61`) | **42.1× RT** C4 · 35.6× C2 · 46× batch |
| KoboldCpp | `5001` | Optional RP/story WebUI | `gemma` 23.1 · `aurum` 70.5 |
| TTI (`sd.cpp`) | CLI / `1234` | Text-to-image | `klein2 --tae` 34.9 s · `klein2 --i8` 4.61 s @512² · `ideogram` 122 s (spectrum) |
| TTV/I2V (`sd.cpp-sm61`) | CLI | Text/image-to-video | `fast` 53 s · `fast-tae` 14–15 s · `upscale` 27 s |
| Router (`llama-swap`) | `8000` | One OpenAI API for every engine, on-demand swap | `./scripts/run-router.sh` |

> Qwen4 PolyStrata numbers are the poly.13 MTP candidate on the production
> `benthecarman` `IQ4_XS` trunk (one-run provisional, see `All_benchmarks.md`
> 1.3c). The older no-draft figures were 702.4 / 35.0 @4K and 414.5 / 35.3 @64K.

Full tables: [`All_benchmarks.md`](All_benchmarks.md) · model/engine map:
[`architectures.md`](architectures.md) · Strata/PolyStrata/Kindi details:
[`strata_poly_kindi_configs.md`](strata_poly_kindi_configs.md) · Extensa:
[`extensa/README.md`](extensa/README.md) · hardware/toolchain:
[`docs/HARDWARE.md`](docs/HARDWARE.md) · rejected ledger:
[`docs/REJECTED.md`](docs/REJECTED.md) · method:
[`docs/BENCH_METHOD.md`](docs/BENCH_METHOD.md).

## Optional add-on: DUNNO proxy

[`addons/dunno-proxy/`](addons/dunno-proxy/README.md) runs the upstream
DUNNO minimal proxy in front of one OpenAI-compatible backend: KV-prefix-safe
context compaction, deterministic tool JSON repair and `<think>` splitting,
with no GPU memory. It is opt-in and does not change the existing engines.
Start with `./scripts/run_llama.sh ornith --port 18080 --ctx 16384`, then see
the add-on README. The SSE loop guard is a patched minimal-mode option, not
the upstream default.

## Quick start (1-command CLI)

```bash
./sm61 setup --lite      # build llama-server (sm_61) + llama-swap + DUNNO, render configs
./sm61 pull --only llama/ornith   # download the Ornith model files
./sm61 doctor            # probe.sh + verify.sh + DUNNO clone check
./sm61 serve             # single router on http://127.0.0.1:8000 (Web UI: /ui)
```

`./sm61 models`, `./sm61 status` and `./sm61 unload` inspect or free the router.
The agent profiles `ornith-32k-dunno`, `ornith-64k-dunno`, `strata-dunno` and
`extensa-dunno` run under the same `:8000` router with per-model compaction
windows and loop guard enabled. Direct entries (e.g. `ornith-64k`, `qwen4`,
`extensa`) stay unchanged for raw benchmarks and Anthropic `/v1/messages`.
`./sm61 pull` delegates to `scripts/download-models.sh`; the single-model
filter is `--only <role-prefix>` (for example `--only llama/ornith`).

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
./scripts/run-kindi.sh list          # optional; local engine removed 2026-12-09

# OCR / ASR / TTS: see docs/OCR.md, docs/ASR.md, docs/TTS.md
# One OpenAI endpoint for every engine (on-demand swap, 300 s TTL)
./scripts/run-router.sh   # http://127.0.0.1:8000/v1 — TTV: /upstream/ttv/sdcpp/v1/vid_gen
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
scripts/                       bootstrap, build, download, run, verify, router
sm61                           single CLI facade (setup, doctor, pull, serve, models, chat)
patches/                       local patches for upstream engines
  historical/                  obsolete Strata/PolyStrata patches (rollback only)
bench/                         harness + sanitized metrics JSONL
docs/                          hardware, method, rejected ledger, router, ASR/TTS/OCR/TTI
asr/                           parakeet.cpp patches, stt_client, build recipe
tts/                           reverb_sm61 engine, gguf_reverb tools, tts_batch
ocr/                           OCR runners, final results, build recipe (no page images)
extensa/                       Extensa engine: README, sm61 dp4a report, bench prompt + sweep
tools/                         repack_experts_type.py and small utilities
```

## What is intentionally not included

- model weights (`.gguf`, `.safetensors`, `.bin`, `.pth`, `.nemo`)
- generated images/videos/audio and TTI/TTV/TTS outputs
- personal voice references, transcripts, or OCR page images
- HF cache, Kindi packs/caches, `.venv`, build directories
- chat logs, benchmark raw text, private prompts
- personal paths, SSH keys, API tokens, LUKS UUIDs

The model manifest links to upstream Hugging Face repositories; for custom
quants, `MODELS.md` gives the base model + conversion/derivation command.

`extensa/` holds the docs and bench harness for the Extensa engine itself
(README, full sm_61 dp4a report, fixed benchmark prompt, sweep script). The
Pascal backend is now upstream (`dialectmaterial/extensa` main ≥ `f69677e`); the
old `KGoldenboy/extensa` tag `sm61-dp4a-v1` is kept for reproduction.

## Hardware rules

- One heavy GPU engine at a time: `Strata`, `PolyStrata`, `Extensa`,
  `llama-server`, OCR, ASR, TTS, Kindi, KoboldCpp or TTI `sd.cpp`.
- PCIe is **Gen3 x16** only after removing the second NVMe that forced x8; see
  [`docs/HARDWARE.md`](docs/HARDWARE.md). Idle Gen1 is ASPM.
- `scripts/check_gpu_free.sh` refuses to start under 500 MiB free (LLMs) or
  6,500 MiB (TTI), and blocks if `sd-server` is running.
- `run-llama.sh` uses `-np 1`; override with `-np 4` only if you need
  concurrent requests.
- Strata uses `--vram-reserve-mib 256`; `ornith-vl` peaks at ~8.0 GiB.
  See `strata_poly_kindi_configs.md` for the measured margins.

## Upstream projects

`llama.cpp`, `Strata`, `PolyStrata`, `Kindi`, `stable-diffusion.cpp`,
`KoboldCpp`, `parakeet.cpp`, `audio.cpp`, `llama-swap`. Extensa is upstream at
`dialectmaterial/extensa` (the old fork tag is historical). See
[`NOTICE`](NOTICE) and [`BUILD.md`](BUILD.md); model licenses remain with their
authors.

## License

Original scripts, configs and docs: MIT (see [`LICENSE`](LICENSE)).
Upstream code/patches and model weights keep their own licenses.
