# Strata / PolyStrata / Kindi — Configuration & Benchmarks

Last updated: **2026-12-05**  
Machine: **GTX 1080 8 GB (sm_61)**, i7-6700K 4C/4T, 32 GB RAM, NVMe.  
Scope: the three large-context / MoE engines. For `llama-server`, `sd.cpp` and the global model map, see [`architectures.md`](architectures.md) and [`All_benchmarks.md`](All_benchmarks.md).

> One heavy GPU engine at a time. All launchers call `tools/check_gpu_free.sh` (500 MiB threshold for LLMs, 6,500 MiB for TTI). Idle GPU is 3 MiB.

---

## 1. Strata — port `8080`

### Files

| Item | Path |
|---|---|
| Engine | `$HOME/apps/strata-qwen4/build-q4lite/strata` — engine **0.1.73** |
| Source | `strata-qwen4`, branch `qwen4-sm61`, `v0.2.25-22-g65e47aa35` |
| Wrapper | `$HOME/apps/strata-qwen4/terminal/serve/server.py` |
| Launcher | [`scripts/run_qwen4.sh`](scripts/run_qwen4.sh) |
| Config | [`configs/strata/strata-qwen4-obliteratus.json.in`](configs/strata/strata-qwen4-obliteratus.json.in) |
| Pack | `$HOME/apps/qwen4-nvme/obliteratus/pack-trunk40` (~773 MB) |
| Native GGUF | `$HOME/apps/qwen4-nvme/obliteratus/qwen4-obliteratus-trunk40.gguf` (~19 GB) |
| PLE | `$HOME/apps/qwen4-nvme/qwen4-engram-ple-iq4.gguf` (~11 GB) |
| Expert profile | `$HOME/apps/qwen4-nvme/obliteratus/expert-profile.bin` (81 KB) |
| MTP draft | `$HOME/apps/qwen4-nvme/mtp-rt-q4` (~497 MB) |

### Current config

| Flag | Value |
|---|---|
| `--max-context` | `32768` |
| `--kv` | `int8` |
| `--kv-grow` | on |
| `--prefill` | `512` |
| `--vram-reserve-mib` | **`256`** (was 448) |
| `--expert-cache` | `auto` |
| `--expert-profile` / `--expert-profile-save` | `obliteratus/expert-profile.bin` |
| `--prompt-cache` | `3` |
| `--conversation-cache-slots` | `1` |
| `--conversation-cache-mib` | `1024` |
| `--mtp` / `--mtp-q4` / `--mtp-hnorm` | `mtp-rt-q4` / `all` / `stream` |
| `--spec` / `--spec-min-p` | `2` / `0.35` |
| Env | `STRATA_NO_ARENA_THP=1`, `STRATA_I8_PASCAL_GRID=0` |

### Benchmark — 24K prompt

| Reserve | Expert slots | Peak VRAM | Prefill | Decode | Final hit rate |
|---:|---:|---:|---:|---:|---:|
| 448 MiB (old) | 2,197 | 7,659 MiB | 355.0 tok/s | 34.0 tok/s | 77.3 % |
| **256 MiB (current)** | **2,315** | **7,849 MiB** | **354.6–362.1 tok/s** | **31.5–35.0 tok/s** | **78.1–80.7 %** |
| 192 MiB (rejected) | 2,355 | 7,915 MiB | 354.6 tok/s | 35.4 tok/s | 80.1 % |

Test: 23,861-token prompt, KV grown to 24,576 cells. `256` gains **+118 slots** over `448`; `192` gains only ~40 slots more and leaves ~272 MiB free, so it is not worth the margin. No OOM/errors at any reserve.

**Do not re-add `--lookup-chain 2`**: measured 28.8 vs 34.9 tok/s on code and 26.5 vs 35.3 tok/s on prose. It is slower with this MTP setup.

### Run

```bash
cd /path/to/sm61-ai-stack
./scripts/run_qwen4.sh strata-obliteratus          # port 8080
./scripts/run_qwen4.sh strata-obliteratus --port 8080 --ctx 32768
```

### Pitfalls

- Engine **0.1.73**. The 0.1.74 update (`v0.2.26`) is not applied; keep `build-q4lite/strata` intact and build any update in a separate worktree/dir.
- The 0.1.74 prefill bug reports (#7917/#8062) require a >2K-token validation before adopting it.
- `--expert-profile-save` rewrites `expert-profile.bin` on clean exit; that is expected.
- 32K is the hard context; beyond that use PolyStrata.

---

## 2. PolyStrata — port `8081`

### Files

| Item | Path |
|---|---|
| Engine | `$HOME/apps/polystrata/build-sm61/strata-poly` |
| Source | `polystrata`, branch `qwen4-sm61-poly10` @ `1cc0767` |
| Wrapper | `$HOME/apps/polystrata/terminal/serve/server.py` |
| Launcher | [`scripts/run_polystrata_qwen4.sh`](scripts/run_polystrata_qwen4.sh) |
| Default config | [`configs/polystrata/polystrata-qwen4-obliteratus.json.in`](configs/polystrata/polystrata-qwen4-obliteratus.json.in) |
| No-draft config | [`configs/polystrata/polystrata-qwen4-obliteratus-basinkv-nodraft.json.in`](configs/polystrata/polystrata-qwen4-obliteratus-basinkv-nodraft.json.in) |
| 32K config | [`configs/polystrata/polystrata-qwen4-obliteratus-32k.json.in`](configs/polystrata/polystrata-qwen4-obliteratus-32k.json.in) |
| Expert profile | `$HOME/apps/qwen4-nvme/obliteratus/poly-expert-profile.bin` (92 KB) |
| DFlash2 draft | `$HOME/apps/qwen4-nvme/dflash2-qwen4` |

### Current config (`basinkv-dflash2`)

| Flag | Value |
|---|---|
| `--max-context` | `131072` |
| `--basinkv` | on |
| `--dflash2` | `$HOME/apps/qwen4-nvme/dflash2-qwen4` |
| `--draft-vocab` | `65536` |
| `--defer-rank` | `4` |
| `--ram-experts-mib` | `13312` |
| `--prompt-cache` | `3` |
| Env | `LD_LIBRARY_PATH=$HOME/cuda-12.8/lib64`, `STRATA_NO_ARENA_THP=1`, `STRATA_POLY_DF2_QUANT=q4_0` |

BasinKV currently uses **`quest` / `int8`** (the defaults).

### Benchmark — 128K

| Metric | Value |
|---|---:|
| Decode | **20.9–23.1 tok/s** |
| VRAM loaded | **7,599 MiB** |
| Expert slots | 2,228 → 2,202 |
| VRAM free | ~524–552 MiB |
| Context | 131,072 |

### Pending experiment — `sphere` + `wht_int4`

Upstream `docs/BASINKV.md` reports at 128K:

- GPU KV: ~137 MiB (`quest/int8`) → **~69 MiB** (`sphere/wht_int4`)
- Pinned host RAM: ~1,475 MiB → **~749 MiB**
- NIAH: PASS in both modes

Not yet A/B-tested locally. To test, add the JSON keys (the server maps them) or raw args:

```json
"basinkv_index": "sphere",
"basinkv_kv_quant": "wht_int4"
```

Do not duplicate `--basinkv` if it is already in `"args"`. Keep the winner only after a 128K NIAH prompt and a speed check.

### Run

```bash
cd /path/to/sm61-ai-stack
./scripts/run_polystrata_qwen4.sh                       # basinkv-dflash2, 128K
./scripts/run_polystrata_qwen4.sh basinkv                # 128K, no draft
./scripts/run_polystrata_qwen4.sh 32k                    # 32K, --vram-pool
```

### Pitfalls

- 8 GB card: VRAM pressure guard may shrink the expert cache if another process uses the GPU.
- 3 CPU expert threads + host thread; the i7-6700K is already saturated. Do not add `--pool-workers` blindly.
- Keep `LD_LIBRARY_PATH` for `libcublas.so.12`.
- `sphere/wht_int4` is memory tuning, not a guaranteed decode win; measure before adopting.

---

## 3. Kindi — port `8093`

### Files

| Item | Path |
|---|---|
| Code / venv | `$HOME/apps/kindi/`, `.venv/bin/python` |
| Launcher | [`run_kindi.sh`](./scripts/run-kindi.sh) |
| Global config | `$HOME/.kindi/kindi.conf` (`ctx = 65536`, `repeat_stop = 1`, `head = exact`, `reasoning_effort = medium`) |
| Packs | `$HOME/.kindi/packs/`, GGUF under `$HOME/apps/koboldcpp/models/` |
| LUKS guard | symlinks to `$LUKS_MOUNT` are checked |

### Registry (current)

| ID | Model | Context | Decode | VRAM | Notes |
|---|---|---:|---:|---:|---|
| `bonsai` | Ternary-Bonsai-2.5-27B `PTQ1_0` | 64K | **28 tok/s** | ~6.7 GiB | Ternary, reasoning-heavy |
| `gemma-quasar` | Gemma-4-12B `QUASAR-Q4_0` | 8K | **26 tok/s** | ~7.5 GiB | Dense 12B |
| `aurum` | Aurum-2B `Q8_0` | 16K | **98 tok/s** | ~2.2 GiB | Qwen3.5 2B |
| `aurum-uncensored-q6` | Aurum-2B Uncensored `i1-Q6_K` | 16K | **105 tok/s** | ~2.0 GiB | Faster uncensored 2B |
| `voltron` | Voltron-1 Mini abliterated `Q4_K_M` | 16K | **139 tok/s** | ~1.4 GiB | Fastest small model |
| `lfm3` | LFM3-1.7B Uncensored Peymandc `Q8_0` | 16K | **107 tok/s** | ~2.3 GiB | |
| `zero-cool-iq2m` | Zero-Cool-Mini 26B MoE `IQ2_M` | 12K | **~29 tok/s** | ~7.4 GiB | Looped MoE, GPU-full |
| `lightning` | Nemotron-3.5-Lightning-30B-A3B ternary | **16K** | **105 tok/s** | 8,039 MiB peak | Was 8K; 32K also runs at 105 tok/s, 8,063 MiB peak |

### Change: `lightning` 8K → 16K

- 16K: 105.0 tok/s, peak 8,039 MiB
- 32K: 105.2 tok/s, peak 8,063 MiB

Kept **16K** as default: 32K adds only ~24 MiB peak in the bench but leaves less headroom for long-context generation. Override per run with `--ctx 32768` if needed.

### Run

```bash
cd /path/to/sm61-ai-stack
./scripts/run-kindi.sh list
./scripts/run-kindi.sh lightning serve --ctx 16384
./scripts/run-kindi.sh aurum chat
./scripts/run-kindi.sh voltron bench
```

### Pitfalls

- `run_kindi.sh` sets `PYTHONPATH`; do not call `python -m kindi` from another cwd.
- Zero-Cool sets `KINDI_INKLING_SPEC=0` automatically.
- The 5-trit cache requires both `g5_<key>.bin` and `g5n_<key>.bin`; deleting one forces regeneration.
- `lightning` uses host experts; the pack is ~8.9 GB and the GPU cache is already near 8 GiB.

---

## 4. Common GPU rules

- Idle GTX 1080: **3 MiB**. If it is not, find the leftover server before launching another engine.
- One heavy engine at a time: Strata, PolyStrata, `run_llama.sh`, Kindi, KoboldCpp or TTI `sd.cpp`.
- `tools/check_gpu_free.sh`: 500 MiB threshold for LLMs, 6,500 MiB for TTI; blocks if `sd-server` is active.
- After a run, confirm `nvidia-smi` returns to ~3 MiB.
- Raw LLM data: `bench/results.jsonl`; curated current speeds: `All_benchmarks.md`.

## 5. Change log — 2026-12-05

- Strata `--vram-reserve-mib` **448 → 256**; 24K test passed (2,315 slots, 354.6/31.5, 7,849 MiB peak).
- Strata `--lookup-chain 2` tested and rejected (code 28.8 vs 34.9 tok/s; prose 26.5 vs 35.3 tok/s).
- Kindi `lightning` default **8K → 16K** (105 tok/s; 32K loads but keeps 16K for margin).
- PolyStrata unchanged; `sphere/wht_int4` queued as the next A/B.
- `llama-server` changes (Nemotron DFlash Q8_0, `ornith-vl` DFlash, `ministral3` 16K) are documented in `All_benchmarks.md` and `README.md`, not here.
- HT remains **off** on the i7-6700K (old microcode; MDS/L1TF mitigation).
