# PolyStrata GTX 1080 Qwen4 IQ4_XS benchmark rerun plan

Goal: close the evidence gaps in `PR-01-benchmark-gtx1080-qwen4-iq4xs.md`
before any upstream submission. Local tables are one-run provisional, on pins
behind mirror HEAD `5f617bd2f6d64e2955c0dd748e4341b4f580cb02`, with no retained
per-request JSON or prompts. Do not post until every step below is done.

## 1. Pin a current PolyStrata commit/release

- Pick a named commit or release tag at/after mirror HEAD
  `5f617bd2f6d64e2955c0dd748e4341b4f580cb02` (or the then-current
  `simplexai-labs/PolyStrata` `main`/release). Record the exact tag and full
  SHA in the report, e.g.:
  ```sh
  cd <polystrata-checkout>
  git fetch origin --tags
  git checkout <release-tag-or-sha>
  git rev-parse HEAD
  git describe --tags --always --dirty   # must be clean
  ```
- Keep a separate build directory per commit/config. Do not reuse old
  `polystrata-poly13`/`polystrata-main` binaries.
- Confirm `simplexai-labs/PolyStrata` is the remote, not `Niko1221/Strata`.

## 2. Build `strata-poly` with CUDA 12.8 / `sm_61`

Use the rig toolchain from `docs/HARDWARE.md` (conda GCC 14.4, CUDA 12.8.61
nvcc, conda cmake, system ninja). Check versions first:

```sh
nvidia-smi --query-gpu=name,memory.total,memory.used,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv
~/cuda-12.8/bin/nvcc --version | tail -2
~/.conda/envs/sdbuild/bin/cmake --version | head -1
```

Build command (same flags as `scripts/build-polystrata-poly13.sh`, adapted to
the pinned checkout):

```sh
SRC=<polystrata-checkout>/engine
BUILD=<build-root-dependent>
export PATH="$HOME/cuda-12.8/bin:$PATH"
~/.conda/envs/sdbuild/bin/cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-gcc" \
  -DCMAKE_CXX_COMPILER="$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_COMPILER="$HOME/cuda-12.8/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="$HOME/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-g++" \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_POLY_MMQ=ON \
  -DSTRATA_GGML_DIR="$SRC/third_party/strata-llama"
nice -n 10 /usr/bin/ninja -C "$BUILD" -j 3 strata-poly
```

Record SHA and binary hash:
```sh
sha256sum "$BUILD/strata-poly"
```

Optional (only if adding `sm_61` evidence to `#340`, not this report): build a
second directory with `-DSTRATA_POLY_MMQ=OFF` on the same commit and run the
same protocol; do not change upstream defaults.

## 3. Fixed hardware / thermal / PCIe checks before each arm

- One engine at a time; stop other GPU/LLM processes. Idle GPU VRAM must be
  ~3 MiB before and after every run; use the local safety wrappers
  (`scripts/check_gpu_free.sh`, `tools/check_gpu_free.sh`, or the rig's
  equivalent).
- Start each arm at <=50 C, idle power, 0 compute apps (`nvidia-smi
  --query-gpu=temperature.gpu,power.draw,clocks.gr,memory.used --format=csv`).
- Verify PCIe link **under load** (idle may show Gen1 from ASPM):
  `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv`
  must show Gen3 / x16 during prefill. Record the observation.
- Record GPU driver (`580.196.11` expected), kernel (`uname -r`), CUDA
  (`12.8.61` expected), CPU governor/load, and background services. Pause
  `tumblerd` or note that it is paused.
- Paste the exact model GGUF filenames, sizes and SHA256; model revision if
  available. Do not reuse old config templates blindly: local templates still
  point at the ex-Obliteratus path, while the intended row is `benthecarman`
  uncensored IQ4_XS. Confirm the model path before launch.

## 4. Configurations to test

Use the same model and fixed launch command per arm:

- Model: Qwen4-35B-A3B uncensored (`benthecarman`) IQ4_XS; PLE table and
  expert profile paths recorded.
- Common flags: `--ple-direct --defer-rank 4 --ram-experts-mib -1
  --prompt-cache 3 --stage-ring 1 --stage-next 1 --prompt-batch 2048`;
  BasinKV `--basinkv --basinkv-index sphere --basinkv-kv-quant wht_int4`.
- Contexts: 32K (`--max-context 32768`) and 128K (`--max-context 131072`).
- Arms:
  - **A**: MTP sidecar Q4_0 + `--draft-screen`
    (`--draft-model <mtp-Qwen4-35B-A3B-uncensored-Q4_0.gguf> --draft-screen`),
    32K and 128K.
  - **B**: `--no-draft`, 32K (optional 128K if time allows).
- Keep the prompt set fixed: the 3 short chat prompts and the 4K/16K prompt
  cases from the earlier `strata_bench.py` local notes (save them verbatim
  under the results folder). State output cap (24 tokens on prompt rows; record
  chat output caps) and whether thinking is off.
- Use a fresh engine/server load between arms or state exactly how state is
  reset. Record load time and peak VRAM/RSS per arm.

## 5. Interleaved A/B/B/A runs and raw artifacts

- Run **3 measured runs per configuration** in interleaved `A/B/B/A` order
  (for example `A B B A`, then `A B` or `B A` to reach 3 each; never all A then
  all B). For same-commit default-vs-MMQ, use the same interleaving.
- Do one warm-up only if it is excluded from the 3 runs and documented; keep
  all runs, failures, caps and outliers in the published data.
- Collect per request/run:
  - `strata_bench.py` output folder (`results.json` plus any per-request logs)
    and/or raw engine timing lines (`timings_pp`, `tg1`, `tg2`, tokens,
    TTFT if available);
  - exact prompt text and scripts used;
  - start/end timestamps, GPU temp/clock, VRAM peak, load time;
  - stdout/stderr and server log (credentials removed).
- Do not fabricate missing fields. Use `not measured` for anything not
  captured. Compute median and range from the 3 runs only.

Suggested invocation (verify flags against the pinned commit's
`terminal/tools/strata_bench.py --help`; run with the configured server or the
script's own start mode):

```sh
cd <polystrata-checkout>
export LD_LIBRARY_PATH="$HOME/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export STRATA_NO_ARENA_THP=1
python terminal/tools/strata_bench.py --config <rendered-config.json> \
  --runs 3 --long --out <results-dir>/arm-<A|B>-<ctx>-<run-index>
```

If a 128K config needs a separate server config, render it explicitly and
record every changed setting (only `--max-context` should differ between the
32K and 128K variants). Save `terminal/tools/strata_bench.py` version/SHA.

## 6. Exact output/report folder

Create the upstream results folder with the exact name:

```text
docs/bench-results/YYYY-MM-DD-community-gtx1080-qwen4-iq4xs/
```

(replace `YYYY-MM-DD` with the measurement date). Include:

- `README.md` using the PolyStrata `docs/COMMUNITY_BENCHMARKS.md` report
  template (and the PR body's community sections):
  - `# Community benchmark on NVIDIA GTX 1080 8 GB (sm_61)`
  - Hardware and software (GPU/VRAM, CPU, RAM, storage, PCIe link under load,
    OS, driver, CUDA, pinned PolyStrata commit/version, source build, power
    limit/background state)
  - Model and configuration (repo/revision, quantization, GGUF filenames,
    context/KV/BasinKV, PLE, expert profile, MTP vs no-draft, sampling/thinking,
    exact launch command)
  - Method (prompts/scripts link, output cap, 3 runs, warm-up, loading, prompt
    reuse, expert-cache state, timing boundaries, memory measurement)
  - Results table with columns `Configuration | Actual prompt tokens | Reused
    tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode
    tok/s median and range | TTFT seconds median and range`
  - Correctness and limitations (NIAH with depths, failures/skipped cases, use
    `not measured` where missing)
- Per-run JSON/CSV and raw logs (sanitized), prompts, and scripts.
- Regenerate the index:
  ```sh
  python tools/bench_results_index.py
  python tools/bench_results_index.py --check
  ```
  `--check` must pass before opening the PR.
- Do not include large model files, packs or credentials. Keep results-only
  changes separate from engine code or docs-link fixes.

## 7. What not tested / remainders

- **Standard protocol**: `strata bench run --suite standard-v1` /
  `docs/BENCHMARK_PROTOCOL.md` (`strata-qwen38-thinking-v1-draft.1`) targets
  Qwen3.8 only. Do not label this Qwen4 `strata-poly` report as a standard
  protocol result.
- **Wrong-repo links**: PolyStrata docs/contributor links still point at
  `Niko1221/Strata` (`.github/CONTRIBUTING.md`, issue templates,
  `.github/scripts/item-check.js`, `docs/COMMUNITY_BENCHMARKS.md:448`,
  `docs/BENCHMARK_PROTOCOL.md:455`). Flag this before posting; do not open the
  benchmark report against the wrong repo and do not bundle a docs-link fix
  into the benchmark PR.
- **#340 MMQ default**: issue `#340` is about Turing (`sm_75`) prompt speed and
  maintainers keep `-DSTRATA_POLY_MMQ=ON` as a build option. This plan does not
  change any default and does not claim an `sm_61` default change. Optional
  same-commit default-vs-MMQ A/B is separate evidence for `#340` only.
- **Duplication**: reference open `#837` (GTX 1080, UD-Q4_K_XL) and `#843`
  (GTX 1070) in Related discussion; coordinate before posting.
- **Not tested**: HIP/SYCL/Metal, other GPUs, other quants, full 128K NIAH
  sweep unless explicitly run; 128K `--no-draft` if skipped.
- **Human confirmation required** before branch/commit/push/PR/issue creation;
  no upstream write action is performed by this pack.
