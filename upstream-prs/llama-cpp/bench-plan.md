# llama.cpp benchmark and validation plan (sm_61)

This plan covers the llama.cpp items in this pack that lack upstream-grade evidence. No build, test, or benchmark was run while preparing the pack. The local numbers in the audit and repository are unverified, self-reported figures from mixed commits, mixed flags, or non-llama.cpp workloads; do not paste them into a PR as measured results. Run the commands below on the real machine, keep raw outputs, and paste them only after the run.

Base commit for every comparison: `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7` (ggml-org/llama.cpp HEAD at audit time). Record the exact patch SHA-256 and build commit in every report.

## 1. Hardware and software matrix

Record this matrix in the PR body and copy the probe outputs into `<details>`.

| Item | Exact value |
|---|---|
| GPU | NVIDIA GTX 1080 8 GiB, GP104, `sm_61`, 20 SM, 2 MiB L2, 96 KiB SMEM/SM, 0 Tensor Cores |
| Power / clocks | 130 W cap, sustained 1,493-1,860 MHz; fan root-locked |
| PCIe | Gen3 x16 verified under load (idle link may be Gen1 from ASPM) |
| CPU / RAM | Intel i7-6700K 4C/4T 4.2 GHz, 31 GiB DDR4 (2666 MT/s) |
| Driver / kernel | NVIDIA 580.196.11, kernel 7.3.7-arch1-1 |
| CUDA | CUDA 12.8.61 at `$CUDA_HOME/bin/nvcc` (CUDA 13.x drops sm_61) |
| C/C++ | conda GCC/G++ 14.4.0 (`~/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-gcc`), set `CMAKE_CUDA_HOST_COMPILER`; system GCC 16 is rejected by nvcc |
| CMake / Ninja | CMake 4.4.3 (`~/.conda/envs/sdbuild/bin/cmake`), `/usr/bin/ninja` 1.13.2 |
| Build flag | `-DCMAKE_CUDA_ARCHITECTURES=61`, `-DGGML_CUDA=ON`, record `GGML_CUDA_FORCE_MMQ` and `LLAMA_CURL` |
| Storage | active models on NVMe |

```bash
nvidia-smi --query-gpu=name,memory.total,memory.used,power.limit,power.draw,pcie.link.gen.current,pcie.link.width.current --format=csv
~/cuda-12.8/bin/nvcc --version
~/.conda/envs/sdbuild/bin/cmake --version | head -1
~/.conda/envs/sdbuild/bin/x86_64-conda-linux-gnu-gcc --version | head -1
```

During a prefill, confirm the link is `3, 16`:

```bash
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv
```

## 2. Clean build from the exact commit and patch

```bash
cd /path/to/llama.cpp
git checkout 80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7
git apply --check /path/to/upstream-prs/llama-cpp/01-spark25-final-layer-input.patch
# Apply only the patch under test. For an isolated experiment, keep a second build or switch env arms on the same binary.
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON -DGGML_CCACHE=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DLLAMA_CURL=OFF
cmake --build build --target llama-bench llama-perplexity llama-cli llama-server llama-quantize test-backend-ops -j"$(nproc)"
```

For kernel A/B tests, build once and switch only the documented environment variable in the same binary. Do not compare two builds that differ in commit, `GGML_CUDA_FORCE_MMQ`, or compiler flags.

## 3. Standard text `llama-bench` (valid only for text-only base models)

At HEAD, `llama-bench` does not accept `-md`, `--spec-type`, or `--mmproj`. Use it for base-model text comparisons only, not for DSpark/DFlash/MTP or OCR-mmproj claims.

```bash
./build/bin/llama-bench \
  -m /path/to/model.gguf \
  -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -t 4 \
  -p 512 -n 128 -r 3 -d 0 -o md
```

Optional depth sweep and interleaved A/B pair (replace flags with the exact arms):

```bash
./build/bin/llama-bench -m /path/to/model.gguf -ngl 999 -fa on \
  -p 512 -n 128 -r 3 -d 0,4096,16384 -o md

./build/bin/llama-bench -m /path/to/model.gguf -ngl 999 -fa on \
  -ctk q8_0 -ctv q8_0 -t 4 -p 512 -n 128 -r 5 -o jsonl
```

Record all table rows and raw JSONL in `<details>`; report hardware, commit SHA, flags, and whether `-fa on` was used.

## 4. `llama-perplexity`

```bash
sh scripts/get-wikitext-2.sh
./build/bin/llama-perplexity \
  -m /path/to/model.gguf \
  -f wikitext-2-raw/wiki.test.raw \
  -c 2048 -b 2048 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -t 4
```

For KL/logit comparison, save the baseline logits file on the baseline build with `--kl-divergence-base /tmp/base.kld`, then run the candidate with `--kl-divergence`. Report model, quant, backend, commit, CUDA/driver, and `-fa on`. This does not exercise a vision mmproj; do not use it as evidence for SM61-072.

## 5. Fixed-prompt `llama-server` timing for speculative and multimodal paths

Use deterministic requests and save the exact prompt text, image bytes, server command, and server log. Parse `timings.prompt_n`, `timings.prompt_per_second`, `timings.predicted_n`, `timings.predicted_per_second`, plus wall time and peak VRAM. Run 5 repetitions per arm in A/B/B/A order (or interleaved A/B pairs) and report every run plus median/range.

### 5.1 Speculative decoding (Spark DSpark, DFlash, MTP, ngram)

Valid for SM61-002/003 follow-up and any speculative model claim; `llama-bench` cannot pass the draft path.

```bash
./build/bin/llama-server \
  -m /path/to/model.gguf \
  -md /path/to/draft.gguf --spec-type draft-dspark \
  --spec-draft-n-max 3 --spec-draft-p-min 0.75 \
  -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 \
  -c 65536 -np 1 -t 4 --host 127.0.0.1 --port 8099 --jinja
```

For DFlash use `--spec-type draft-dflash`; for MTP use `--spec-type draft-mtp`; keep the draft path and flags identical between arms. Send the same fixed prompt:

```bash
curl -s http://127.0.0.1:8099/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"<FIXED PROMPT TEXT>"}],"max_tokens":256,"temperature":0,"seed":42,"stream":false}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("timings"), d.get("usage"))'
```

Record draft acceptance from server logs and save the prompt bytes. The repository has no stored prompt/corpus for its published numbers; that must be fixed before using them upstream.

### 5.2 PaddleOCR-VL mmproj (SM61-004 and SM61-072; also covers SM61-003 target/draft pairing)

Start one server per arm on idle GPU with the same model, mmproj, flags, and image.

```bash
GGML_FA_D72_SM61=0 ./build/bin/llama-server \
  -m /path/to/PaddleOCR-VL-1.8.Q8_0.gguf \
  --mmproj /path/to/PaddleOCR-VL-1.8.mmproj-q8_0-800k4320.gguf \
  -c 4096 -ngl 999 -fa on -ctk f16 -ctv f16 -np 1 -t 4 \
  --host 127.0.0.1 --port 8099
```

Send one fixed base64-encoded image and one fixed OCR prompt; save both files and their SHA-256:

```bash
IMG_B64=$(base64 -w0 /path/to/fixed-page.png)
curl -s http://127.0.0.1:8099/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Extract all text from this page.\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,${IMG_B64}\"}}]}],\"max_tokens\":256,\"temperature\":0,\"seed\":42,\"stream\":false}" \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("timings"), d.get("usage"))'
```

Record `timings.prompt_per_second`, `timings.predicted_per_second`, wall time, peak VRAM, output text, and OCR recall on fixed pages. For SM61-004, repeat with `GGML_FA_D72_SM61=1` on the same binary and build flags (A/B/B/A, 5 runs). For SM61-072, use the same mmproj quantized before and after the conversion change.

## 6. `test-backend-ops` correctness and perf commands

`test` compares the CUDA backend against the CPU reference; `perf` reports timings. Run on sm_61 and, for items that can affect sm_70+ (Winograd), on at least one sm_70+ CUDA device. Keep full outputs in `<details>`.

### 6.1 SM61-004: D=72 attention

```bash
./build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=72.*hsv=72.*type_KV=f16'
./build/bin/test-backend-ops perf -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=72.*hsv=72'
./build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT
```

Existing D=72 F16 cases include `attention.cpp` lines 1847, 1849, and 2162. The full `FLASH_ATTN_EXT` run checks fallback and other types against CPU. The proposed kernel must default off (`GGML_FA_D72_SM61=1` opt-in); run the A/B with identical binary, MMQ, and build flags.

### 6.2 SM61-060: Pascal FA2 int8 D=64/128

```bash
./build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=128.*hsv=128.*type_KV=f16'
./build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=64.*hsv=64.*type_KV=f16'
./build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=128.*hsv=128.*type_KV=f32'
./build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=64.*hsv=64.*type_KV=f32'
./build/bin/test-backend-ops perf -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=128.*hsv=128'
```

The local kernel is maskless and non-causal only; add explicit causal-mask and mask-shape tests before claiming causal LLM coverage. If causal support is added, run `llama-perplexity` and `llama-bench` on a causal LLM. The audit also notes #22032/#33881 as mask-scan context; do not fold that work into this test.

### 6.3 SM61-058/059: Winograd Conv3D and Conv2D

```bash
./build/bin/test-backend-ops test -b CUDA0 -o 'CONV_2D.*,CONV_3D.*'
./build/bin/test-backend-ops perf -b CUDA0 -o 'CONV_2D.*,CONV_3D.*'
```

Run once on sm_61 and repeat on a Volta sm_70+ CUDA device because the proposed `!use_mma` scope includes sm_70+. `llama-bench` and `llama-perplexity` do not exercise convolution ops in text LLMs; state that limitation and use fixed image/video PSNR/SSIM plus wall time under A/B/B/A for stable-diffusion-style workloads. Keep raw outputs and state that they cover conv ops, not text perplexity.

## 7. Isolated SM61-004 OCR A/B (same binary, env 0 vs 1)

Do not compare a patched `GGML_CUDA_FORCE_MMQ=ON` build with a stock `MMQ=OFF` build on another commit. The local comparison is confounded; repeat it correctly:

1. Rebase only the minimal D=72 kernel and hook onto HEAD `80d05b1e`, build once with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61`, and record the exact `GGML_CUDA_FORCE_MMQ` value (keep it identical for both arms).
2. Use one binary. Arm A: `GGML_FA_D72_SM61=0` (stock generic tile path). Arm B: `GGML_FA_D72_SM61=1`. Run A/B/B/A, 5 repetitions per arm, after idle GPU check and start temp <= 50 C.
3. For each run, use the fixed image and OCR prompt from section 5.2, parse the server `timings` JSON, wall time, peak VRAM, output text, and recall on the fixed page set.
4. Record every run, median, and range in `<details>`. Do not use `GGML_CUDA_OP_PROFILE=1` debug output (SM61-005 stays local) as upstream evidence.

## 8. SM61-072 `llama-quantize` check

Reproduce the current fallback on the BF16 mmproj:

```bash
./build/bin/llama-quantize /path/to/PaddleOCR-VL-1.8.mmproj-bf16.gguf /tmp/mmproj-q8.gguf q8_0
```

Expected current HEAD behavior: a warning that `ncols 4304` is not divisible by 32 and the tensor must use F16 due to unusual shape. After the converter padding change, verify the GGUF metadata and tensor types (using the repo's `gguf-py`):

```bash
PYTHONPATH=gguf-py python3 - /tmp/mmproj-q8.gguf <<'PY'
import sys
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
ff = r.get_field("clip.vision.feed_forward_length").contents()
print("feed_forward_length", ff)
for t in r.tensors:
    if t.name.endswith(("ffn_up.weight", "ffn_down.weight")):
        print(t.name, t.tensor_type.name, list(t.shape))
PY
```

All `ffn_up.weight` and `ffn_down.weight` tensors must be `Q8_0`, and `feed_forward_length` must equal the padded width. Then run fixed-page OCR recall and timing with the same binary and A/B/B/A rules. There is no `llama-perplexity` path for a vision mmproj; state that limitation.

## 9. Paired A/B/B/A rules

- Check `cat /proc/sys/kernel/tainted` and run only when the GPU is healthy and idle (about 3 MiB used); never run while another engine or stale server holds VRAM.
- Start each pair at GPU temp <= 50 C and keep the 130 W cap fixed. The fan is root-locked; do not raise the cap.
- Use the same binary, same model files, same quant, same `GGML_CUDA_FORCE_MMQ`, same CUDA/driver/kernel, same prompt/image bytes, and the same cache/context flags.
- Order runs A, B, B, A (or interleaved A/B pairs). Do not run one arm for all reps and then the other.
- Use fixed deterministic requests (`temperature: 0`, fixed `seed`, `stream: false`) and fresh server state for each arm.
- Keep every run in the report; give median and range, not only the best value. Report hardware, commit SHA, patch SHA-256, exact flags, and whether `-fa on` was used.
- Do not use 1024x1024 diffusion wall time for A/B due to clock variance; use 512x512 or per-op event timings where relevant.

## 10. What to keep in `<details>`

Put all long material inside a collapsed `<details>` block in the PR body: full commands, commit SHA and patch hash, environment probe (`nvidia-smi`, `nvcc --version`, compiler, CMake), complete `llama-bench` table and raw JSONL, full `llama-perplexity` output and KL file path, every server `timings` payload, wall time, peak VRAM, draft acceptance log lines, raw `test-backend-ops test` and `perf` outputs, all A/B/B/A run logs, fixed prompt/image hashes, and any failed or skipped runs. A successful build alone is not hardware correctness evidence.

## 11. NOT tested in this pack (and limits to state)

- No CUDA build, runtime run, `test-backend-ops`, `llama-bench`, `llama-perplexity`, `llama-quantize`, or OCR test was run for this pack. Every command above still needs a human run on the GPU host.
- CPU, Vulkan, Metal, HIP, and MUSA backend correctness or performance was not tested. Only static compile guards were inspected; the D=72 local header lacks a HIP/MUSA guard at HEAD and needs one.
- sm_70+ runtime was not tested. The D=72 and FA2 kernels are gated to sm_61/sm_62 at runtime; the Winograd Conv2D/Conv3D candidate would affect `!use_mma` CUDA devices including Volta sm_70+, so a second sm_70+ CUDA device test is mandatory before any PR.
- Causal flash attention, masked attention in llama.cpp speculative paths, long context beyond ~24K, and mask-shape edge cases (#22032/#33881) were not tested. SM61-060 currently covers maskless non-causal use only.
- Vision quality, OCR recall, and timing claims for SM61-004/072 are self-reported/unverified locally; `llama-perplexity` does not exercise a vision mmproj.
- `llama-bench` cannot pass `-md`, `--spec-type`, or `--mmproj`; those claims require the fixed-prompt server method. Text perplexity/bench cannot exercise Conv2D/Conv3D kernels.
- Multi-process, concurrent request, other quantization types, and other model architectures were not tested. `SM61-005` `GGML_CUDA_OP_PROFILE`, `SM61-061` Pascal CUDA graph gate (duplicate of open #27721), and `SM61-073` NVML header stub are local or tracked elsewhere and have no benchmark plan here.
- Older/newer toolchains (CUDA 13.x drops sm_61, system GCC 16, system CMake) and pre-x16 PCIe states were not re-tested; use the exact matrix above and verify x16 under load.
- No upstream duplicate guarantee: PR/issue states may change after 2026-12-20; re-run duplicate searches before any human submission.
