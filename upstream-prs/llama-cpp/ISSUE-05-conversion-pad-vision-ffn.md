# conversion : pad non-block-aligned vision FFN width for PaddleOCR-VL mmproj

This issue asks where llama.cpp should handle a vision mmproj whose FFN width is not divisible by the quantization block size. PaddleOCR-VL-1.8 BF16 mmproj metadata observed during the audit has `clip.vision.feed_forward_length=4304` and 27 `ffn_down` tensors; 4304 is not divisible by the Q8_0 block size of 32, so `src/llama-quant.cpp:488-521` warns and falls back to F16.

The local workaround `ocr/pad_mmproj_4320.py` zero-pads BF16 `ffn_up` and `ffn_down` tensors from 4304 to 4320, updates `clip.vision.feed_forward_length`, and also overrides image crop limits (112896 and 800000). The crop overrides and private paths stay local. The upstream design question is whether `conversion/ernie.py` (`PaddleOCRVisionModel`) should zero-pad vision FFN tensors to the next block-aligned width before writing GGUF metadata, or whether the quantizer should instead document or handle the non-divisible rows. No matching issue or PR was found by the 2026-12-20 audit; repeat the duplicate search before filing.

If maintainers prefer converter padding, the proposed focused change is generic zero padding of `ffn_up` and `ffn_down` rows/columns to the next multiple of 32 with matching metadata, without model-specific crop caps or local paths. The tradeoff is a small increase in channels (16 of 4304, about 0.37 percent), zero rows contribute zero to the GEMM, and Q8_0 remains approximate after quantization. CPU, Vulkan, and Metal backends support Q8_0; no sm_70+ breakage is expected. The quantizer fallback behavior should stay as the safe fallback for other non-divisible models.

Validation plan, not run for this issue draft (no GPU build, quantization, or OCR run was performed): reproduce the current fallback with `./build/bin/llama-quantize /path/to/PaddleOCR-VL-1.8.mmproj-bf16.gguf /tmp/mmproj-q8.gguf q8_0` and confirm the warning about 4304 not being divisible by 32. After any converter change, verify GGUF metadata `clip.vision.feed_forward_length` equals the padded width and every `ffn_up` and `ffn_down` tensor is Q8_0, then compare OCR recall and server timings on the same fixed page images, same binary, and A/B/B/A order. Build and run on the audit matrix: GTX 1080 8 GiB sm_61, driver 580.196.11, kernel 7.3.7-arch1-1, CUDA 12.8.61, GCC 14.4.0, CMake 4.4.3, PCIe Gen3 x16. `llama-perplexity` does not exercise a vision mmproj, so state that limitation instead of reporting text perplexity as vision quality.

Evidence gaps: the local OCR recall and speed claims are self-reported and unverified, with no stored raw prompts, images, or logs. There is no quantized-GGUF tensor-type report or recall table in the repository for HEAD, and the local script is model-specific with private paths. The upstream converter and quantizer behavior at HEAD `80d05b1e` was checked by static source reading only, not by a live conversion.

Proposed commit trailer for any follow-up PR: Assisted-by: DeepSeek

AI usage disclosure: YES - DeepSeek helped with the static source analysis and this issue draft. All code findings are unconfirmed static analysis; local figures are self-reported and unverified. The human submitter must review and run the validation before posting.

_Written with DeepSeek_
