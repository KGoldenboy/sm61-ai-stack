# Rejected by data — do not repeat

Every entry was measured on this machine. “Rejected” means the change was
slower, unstable, or not reproducible; it is not a guess.

## LLM — Strata / PolyStrata

| Tweak | Measured | Why rejected |
|---|---|---|
| `gu=Q3_K` expert repack | 47.6 → **20.0 tok/s** @4K; 46.8 → 19.7 @24K | Q3_K CPU `vec_dot` 5.2 GB/s vs 15.0 on IQ4_XS; +334 slots cannot pay for 3× miss cost |
| `STRATA_ROUTE_TAIL_SKIP=7` + `--pcie-frac 0` | 36.3 @4K / 39.2 @24K | the two cancel; `pcie-frac 0` alone is the winner |
| `STRATA_I8_PASCAL_GRID=1` | 44.9 (−5.7 %) | cancels the tail-skip gain |
| `--kv q4_0` (Strata) | 44.7 / 46.9 combined | not cumulative with tail-skip; quality risk |
| `--spec 3` / `--spec 4` | 46.9 / not run | acceptance drops 80.6 → 74.0 %; verification cost eats the token |
| `STRATA_HC_SPLIT=0` | 32.2 (−32 %) | staged split is the correct sm_61 path |
| `STRATA_DENSE_F32=1` | no-op | `--compat-bf16` already routes through FP32 `cublasSgemm` |
| `--lookup-chain 2` | 28.8 vs 34.9 code | slower on both code and prose |
| new MTP Qwen draft (7 Dec) | 39.0 / acc 78.6 % | drafter trained on base, not the abliterated target |
| Poly `--vram-pool` | 25.9 TG / 402.6 PP | −11.6 % TG, −20.8 % PP |
| Poly `--pin-workers auto --lock-experts` | 27.0 / 454.3 | −7.8 % TG |
| Poly `--cold-lut` | 16.9 / 265.9 | −42 % TG |
| Poly `--cold-q2-lut` alone | 33.3 / 505.4 but load 110 s, RSS 20.1 GiB | unstable in composition |
| Poly `STRATA_POLY_DF2_QUANT=q8_0` | 31.8 / 509.1 | dominated by q4_0 |
| Poly `--defer-rank 0` | 30.5 / 509.0 | does not compose |
| Poly `--dmtp` q8, 32K | 31.6 chat / 22.1 4K vs MTP 44.3 / 35.9 | 530 MiB drafter cuts experts 2469→2055; −29 % chat |
| Poly `CPU_IQ8` / `MOE_FUSED` / `GR_FUSED` | 29.4 / 24.6 / 21.4 | neutral or slower |
| `--prefill auto` (Strata) | 569.2 @24K | ±3.3 % run-to-run noise; gain not demonstrated |
| `STRATA_PREFILL_CPU_SHARE=auto` | 556.7 @4K | −4.0 % |

## LLM — llama.cpp

| Tweak | Measured | Why rejected |
|---|---|---|
| `ministral3` n-gram | 0 % over 3 modes | no repetition to exploit |
| `twil` KV `q4_0` | NIAH 0/4 | loops on 5.6K raw NIAH; `q8_0` is 4/4 at same speed |
| `llama-export-lora` `twil-hermes` | 16 GB F16 for 280 tensors | `output is forced to f16`; unusable on 8 GB without a separate quantize |
| `spark` without draft | 43.7 NIAH / 47.9 code (48.16 / 51.42 on `f5b4584`) | slower than `dspark-lite32K` n-max 3 + p-min 0.75 (103.8 code / 58.5 prose) |
| `lfm25` abliterated + `DSpark` (`Q8_0`/`Q4_K_M`) | OOM @ 131K (`-6`); 64K `89.9–107.1` prose vs `119.7` nodraft | 1.5B-active MoE already bandwidth-bound at ~118–120 tok/s; abliteration lowers prose draft acceptance (`26–43 %` at `p-min 0`) and draft KV overflows 8 GB at 131K |
| `minicpm5` `d2t32k-Q8_0` (`oneiron-dev`) | 140.7 code / 60.0 prose (vs 200.7 / 65.3 orig) | 32K vocab trim hurts acceptance (`58.1 %` vs `95.7 %`); `d2t98k-Q4_0` (`203.5 / 63.3`) matches orig without regression |
| `IsValorum` 3-bit `nodraft` short chat (`poly.14`) | 32.5 chat (vs 40.0–42.4 `IQ4_XS+MTP`) | cold short-chat decode is slower than `IQ4_XS+MTP`; `+MTP` reaches `49.0 tok/s` in 15K agent sessions (4,352 VRAM experts), kept optional |

## Extensa

| Tweak | Measured | Why rejected |
|---|---|---|
| P5A single-token GQA `q8` attention | bit-exact but slower | opt-in only; documented as a negative result |
| spec-window shrink | −27 % | fewer accepted tokens |
| `EXTENSA_DRAFT_VOCAB=32768` | acceptance 68.5 → 46.9 % | −18 % |
| non-resident prefetch at B≥256 | reverted | no gain, extra PCIe |
| THP pin | no effect | kept off |
| uncensored NVFP4 variant | acceptance 69 → 47–64 % | drafter is base-model trained |
| `v0.7.0` auto `--kv-mode int4` at `>=32K` (`sm_61`) | 391.3 PP / 31.32 decode @ 32K vs **456.0 / 48.91** with `--kv-mode int8` | `int4` KV hurts Pascal throughput; pass `--kv-mode int8` explicitly on `sm_61` |

## ASR — parakeet.cpp / audio.cpp

| Tweak | Measured | Why rejected |
|---|---|---|
| `GGML_CUDA_FORCE_MMQ=ON` | 0.78–0.79 vs 0.77–0.80 s (68 s) | no gain; Q8_0 MMQ already saturated |
| `GGML_NATIVE=ON` | flat | host `joint` is BW-bound, `pred` sync-bound |
| subsampling tile sweep (250→0) | 486–497 ms flat | subsampling is ~4 % of encoder |
| `QUIET_RMS` ×32768 | WER 24.64 → 29.93 % | chasing quiet dips destroys words |
| overlapping chunks / sub-Q8 quants | WER 4.9–5.2 % vs 4.46 % | 120–250 MiB saved is not worth the errors |
| `__launch_bounds__(256,4)` | ~6 % faster but 32 B stack + spills | fails the 0/0 gate |
| W3.4b XOR-swizzled attention | 82.5 → 73.9 ms, but WER 6.22 → 7.25 % | opt-in only |
| `perf_mode=flash_attention` on s16L6 | 13.38 s vs 13.1 s | no win on sm_61 |

## TTS — Reverb

| Tweak | Measured | Why rejected |
|---|---|---|
| `GGML_CUDA_FORCE_MMQ=1` | ~640 vs ~490 ms | 1.3× slower for these shapes |
| `reverb.weight_type=f32` | 629 vs 571 ms | 3.5× weight traffic |
| `codec_weight_type=f32` | 722.4 vs 722.7 ms | no-op |
| `F`-bucketing in audio.cpp | build_target 3 ms | padded mask-free attention corrupts; rebuild is negligible |
| 3-graph `target_polish` split | saves 1.2 ms, costs 4 ms | net-negative per sentence |
| AVX2 `log_softmax` | ~3 % gain | breaks seed-42 byte parity |
| global `REVERB_SM61_GEMM_ALGO=1` | CUDA error | one handle serves int8 and sgemm; per-shape ALGO1 only ~4 % |
| GPU bitonic sampler | ~40–60 ms/batch | syncs are only ~6–9 % of batch time |
| `cudnn.benchmark=True` | 9.5 s first-run stall | fixed by `False` |
| `sinf` inside `_Snake1d` kernel | fails `ptxas` gate (32 B stack frame) | libm range-reduction spill; `__sinf` passes `0/0` at `max_abs_diff = 2.55e-6` |
| Phonon `gradium_phonon.use_full_mimi=true` (CUDA offline) | `0.801 s` vs `0.792 s` (`+1.1 %`) | neutral on 12.08 s FR sentence (`seed 42`); kept off |
| Phonon CPU `--threads 8` (vs `--threads 4`) | `1.862 s` vs `1.550 s` (`+20.1 %` slower) | i7-6700K HT contention; `--threads 4` kept for CPU fallback |

## TTI / sd.cpp

| Tweak | Measured | Why rejected |
|---|---|---|
| flat block ordering | 2× slower | `GROUP_M=8` serpentine is already optimal |
| rotating K start per block | +15 % @K=12288, −7 % @3072 | net loss |
| `sage_attention_sm61.cu` draft | 1.66× slower than ggml fattn-tile | experimental; not an optimization PR |
| Pascal CUDA graphs | 4.58 vs 4.54/4.58 s | no measurable win; opt-in |
| 1024² wall time as A/B | 57–90 s for the same run | thermal noise; use 512² |
| `sd.cpp-sm61-head` (`bb5af6a`) as general TTI/TTV default | `klein2` 512² `6.63` vs `6.43 s` (+3.1 %); `z-nsfw` `16.98` vs `16.86 s` (+0.7 %); `fast-tae` 25f `10.70` vs `10.70 s` (+0.1 %) | neutral vs `sd.cpp-sm61` (`f036d77`) on models that fit in VRAM; kept dedicated to `ideogram` where it unifies `sm_61` Winograd + `--i8` |

### Deferred / not built

| Item | Status | Why |
|---|---|---|
| `GGML_CUDA_FORCE_MMQ=ON` for TTI | `build-mmq` not completed (~600 CUDA objects on 4 cores) | **not a negative benchmark**; no evidence for TTI, default stays `OFF`. PolyStrata MMQ is a different result (`+1.9×` prefill) and is adopted there. |

## Extensa — Stage 3 C++ audit (2026-12-11)

| Candidate | Finding | Decision |
|---|---|---|
| `sm61_sam_bypass` (DFlash2 bypass on SAM hit) | Current `extensa` branch `sm61-opt-v2` (`6e01452`) **already** does this: `sam_query_longest_suffix()` sets `ngram_hit`, and the `if (!ngram_hit) drafter_->draft(...)` gate skips DFlash2 for match lengths >= 6/8. `EXTENSA_TREE_SPEC` keeps SAM as Branch B for 4-5 gram. The proposed base `extensa-ec6aa0a` (`ec6aa0a`) has **no SAM at all**. | **Not implemented — redundant.** No C++ header committed. |
| `sm61_adaptive_think` (soft warn/wrap + `first_forced_at` Radix guard) | Extensa has `wait_think_end` only for grammar/tool-choice; it has no soft 60/85 % landing or forced-token Radix guard. Integration needs Qwen4 tokenizer IDs, decode-loop calls, and a real A/B. | **Deferred.** Standalone header was not committed without engine integration. |

## OCR

| Tweak | Measured | Why rejected |
|---|---|---|
| 6.29 Mpx mmproj everywhere | cgv 44.3 s / 97.4 %; photo 65.2 s | too slow; 2 Mpx is the sweet spot |
| `GGML_CUDA_FORCE_MMQ=ON` for vision | 19.7 → 19.3 s (cgv), 11.5 → 10.8 s (photo) | ~5–15 %, attention-bound; kept only because the binary is healthy |
| `ngram-mod` on Paddle | 27.6 vs 26.5 s, acceptance 7.5 % | slower |
| KV `q8_0` for damaged pages | recall 76 → 49 % | keep f16 |
| `-np 6` / >3 parallel | no gain | 3 slots is the plateau |
| LightOn raw on the text wall | 0 % in 4.1 s | empty output; PP-OCRv6 bands are the fallback |
| `llama.cpp-stock` (`f5b4584`, no `fattn-d72-sm61`, `MMQ=OFF`) on PaddleOCR-VL 1.8 | 25.8 s vs **22.3 s** (+15.7 % slower) on 3-page bench (`cgv/medium`, `devis/clean`, `photo-oblique/medium`); 808.7 vs 915.1 tok/s PP, 206.1 vs 226.3 tok/s gen | lacks `fattn-d72-sm61` INT8 dp4a ViT attention and `MMQ=ON`; `build-fa72` stays faster at identical recall |
| `ggml-org/GLM-OCR-GGUF` (`0.9B Q8_0` + `mmproj Q8_0`) on `f5b4584` | 25.50 s vs **22.3 s** (+14.3 % slower); recall **88.5 / 92.5 / 85.3 %** vs **99.6 / 99.3 / 98.5 %** | −7 to −13 pts recall loss on dense/oblique French docs, flattens HTML/Markdown tables, misreads (`Ragrége`) |

## LLM — Sushi STQ-4 (`Qwen4-35B-A3B-Sushi-STQ-4bpw`, 2026-12-28)

Independent confirmation on GTX 1080 8 GB (`sm_61`, 130 W, CUDA 12.8, Core +100 / Mem +984 OC active) of `polystrata-stq` / `stq-sm61` M6 results. Pack is 57 GB on disk: ~18.4 GiB active weights (15.15 GiB routed experts + ~2.8 GiB dense) + 38.15 GiB BF16 PLE n-gram shards read by `pread()`.

| Run | Measured | Notes |
|---|---|---|
| Chat 35 + 128 tok (`--kv q8_0 --vram-budget-mib 7200 --prompt-batch 128 --window 1 --no-draft --no-graphs`) | prefill **36.4 tok/s**, decode **21.04 tok/s**, 50.4 % VRAM expert hit | peak VRAM **7,713 MiB**, peak RSS **11.8 GiB**, `Swaps: 0`; load 30.7 s; 10.97 GiB pinned cold-expert mirror |
| 4K NIAH (3,622 tok) | prefill **101.3 tok/s**, decode **16.95 tok/s**, recall exact `tundra-copper-431` | peak VRAM **7,767 MiB**, peak RSS **13.5 GiB**, `Swaps: 0`; load 25.1 s |
| 16K / 32K NIAH (recorded M6) | prefill **99.5 / 101.1 tok/s**, decode **15.94 / 16.83 tok/s**, recall exact | peak RSS **13.7 / 13.9 GiB**; 32K VRAM-tight (one prior signal-11 crash at 7,961 MiB) |
| Quality (recorded M6 KLD vs BF16) | KLD **0.0356–0.0499**, top-1 **93.68–94.34 %** | Not demonstrated to beat Extensa NVFP4 or Strata `IQ4_XS` |

**Decision: ARCHIVE / RECLAIM 57 GB (not adopted).** Decode is 16–21 tok/s vs Extensa `69–75` short / `45.7–49.0 @16K`, Strata `46.4–47.5`, PolyStrata `35.0`; prefill is `101` vs `332–702`. Quality does not clearly beat production champions, and the 57 GB pack also pressures 31 GiB RAM (loading moved ~1.5 GiB of other processes to swap while the process itself had `Swaps: 0`). Keep `polystrata-stq` / `stq-sm61` code for reference; the 57 GB model is safe to delete after confirming no further quality study is wanted.

Reproduce:
```bash
/home/arco/apps/polystrata-stq/build-stq-sm61/strata-poly \
  --model /home/arco/models/Qwen4-35B-A3B-Sushi-STQ-4bpw --model-format stq \
  --kv q8_0 --vram-budget-mib 7200 --max-context 8192 --prompt-batch 256 \
  --window 1 --no-draft --no-graphs --tokens @/tmp/opencode/niah4k.ids \
  --max-new 16 --eos-ids 248044,248046
```

