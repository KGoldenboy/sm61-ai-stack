# Contribution Matrix (Wave 2 Gate)

Canonical routing table for every local inventory item. Live rules: `docs/upstream/UPSTREAM_RULES.md`; source inventory: `docs/upstream/LOCAL_INVENTORY.json`; audits: `docs/upstream/audits/{llama-cpp,strata,polystrata}-audit.md`.

Conventions: Target Repo is one of `llama.cpp`, `Strata`, `PolyStrata`, `local`. `local` covers rig launchers/docs and patches whose true owner is outside the three plan target repos (Extensa, parakeet.cpp, audio.cpp, stable-diffusion.cpp, Kindi, DUNNO); their `WRONG_REPO_ROUTE` rows name that true owner. Priority: `P0` build-break/bugfix, `P1` opt-in perf/docs, `P2` scope-agreement feature/default, `P3` benchmark report, `n/a` drop/local. No public write action is allowed; all packs are local drafts for human submission.

| ID | Target Repo | Final disposition | Proposed PR/Issue slug | Priority | Deduplication status | Blocker |
|---|---|---|---|---|---|---|
| SM61-001 | llama.cpp | ALREADY_UPSTREAM | none (merged #34205) | n/a | Merged upstream 2026-12-17 (`77aef257b3`) | Drop local Aion hunks from patch stack; none upstream |
| SM61-002 | llama.cpp | ALREADY_UPSTREAM | none (merged #34316/#34254/#34431) | n/a | Merged upstream; residual old-GGUF issue #31985 open | Do not submit unconditional `n_swa += 1`; old-GGUF residual unproven |
| SM61-003 | llama.cpp | PR_DIRECT | `llama-spark25-final-layer-input` | P1 | Pass (no matching PR; #31295 partial) | Needs repro/test with `target_layer_ids` containing `n_layer`; isolated `spark2-5.cpp` hunk only |
| SM61-004 | llama.cpp | ISSUE_FIRST | `llama-sm61-d72-int8-fattn` | P2 | FAIL: open #34201, #34930, #34204 | Scope agreement on #34204; rebase to HEAD, guard HIP/MUSA, make opt-in, isolated A/B + `test-backend-ops` |
| SM61-005 | llama.cpp | KEEP_LOCAL | none | n/a | n/a (debug instrumentation) | Strip from local `0002`; no upstream PR |
| SM61-006 | Strata | ALREADY_UPSTREAM | none (superseded by v0.2.29+) | n/a | Already present at Strata 0.2.35 / 0.1.85 | Drop historical rollback-only patch |
| SM61-007 | PolyStrata | ALREADY_UPSTREAM | none (native `--ple-gguf`, #496) | n/a | Already present at PolyStrata HEAD | Drop historical rollback-only patch |
| SM61-008 | local | KEEP_LOCAL | none | n/a | All flags verified upstream | Update local docs (18 profiles, stock binary default) |
| SM61-009 | local | KEEP_LOCAL | none | n/a | n/a | Rig router template only |
| SM61-010 | local | KEEP_LOCAL | none | n/a | n/a | Rig CLI facade only |
| SM61-011 | local | KEEP_LOCAL | none | n/a | n/a | Local VRAM wait wrapper |
| SM61-012 | local | KEEP_LOCAL | none | n/a | n/a | Local bench method; upstream has own benchmark guide |
| SM61-013 | local | KEEP_LOCAL | none | n/a | n/a | Machine-specific hardware notes |
| SM61-014 | PolyStrata | BENCH_REPORT | `polystrata-gtx1080-qwen4-iq4xs` | P3 | Coordinate #837/#843 (different config), do not duplicate | Rerun current commit with raw per-run JSON/prompts; split out Strata rows; flag wrong-repo links |
| SM61-015 | PolyStrata | BENCH_REPORT | `polystrata-gtx1080-qwen4-iq4xs` (supporting data) | P3 | Same report as SM61-014; no separate PR | Old poly rows lack prompts/raw JSON; fold only after rerun |
| SM61-016 | local | KEEP_LOCAL | none | n/a | n/a | Local harness; cannot launch Strata/PolyStrata |
| SM61-017 | local | KEEP_LOCAL | none | n/a | n/a | Local model manifest/catalogue |
| SM61-018 | local | KEEP_LOCAL | none | n/a | n/a | Local build pins stale vs upstream; update locally |
| SM61-019 | local | KEEP_LOCAL | none | n/a | n/a | Local stack docs; stale profile counts |
| SM61-020 | local | KEEP_LOCAL | none | n/a | Strata rows route Strata only if rerun; Poly rows feed benchmark | Mixes engines and lacks raw artifacts; do not submit as-is |
| SM61-021 | local | KEEP_LOCAL | none | n/a | Flags exist upstream; engine docs belong Strata if ever | Rig launcher; open #9280 conflicts with fixed prefill default |
| SM61-022 | local | KEEP_LOCAL | none | n/a | All flags exist at PolyStrata HEAD | Rig launcher/config only |
| SM61-023 | local | KEEP_LOCAL | none | n/a | Options exist at PolyStrata HEAD; pin behind HEAD | Local poly.13 build/launcher; no default MMQ change (#340) |
| SM61-024 | local | KEEP_LOCAL | none | n/a | n/a | Local model download/shard helpers |
| SM61-025 | local | KEEP_LOCAL | none | n/a | Poly flags upstream; QWEN4_PACK is Strata workflow | Local guide mixed with PolyStrata; pins stale |
| SM61-026 | local | WRONG_REPO_ROUTE | Extensa P0 hardening (owner: dialectmaterial/extensa) | P0 | UNVERIFIED_OFFLINE (Extensa not audited) | Port to upstream ec6aa0a modularized engine + tests |
| SM61-027 | local | WRONG_REPO_ROUTE | Extensa BF16 validation (owner: Extensa) | P0 | UNVERIFIED_OFFLINE | Port to upstream `gemv_*.cu`/`engine_prefill.cpp` + tests |
| SM61-028 | local | WRONG_REPO_ROUTE | Extensa bounds/null guards (owner: Extensa) | P0 | UNVERIFIED_OFFLINE | Verify which fixes remain vs ec6aa0a; port + tests |
| SM61-029 | local | WRONG_REPO_ROUTE | Extensa P1 FP8->INT8 (owner: Extensa) | P1 | UNVERIFIED_OFFLINE | Rebase/re-measure on ec6aa0a; old prefill already higher |
| SM61-030 | local | WRONG_REPO_ROUTE | Extensa P2 SMEM Q6 (owner: Extensa) | P1 | UNVERIFIED_OFFLINE | Rebase/re-measure on ec6aa0a |
| SM61-031 | local | WRONG_REPO_ROUTE | Extensa P3 SGEMM indexer (owner: Extensa) | P1 | UNVERIFIED_OFFLINE | Rebase/re-measure on ec6aa0a |
| SM61-032 | local | WRONG_REPO_ROUTE | Extensa P4 tiled prefill MoE (owner: Extensa) | P1 | UNVERIFIED_OFFLINE | Rebase/re-measure on ec6aa0a; upstream unit-suite failure to resolve |
| SM61-033 | local | KEEP_LOCAL | none (negative result) | P1 | n/a | Bit-exact but slower; keep opt-in or docs note only |
| SM61-034 | local | KEEP_LOCAL | none | P1 | UNVERIFIED_OFFLINE | No clear speedup; keep opt-in off |
| SM61-035 | local | KEEP_LOCAL | none | n/a | n/a | Patch maps/porting notes only |
| SM61-036 | local | KEEP_LOCAL | none | P3 | n/a | Extensa reports outside plan target repos |
| SM61-037 | local | KEEP_LOCAL | none | P3 | n/a | Extensa sweep/prompt local |
| SM61-038 | local | KEEP_LOCAL | none | P3 | n/a | Extensa build/bench scripts local paths |
| SM61-039 | Strata | ISSUE_FIRST | `strata-repack-experts-type-tool` | P2 | No direct duplicate found; Q3_K rejected | Missing `_paths`/`strata_quants` imports; needs unit tests; low priority |
| SM61-040 | local | WRONG_REPO_ROUTE | parakeet custom-op dispatch (owner: mudler/parakeet.cpp) | P1 | UNVERIFIED_OFFLINE | Adapt to parakeet vendored ggml; llama.cpp uses newer internal op API |
| SM61-041 | local | WRONG_REPO_ROUTE | parakeet pk-conformer-sm61 kernels (owner: parakeet.cpp) | P1 | UNVERIFIED_OFFLINE | Upstream parakeet rebase/build evidence needed |
| SM61-042 | local | WRONG_REPO_ROUTE | parakeet pk-tdt-sm61 kernels (owner: parakeet.cpp) | P1 | UNVERIFIED_OFFLINE | Upstream parakeet rebase/build evidence needed |
| SM61-043 | local | WRONG_REPO_ROUTE | parakeet fused conformer (owner: parakeet.cpp) | P1 | UNVERIFIED_OFFLINE | Rebase to parakeet HEAD + benchmark |
| SM61-044 | local | WRONG_REPO_ROUTE | parakeet cooperative TDT batch (owner: parakeet.cpp) | P1 | UNVERIFIED_OFFLINE | Rebase to parakeet HEAD + benchmark |
| SM61-045 | local | WRONG_REPO_ROUTE | parakeet bench/tests (owner: parakeet.cpp) | P1 | UNVERIFIED_OFFLINE | Rebase to parakeet HEAD |
| SM61-046 | local | WRONG_REPO_ROUTE | parakeet sm61 glue/mel fix (owner: parakeet.cpp) | P0 | UNVERIFIED_OFFLINE | Rebase to parakeet HEAD + regression check |
| SM61-047 | local | KEEP_LOCAL | none | n/a | n/a | ASR client local |
| SM61-048 | local | KEEP_LOCAL | none | n/a | n/a | ASR local build/report |
| SM61-049 | local | KEEP_LOCAL | none | n/a | n/a | Cohere fallback local |
| SM61-050 | local | WRONG_REPO_ROUTE | audio.cpp Reverb wave-2 (owner: 0xShug0/audio.cpp) | P1 | UNVERIFIED_OFFLINE | Rebase to audio.cpp HEAD; benchmark + parity |
| SM61-051 | local | KEEP_LOCAL | none | n/a | n/a | Standalone TTS engine local |
| SM61-052 | local | KEEP_LOCAL | none | n/a | n/a | TTS Python engine local |
| SM61-053 | local | KEEP_LOCAL | none | n/a | n/a | TTS A/B tools local |
| SM61-054 | local | KEEP_LOCAL | none | n/a | n/a | TTS config/CLI local |
| SM61-055 | local | KEEP_LOCAL | none | P3 | n/a | Local TTS report |
| SM61-056 | local | WRONG_REPO_ROUTE | sd.cpp sm61 INT8 GEMM (owner: leejet/stable-diffusion.cpp) | P1 | UNVERIFIED_OFFLINE | Rebase to sd.cpp HEAD; backend tests |
| SM61-057 | local | KEEP_LOCAL | none | n/a | n/a | Debug profiler only |
| SM61-058 | llama.cpp | ISSUE_FIRST | `llama-cuda-winograd-conv3d-sm61` | P2 | Pass for issue (no matching PR/issue found) | New default-on CUDA algorithm; rebase to HEAD `conv3d.cu`, drop SD_* debug, opt-in policy, test-backend-ops sm61+sm70 |
| SM61-059 | llama.cpp | ISSUE_FIRST | `llama-cuda-winograd-conv2d-sm61` | P2 | Pass for issue (no duplicate); `use_simt` already upstream | Drop obsolete `common.cuh`/`use_simt` hunks; opt-in policy; test-backend-ops sm61+sm70 |
| SM61-060 | llama.cpp | ISSUE_FIRST | `llama-cuda-fa2-pascal-int8` | P2 | FAIL: open #34201, #34930, #34204 | Coordinate on #34204; maskless/non-causal only; rebase, opt-in, backend tests |
| SM61-061 | llama.cpp | KEEP_LOCAL | none (duplicate open #27721) | n/a | Duplicate of open PR #27721 | Do not submit competing PR; local TTI result neutral |
| SM61-062 | local | WRONG_REPO_ROUTE | sd.cpp ffmpeg fps_mode fix (owner: stable-diffusion.cpp) | P0 | UNVERIFIED_OFFLINE | Small app-level fix; upstream PR to sd.cpp only |
| SM61-063 | local | WRONG_REPO_ROUTE | sd.cpp bb5af6a rebase (owner: stable-diffusion.cpp) | P1 | UNVERIFIED_OFFLINE | Rebase/re-measure; neutral vs f036d77 except ideogram |
| SM61-064 | local | KEEP_LOCAL | none | n/a | n/a | Archived reference patches only |
| SM61-065 | local | KEEP_LOCAL | none | n/a | n/a | TTI/TTV launcher profiles local |
| SM61-066 | local | KEEP_LOCAL | none | P3 | n/a | Local TTI/TTV reports; internal binary-default contradiction |
| SM61-067 | local | WRONG_REPO_ROUTE | Kindi sm61 patch (owner: ahtx/kindi) | P2 | UNVERIFIED_OFFLINE | Optional engine unverified since 2026-12-08 |
| SM61-068 | local | WRONG_REPO_ROUTE | Kindi 16K launcher (owner: ahtx/kindi) | P2 | UNVERIFIED_OFFLINE | Optional engine; rebase/confirm |
| SM61-069 | local | KEEP_LOCAL | none | n/a | n/a | Optional local Kindi launcher/config |
| SM61-070 | local | KEEP_LOCAL | none | n/a | n/a | Local OCR pipeline |
| SM61-071 | local | KEEP_LOCAL | none | n/a | n/a | Local OCR wall fallback |
| SM61-072 | llama.cpp | ISSUE_FIRST | `llama-conversion-pad-vision-ffn` | P2 | Pass for issue (no matching issue/PR) | Scope choice converter padding vs quantizer; model caps stay local; recall/quant test |
| SM61-073 | llama.cpp | KEEP_LOCAL | none (tracked open #32847) | n/a | Existing open issue #32847; no duplicate issue | Keep local include stub until upstream NVML guard/PR; do not file duplicate |
| SM61-074 | local | KEEP_LOCAL | none | n/a | n/a | Local OCR experiment harnesses |
| SM61-075 | local | KEEP_LOCAL | none | P3 | n/a | Local OCR reports; perf claims need clean A/B evidence |
| SM61-076 | local | KEEP_LOCAL | none | n/a | n/a | Local GPU safety wrappers |
| SM61-077 | local | KEEP_LOCAL | none | n/a | n/a | Machine-specific swap script |
| SM61-078 | Strata | ISSUE_FIRST | `strata-check-sm61-ptx-tool` | P2 | No duplicate found; overlaps `check_isa_guard.py`/CI | Hardcoded `/home/arco` CUDA 12.8 path; needs portable discovery + tests |
| SM61-079 | local | KEEP_LOCAL | none | n/a | #33786 already merged; no local patch for generator gap | Update stale local docs; optional cvector-generator issue needs maintainer scope |
| SM61-080 | Strata | ISSUE_FIRST | `strata-ple-pagecache-audit-tool` | P2 | No duplicate found (#756 unrelated) | Linux mincore-only; optional new tool; tests/portability |
| SM61-081 | Strata | ISSUE_FIRST | `strata-strp-profile-coverage-tool` | P2 | Partial overlap with upstream STRP tools | Split STRP-only; Poly/Extensa formats stay local; malformed-file tests |
| SM61-082 | local | KEEP_LOCAL | none | n/a | n/a | Local KV trace proxy/report |
| SM61-083 | local | KEEP_LOCAL | none | n/a | n/a | Local constants/helpers |
| SM61-084 | local | KEEP_LOCAL | none | n/a | n/a | Local DS4 audit docs; stale #33786 claim to fix locally |
| SM61-085 | local | WRONG_REPO_ROUTE | DUNNO sidecar fixes (owner: lotar/dunno-engine) | P1 | UNVERIFIED_OFFLINE | Pinned DUNNO proxy; external repo, not one of 3 targets |
| SM61-086 | local | KEEP_LOCAL | none | n/a | n/a | Local DUNNO wrapper/supervisor |
| SM61-087 | local | KEEP_LOCAL | none | n/a | n/a | Local setup/build pipeline |
| SM61-088 | local | KEEP_LOCAL | none | n/a | n/a | Local KoboldCpp launcher/configs |
| SM61-089 | local | KEEP_LOCAL | none | n/a | n/a | Local router doc |
| SM61-090 | local | KEEP_LOCAL | none | n/a | n/a | Local nvdriver draft; not posted |
| SM61-091 | local | KEEP_LOCAL | none | n/a | n/a | Local env template |
