# Upstream staging

Drafts and patch series for upstream projects. Nothing here is posted or opened
as a PR.

- `nvdriver-616-comment.md` — draft comment for issue #616 (GTX 1080 GP104).
- `../patches/parakeet/` — W3.1/W3.3/W3.4/Wave 2b series.
- `../patches/audio.cpp/` — Reverb Wave-2 sampler surgery.
- `../patches/sd.cpp/` — sm_61 INT8 GEMM + BK=64 + Pascal graphs.
- `../patches/llama-qwen4/0002-fattn-d72-sm61.patch` — OCR d72 attention kernel.
- `../patches/extensa/` — P0–P5A + rebase notes.

## Fetched 2026-12-10 (read-only)

- `nvdriver/nvdriver` master: `f2ccce07`
- `randomchaos7800-hub/nvdriver` `gp102-1080ti`: `c05126d7`
- `dialectmaterial/extensa` main: `ec6aa0a`; local `sm61-rebase` branch points
  there. A cherry-pick of P0 conflicts because `engine.cpp` was modularized;
  see `patches/extensa/REBASE_NOTES.md`.

Rules: no comments/PRs without per-repo approval; no generated reports, no
private paths, no personal voice data.
