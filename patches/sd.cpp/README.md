# sd.cpp patches

`build-all.sh` applies only the two cumulative patches on `f036d77`:

- `ttv-cumulative.patch` (parent tree, TTI + TTV)
- `ttv-ggml-cumulative.patch` (inside `ggml`)

`head-bb5af6a/` holds the rebased `sm_61` patch for upstream `bb5af6a` (used by
the `ideogram` profile via `sd.cpp-sm61-head`, reusing `../ttv-ggml-cumulative.patch`
since `ggml` stays at `5db9ef67`). Build on `sm_61` with:
`-DCMAKE_CUDA_ARCHITECTURES=61-real -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja -DSD_CUDA_CUTLASS_PATH="" -DOPENSSL_ROOT_DIR="$HOME/.conda/envs/sdbuild"`.

`archive/0001..0004` are the earlier granular TTI-only series, kept for
reference. Do not apply them on top of the cumulative patches.
