# sd.cpp patches

`build-all.sh` applies only the two cumulative patches:

- `ttv-cumulative.patch` (parent tree, TTI + TTV)
- `ttv-ggml-cumulative.patch` (inside `ggml`)

`archive/0001..0004` are the earlier granular TTI-only series, kept for
reference. Do not apply them on top of the cumulative patches.
