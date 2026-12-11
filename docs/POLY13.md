# PolyStrata v0.2.20-poly.13 on `sm_61`

Candidate build for Qwen4-35B-A3B with **sphere/wht_int4 BasinKV**, the MTP
sidecar + `--draft-screen`, and the sm_61 MMQ build.

- Source: `simplexai-labs/PolyStrata` `v0.2.20-poly.13` (`7c055a7`).
- Build: `scripts/build-polystrata-poly13.sh` (same flags as `build-sm61-mmq`,
  `-DSTRATA_POLY_MMQ=ON -DSTRATA_EXPERIMENTAL_SM60=ON`).
- Run: `scripts/run_polystrata_poly13.sh sphere|mtp32k|mtp128k|dmtp32k|dmtp32k-noscreen`.

| Config | Chat | 4K | 16K | Experts |
|---|---:|---:|---:|---:|
| `sphere/wht_int4`, no-draft, 32K | 32.7 | 33.9 | 33.5 | 2,817 |
| `quest/int8`, no-draft, 32K | 31.0 | 32.8 | 32.8 | 2,808 |
| **MTP + `--draft-screen`, 32K** | **44.3** | 35.9 | **43.4** | 2,469 |
| **MTP + `--draft-screen`, 128K** | **41.9** | 38.8 | **44.7** | 2,458 |
| DMTP q8, no screen, 32K | 31.6 | 22.1 | 20.3 | 2,055 |

128K NIAH at depth 50 passed (107,805 tok, 384 s); this is **1/1**, not a full
4/4 sweep. DMTP q8 is rejected: the 530 MiB drafter costs too many expert slots
on 8 GB.

The five configs are templates in `configs/polystrata/polystrata-qwen4-poly13-*.json.in`;
render with `scripts/render-configs.sh` and set `POLYSTRATA_DIR`/`QWEN4_ROOT`.
These numbers are **provisional, one run per config**.
