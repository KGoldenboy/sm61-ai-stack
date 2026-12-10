#!/usr/bin/env bash
# Print the hardware/toolchain facts this stack was tuned for.
set -euo pipefail
echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,memory.used,power.limit,power.draw,pcie.link.gen.current,pcie.link.width.current --format=csv
echo "== CPU / RAM =="
printf 'cores: '; nproc
free -h | sed -n '2p'
echo "== Toolchain =="
gcc --version | head -1
~/.conda/envs/sdbuild/bin/cmake --version 2>/dev/null | head -1 || cmake --version | head -1
/usr/bin/ninja --version 2>/dev/null || true
~/cuda-12.8/bin/nvcc --version 2>/dev/null | tail -2 || echo "nvcc 12.8 not found"
echo "== Expected =="
echo "PCIe: Gen3 x16 under load (Gen1 idle = ASPM); H2D probe ~12.6 GB/s"
echo "Power cap: 130 W (VBIOS default 180 W)"
echo "Idle VRAM: 3 MiB"
