# Upstream staging — not posted

These files are drafts. Nothing here has been posted to GitHub, and no PR has
been opened.

## nvdriver #616 — draft comment

Context: #358 is closed as superseded by #545. The GP104 runtime-clock gate is
`Gp102 | Gp107`; `4c470033` is the PMU bootloader halt mailbox, not a clock note.
Do not mention `mmq`/`__dp4a` — they are inference kernels, not driver issues.

> Updated environment on the same headless MSI GTX 1080 `10de:1b80`: stock
> **580.196.11**, kernel **7.3.7-arch1-1**, PCIe **Gen3 x16** current (Gen1 idle
> = ASPM; 40/40 x16 samples under prefill load), 130 W service cap, 3–5 MiB idle
> VRAM.
>
> I re-read the thread and will retest **#545** rather than #358 (closed as
> superseded). Before I do: is the correct GP104 base #545 + the #636 PROM clock
> tables, or should I stack `tillo88`’s `gp104-1080` P8↔P0 work on top? I can
> also provide a cold-boot BAR0 capture on `1b80` and `gddr5x_timing_profile=0/1/2`
> LLM benchmarks once a runtime context is available.
>
> Telemetry still looks wrong on GP104 (power EIO, 99 % idle util, max MCLK 877,
> 300 W reported). Should that be a separate issue?

## What to attach when posting

- `nvidia-smi -q` before/after, and the exact `cuInit/cuDeviceGet/cuCtxCreate_v2`
  return codes.
- `dmesg` from the first open; the last RM call before the failure.
- The cold-boot PCI/BAR0 snapshot from `nvdriver-gp104-test/06-coldboot-read.sh`
  (sanitize `<home>` and the sudoers snippet first).
- PCIe link state under load (`nvidia-smi --query-gpu=pcie.link...`).

## Extensa

See `patches/extensa/REBASE_NOTES.md`. The local branch cannot be cherry-picked
onto `ec6aa0a`; it needs a feature port.

## parakeet.cpp / audio.cpp / sd.cpp

Patch series are in `patches/parakeet/`, `patches/audio.cpp/`, and
`patches/sd.cpp/`. Do not submit until the post-x16 rebench and the upstream
apply-order check are green.
