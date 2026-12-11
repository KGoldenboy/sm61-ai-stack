# Security

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's
**private vulnerability reporting** (Security → Advisories → Report a
vulnerability) on this repository, or contact the maintainer through the
GitHub profile linked in `README.md`.

Include the affected file/version, a minimal reproduction, and the impact.
Avoid attaching real credentials, private audio, or model weights.

## Scope

This repository contains launchers, configs, patches, and benchmark data. It
does **not** ship model weights or run a public service by default. The router
binds to `127.0.0.1` in the shipped config.

## Hard rules

- Never commit `.env`, tokens, private keys, model weights, generated media, or
  personal voice/OCR data.
- Treat downloaded models and scripts as untrusted; pin revisions and verify
  hashes before running them.
- The `scripts/download-isvalorum-*.sh` helpers are local-only and ignored: they
  download and execute a script from a mutable model repository.
