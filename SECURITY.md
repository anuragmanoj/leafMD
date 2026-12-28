# Security Policy

## Supported Versions

Security fixes are applied to the latest release on the `main` branch.

| Version | Supported |
| --- | --- |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Reporting a Vulnerability

If you discover a security issue, panic on untrusted input, integer overflow, or resource exhaustion bug in `leafMD`:

1. Open a private security advisory on GitHub (`https://github.com/anuragmanoj/leafMD/security/advisories/new`).
2. Include a minimal reproduction input (JSON payload or Rust test case), expected behavior, and observed behavior.
3. Do not disclose the issue publicly until a fix is merged.

We aim to acknowledge reports within 72 hours and publish a fix promptly once reproduced.

## Threat Model & Hardening Invariants (v0.2)

`leafMD` processes untrusted image buffers, JSON manifests, and CLI payloads with zero third-party Rust dependencies and no `unsafe` code:

- **Memory and Allocation Bounds:**
  - Single image buffers are capped at `MAX_PIXELS` (`67,108,864` elements).
  - Tile grids are capped at `MAX_TILES_PER_IMAGE` (`16,384` tiles) and `MAX_PIXELS` total output elements.
  - CLI JSON inputs from files or `stdin` are bounded to `MAX_JSON_BYTES` (`128 MiB`) before UTF-8 decoding.
  - JSON parsing enforces a maximum nesting depth of `64` and a maximum node count of `MAX_JSON_NODES` (`16,777,216`); serialization also enforces the `64`-level depth cap.
  - Cumulative batch pixel allocations in both `synthetic` and `pixels` modes are bounded to `MAX_BATCH_BYTES` (`256 MiB`).
- **Concurrency Bounds:**
  - Worker thread pools are clamped to `MAX_WORKER_THREADS` (`64`) regardless of caller-supplied `threads` values.
- **Numerical and Arithmetic Safety:**
  - All `f32` inputs and outputs are validated for finiteness (`!is_nan() && !is_infinite()`).
  - Calibration variance accumulates in `f64` using the `f64` mean to avoid catastrophic precision loss on large adjacent floats.
  - `JsonValue::as_u64` preserves exact `u64` integer tokens via `JsonValue::Uint` and rejects fractional/float tokens (including values that round to integers in `f64`).
  - Dimension, stride, and reflection period calculations use checked arithmetic to prevent signed/unsigned overflow panics.
