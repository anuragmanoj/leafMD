# Benchmark & Parity Results

## Parity Verification

- Workload: `2 x 64x64x3 -> 48x48x3` with overlap-tiling (`Reflect`), sRGB LUT normalization, and 2048-bin KL-divergence INT8 calibration.
- Max tile L2 diff (Rust vs pure Python): `2.389e-06` (threshold `< 1e-5`)
- Max KL threshold diff: `2.717e-07`
- Max scale diff: `1.362e-09`
- Single-thread vs multi-thread checksums bit-exact: `True`

## Measured Throughput & Latency

| Engine | Workload | Engine MPix/s | Subprocess MPix/s | p50 (ms) | p95 (ms) | Total (ms) |
|---|---|---:|---:|---:|---:|---:|
| Rust (release, 1t) | `16x1024x1024x3` | 24.768 | 24.065 | 42.112 | 43.686 | 677.364 |
| Rust (release, 14t) | `16x1024x1024x3` | 169.932 | 135.651 | 59.615 | 69.977 | 98.729 |
| Rust (release, 1t) | `2x128x128x3` | 1.494 | 1.295 | 10.967 | 10.994 | 21.935 |
| Pure Python (stdlib, 1t) | `2x128x128x3` | 0.048 | n/a | 340.892 | 341.249 | 681.79 |

- Single-thread Rust vs pure-Python speedup on `2x128x128x3`: **31.1x** (in-engine time).
- Full `16x1024x1024x3` Rust `1t` vs `14t` checksums identical: `True`.
