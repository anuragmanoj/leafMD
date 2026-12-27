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
| Rust (release, 1t) | `16x1024x1024x3` | 22.93 | 22.329 | 46.103 | 47.511 | 731.684 |
| Rust (release, 14t) | `16x1024x1024x3` | 161.911 | 130.538 | 61.443 | 70.381 | 103.62 |
| Rust (release, 1t) | `2x128x128x3` | 1.287 | 1.137 | 12.729 | 12.89 | 25.458 |
| Pure Python (stdlib, 1t) | `2x128x128x3` | 0.028 | n/a | 583.873 | 586.03 | 1167.749 |

- Single-thread Rust vs pure-Python speedup on `2x128x128x3`: **45.9x** (in-engine time).
- Full `16x1024x1024x3` Rust `1t` vs `14t` checksums identical: `True`.
