# leafMD

Deterministic, zero-dependency Rust 2021 image preprocessing, overlap-tiling, and INT8 quantization calibration engine with a thin stdlib-only Python subprocess adapter.

## Design Highlights

- **Zero external Rust dependencies:** pure `std` Rust 2021 (`[dependencies]` empty), zero `unsafe` blocks, and a custom strict RFC 8259 JSON codec (`src/json_io.rs`).
- **Validated domain model:** private `ImageBuffer` fields with checked constructors (`checked_mul`, `MAX_PIXELS`, finiteness guards) and `LeafMdError` diagnostics.
- **Core algorithms:**
  - Precomputed 256-entry IEC 61966-2-1 sRGB-to-linear LUT, CIE `L*a*b*` (D65) helper, and `NORM_EPSILON`-guarded `f64` normalization (`src/color.rs`).
  - Separable anti-aliased box downsampling (ordered to minimize intermediate buffer area, `f64` accumulation) and center-aligned bilinear resampling (`src/resize.rs`).
  - Overlap-tile grid extraction with `Zero`, `Reflect` (`len == 1` clamp fallback), and `Clamp` padding plus `stride > tile` gap reporting (`src/tiler.rs`).
  - Asymmetric Min-Max (zero-included `f64` range) and TensorRT-style 2048-bin KL-divergence INT8 calibration (`src/calibrate.rs`).
- **Deterministic parallelism:** `std::thread::scope` with `Builder::spawn_scoped`, atomic work-stealing, per-worker reusable scratch buffers, full handle joining, and bit-exact ordering by image index and `tile.id` (`src/pipeline.rs`).

## Layout

```text
Cargo.toml                 # Zero-dependency Rust 2021 manifest
src/
  lib.rs                   # Public crate exports
  types.rs                 # Domain structs and LeafMdError
  validate.rs              # Checked-math and invariant guards
  color.rs                 # sRGB LUT, Lab helper, normalization
  resize.rs                # Bilinear and separable box resampling
  tiler.rs                 # Overlap-tile extraction and padding
  calibrate.rs             # Min-Max and 2048-bin KL calibration
  pipeline.rs              # Scoped-thread batch processor
  json_io.rs               # Strict RFC 8259 JSON codec
  main.rs                  # CLI binary (pixels and synthetic modes)
python/leafmd_py.py        # Thin stdlib subprocess JSON adapter
benchmarks/bench.py        # Pure-Python baseline and parity harness
benchmarks/results/        # Recorded JSON/Markdown measurements
tests/                     # Rust and Python test suites
contracts/CONTRACT.json    # Verification criteria and recorded metrics
DECISIONS.md               # Architecture decision records
```

## Build & Verify

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
python3 -m unittest discover -s tests -p "test_*.py"
python3 benchmarks/bench.py --verify-parity --images 16 --size 1024
```

## CLI Usage

Pass a JSON request via `stdin` or `--input <path>` (optional `--output <path>`, `--threads <n>`):

```bash
echo '{"mode":"synthetic","seed":42,"count":4,"width":256,"height":256,"channels":3,"tile":{"tile_w":128,"tile_h":128,"stride_x":96,"stride_y":96,"pad_mode":"reflect"},"norm":{"mean":[0.485,0.456,0.406],"std":[0.229,0.224,0.225]},"calibration":"kl","include_tiles":false}' \
  | ./target/release/leafmd --threads 0
```

Use `"mode":"pixels"` with `"images":[{"width":...,"height":...,"channels":3,"color_space":"srgb","data":[...]}]` for explicit pixel arrays. See `python/leafmd_py.py` for the subprocess helper.

## Benchmark & Parity Summary

Recorded from `benchmarks/results/BENCHMARK.md`:

- **Rust vs pure-Python parity (`2x64x64x3 -> 48x48x3`, `Reflect`, `kl`):** max tile L2 diff `2.389e-06` (`< 1e-5`), max KL threshold diff `2.717e-07`, max scale diff `1.362e-09`.
- **Single-thread vs 14-thread determinism (`16x1024x1024x3`):** FNV-1a checksums identical across all 16 images.

| Engine | Workload | Engine MPix/s | Subprocess MPix/s | p50 (ms) | p95 (ms) | Total (ms) |
|---|---|---:|---:|---:|---:|---:|
| Rust (release, 1t) | `16x1024x1024x3` | 24.768 | 24.065 | 42.112 | 43.686 | 677.364 |
| Rust (release, 14t) | `16x1024x1024x3` | 169.932 | 135.651 | 59.615 | 69.977 | 98.729 |
| Rust (release, 1t) | `2x128x128x3` | 1.494 | 1.295 | 10.967 | 10.994 | 21.935 |
| Pure Python (stdlib, 1t) | `2x128x128x3` | 0.048 | n/a | 340.892 | 341.249 | 681.79 |

Single-thread Rust vs pure-Python speedup on `2x128x128x3`: **31.1x** (in-engine time).

## License

MIT — see [LICENSE](LICENSE).
