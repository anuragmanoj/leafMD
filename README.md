# leafMD

Deterministic, zero-dependency Rust 2021 image preprocessing, overlap-tiling, and INT8 quantization calibration engine with a thin Python subprocess adapter.

## Status

Initial repository scaffold. Core modules, CLI, Python adapter, tests, and benchmarks are tracked via GitHub issues `#1`–`#6`.

## Build & Verify

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## License

MIT — see [LICENSE](LICENSE).
