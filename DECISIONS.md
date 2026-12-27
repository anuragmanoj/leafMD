# Architecture Decision Records

## ADR-001: Zero-Dependency Pure `std` Rust 2021 Core
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Build the entire `leafmd` library and CLI binary using only the Rust 2021 standard library with zero external crates and zero `unsafe` blocks.
- **Rationale:** Minimizes supply-chain surface, eliminates C/FFI toolchain coupling, guarantees portable deterministic builds, and enforces memory safety via checked indexing and iterators.
- **Alternatives Considered:** Using `image`, `rayon`, and `serde_json` crates; rejected to keep the core self-contained, auditable, and strictly zero-dependency.

## ADR-002: Precomputed 256-Entry sRGB-to-Linear LUT and Epsilon-Guarded Normalization
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Use a compile-time `[f32; 256]` lookup table for IEC 61966-2-1 sRGB `u8` to linear `f32` conversion and guard channel normalization with `NORM_EPSILON = 1e-6`.
- **Rationale:** Eliminates per-pixel `powf` calls while guaranteeing exact bit-for-bit reproducibility and zero NaN/Inf outputs when a channel has zero variance.
- **Alternatives Considered:** Per-pixel `powf` evaluation (slower, potential platform libm drift) and returning errors on zero standard deviation (breaks uniform-image batches).

## ADR-003: Separable Anti-Aliased Box Downsampling and Center-Aligned Bilinear Resizing
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Use exact fractional overlap box averaging when downsampling an axis (`out_dim < in_dim`) and center-aligned bilinear interpolation (`(x' + 0.5) * (in_dim / out_dim) - 0.5`) when upsampling.
- **Rationale:** Prevents aliasing artifacts during aggressive downscaling while keeping coordinates symmetric at `1x1` and edge boundaries.
- **Alternatives Considered:** Nearest-neighbor or pure bilinear downsampling; rejected due to aliasing loss on high-frequency textures.

## ADR-004: Min-Max and 2048-Bin KL-Divergence INT8 Calibration
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Support both asymmetric Min-Max calibration (`scale`, `zero_point`) and TensorRT-style 2048-bin histogram KL-divergence threshold selection quantized to 128 bins.
- **Rationale:** Min-Max is fast and exact for bounded inputs, while KL-divergence reduces outlier distortion for heavy-tailed activation distributions.
- **Alternatives Considered:** Percentile clipping only; rejected because KL-divergence directly minimizes quantized distribution divergence.

## ADR-005: Scoped-Thread Work-Stealing Pipeline with Deterministic Ordering
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Parallelize batch preprocessing across images using `std::thread::scope` with an atomic work counter and preallocated per-worker scratch buffers, assembling outputs in strict index and `tile.id` order.
- **Rationale:** Delivers multi-core throughput without external thread-pool crates and guarantees bit-identical results across thread counts.
- **Alternatives Considered:** Unbounded `thread::spawn` per image or channel-ordered emission; rejected for thread overhead and non-deterministic ordering.

## ADR-006: Minimal Zero-Dependency JSON Codec and Seeded Synthetic Benchmark Mode
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Implement a strict RFC 8259 JSON parser/serializer in `src/json_io.rs` and support a deterministic SplitMix64 synthetic batch mode alongside explicit pixel-array payloads.
- **Rationale:** Keeps IPC dependency-free and lets benchmarks measure both raw in-engine compute throughput and end-to-end subprocess latency without multi-megabyte JSON serialization dominating IPC.
- **Alternatives Considered:** Requiring external JSON crates or only passing raw float arrays through stdin; rejected for dependency policy and IPC distortion.

## ADR-007: Review-Driven Safety Hardening and Measured Parity Verification
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Document key safety refinements made during implementation review and record measured release parity/performance metrics.
- **Decisions Captured:**
  - Encapsulated `ImageBuffer` fields as `pub(crate)` with read-only accessors to prevent bypassing validation invariants.
  - Ordered separable resize to minimize intermediate buffer area and accumulated box weights in `f64`.
  - Built KL-divergence quantized distribution `Q` from the un-folded truncated histogram while folding tail mass only into `P`; included `0.0` in asymmetric Min-Max range calculations with `f64` arithmetic and checked histogram increments.
  - Replaced `scope.spawn` with `Builder::spawn_scoped`, joined every handle unconditionally before returning errors, and used saturating pixel summation.
  - Enforced strict optional-field type checks, `f32` finiteness after cast, `2^64` exclusion in `as_u64`, O(1) UTF-8 string decoding, and bounded synthetic batch allocations.
- **Measured Outcome:** Rust vs pure-Python parity max tile L2 diff `2.389e-06` (`< 1e-5`); `16x1024x1024x3` release throughput `24.768 MPix/s` (1t) and `169.932 MPix/s` (14t engine, `135.651 MPix/s` subprocess, `p95 = 69.977 ms`) with identical FNV-1a checksums across thread counts; `31.1x` single-thread speedup vs pure Python on `2x128x128x3`.
- **Alternatives Considered:** Keeping unencapsulated structs or skipping full KL tail comparison; rejected due to invariant bypasses and cutoff-128 degeneracy.
