pub mod calibrate;
pub mod color;
pub mod json_io;
pub mod pipeline;
pub mod resize;
pub mod tiler;
pub mod types;
pub mod validate;

pub use calibrate::{calibrate_kl_divergence, calibrate_minmax, KL_BINS, QUANT_BINS};
pub use color::{
    linear_rgb_to_lab, linear_to_srgb_f32, linear_to_srgb_u8, normalize_in_place,
    srgb_f32_to_linear, srgb_u8_to_linear, to_linear, to_linear_into, SRGB_TO_LINEAR_LUT,
};
pub use json_io::{parse_json, to_json_string, JsonValue, MAX_JSON_BYTES, MAX_JSON_NODES};
pub use pipeline::{
    checksum_tiles, effective_threads, process_batch, process_batch_single, process_image,
    BatchResult, CalibrationMethod, ImageResult, PipelineConfig, ScratchBuffers,
    MAX_WORKER_THREADS,
};
pub use resize::{
    resize_antialiased, resize_antialiased_with_scratch, resize_bilinear, resize_image,
    resize_linear_image, ResizeShape,
};
pub use tiler::{extract_tiles, map_coord};
pub use types::{
    CalibrationStats, ColorSpace, ImageBuffer, LeafMdError, PadMode, PixelData, Result, Tile,
    TileSpec, HIST_BINS, MAX_PIXELS, MAX_TILES_PER_IMAGE, NORM_EPSILON,
};
pub use validate::{
    checked_buffer_len, checked_tile_grid, has_stride_gap, validate_channels, validate_dimensions,
    validate_finite, validate_image, validate_norm_params, validate_tile_spec,
};
