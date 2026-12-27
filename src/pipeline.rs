use std::time::Instant;

use crate::calibrate::{calibrate_kl_divergence, calibrate_minmax};
use crate::color::{normalize_in_place, to_linear_into};
use crate::resize::{resize_antialiased_with_scratch, ResizeShape};
use crate::tiler::extract_tiles;
use crate::types::{CalibrationStats, ImageBuffer, Result, Tile, TileSpec};
use crate::validate::{validate_dimensions, validate_norm_params, validate_tile_spec};

/// Supported INT8 quantization calibration strategies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationMethod {
    MinMax,
    KlDivergence,
}

/// Configuration for preprocessing a batch of images.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PipelineConfig {
    pub resize_w: Option<u32>,
    pub resize_h: Option<u32>,
    pub tile_spec: TileSpec,
    pub norm_mean: [f32; 3],
    pub norm_std: [f32; 3],
    pub calibration: CalibrationMethod,
    pub threads: usize,
    pub include_tiles: bool,
}

/// Reusable per-worker scratch buffers to minimize heap churn across batch images.
#[derive(Default)]
pub struct ScratchBuffers {
    linear: Vec<f32>,
    resize_tmp: Vec<f32>,
    resized: Vec<f32>,
}

/// Per-image preprocessing result.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageResult {
    pub index: usize,
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub tile_count: usize,
    pub gap_warning: bool,
    pub stats: CalibrationStats,
    pub kl_threshold: Option<f32>,
    pub checksum_fnv64: u64,
    pub tiles: Vec<Tile>,
    pub elapsed_ms: f64,
}

/// Aggregate result for a preprocessed batch.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchResult {
    pub images: Vec<ImageResult>,
    pub total_ms: f64,
    pub mpix_per_sec: f64,
    pub threads_used: usize,
}

/// Computes a deterministic FNV-1a 64-bit checksum over ordered tiles.
pub fn checksum_tiles(tiles: &[Tile]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let prime: u64 = 0x0100_0000_01b3;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(prime);
        }
    };

    for tile in tiles {
        mix(&tile.id.to_le_bytes());
        mix(&tile.x.to_le_bytes());
        mix(&tile.y.to_le_bytes());
        mix(&tile.w.to_le_bytes());
        mix(&tile.h.to_le_bytes());
        mix(&tile.valid_w.to_le_bytes());
        mix(&tile.valid_h.to_le_bytes());
        for &v in &tile.data {
            let bits = if v == 0.0 {
                0.0_f32.to_bits()
            } else {
                v.to_bits()
            };
            mix(&bits.to_le_bytes());
        }
    }
    hash
}

fn validate_config(config: &PipelineConfig) -> Result<()> {
    if let Some(w) = config.resize_w {
        validate_dimensions(w, 1)?;
    }
    if let Some(h) = config.resize_h {
        validate_dimensions(1, h)?;
    }
    validate_tile_spec(&config.tile_spec)?;
    validate_norm_params(&config.norm_mean, &config.norm_std)?;
    Ok(())
}

/// Processes a single image using caller-supplied reusable scratch buffers.
pub fn process_image(
    index: usize,
    image: &ImageBuffer,
    config: &PipelineConfig,
    scratch: &mut ScratchBuffers,
) -> Result<ImageResult> {
    validate_config(config)?;
    let start = Instant::now();

    to_linear_into(image, &mut scratch.linear)?;

    let dst_w = config.resize_w.unwrap_or(image.width());
    let dst_h = config.resize_h.unwrap_or(image.height());
    let shape = ResizeShape {
        src_w: image.width(),
        src_h: image.height(),
        channels: image.channels(),
        dst_w,
        dst_h,
    };
    resize_antialiased_with_scratch(
        &scratch.linear,
        shape,
        &mut scratch.resize_tmp,
        &mut scratch.resized,
    )?;

    normalize_in_place(
        &mut scratch.resized,
        image.channels(),
        &config.norm_mean,
        &config.norm_std,
    )?;

    let (stats, kl_threshold) = match config.calibration {
        CalibrationMethod::MinMax => (calibrate_minmax(&scratch.resized, image.channels())?, None),
        CalibrationMethod::KlDivergence => {
            let (st, th) = calibrate_kl_divergence(&scratch.resized, image.channels())?;
            (st, Some(th))
        }
    };

    let (mut tiles, gap_warning) = extract_tiles(
        &scratch.resized,
        dst_w,
        dst_h,
        image.channels(),
        &config.tile_spec,
    )?;
    tiles.sort_unstable_by_key(|t| t.id);
    let tile_count = tiles.len();
    let checksum_fnv64 = checksum_tiles(&tiles);
    if !config.include_tiles {
        tiles.clear();
        tiles.shrink_to_fit();
    }

    Ok(ImageResult {
        index,
        width: dst_w,
        height: dst_h,
        channels: image.channels(),
        tile_count,
        gap_warning,
        stats,
        kl_threshold,
        checksum_fnv64,
        tiles,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Processes a batch of images on a single thread with scratch buffer reuse.
pub fn process_batch_single(
    images: &[ImageBuffer],
    config: &PipelineConfig,
) -> Result<BatchResult> {
    validate_config(config)?;
    let start = Instant::now();
    let mut scratch = ScratchBuffers::default();
    let mut results = Vec::with_capacity(images.len());
    let mut total_pixels: u64 = 0;

    for (idx, img) in images.iter().enumerate() {
        total_pixels =
            total_pixels.saturating_add(u64::from(img.width()) * u64::from(img.height()));
        results.push(process_image(idx, img, config, &mut scratch)?);
    }

    let total_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mpix_per_sec = if total_ms > 0.0 {
        (total_pixels as f64 / 1_000_000.0) / (total_ms / 1000.0)
    } else {
        0.0
    };
    Ok(BatchResult {
        images: results,
        total_ms,
        mpix_per_sec,
        threads_used: 1,
    })
}

