use crate::types::{
    ColorSpace, ImageBuffer, LeafMdError, PixelData, Result, TileSpec, MAX_PIXELS,
    MAX_TILES_PER_IMAGE,
};

/// Validates that image width and height are non-zero.
pub fn validate_dimensions(width: u32, height: u32) -> Result<()> {
    if width == 0 {
        return Err(LeafMdError::ZeroDimension("width"));
    }
    if height == 0 {
        return Err(LeafMdError::ZeroDimension("height"));
    }
    Ok(())
}

/// Validates that channel count is one of `{1, 3, 4}`.
pub fn validate_channels(channels: u8) -> Result<()> {
    match channels {
        1 | 3 | 4 => Ok(()),
        other => Err(LeafMdError::UnsupportedChannels(other)),
    }
}

/// Computes `width * height * channels` with overflow and `MAX_PIXELS` bounds checks.
pub fn checked_buffer_len(width: u32, height: u32, channels: u8) -> Result<usize> {
    validate_dimensions(width, height)?;
    validate_channels(channels)?;
    let w = usize::try_from(width).map_err(|_| LeafMdError::DimensionOverflow)?;
    let h = usize::try_from(height).map_err(|_| LeafMdError::DimensionOverflow)?;
    let c = usize::from(channels);
    let total = w
        .checked_mul(h)
        .and_then(|wh| wh.checked_mul(c))
        .ok_or(LeafMdError::DimensionOverflow)?;
    if total > MAX_PIXELS {
        return Err(LeafMdError::BufferTooLarge {
            got: total,
            max: MAX_PIXELS,
        });
    }
    Ok(total)
}

/// Validates that every float in `values` is finite (not NaN or Inf).
pub fn validate_finite(values: &[f32], context: &'static str) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(LeafMdError::NonFiniteValue(context));
    }
    Ok(())
}

/// Validates an [`ImageBuffer`] against dimension, channel, size, and finiteness invariants.
pub fn validate_image(image: &ImageBuffer) -> Result<()> {
    let expected = checked_buffer_len(image.width, image.height, image.channels)?;
    let got = image.data.len();
    if got != expected {
        return Err(LeafMdError::LengthMismatch { expected, got });
    }
    if let PixelData::F32(ref buf) = image.data {
        validate_finite(buf, "image buffer")?;
    }
    Ok(())
}

/// Validates channel normalization mean and standard deviation parameters.
pub fn validate_norm_params(mean: &[f32; 3], std: &[f32; 3]) -> Result<()> {
    validate_finite(mean, "normalization mean")?;
    validate_finite(std, "normalization std")?;
    if std.iter().any(|&s| s < 0.0) {
        return Err(LeafMdError::InvalidNormalization(
            "std entries must be non-negative",
        ));
    }
    Ok(())
}

/// Validates tile dimensions and strides are strictly positive.
pub fn validate_tile_spec(spec: &TileSpec) -> Result<()> {
    if spec.tile_w == 0 {
        return Err(LeafMdError::InvalidTileSpec("tile_w must be > 0"));
    }
    if spec.tile_h == 0 {
        return Err(LeafMdError::InvalidTileSpec("tile_h must be > 0"));
    }
    if spec.stride_x == 0 {
        return Err(LeafMdError::InvalidTileSpec("stride_x must be > 0"));
    }
    if spec.stride_y == 0 {
        return Err(LeafMdError::InvalidTileSpec("stride_y must be > 0"));
    }
    Ok(())
}

/// Returns `true` when tile stride exceeds tile dimensions, leaving uncovered gaps.
pub fn has_stride_gap(spec: &TileSpec) -> bool {
    spec.stride_x > spec.tile_w || spec.stride_y > spec.tile_h
}

/// Computes `(nx, ny)` tile grid dimensions and verifies tile and output bounds.
pub fn checked_tile_grid(
    width: u32,
    height: u32,
    channels: u8,
    spec: &TileSpec,
) -> Result<(u32, u32)> {
    validate_dimensions(width, height)?;
    validate_channels(channels)?;
    validate_tile_spec(spec)?;

    let nx = if width <= spec.tile_w {
        1
    } else {
        (width - spec.tile_w)
            .div_ceil(spec.stride_x)
            .checked_add(1)
            .ok_or(LeafMdError::DimensionOverflow)?
    };
    let ny = if height <= spec.tile_h {
        1
    } else {
        (height - spec.tile_h)
            .div_ceil(spec.stride_y)
            .checked_add(1)
            .ok_or(LeafMdError::DimensionOverflow)?
    };

    let tile_count = usize::try_from(nx)
        .ok()
        .and_then(|x| usize::try_from(ny).ok().and_then(|y| x.checked_mul(y)))
        .ok_or(LeafMdError::DimensionOverflow)?;
    if tile_count > MAX_TILES_PER_IMAGE {
        return Err(LeafMdError::TooManyTiles {
            got: tile_count,
            max: MAX_TILES_PER_IMAGE,
        });
    }

    let tile_elems = usize::try_from(spec.tile_w)
        .ok()
        .and_then(|tw| {
            usize::try_from(spec.tile_h)
                .ok()
                .and_then(|th| tw.checked_mul(th))
        })
        .and_then(|area| area.checked_mul(usize::from(channels)))
        .ok_or(LeafMdError::DimensionOverflow)?;
    let total_elems = tile_count
        .checked_mul(tile_elems)
        .ok_or(LeafMdError::DimensionOverflow)?;
    if total_elems > MAX_PIXELS {
        return Err(LeafMdError::BufferTooLarge {
            got: total_elems,
            max: MAX_PIXELS,
        });
    }

    Ok((nx, ny))
}

impl ImageBuffer {
    /// Constructs a validated `u8` image buffer.
    pub fn from_u8(
        width: u32,
        height: u32,
        channels: u8,
        color_space: ColorSpace,
        data: Vec<u8>,
    ) -> Result<Self> {
        let img = Self {
            width,
            height,
            channels,
            color_space,
            data: PixelData::U8(data),
        };
        validate_image(&img)?;
        Ok(img)
    }

    /// Constructs a validated finite `f32` image buffer.
    pub fn from_f32(
        width: u32,
        height: u32,
        channels: u8,
        color_space: ColorSpace,
        data: Vec<f32>,
    ) -> Result<Self> {
        let img = Self {
            width,
            height,
            channels,
            color_space,
            data: PixelData::F32(data),
        };
        validate_image(&img)?;
        Ok(img)
    }
}
