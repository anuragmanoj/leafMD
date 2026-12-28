use crate::types::{LeafMdError, PadMode, Result, Tile, TileSpec};
use crate::validate::{checked_buffer_len, checked_tile_grid, has_stride_gap, validate_finite};

/// Maps a potentially out-of-bounds signed pixel coordinate according to `mode`.
///
/// Returns `None` for out-of-bounds indices under [`PadMode::Zero`].
/// Falls back to clamping when `len <= 1` under [`PadMode::Reflect`].
pub fn map_coord(idx: i64, len: i64, mode: PadMode) -> Option<usize> {
    if len <= 0 {
        return None;
    }
    match mode {
        PadMode::Zero => {
            if idx < 0 || idx >= len {
                None
            } else {
                Some(idx as usize)
            }
        }
        PadMode::Clamp => Some(idx.clamp(0, len - 1) as usize),
        PadMode::Reflect => {
            if len == 1 {
                Some(0)
            } else if let Some(period) = len.checked_sub(1).and_then(|d| d.checked_mul(2)) {
                let rem = idx.rem_euclid(period);
                let mapped = if rem >= len { period - rem } else { rem };
                Some(mapped as usize)
            } else {
                Some(idx.clamp(0, len - 1) as usize)
            }
        }
    }
}

/// Extracts row-major overlap tiles from an interleaved `f32` image buffer.
///
/// Returns `(tiles, gap_warning)` where `gap_warning` is `true` when `stride > tile`.
pub fn extract_tiles(
    src: &[f32],
    width: u32,
    height: u32,
    channels: u8,
    spec: &TileSpec,
) -> Result<(Vec<Tile>, bool)> {
    let expected = checked_buffer_len(width, height, channels)?;
    if src.len() != expected {
        return Err(LeafMdError::LengthMismatch {
            expected,
            got: src.len(),
        });
    }
    validate_finite(src, "tiler input")?;

    let (nx, ny) = checked_tile_grid(width, height, channels, spec)?;
    let gap_warning = has_stride_gap(spec);
    let c = usize::from(channels);
    let w_usize = width as usize;
    let tw = spec.tile_w as usize;
    let th = spec.tile_h as usize;
    let tile_elems = tw * th * c;
    let total_tiles = (nx as usize) * (ny as usize);
    let mut tiles = Vec::with_capacity(total_tiles);
    let mut x_map = Vec::with_capacity(tw);

    for ty in 0..ny {
        let origin_y = ty
            .checked_mul(spec.stride_y)
            .ok_or(LeafMdError::DimensionOverflow)?;
        let valid_h = height.saturating_sub(origin_y).min(spec.tile_h);

        for tx in 0..nx {
            let origin_x = tx
                .checked_mul(spec.stride_x)
                .ok_or(LeafMdError::DimensionOverflow)?;
            let valid_w = width.saturating_sub(origin_x).min(spec.tile_w);
            let id = ty
                .checked_mul(nx)
                .and_then(|base| base.checked_add(tx))
                .ok_or(LeafMdError::DimensionOverflow)?;

            x_map.clear();
            for lx in 0..spec.tile_w {
                let gx = i64::from(origin_x) + i64::from(lx);
                x_map.push(map_coord(gx, i64::from(width), spec.pad_mode));
            }

            let mut data = vec![0.0_f32; tile_elems];
            let fully_inside_x = origin_x.saturating_add(spec.tile_w) <= width;

            for ly in 0..spec.tile_h {
                let gy = i64::from(origin_y) + i64::from(ly);
                let Some(sy) = map_coord(gy, i64::from(height), spec.pad_mode) else {
                    continue;
                };
                let src_row = &src[sy * w_usize * c..(sy + 1) * w_usize * c];
                let dst_row = &mut data[ly as usize * tw * c..(ly as usize + 1) * tw * c];

                if fully_inside_x {
                    let start = origin_x as usize * c;
                    let end = start + tw * c;
                    dst_row.copy_from_slice(&src_row[start..end]);
                } else {
                    for (lx, maybe_sx) in x_map.iter().enumerate() {
                        if let Some(sx) = *maybe_sx {
                            let s_off = sx * c;
                            let d_off = lx * c;
                            dst_row[d_off..d_off + c].copy_from_slice(&src_row[s_off..s_off + c]);
                        }
                    }
                }
            }

            tiles.push(Tile {
                id,
                x: origin_x,
                y: origin_y,
                w: spec.tile_w,
                h: spec.tile_h,
                valid_w,
                valid_h,
                data,
            });
        }
    }

    Ok((tiles, gap_warning))
}
