use crate::types::{ColorSpace, ImageBuffer, LeafMdError, Result};
use crate::validate::{checked_buffer_len, validate_finite, validate_image};

#[derive(Clone, Copy)]
struct LinearTap {
    i0: usize,
    i1: usize,
    weight: f32,
}

struct BoxSpan {
    start: usize,
    len: usize,
}

struct BoxTable {
    spans: Vec<BoxSpan>,
    indices: Vec<usize>,
    weights: Vec<f64>,
}

fn build_linear_table(in_len: u32, out_len: u32) -> Vec<LinearTap> {
    let in_f = f64::from(in_len);
    let out_f = f64::from(out_len);
    let max_idx = (in_len - 1) as f64;
    let ratio = in_f / out_f;
    let mut table = Vec::with_capacity(out_len as usize);

    for i in 0..out_len {
        let coord = ((f64::from(i) + 0.5) * ratio - 0.5).clamp(0.0, max_idx);
        let i0 = coord.floor() as usize;
        let i1 = (i0 + 1).min(in_len as usize - 1);
        let weight = (coord - i0 as f64) as f32;
        table.push(LinearTap { i0, i1, weight });
    }
    table
}

fn build_box_table(in_len: u32, out_len: u32) -> BoxTable {
    let scale = f64::from(in_len) / f64::from(out_len);
    let max_in = in_len as usize;
    let mut spans = Vec::with_capacity(out_len as usize);
    let mut indices = Vec::new();
    let mut weights = Vec::new();

    for i in 0..out_len {
        let range_start = f64::from(i) * scale;
        let range_end = f64::from(i + 1) * scale;
        let lo = range_start.floor() as usize;
        let hi = (range_end.ceil() as usize).min(max_in);
        let span_start = indices.len();
        let mut w_sum = 0.0_f64;

        for src_i in lo..hi {
            let left = (src_i as f64).max(range_start);
            let right = ((src_i + 1) as f64).min(range_end);
            let overlap = (right - left).max(0.0);
            if overlap > 0.0 {
                indices.push(src_i);
                weights.push(overlap);
                w_sum += overlap;
            }
        }

        if w_sum > 0.0 {
            let inv = 1.0 / w_sum;
            for w in &mut weights[span_start..] {
                *w *= inv;
            }
        }
        spans.push(BoxSpan {
            start: span_start,
            len: indices.len() - span_start,
        });
    }

    BoxTable {
        spans,
        indices,
        weights,
    }
}

fn resample_horizontal(
    src: &[f32],
    src_w: u32,
    height: u32,
    channels: usize,
    dst_w: u32,
    out: &mut Vec<f32>,
) {
    out.clear();
    if src_w == dst_w {
        out.extend_from_slice(src);
        return;
    }

    let h = height as usize;
    let sw = src_w as usize;
    let dw = dst_w as usize;
    out.resize(dw * h * channels, 0.0);

    if dst_w < src_w {
        let table = build_box_table(src_w, dst_w);
        for y in 0..h {
            let src_row = &src[y * sw * channels..(y + 1) * sw * channels];
            let dst_row = &mut out[y * dw * channels..(y + 1) * dw * channels];
            for (ox, span) in table.spans.iter().enumerate() {
                let dst_px = &mut dst_row[ox * channels..(ox + 1) * channels];
                for c in 0..channels {
                    let mut acc = 0.0_f64;
                    for k in 0..span.len {
                        let idx = table.indices[span.start + k];
                        let w = table.weights[span.start + k];
                        acc += f64::from(src_row[idx * channels + c]) * w;
                    }
                    dst_px[c] = acc as f32;
                }
            }
        }
    } else {
        let table = build_linear_table(src_w, dst_w);
        for y in 0..h {
            let src_row = &src[y * sw * channels..(y + 1) * sw * channels];
            let dst_row = &mut out[y * dw * channels..(y + 1) * dw * channels];
            for (ox, tap) in table.iter().enumerate() {
                let inv = 1.0 - tap.weight;
                let dst_px = &mut dst_row[ox * channels..(ox + 1) * channels];
                let p0 = &src_row[tap.i0 * channels..(tap.i0 + 1) * channels];
                let p1 = &src_row[tap.i1 * channels..(tap.i1 + 1) * channels];
                for c in 0..channels {
                    dst_px[c] = inv * p0[c] + tap.weight * p1[c];
                }
            }
        }
    }
}

fn resample_vertical(
    src: &[f32],
    width: u32,
    src_h: u32,
    channels: usize,
    dst_h: u32,
    out: &mut Vec<f32>,
) {
    out.clear();
    if src_h == dst_h {
        out.extend_from_slice(src);
        return;
    }

    let row_elems = width as usize * channels;
    let dh = dst_h as usize;
    out.resize(row_elems * dh, 0.0);

    if dst_h < src_h {
        let table = build_box_table(src_h, dst_h);
        let mut row_acc = vec![0.0_f64; row_elems];
        for (oy, span) in table.spans.iter().enumerate() {
            row_acc.fill(0.0);
            for k in 0..span.len {
                let sy = table.indices[span.start + k];
                let w = table.weights[span.start + k];
                let src_row = &src[sy * row_elems..(sy + 1) * row_elems];
                for (d, &s) in row_acc.iter_mut().zip(src_row.iter()) {
                    *d += f64::from(s) * w;
                }
            }
            let dst_row = &mut out[oy * row_elems..(oy + 1) * row_elems];
            for (d, &a) in dst_row.iter_mut().zip(row_acc.iter()) {
                *d = a as f32;
            }
        }
    } else {
        let table = build_linear_table(src_h, dst_h);
        for (oy, tap) in table.iter().enumerate() {
            let inv = 1.0 - tap.weight;
            let dst_row = &mut out[oy * row_elems..(oy + 1) * row_elems];
            let r0 = &src[tap.i0 * row_elems..(tap.i0 + 1) * row_elems];
            let r1 = &src[tap.i1 * row_elems..(tap.i1 + 1) * row_elems];
            for ((d, &a), &b) in dst_row.iter_mut().zip(r0.iter()).zip(r1.iter()) {
                *d = inv * a + tap.weight * b;
            }
        }
    }
}

/// Resizes an interleaved `f32` image using center-aligned bilinear interpolation.
pub fn resize_bilinear(
    src: &[f32],
    src_w: u32,
    src_h: u32,
    channels: u8,
    dst_w: u32,
    dst_h: u32,
    out: &mut Vec<f32>,
) -> Result<()> {
    let expected = checked_buffer_len(src_w, src_h, channels)?;
    let dst_len = checked_buffer_len(dst_w, dst_h, channels)?;
    if src.len() != expected {
        return Err(LeafMdError::LengthMismatch {
            expected,
            got: src.len(),
        });
    }
    validate_finite(src, "resize input")?;

    out.clear();
    if src_w == dst_w && src_h == dst_h {
        out.extend_from_slice(src);
        return Ok(());
    }

    let c = usize::from(channels);
    let sw = src_w as usize;
    let dw = dst_w as usize;
    let x_table = build_linear_table(src_w, dst_w);
    let y_table = build_linear_table(src_h, dst_h);
    out.resize(dst_len, 0.0);

    for (oy, yt) in y_table.iter().enumerate() {
        let dy0 = 1.0 - yt.weight;
        let dy1 = yt.weight;
        let row0 = &src[yt.i0 * sw * c..(yt.i0 + 1) * sw * c];
        let row1 = &src[yt.i1 * sw * c..(yt.i1 + 1) * sw * c];
        let dst_row = &mut out[oy * dw * c..(oy + 1) * dw * c];

        for (ox, xt) in x_table.iter().enumerate() {
            let dx0 = 1.0 - xt.weight;
            let dx1 = xt.weight;
            let w00 = dx0 * dy0;
            let w10 = dx1 * dy0;
            let w01 = dx0 * dy1;
            let w11 = dx1 * dy1;

            let p00 = &row0[xt.i0 * c..(xt.i0 + 1) * c];
            let p10 = &row0[xt.i1 * c..(xt.i1 + 1) * c];
            let p01 = &row1[xt.i0 * c..(xt.i0 + 1) * c];
            let p11 = &row1[xt.i1 * c..(xt.i1 + 1) * c];
            let dst_px = &mut dst_row[ox * c..(ox + 1) * c];

            for ch in 0..c {
                dst_px[ch] = w00 * p00[ch] + w10 * p10[ch] + w01 * p01[ch] + w11 * p11[ch];
            }
        }
    }

    validate_finite(out, "resize output")?;
    Ok(())
}

/// Geometry parameters for resizing interleaved image buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResizeShape {
    pub src_w: u32,
    pub src_h: u32,
    pub channels: u8,
    pub dst_w: u32,
    pub dst_h: u32,
}

/// Resizes an interleaved `f32` image using separable box downsampling and bilinear upsampling.
pub fn resize_antialiased_with_scratch(
    src: &[f32],
    shape: ResizeShape,
    scratch: &mut Vec<f32>,
    out: &mut Vec<f32>,
) -> Result<()> {
    let ResizeShape {
        src_w,
        src_h,
        channels,
        dst_w,
        dst_h,
    } = shape;
    let expected = checked_buffer_len(src_w, src_h, channels)?;
    let _dst_len = checked_buffer_len(dst_w, dst_h, channels)?;
    if src.len() != expected {
        return Err(LeafMdError::LengthMismatch {
            expected,
            got: src.len(),
        });
    }
    validate_finite(src, "resize input")?;

    if src_w == dst_w && src_h == dst_h {
        out.clear();
        out.extend_from_slice(src);
        return Ok(());
    }

    let c = usize::from(channels);
    if src_w == dst_w {
        resample_vertical(src, src_w, src_h, c, dst_h, out);
    } else if src_h == dst_h {
        resample_horizontal(src, src_w, src_h, c, dst_w, out);
    } else {
        let h_first_area = u64::from(dst_w) * u64::from(src_h);
        let v_first_area = u64::from(src_w) * u64::from(dst_h);
        if h_first_area <= v_first_area {
            let _mid_len = checked_buffer_len(dst_w, src_h, channels)?;
            resample_horizontal(src, src_w, src_h, c, dst_w, scratch);
            resample_vertical(scratch, dst_w, src_h, c, dst_h, out);
        } else {
            let _mid_len = checked_buffer_len(src_w, dst_h, channels)?;
            resample_vertical(src, src_w, src_h, c, dst_h, scratch);
            resample_horizontal(scratch, src_w, dst_h, c, dst_w, out);
        }
    }

    validate_finite(out, "resize output")?;
    Ok(())
}

/// Convenience wrapper for [`resize_antialiased_with_scratch`] without caller-managed scratch.
pub fn resize_antialiased(
    src: &[f32],
    src_w: u32,
    src_h: u32,
    channels: u8,
    dst_w: u32,
    dst_h: u32,
    out: &mut Vec<f32>,
) -> Result<()> {
    let mut scratch = Vec::new();
    let shape = ResizeShape {
        src_w,
        src_h,
        channels,
        dst_w,
        dst_h,
    };
    resize_antialiased_with_scratch(src, shape, &mut scratch, out)
}

/// Resizes an `f32` [`ImageBuffer`] using anti-aliased separable resampling.
pub fn resize_image(image: &ImageBuffer, dst_w: u32, dst_h: u32) -> Result<ImageBuffer> {
    validate_image(image)?;
    let src = image
        .as_f32()
        .ok_or(LeafMdError::InvalidColorSpace("resize requires f32 image"))?;
    let mut out = Vec::new();
    resize_antialiased(
        src,
        image.width(),
        image.height(),
        image.channels(),
        dst_w,
        dst_h,
        &mut out,
    )?;
    ImageBuffer::from_f32(dst_w, dst_h, image.channels(), image.color_space(), out)
}

/// Keeps helper visible for callers verifying linear RGB resize invariants.
pub fn resize_linear_image(image: &ImageBuffer, dst_w: u32, dst_h: u32) -> Result<ImageBuffer> {
    if image.color_space() != ColorSpace::LinearRgb {
        return Err(LeafMdError::InvalidColorSpace("expected LinearRgb image"));
    }
    resize_image(image, dst_w, dst_h)
}
