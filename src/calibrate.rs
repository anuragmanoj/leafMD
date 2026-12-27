use crate::types::{CalibrationStats, LeafMdError, Result, HIST_BINS};
use crate::validate::{validate_channels, validate_finite};

/// Number of histogram bins used for KL-divergence threshold search.
pub const KL_BINS: usize = 2048;

/// Number of quantized magnitude bins used for symmetric INT8 KL calibration.
pub const QUANT_BINS: usize = 128;

const KL_EPS: f64 = 1e-12;

fn active_channels(channels: u8) -> usize {
    if channels == 1 {
        1
    } else {
        3
    }
}

/// Computes per-channel summary stats, 256-bin histograms, and asymmetric Min-Max INT8 params.
pub fn calibrate_minmax(data: &[f32], channels: u8) -> Result<CalibrationStats> {
    validate_channels(channels)?;
    if data.is_empty() {
        return Err(LeafMdError::ZeroDimension("calibration buffer"));
    }
    let c = usize::from(channels);
    if data.len() % c != 0 {
        return Err(LeafMdError::LengthMismatch {
            expected: (data.len() / c) * c,
            got: data.len(),
        });
    }
    validate_finite(data, "calibration input")?;

    let active = active_channels(channels);
    let px_count = data.len() / c;
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    let mut sum = [0.0_f64; 3];

    for px in data.chunks_exact(c) {
        for ch in 0..active {
            let v = px[ch];
            if v < min_v[ch] {
                min_v[ch] = v;
            }
            if v > max_v[ch] {
                max_v[ch] = v;
            }
            sum[ch] += f64::from(v);
        }
    }

    let mut mean = [0.0_f32; 3];
    let mut sum_sq = [0.0_f64; 3];
    let mut hist = vec![0_u32; HIST_BINS * 3];
    let inv_n = 1.0 / px_count as f64;
    for ch in 0..active {
        mean[ch] = (sum[ch] * inv_n) as f32;
    }

    let mut bin_scales = [0.0_f64; 3];
    for ch in 0..active {
        let range = f64::from(max_v[ch]) - f64::from(min_v[ch]);
        if range > f64::from(f32::EPSILON) {
            bin_scales[ch] = (HIST_BINS - 1) as f64 / range;
        }
    }

    for px in data.chunks_exact(c) {
        for ch in 0..active {
            let v = px[ch];
            let diff = f64::from(v) - f64::from(mean[ch]);
            sum_sq[ch] += diff * diff;
            let bin = if bin_scales[ch] > 0.0 {
                let raw = (f64::from(v) - f64::from(min_v[ch])) * bin_scales[ch];
                raw.round().clamp(0.0, (HIST_BINS - 1) as f64) as usize
            } else {
                0
            };
            hist[ch * HIST_BINS + bin] += 1;
        }
    }

    let mut std = [0.0_f32; 3];
    let mut g_min = min_v[0];
    let mut g_max = max_v[0];
    for ch in 0..active {
        std[ch] = (sum_sq[ch] * inv_n).sqrt() as f32;
        if min_v[ch] < g_min {
            g_min = min_v[ch];
        }
        if max_v[ch] > g_max {
            g_max = max_v[ch];
        }
    }
    for ch in active..3 {
        min_v[ch] = 0.0;
        max_v[ch] = 0.0;
    }

    let range = g_max - g_min;
    let (scale, zero_point) = if range <= f32::EPSILON || !range.is_finite() {
        (1.0_f32, 0_i8)
    } else {
        let sc = range / 255.0;
        let zp = ((-g_min / sc).round() - 128.0).clamp(-128.0, 127.0) as i8;
        (sc, zp)
    };

    Ok(CalibrationStats {
        min: min_v,
        max: max_v,
        mean,
        std,
        hist,
        scale,
        zero_point,
    })
}

fn kl_divergence_for_threshold(hist: &[u32; KL_BINS], total: f64, cutoff: usize) -> f64 {
    let mut p = [0.0_f64; KL_BINS];
    let mut tail = 0.0_f64;
    for &count in &hist[cutoff..KL_BINS] {
        tail += f64::from(count);
    }
    for (dst, &count) in p[..cutoff].iter_mut().zip(hist[..cutoff].iter()) {
        *dst = f64::from(count);
    }
    p[cutoff - 1] += tail;

    let mut bucket_sum = [0.0_f64; QUANT_BINS];
    let mut bucket_nz = [0_usize; QUANT_BINS];
    for (k, &val) in p[..cutoff].iter().enumerate() {
        let b = (k * QUANT_BINS) / cutoff;
        bucket_sum[b] += val;
        if val > 0.0 {
            bucket_nz[b] += 1;
        }
    }

    let mut div = 0.0_f64;
    let inv_total = 1.0 / total;
    for (k, &pk_raw) in p[..cutoff].iter().enumerate() {
        if pk_raw <= 0.0 {
            continue;
        }
        let b = (k * QUANT_BINS) / cutoff;
        let qk_raw = bucket_sum[b] / bucket_nz[b] as f64;
        let pk = pk_raw * inv_total;
        let qk = (qk_raw * inv_total).max(KL_EPS);
        div += pk * (pk / qk).ln();
    }
    div
}

/// Computes summary stats and TensorRT-style 2048-bin KL-divergence symmetric INT8 calibration.
///
/// Returns `(stats, threshold)` with `scale = threshold / 127.0` and `zero_point = 0`.
pub fn calibrate_kl_divergence(data: &[f32], channels: u8) -> Result<(CalibrationStats, f32)> {
    let mut stats = calibrate_minmax(data, channels)?;
    let active = active_channels(channels);
    let c = usize::from(channels);

    let mut max_abs = 0.0_f32;
    for ch in 0..active {
        max_abs = max_abs.max(stats.min[ch].abs()).max(stats.max[ch].abs());
    }
    if max_abs <= f32::EPSILON || !max_abs.is_finite() {
        stats.scale = 1.0;
        stats.zero_point = 0;
        return Ok((stats, 0.0));
    }

    let mut hist = [0_u32; KL_BINS];
    let inv_step = (KL_BINS as f64) / f64::from(max_abs);
    let mut total = 0.0_f64;
    for px in data.chunks_exact(c) {
        for &val in &px[..active] {
            let idx = (f64::from(val.abs()) * inv_step)
                .floor()
                .clamp(0.0, (KL_BINS - 1) as f64) as usize;
            hist[idx] += 1;
            total += 1.0;
        }
    }

    let mut best_cutoff = KL_BINS;
    let mut best_div = f64::INFINITY;
    for cutoff in QUANT_BINS..=KL_BINS {
        let div = kl_divergence_for_threshold(&hist, total, cutoff);
        if div < best_div {
            best_div = div;
            best_cutoff = cutoff;
        }
    }

    let threshold = (best_cutoff as f32 - 0.5) * (max_abs / KL_BINS as f32);
    let scale = (threshold / 127.0).max(f32::EPSILON);
    stats.scale = scale;
    stats.zero_point = 0;
    Ok((stats, threshold))
}
