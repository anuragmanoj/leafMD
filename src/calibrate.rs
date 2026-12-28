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

    let mut mean64 = [0.0_f64; 3];
    let mut mean = [0.0_f32; 3];
    let mut sum_sq = [0.0_f64; 3];
    let mut hist = vec![0_u32; HIST_BINS * 3];
    let inv_n = 1.0 / px_count as f64;
    for ch in 0..active {
        mean64[ch] = sum[ch] * inv_n;
        mean[ch] = mean64[ch] as f32;
    }

    let mut bin_scales = [0.0_f64; 3];
    for ch in 0..active {
        let range = f64::from(max_v[ch]) - f64::from(min_v[ch]);
        if range > 0.0 && range.is_finite() {
            bin_scales[ch] = (HIST_BINS - 1) as f64 / range;
        }
    }

    for px in data.chunks_exact(c) {
        for ch in 0..active {
            let v = px[ch];
            let diff = f64::from(v) - mean64[ch];
            sum_sq[ch] += diff * diff;
            let bin = if bin_scales[ch] > 0.0 {
                let raw = (f64::from(v) - f64::from(min_v[ch])) * bin_scales[ch];
                raw.round().clamp(0.0, (HIST_BINS - 1) as f64) as usize
            } else {
                0
            };
            let slot = &mut hist[ch * HIST_BINS + bin];
            *slot = slot.checked_add(1).ok_or(LeafMdError::DimensionOverflow)?;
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

    // Include zero in asymmetric INT8 calibration range to avoid saturating one-sided inputs.
    let range_min = f64::from(g_min.min(0.0));
    let range_max = f64::from(g_max.max(0.0));
    let range = range_max - range_min;
    let (scale, zero_point) = if range <= 0.0 || !range.is_finite() {
        (1.0_f32, 0_i8)
    } else {
        let sc64 = range / 255.0;
        let sc = sc64 as f32;
        if sc <= 0.0 || !sc.is_finite() {
            (1.0_f32, 0_i8)
        } else {
            let zp = ((-range_min / sc64).round() - 128.0).clamp(-128.0, 127.0) as i8;
            (sc, zp)
        }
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

    // Build quantized distribution Q from the un-folded truncated histogram so tail mass
    // is properly penalized at lower cutoffs (including cutoff == QUANT_BINS).
    let mut bucket_sum = [0.0_f64; QUANT_BINS];
    let mut bucket_nz = [0_usize; QUANT_BINS];
    for (k, &count) in hist[..cutoff].iter().enumerate() {
        let val = f64::from(count);
        let b = (k * QUANT_BINS) / cutoff;
        bucket_sum[b] += val;
        if val > 0.0 {
            bucket_nz[b] += 1;
        }
    }

    let mut q_total = 0.0_f64;
    for &s in &bucket_sum {
        q_total += s;
    }
    if q_total <= 0.0 {
        return f64::INFINITY;
    }

    let inv_q_total = 1.0 / q_total;
    let mut q_smooth = [0.0_f64; KL_BINS];
    let mut q_norm = 0.0_f64;
    for k in 0..cutoff {
        let b = (k * QUANT_BINS) / cutoff;
        let qk = if bucket_nz[b] > 0 && hist[k] > 0 {
            let qk_raw = bucket_sum[b] / bucket_nz[b] as f64;
            (qk_raw * inv_q_total).max(KL_EPS)
        } else {
            KL_EPS
        };
        q_smooth[k] = qk;
        q_norm += qk;
    }

    let mut div = 0.0_f64;
    let inv_p_total = 1.0 / total;
    for (k, &pk_raw) in p[..cutoff].iter().enumerate() {
        if pk_raw <= 0.0 {
            continue;
        }
        let pk = pk_raw * inv_p_total;
        let qk = q_smooth[k] / q_norm;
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
    if max_abs <= 0.0 || !max_abs.is_finite() {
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
            let slot = &mut hist[idx];
            *slot = slot.checked_add(1).ok_or(LeafMdError::DimensionOverflow)?;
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

    let threshold = ((best_cutoff as f64 - 0.5) * (f64::from(max_abs) / KL_BINS as f64)) as f32;
    let scale = threshold / 127.0;
    stats.scale = if scale > 0.0 && scale.is_finite() {
        scale
    } else {
        1.0
    };
    stats.zero_point = 0;
    Ok((stats, threshold))
}
