use crate::types::{ColorSpace, ImageBuffer, LeafMdError, PixelData, Result, NORM_EPSILON};
use crate::validate::{validate_channels, validate_finite, validate_image, validate_norm_params};

/// Precomputed IEC 61966-2-1 sRGB `u8` to linear `f32` lookup table.
pub static SRGB_TO_LINEAR_LUT: [f32; 256] = [
    0.000000000_f32,
    0.000303527_f32,
    0.000607054_f32,
    0.000910581_f32,
    0.001214108_f32,
    0.001517635_f32,
    0.001821162_f32,
    0.002124689_f32,
    0.002428216_f32,
    0.002731743_f32,
    0.003_035_27_f32,
    0.003346536_f32,
    0.003676507_f32,
    0.004024717_f32,
    0.004391442_f32,
    0.004776953_f32,
    0.005181517_f32,
    0.005605392_f32,
    0.006048833_f32,
    0.006512091_f32,
    0.006_995_41_f32,
    0.007499032_f32,
    0.008023193_f32,
    0.008568126_f32,
    0.009134059_f32,
    0.009721217_f32,
    0.010329823_f32,
    0.010960094_f32,
    0.011612245_f32,
    0.012286488_f32,
    0.012983032_f32,
    0.013702083_f32,
    0.014443844_f32,
    0.015208514_f32,
    0.015996293_f32,
    0.016807376_f32,
    0.017641954_f32,
    0.018_500_22_f32,
    0.019382361_f32,
    0.020288563_f32,
    0.021_219_01_f32,
    0.022173885_f32,
    0.023153366_f32,
    0.024157632_f32,
    0.025_186_86_f32,
    0.026241222_f32,
    0.027320892_f32,
    0.028_426_04_f32,
    0.029556834_f32,
    0.030713444_f32,
    0.031896033_f32,
    0.033104767_f32,
    0.034339807_f32,
    0.035601315_f32,
    0.036_889_45_f32,
    0.038204372_f32,
    0.039546235_f32,
    0.040_915_2_f32,
    0.042_311_41_f32,
    0.043735029_f32,
    0.045186204_f32,
    0.046665086_f32,
    0.048171824_f32,
    0.049706566_f32,
    0.051269458_f32,
    0.052860647_f32,
    0.054480276_f32,
    0.056_128_49_f32,
    0.057_805_43_f32,
    0.059511238_f32,
    0.061246054_f32,
    0.063010018_f32,
    0.064803267_f32,
    0.066_625_94_f32,
    0.068_478_17_f32,
    0.070360096_f32,
    0.072_271_85_f32,
    0.074213568_f32,
    0.076_185_38_f32,
    0.078_187_42_f32,
    0.080_219_82_f32,
    0.082_282_71_f32,
    0.084_376_21_f32,
    0.086_500_46_f32,
    0.088_655_58_f32,
    0.090_841_71_f32,
    0.093058963_f32,
    0.095_307_47_f32,
    0.097_587_35_f32,
    0.099898728_f32,
    0.102_241_73_f32,
    0.104616484_f32,
    0.107023103_f32,
    0.109_461_71_f32,
    0.111_932_43_f32,
    0.114435374_f32,
    0.116970668_f32,
    0.119_538_43_f32,
    0.122_138_77_f32,
    0.124_771_82_f32,
    0.127_437_68_f32,
    0.130_136_47_f32,
    0.132_868_32_f32,
    0.135_633_33_f32,
    0.138_431_61_f32,
    0.141_263_29_f32,
    0.144_128_47_f32,
    0.147_027_27_f32,
    0.149_959_79_f32,
    0.152_926_15_f32,
    0.155_926_47_f32,
    0.158_960_83_f32,
    0.162_029_37_f32,
    0.165_132_2_f32,
    0.168_269_4_f32,
    0.171_441_11_f32,
    0.174_647_4_f32,
    0.177_888_42_f32,
    0.181_164_25_f32,
    0.184_474_99_f32,
    0.187_820_78_f32,
    0.191_201_69_f32,
    0.194_617_82_f32,
    0.198_069_32_f32,
    0.201_556_25_f32,
    0.205_078_74_f32,
    0.208_636_87_f32,
    0.212_230_76_f32,
    0.215_860_5_f32,
    0.219_526_2_f32,
    0.223_227_96_f32,
    0.226_965_87_f32,
    0.230_740_06_f32,
    0.234_550_58_f32,
    0.238_397_57_f32,
    0.242_281_12_f32,
    0.246_201_32_f32,
    0.250_158_28_f32,
    0.254_152_1_f32,
    0.258_182_85_f32,
    0.262_250_66_f32,
    0.266_355_6_f32,
    0.270_497_8_f32,
    0.274_677_3_f32,
    0.278_894_28_f32,
    0.283_148_74_f32,
    0.287_440_84_f32,
    0.291_770_64_f32,
    0.296_138_26_f32,
    0.300_543_79_f32,
    0.304_987_3_f32,
    0.309_468_92_f32,
    0.313_988_72_f32,
    0.318_546_77_f32,
    0.323_143_2_f32,
    0.327_778_1_f32,
    0.332_451_52_f32,
    0.337_163_63_f32,
    0.341_914_42_f32,
    0.346_704_07_f32,
    0.351_532_6_f32,
    0.356_400_13_f32,
    0.361_306_8_f32,
    0.366_252_6_f32,
    0.371_237_67_f32,
    0.376_262_13_f32,
    0.381_326_02_f32,
    0.386_429_43_f32,
    0.391_572_48_f32,
    0.396_755_22_f32,
    0.401_977_78_f32,
    0.407_240_2_f32,
    0.412_542_6_f32,
    0.417_885_07_f32,
    0.423_267_66_f32,
    0.428_690_5_f32,
    0.434_153_65_f32,
    0.439_657_18_f32,
    0.445_201_2_f32,
    0.450_785_8_f32,
    0.456_411_03_f32,
    0.462_077_f32,
    0.467_783_8_f32,
    0.473_531_48_f32,
    0.479_320_17_f32,
    0.485_149_95_f32,
    0.491_020_86_f32,
    0.496_932_98_f32,
    0.502_886_5_f32,
    0.508_881_33_f32,
    0.514_917_7_f32,
    0.520_995_56_f32,
    0.527_115_1_f32,
    0.533_276_4_f32,
    0.539_479_5_f32,
    0.545_724_45_f32,
    0.552_011_43_f32,
    0.558_340_4_f32,
    0.564_711_5_f32,
    0.571_124_85_f32,
    0.577_580_45_f32,
    0.584_078_43_f32,
    0.590_618_85_f32,
    0.597_201_76_f32,
    0.603_827_36_f32,
    0.610_495_57_f32,
    0.617_206_6_f32,
    0.623_960_4_f32,
    0.630_757_15_f32,
    0.637_596_85_f32,
    0.644_479_7_f32,
    0.651_405_63_f32,
    0.658_374_85_f32,
    0.665_387_3_f32,
    0.672_443_15_f32,
    0.679_542_5_f32,
    0.686_685_3_f32,
    0.693_871_74_f32,
    0.701_101_9_f32,
    0.708_375_75_f32,
    0.715_693_5_f32,
    0.723_055_1_f32,
    0.730_460_76_f32,
    0.737_910_4_f32,
    0.745_404_2_f32,
    0.752_942_2_f32,
    0.760_524_5_f32,
    0.768_151_16_f32,
    0.775_822_2_f32,
    0.783_537_8_f32,
    0.791_297_9_f32,
    0.799_102_7_f32,
    0.806_952_24_f32,
    0.814_846_6_f32,
    0.822_785_74_f32,
    0.830_769_9_f32,
    0.838_799_f32,
    0.846_873_2_f32,
    0.854_992_6_f32,
    0.863_157_2_f32,
    0.871_367_1_f32,
    0.879_622_4_f32,
    0.887_923_1_f32,
    0.896_269_4_f32,
    0.904_661_2_f32,
    0.913_098_63_f32,
    0.921_581_86_f32,
    0.930_110_9_f32,
    0.938_685_7_f32,
    0.947_306_5_f32,
    0.955_973_3_f32,
    0.964_686_3_f32,
    0.973_445_3_f32,
    0.982_250_6_f32,
    0.991_102_1_f32,
    1.000000000_f32,
];

/// Converts a single sRGB `u8` sample to linear RGB `f32` via table lookup.
#[inline]
pub fn srgb_u8_to_linear(value: u8) -> f32 {
    SRGB_TO_LINEAR_LUT[usize::from(value)]
}

/// Converts a normalized sRGB `f32` sample (`[0, 1]`) to linear RGB `f32`.
#[inline]
pub fn srgb_f32_to_linear(value: f32) -> f32 {
    let c = value.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a linear RGB `f32` sample to normalized sRGB `f32` (`[0, 1]`).
#[inline]
pub fn linear_to_srgb_f32(value: f32) -> f32 {
    let c = value.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts a linear RGB `f32` sample to sRGB `u8`.
#[inline]
pub fn linear_to_srgb_u8(value: f32) -> u8 {
    (linear_to_srgb_f32(value) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8
}

/// Converts a linear RGB triple (`[0, 1]`) to CIE `L*a*b*` using D65 reference white.
pub fn linear_rgb_to_lab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let x = (0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b) / 0.950_47;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = (0.019_333_9 * r + 0.119_192 * g + 0.950_304_1 * b) / 1.088_83;

    let f = |t: f32| {
        if t > 0.008_856_452 {
            t.cbrt()
        } else {
            7.787_037 * t + 16.0 / 116.0
        }
    };
    let fx = f(x.max(0.0));
    let fy = f(y.max(0.0));
    let fz = f(z.max(0.0));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Converts `image` into linear `f32` pixel values written into `out`.
///
/// For 4-channel RGBA buffers, color channels are converted while alpha is scaled to `[0, 1]`.
pub fn to_linear_into(image: &ImageBuffer, out: &mut Vec<f32>) -> Result<()> {
    validate_image(image)?;
    if image.color_space() == ColorSpace::Lab {
        return Err(LeafMdError::InvalidColorSpace(
            "cannot convert Lab directly to LinearRgb",
        ));
    }

    let c = usize::from(image.channels());
    out.clear();
    out.reserve(image.data().len());

    match (image.color_space(), image.data()) {
        (ColorSpace::Srgb, PixelData::U8(src)) => {
            if c == 4 {
                for px in src.chunks_exact(4) {
                    out.push(srgb_u8_to_linear(px[0]));
                    out.push(srgb_u8_to_linear(px[1]));
                    out.push(srgb_u8_to_linear(px[2]));
                    out.push(f32::from(px[3]) / 255.0);
                }
            } else {
                for &v in src {
                    out.push(srgb_u8_to_linear(v));
                }
            }
        }
        (ColorSpace::Srgb, PixelData::F32(src)) => {
            if c == 4 {
                for px in src.chunks_exact(4) {
                    out.push(srgb_f32_to_linear(px[0]));
                    out.push(srgb_f32_to_linear(px[1]));
                    out.push(srgb_f32_to_linear(px[2]));
                    out.push(px[3]);
                }
            } else {
                for &v in src {
                    out.push(srgb_f32_to_linear(v));
                }
            }
        }
        (ColorSpace::LinearRgb, PixelData::U8(src)) => {
            for &v in src {
                out.push(f32::from(v) / 255.0);
            }
        }
        (ColorSpace::LinearRgb, PixelData::F32(src)) => {
            out.extend_from_slice(src);
        }
        (ColorSpace::Lab, _) => unreachable!("handled above"),
    }

    validate_finite(out, "linear conversion output")?;
    Ok(())
}

/// Converts `image` into an owned linear RGB `ImageBuffer`.
pub fn to_linear(image: &ImageBuffer) -> Result<ImageBuffer> {
    let mut data = Vec::with_capacity(image.data().len());
    to_linear_into(image, &mut data)?;
    ImageBuffer::from_f32(
        image.width(),
        image.height(),
        image.channels(),
        ColorSpace::LinearRgb,
        data,
    )
}

/// Normalizes interleaved `f32` pixels in place using `y = (x - mean[c]) / std[c]`.
///
/// Channels with `std[c] <= NORM_EPSILON` safely evaluate to `0.0` instead of dividing by zero.
/// For 4-channel RGBA buffers, the alpha channel is left unchanged.
pub fn normalize_in_place(
    data: &mut [f32],
    channels: u8,
    mean: &[f32; 3],
    std: &[f32; 3],
) -> Result<()> {
    validate_channels(channels)?;
    validate_norm_params(mean, std)?;
    validate_finite(data, "normalization input")?;

    let c = usize::from(channels);
    if data.len() % c != 0 {
        return Err(LeafMdError::LengthMismatch {
            expected: (data.len() / c) * c,
            got: data.len(),
        });
    }

    let active_std = [
        std[0] > NORM_EPSILON,
        std[1] > NORM_EPSILON,
        std[2] > NORM_EPSILON,
    ];
    let inv_std = [
        if active_std[0] {
            1.0_f64 / f64::from(std[0])
        } else {
            0.0_f64
        },
        if active_std[1] {
            1.0_f64 / f64::from(std[1])
        } else {
            0.0_f64
        },
        if active_std[2] {
            1.0_f64 / f64::from(std[2])
        } else {
            0.0_f64
        },
    ];
    let mean64 = [f64::from(mean[0]), f64::from(mean[1]), f64::from(mean[2])];

    match c {
        1 => {
            if active_std[0] {
                for v in data.iter_mut() {
                    *v = ((f64::from(*v) - mean64[0]) * inv_std[0]) as f32;
                }
            } else {
                data.fill(0.0);
            }
        }
        3 | 4 => {
            for px in data.chunks_exact_mut(c) {
                for ch in 0..3 {
                    px[ch] = if active_std[ch] {
                        ((f64::from(px[ch]) - mean64[ch]) * inv_std[ch]) as f32
                    } else {
                        0.0
                    };
                }
            }
        }
        _ => unreachable!("validated above"),
    }

    validate_finite(data, "normalization output")?;
    Ok(())
}
