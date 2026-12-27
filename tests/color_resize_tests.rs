use leafmd::{
    linear_rgb_to_lab, linear_to_srgb_u8, normalize_in_place, resize_antialiased,
    resize_antialiased_with_scratch, resize_bilinear, srgb_u8_to_linear, to_linear, ColorSpace,
    ImageBuffer, ResizeShape, SRGB_TO_LINEAR_LUT,
};

#[test]
fn srgb_lut_is_monotonic_accurate_and_round_trips() {
    assert_eq!(SRGB_TO_LINEAR_LUT[0], 0.0);
    assert_eq!(SRGB_TO_LINEAR_LUT[255], 1.0);
    for v in 0..255_u8 {
        assert!(SRGB_TO_LINEAR_LUT[usize::from(v)] < SRGB_TO_LINEAR_LUT[usize::from(v + 1)]);
    }
    for v in 0..=255_u8 {
        let lin = srgb_u8_to_linear(v);
        let c = f64::from(v) / 255.0;
        let expected = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
        assert!((f64::from(lin) - expected).abs() < 1e-6);
        assert_eq!(linear_to_srgb_u8(lin), v);
    }
}

#[test]
fn lab_conversion_matches_d65_black_and_white() {
    let black = linear_rgb_to_lab(0.0, 0.0, 0.0);
    assert!(black[0].abs() < 1e-4);
    let white = linear_rgb_to_lab(1.0, 1.0, 1.0);
    assert!((white[0] - 100.0).abs() < 0.01);
    assert!(white[1].abs() < 0.02);
    assert!(white[2].abs() < 0.02);
}

#[test]
fn normalization_guards_zero_sigma_and_extreme_values() {
    let mut data = vec![
        f32::MAX,
        -f32::MAX,
        0.5,
        0.9,
        -f32::MAX,
        f32::MAX,
        0.25,
        0.1,
    ];
    normalize_in_place(&mut data, 4, &[-f32::MAX, f32::MAX, 0.5], &[0.0, 0.0, 0.25])
        .expect("normalization should remain finite");
    assert_eq!(data[0], 0.0);
    assert_eq!(data[1], 0.0);
    assert_eq!(data[2], 0.0);
    assert_eq!(data[3], 0.9);
    assert_eq!(data[4], 0.0);
    assert_eq!(data[5], 0.0);
    assert!((data[6] + 1.0).abs() < 1e-6);
    assert_eq!(data[7], 0.1);
}

#[test]
fn resize_handles_1x1_constant_box_and_mixed_axes() {
    let one = vec![0.2, 0.4, 0.6];
    let mut out = Vec::new();
    resize_bilinear(&one, 1, 1, 3, 4, 4, &mut out).expect("upscale 1x1");
    assert_eq!(out.len(), 48);
    for px in out.chunks_exact(3) {
        assert_eq!(px, &[0.2, 0.4, 0.6]);
    }

    let ones = vec![1.0_f32; 1024];
    resize_antialiased(&ones, 1024, 1, 1, 1, 1, &mut out).expect("box downsample");
    assert_eq!(out.len(), 1);
    assert!((out[0] - 1.0).abs() < 1e-6);

    // Mixed axis 1x64 -> 64x1 should shrink height first without allocating 64x64.
    let col: Vec<f32> = (0..64).map(|_| 0.75_f32).collect();
    let mut scratch = Vec::new();
    let shape = ResizeShape {
        src_w: 1,
        src_h: 64,
        channels: 1,
        dst_w: 64,
        dst_h: 1,
    };
    resize_antialiased_with_scratch(&col, shape, &mut scratch, &mut out).expect("mixed resize");
    assert_eq!(out.len(), 64);
    assert!(scratch.len() <= 64);
    assert!(scratch.capacity() <= 64);
    assert!(out.iter().all(|&v| (v - 0.75).abs() < 1e-6));

    // Identity fast-path preserves linear values exactly.
    let img = ImageBuffer::from_u8(2, 2, 1, ColorSpace::Srgb, vec![0, 64, 128, 255]).unwrap();
    let lin = to_linear(&img).unwrap();
    let src = lin.as_f32().unwrap();
    resize_antialiased(src, 2, 2, 1, 2, 2, &mut out).unwrap();
    assert_eq!(out, src);
}
