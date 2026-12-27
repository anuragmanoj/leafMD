use leafmd::{
    checked_buffer_len, checked_tile_grid, validate_norm_params, validate_tile_spec, ColorSpace,
    ImageBuffer, LeafMdError, PadMode, TileSpec, MAX_PIXELS,
};

#[test]
fn rejects_zero_dimensions_and_bad_channels() {
    assert_eq!(
        checked_buffer_len(0, 10, 3),
        Err(LeafMdError::ZeroDimension("width"))
    );
    assert_eq!(
        checked_buffer_len(10, 0, 3),
        Err(LeafMdError::ZeroDimension("height"))
    );
    assert_eq!(
        checked_buffer_len(4, 4, 2),
        Err(LeafMdError::UnsupportedChannels(2))
    );
    assert_eq!(checked_buffer_len(4, 4, 1), Ok(16));
    assert_eq!(checked_buffer_len(4, 4, 3), Ok(48));
    assert_eq!(checked_buffer_len(4, 4, 4), Ok(64));
}

#[test]
fn detects_overflow_and_oversized_buffers() {
    assert_eq!(
        checked_buffer_len(u32::MAX, u32::MAX, 4),
        Err(LeafMdError::DimensionOverflow)
    );
    let err = checked_buffer_len(8192, 8192, 3).unwrap_err();
    assert_eq!(
        err,
        LeafMdError::BufferTooLarge {
            got: 8192 * 8192 * 3,
            max: MAX_PIXELS
        }
    );
}

#[test]
fn validates_image_length_and_finiteness() {
    let ok = ImageBuffer::from_u8(2, 2, 3, ColorSpace::Srgb, vec![0; 12]);
    assert!(ok.is_ok());

    let mismatch = ImageBuffer::from_u8(2, 2, 3, ColorSpace::Srgb, vec![0; 11]);
    assert_eq!(
        mismatch,
        Err(LeafMdError::LengthMismatch {
            expected: 12,
            got: 11
        })
    );

    let nan_img = ImageBuffer::from_f32(1, 1, 1, ColorSpace::LinearRgb, vec![f32::NAN]);
    assert_eq!(nan_img, Err(LeafMdError::NonFiniteValue("image buffer")));

    let inf_img = ImageBuffer::from_f32(1, 1, 1, ColorSpace::LinearRgb, vec![f32::INFINITY]);
    assert_eq!(inf_img, Err(LeafMdError::NonFiniteValue("image buffer")));
}

#[test]
fn validates_norm_params_and_tile_specs() {
    assert!(validate_norm_params(&[0.0; 3], &[0.0, 1.0, 2.0]).is_ok());
    assert!(validate_norm_params(&[0.0; 3], &[-0.1, 1.0, 1.0]).is_err());
    assert!(validate_norm_params(&[f32::NAN, 0.0, 0.0], &[1.0; 3]).is_err());

    let bad_spec = TileSpec {
        tile_w: 0,
        tile_h: 4,
        stride_x: 2,
        stride_y: 2,
        pad_mode: PadMode::Reflect,
    };
    assert!(validate_tile_spec(&bad_spec).is_err());

    let spec = TileSpec {
        tile_w: 256,
        tile_h: 256,
        stride_x: 128,
        stride_y: 128,
        pad_mode: PadMode::Zero,
    };
    assert_eq!(checked_tile_grid(100, 300, 3, &spec), Ok((1, 2)));
}

#[test]
fn rejects_excessive_tile_grid_output() {
    let spec = TileSpec {
        tile_w: 256,
        tile_h: 256,
        stride_x: 1,
        stride_y: 1,
        pad_mode: PadMode::Clamp,
    };
    assert!(checked_tile_grid(512, 512, 3, &spec).is_err());
}
