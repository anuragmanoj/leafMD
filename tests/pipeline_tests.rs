use leafmd::{
    process_batch, process_batch_single, CalibrationMethod, ColorSpace, ImageBuffer, PadMode,
    PipelineConfig, TileSpec,
};

fn make_batch(count: usize, width: u32, height: u32) -> Vec<ImageBuffer> {
    (0..count)
        .map(|i| {
            let mut data = Vec::with_capacity((width * height * 3) as usize);
            for y in 0..height {
                for x in 0..width {
                    let base = ((i as u32 * 37) + x * 13 + y * 29) & 255;
                    data.push(base as u8);
                    data.push(((base.wrapping_mul(3) + 17) & 255) as u8);
                    data.push(((base.wrapping_mul(5) + 91) & 255) as u8);
                }
            }
            ImageBuffer::from_u8(width, height, 3, ColorSpace::Srgb, data).expect("valid image")
        })
        .collect()
}

#[test]
fn single_and_multi_thread_batches_are_bit_exact() {
    let images = make_batch(8, 32, 24);
    let base = PipelineConfig {
        resize_w: Some(20),
        resize_h: Some(16),
        tile_spec: TileSpec {
            tile_w: 8,
            tile_h: 8,
            stride_x: 6,
            stride_y: 6,
            pad_mode: PadMode::Reflect,
        },
        norm_mean: [0.485, 0.456, 0.406],
        norm_std: [0.229, 0.224, 0.225],
        calibration: CalibrationMethod::KlDivergence,
        threads: 1,
        include_tiles: true,
    };

    let single = process_batch_single(&images, &base).expect("single ok");
    let mut multi_cfg = base;
    multi_cfg.threads = 4;
    let multi = process_batch(&images, &multi_cfg).expect("multi ok");

    assert_eq!(single.images.len(), multi.images.len());
    assert!(multi.threads_used >= 2);

    for (a, b) in single.images.iter().zip(multi.images.iter()) {
        assert_eq!(a.index, b.index);
        assert_eq!(a.checksum_fnv64, b.checksum_fnv64);
        assert_eq!(a.stats, b.stats);
        assert_eq!(a.kl_threshold, b.kl_threshold);
        assert_eq!(a.tiles.len(), b.tiles.len());
        for (ta, tb) in a.tiles.iter().zip(b.tiles.iter()) {
            assert_eq!(ta.id, tb.id);
            let ba: Vec<u32> = ta.data.iter().map(|v| v.to_bits()).collect();
            let bb: Vec<u32> = tb.data.iter().map(|v| v.to_bits()).collect();
            assert_eq!(ba, bb);
        }
    }
}

#[test]
fn empty_batch_and_minmax_omit_tiles_mode_work() {
    let cfg = PipelineConfig {
        resize_w: None,
        resize_h: None,
        tile_spec: TileSpec {
            tile_w: 8,
            tile_h: 8,
            stride_x: 8,
            stride_y: 8,
            pad_mode: PadMode::Zero,
        },
        norm_mean: [0.0; 3],
        norm_std: [1.0; 3],
        calibration: CalibrationMethod::MinMax,
        threads: 0,
        include_tiles: false,
    };

    let empty = process_batch(&[], &cfg).expect("empty ok");
    assert!(empty.images.is_empty());

    let images = make_batch(3, 16, 16);
    let res = process_batch(&images, &cfg).expect("batch ok");
    assert_eq!(res.images.len(), 3);
    for img in &res.images {
        assert_eq!(img.tile_count, 4);
        assert!(img.tiles.is_empty());
        assert!(img.kl_threshold.is_none());
    }
}
