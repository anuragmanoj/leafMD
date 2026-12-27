use leafmd::{extract_tiles, map_coord, PadMode, TileSpec};

#[test]
fn reflect_on_unit_length_matches_clamp() {
    for idx in -5..=5 {
        assert_eq!(
            map_coord(idx, 1, PadMode::Reflect),
            map_coord(idx, 1, PadMode::Clamp)
        );
        assert_eq!(map_coord(idx, 1, PadMode::Reflect), Some(0));
    }

    assert_eq!(map_coord(-1, 3, PadMode::Reflect), Some(1));
    assert_eq!(map_coord(3, 3, PadMode::Reflect), Some(1));
    assert_eq!(map_coord(4, 3, PadMode::Reflect), Some(0));
    assert_eq!(map_coord(-1, 3, PadMode::Zero), None);
    assert_eq!(map_coord(3, 3, PadMode::Clamp), Some(2));
}

#[test]
fn tile_larger_than_image_pads_under_all_modes() {
    let img = vec![1.0_f32, 2.0, 3.0, 4.0]; // 2x2 grayscale
    for mode in [PadMode::Zero, PadMode::Clamp, PadMode::Reflect] {
        let spec = TileSpec {
            tile_w: 4,
            tile_h: 4,
            stride_x: 2,
            stride_y: 2,
            pad_mode: mode,
        };
        let (tiles, gap) = extract_tiles(&img, 2, 2, 1, &spec).expect("extract ok");
        assert!(!gap);
        assert_eq!(tiles.len(), 1);
        let t = &tiles[0];
        assert_eq!(t.id, 0);
        assert_eq!(t.valid_w, 2);
        assert_eq!(t.valid_h, 2);
        assert_eq!(t.data.len(), 16);
        match mode {
            PadMode::Zero => assert_eq!(t.data[2], 0.0),
            PadMode::Clamp => assert_eq!(t.data[2], 2.0),
            PadMode::Reflect => assert_eq!(t.data[2], 1.0),
        }
    }
}

#[test]
fn stride_larger_than_tile_reports_gap_warning_and_stays_safe() {
    let img = vec![10.0, 20.0, 30.0, 40.0, 50.0]; // 5x1 grayscale
    let spec = TileSpec {
        tile_w: 2,
        tile_h: 1,
        stride_x: 8,
        stride_y: 1,
        pad_mode: PadMode::Zero,
    };
    let (tiles, gap) = extract_tiles(&img, 5, 1, 1, &spec).expect("gap allowed");
    assert!(gap);
    assert_eq!(tiles.len(), 2);
    assert_eq!(tiles[0].id, 0);
    assert_eq!(tiles[0].valid_w, 2);
    assert_eq!(tiles[0].data, vec![10.0, 20.0]);
    assert_eq!(tiles[1].id, 1);
    assert_eq!(tiles[1].x, 8);
    assert_eq!(tiles[1].valid_w, 0);
    assert_eq!(tiles[1].data, vec![0.0, 0.0]);
}

#[test]
fn row_major_tile_ids_are_ordered() {
    let img: Vec<f32> = (0..16).map(|i| i as f32).collect(); // 4x4 grayscale
    let spec = TileSpec {
        tile_w: 2,
        tile_h: 2,
        stride_x: 2,
        stride_y: 2,
        pad_mode: PadMode::Clamp,
    };
    let (tiles, gap) = extract_tiles(&img, 4, 4, 1, &spec).expect("ok");
    assert!(!gap);
    let ids: Vec<u32> = tiles.iter().map(|t| t.id).collect();
    let origins: Vec<(u32, u32)> = tiles.iter().map(|t| (t.x, t.y)).collect();
    assert_eq!(ids, vec![0, 1, 2, 3]);
    assert_eq!(origins, vec![(0, 0), (2, 0), (0, 2), (2, 2)]);
    assert_eq!(tiles[3].data, vec![10.0, 11.0, 14.0, 15.0]);
}
