use std::io::Write;
use std::process::{Command, Stdio};

use leafmd::{
    calibrate_kl_divergence, calibrate_minmax, checked_buffer_len, checked_tile_grid,
    effective_threads, extract_tiles, map_coord, normalize_in_place, parse_json, resize_bilinear,
    to_json_string, JsonValue, LeafMdError, PadMode, TileSpec, MAX_WORKER_THREADS,
};

fn run_cli_bytes(payload: &[u8]) -> (Option<i32>, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_leafmd"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn leafmd");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(payload)
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait leafmd");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn variance_precision_preserved_for_adjacent_large_floats() {
    let data = [16_777_216.0_f32, 16_777_218.0_f32];
    let stats = calibrate_minmax(&data, 1).expect("calibration succeeds");
    assert_eq!(stats.std[0], 1.0);

    let rgb = [
        16_777_216.0_f32,
        -16_777_216.0_f32,
        16_777_216.0_f32,
        16_777_218.0_f32,
        -16_777_218.0_f32,
        16_777_218.0_f32,
    ];
    let rgb_stats = calibrate_minmax(&rgb, 3).expect("rgb calibration succeeds");
    assert_eq!(rgb_stats.std, [1.0, 1.0, 1.0]);
}

#[test]
fn json_depth_limit_rejects_ten_thousand_nested_containers() {
    let nested_arrays = format!("{}{}", "[".repeat(10_000), "]".repeat(10_000));
    assert!(matches!(
        parse_json(&nested_arrays),
        Err(LeafMdError::InvalidJson(_))
    ));

    let nested_objects = format!("{}{{}}{}", r#"{"k":"#.repeat(10_000), "}".repeat(10_000));
    assert!(matches!(
        parse_json(&nested_objects),
        Err(LeafMdError::InvalidJson(_))
    ));

    let mut deep = JsonValue::Null;
    for _ in 0..70 {
        deep = JsonValue::Array(vec![deep]);
    }
    assert!(matches!(
        to_json_string(&deep),
        Err(LeafMdError::InvalidJson(_))
    ));
}

#[test]
fn json_integer_precision_preserves_exact_u64_and_rejects_fractional_rounding() {
    let exact_above_f64 = parse_json("9007199254740993").expect("valid JSON integer");
    assert_eq!(exact_above_f64.as_u64(), Some(9_007_199_254_740_993));

    let u64_max = parse_json("18446744073709551615").expect("valid u64::MAX");
    assert_eq!(u64_max.as_u64(), Some(u64::MAX));

    let rounded_half = parse_json("9007199254740990.5").expect("valid JSON float");
    assert_eq!(rounded_half.as_u64(), None);

    let rounded_tiny_frac = parse_json("1.0000000000000001").expect("valid JSON float");
    assert_eq!(rounded_tiny_frac.as_u64(), None);

    let negative = parse_json("-1").expect("valid JSON number");
    assert_eq!(negative.as_u64(), None);

    let fractional = parse_json("1.5").expect("valid JSON number");
    assert_eq!(fractional.as_u64(), None);
}

#[test]
fn malformed_json_corpus_returns_errors_without_panics() {
    let hostile = [
        "",
        "   ",
        "{",
        "[1, 2,]",
        "{\"a\": 1,}",
        "01",
        "-01",
        "1.",
        "1e",
        "1e+",
        "1e400",
        "-1e400",
        "\"unterminated",
        "\"bad\\xescape\"",
        "\"\\uD800\"",
        "\"\\uDC00\"",
        "\"\\uD800\\u0041\"",
        "\"raw\nnewline\"",
        "\"raw\x00nul\"",
        "true false",
        "nul",
        "tru",
        "fals",
        "NaN",
        "Infinity",
    ];
    for sample in hostile {
        assert!(
            matches!(parse_json(sample), Err(LeafMdError::InvalidJson(_))),
            "expected InvalidJson for {sample:?}"
        );
    }
}

#[test]
fn tiler_and_thread_bounds_handle_extreme_inputs_without_overflow() {
    for mode in [PadMode::Zero, PadMode::Clamp, PadMode::Reflect] {
        let _ = map_coord(i64::MIN, i64::MAX, mode);
        let _ = map_coord(i64::MAX, i64::MAX, mode);
        let _ = map_coord(-1, 0, mode);
        let _ = map_coord(0, -5, mode);
        let _ = map_coord(0, 1, mode);
    }
    assert_eq!(map_coord(0, i64::MAX, PadMode::Reflect), Some(0));
    assert_eq!(
        map_coord(i64::MAX, i64::MAX, PadMode::Reflect),
        Some((i64::MAX - 1) as usize)
    );

    assert_eq!(effective_threads(usize::MAX, 100_000), MAX_WORKER_THREADS);
    assert_eq!(effective_threads(usize::MAX, 1), 1);

    let bad_grid = TileSpec {
        tile_w: u32::MAX,
        tile_h: 2,
        stride_x: 1,
        stride_y: 1,
        pad_mode: PadMode::Zero,
    };
    assert!(checked_tile_grid(u32::MAX, 2, 3, &bad_grid).is_err());
    assert!(checked_buffer_len(u32::MAX, 2, 4).is_err());
}

#[test]
fn calibration_resize_and_normalization_reject_hostile_floats_and_lengths() {
    assert!(calibrate_minmax(&[], 1).is_err());
    assert!(calibrate_minmax(&[1.0, 2.0], 3).is_err());
    assert!(calibrate_minmax(&[f32::NAN, 1.0, 2.0], 3).is_err());
    assert!(calibrate_kl_divergence(&[f32::INFINITY, 0.0, 0.0], 3).is_err());

    let extreme = [-f32::MAX, f32::MAX];
    let st = calibrate_minmax(&extreme, 1).expect("extreme finite floats ok");
    assert!(st.scale.is_finite() && st.scale > 0.0);
    assert!(st.std[0].is_finite());

    let subnormal = [1e-40_f32, -1e-40_f32, 0.0];
    let (kl_st, th) = calibrate_kl_divergence(&subnormal, 1).expect("subnormals ok");
    assert!(kl_st.scale.is_finite() && kl_st.scale > 0.0);
    assert!(th.is_finite());

    let mut bad_norm = vec![1.0_f32, 2.0];
    assert!(normalize_in_place(&mut bad_norm, 3, &[0.0; 3], &[1.0; 3]).is_err());
    let mut nan_norm = vec![f32::NAN, 0.0, 0.0];
    assert!(normalize_in_place(&mut nan_norm, 3, &[0.0; 3], &[1.0; 3]).is_err());

    let mut out = Vec::new();
    assert!(resize_bilinear(&[f32::NAN], 1, 1, 1, 2, 2, &mut out).is_err());
    assert!(resize_bilinear(&[0.0], 2, 2, 1, 2, 2, &mut out).is_err());

    let spec = TileSpec {
        tile_w: 2,
        tile_h: 2,
        stride_x: 2,
        stride_y: 2,
        pad_mode: PadMode::Zero,
    };
    assert!(extract_tiles(&[f32::NEG_INFINITY], 1, 1, 1, &spec).is_err());
}

#[test]
fn cli_rejects_invalid_utf8_and_malformed_pixel_payloads() {
    let (code, _, stderr) = run_cli_bytes(&[0xFF, 0xFE, 0xFD]);
    assert_eq!(code, Some(1));
    assert!(stderr.contains("UTF-8"), "stderr: {stderr}");

    let tile = r#""tile":{"tile_w":2,"tile_h":2,"stride_x":2,"stride_y":2,"pad_mode":"zero"}"#;
    let mismatch = format!(
        r#"{{"mode":"pixels",{tile},"images":[{{"width":2,"height":2,"channels":3,"data":[0,1,2]}}]}}"#
    );
    let (code, _, stderr) = run_cli_bytes(mismatch.as_bytes());
    assert_eq!(code, Some(1));
    assert!(stderr.contains("mismatch"), "stderr: {stderr}");

    let bad_byte = format!(
        r#"{{"mode":"pixels",{tile},"images":[{{"width":1,"height":1,"channels":1,"data":[256]}}]}}"#
    );
    let (code, _, stderr) = run_cli_bytes(bad_byte.as_bytes());
    assert_eq!(code, Some(1));
    assert!(stderr.contains("out of u8 range"), "stderr: {stderr}");

    let null_entries = vec!["null"; 10_000].join(",");
    let many_nulls = format!(r#"{{"mode":"pixels",{tile},"images":[{null_entries}]}}"#);
    let (code, _, stderr) = run_cli_bytes(many_nulls.as_bytes());
    assert_eq!(code, Some(1));
    assert!(
        stderr.contains("images[0] must be an object"),
        "stderr: {stderr}"
    );
}
