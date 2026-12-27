use std::io::Write;
use std::process::{Command, Stdio};

use leafmd::{calibrate_kl_divergence, calibrate_minmax, parse_json, JsonValue};

fn run_cli(payload: &str) -> (Option<i32>, String, String) {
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
        .write_all(payload.as_bytes())
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait leafmd");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn minmax_handles_constant_one_sided_and_tiny_ranges() {
    let zeros = vec![0.0_f32; 16];
    let st_z = calibrate_minmax(&zeros, 1).expect("zeros ok");
    assert_eq!(st_z.scale, 1.0);
    assert_eq!(st_z.zero_point, 0);

    // Non-zero constant includes zero in the asymmetric range: [0.0, 3.5].
    let constant = vec![3.5_f32; 16];
    let st_c = calibrate_minmax(&constant, 1).expect("const ok");
    assert!((st_c.scale - 3.5 / 255.0).abs() < 1e-6);
    assert_eq!(st_c.zero_point, -128);

    let one_sided = vec![1.0_f32, 1.25, 1.5, 1.75, 2.0];
    let st_o = calibrate_minmax(&one_sided, 1).expect("one-sided ok");
    let q = |x: f32| ((x / st_o.scale).round() + f32::from(st_o.zero_point)).clamp(-128.0, 127.0);
    assert_ne!(q(1.0), q(2.0));

    let tiny = vec![0.0_f32, 1e-8_f32, 5e-9_f32];
    let st_t = calibrate_minmax(&tiny, 1).expect("tiny ok");
    assert!(st_t.scale > 0.0 && st_t.scale < 1e-6);
}

#[test]
fn kl_selects_sub_outlier_threshold_and_handles_zero_buffer() {
    let zeros = vec![0.0_f32; 16];
    let (st_z, th_z) = calibrate_kl_divergence(&zeros, 1).expect("zeros ok");
    assert_eq!(st_z.scale, 1.0);
    assert_eq!(th_z, 0.0);

    // Dense body in [0, 1] with a few extreme outliers at 10.0.
    let mut data: Vec<f32> = (0..1000).map(|i| (i as f32) / 1000.0).collect();
    data.extend_from_slice(&[10.0, 9.5, 10.0]);
    let (st, threshold) = calibrate_kl_divergence(&data, 1).expect("kl ok");
    assert_eq!(st.zero_point, 0);
    assert!(threshold > 0.0 && threshold < 10.0);
    assert!(st.scale.is_finite() && st.scale > 0.0);
}

#[test]
fn json_codec_enforces_depth_bounds_u64_limit_and_finiteness() {
    let ok_64 = format!("{}{}", "[".repeat(64), "]".repeat(64));
    assert!(parse_json(&ok_64).is_ok());

    let bad_65 = format!("{}{}", "[".repeat(65), "]".repeat(65));
    assert!(parse_json(&bad_65).is_err());

    let obj_64 = format!("{}{{}}{}", r#"{"a":"#.repeat(63), "}".repeat(63));
    assert!(parse_json(&obj_64).is_ok());

    let obj_65 = format!("{}{{}}{}", r#"{"a":"#.repeat(64), "}".repeat(64));
    assert!(parse_json(&obj_65).is_err());

    let over_u64 = parse_json("18446744073709551616").expect("valid json number");
    assert_eq!(over_u64.as_u64(), None);

    assert_eq!(JsonValue::Number(f64::NAN).as_f64(), None);
    assert_eq!(JsonValue::Number(f64::INFINITY).as_f64(), None);

    let utf8 = parse_json(r#"{"msg":"café 日本語"}"#).expect("utf8 ok");
    assert_eq!(
        utf8.as_object()
            .unwrap()
            .get("msg")
            .and_then(JsonValue::as_str),
        Some("café 日本語")
    );
}

#[test]
fn cli_rejects_malformed_types_overflows_and_is_deterministic() {
    let tile = r#""tile":{"tile_w":8,"tile_h":8,"stride_x":8,"stride_y":8,"pad_mode":"reflect"}"#;
    let base = |extra: &str| {
        format!(
            r#"{{"mode":"synthetic","seed":7,"count":2,"width":16,"height":16,"channels":3,{tile}{extra}}}"#
        )
    };

    let cases = [
        (
            base(r#","norm":{"mean":[1e100,0,0],"std":[1,1,1]}"#),
            "non-finite",
        ),
        (
            format!(
                r#"{{"mode":"synthetic","count":999999999,"width":16,"height":16,"channels":3,{tile}}}"#
            ),
            "exceeds maximum",
        ),
        (base(r#","threads":"bad""#), "'threads'"),
        (base(r#","calibration":42"#), "'calibration'"),
        (base(r#","include_tiles":1"#), "'include_tiles'"),
    ];
    for (payload, expected_msg) in cases {
        let (code, _, stderr) = run_cli(&payload);
        assert_eq!(code, Some(1), "expected exit 1 for payload: {payload}");
        assert!(
            stderr.starts_with("error:") && stderr.contains(expected_msg),
            "unexpected stderr for {payload}: {stderr}"
        );
    }

    let valid = base(r#","calibration":"kl","threads":2"#);
    let (code1, out1, _) = run_cli(&valid);
    let (code2, out2, _) = run_cli(&valid);
    assert_eq!(code1, Some(0));
    assert_eq!(code2, Some(0));

    let j1 = parse_json(&out1).expect("json 1");
    let j2 = parse_json(&out2).expect("json 2");
    let imgs1 = j1
        .as_object()
        .unwrap()
        .get("images")
        .unwrap()
        .as_array()
        .unwrap();
    let imgs2 = j2
        .as_object()
        .unwrap()
        .get("images")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(imgs1.len(), 2);
    assert_eq!(imgs2.len(), 2);
    for (a, b) in imgs1.iter().zip(imgs2.iter()) {
        let am = a.as_object().unwrap();
        let bm = b.as_object().unwrap();
        let ca = am
            .get("checksum_fnv64")
            .and_then(JsonValue::as_str)
            .unwrap();
        let cb = bm
            .get("checksum_fnv64")
            .and_then(JsonValue::as_str)
            .unwrap();
        let ta = am.get("kl_threshold").and_then(JsonValue::as_f64).unwrap();
        let tb = bm.get("kl_threshold").and_then(JsonValue::as_f64).unwrap();
        assert_eq!(ca.len(), 16);
        assert_eq!(ca, cb);
        assert_eq!(ta, tb);
    }
}
