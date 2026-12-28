use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::time::Instant;

use leafmd::{
    checked_buffer_len, json_io::MAX_JSON_BYTES, parse_json, process_batch, to_json_string,
    BatchResult, CalibrationMethod, ColorSpace, ImageBuffer, JsonValue, LeafMdError, PadMode,
    PipelineConfig, Result, TileSpec,
};

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn generate_synthetic_image(
    seed: u64,
    index: usize,
    width: u32,
    height: u32,
    channels: u8,
) -> Result<ImageBuffer> {
    let len = checked_buffer_len(width, height, channels)?;
    let mut state = seed.wrapping_add((index as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
    let mut data = Vec::with_capacity(len);
    while data.len() < len {
        let block = splitmix64_next(&mut state).to_le_bytes();
        let remaining = len - data.len();
        data.extend_from_slice(&block[..remaining.min(8)]);
    }
    ImageBuffer::from_u8(width, height, channels, ColorSpace::Srgb, data)
}

fn req_obj<'a>(val: &'a JsonValue, ctx: &str) -> Result<&'a BTreeMap<String, JsonValue>> {
    val.as_object()
        .ok_or_else(|| LeafMdError::InvalidJson(format!("{ctx} must be an object")))
}

fn req_u32(map: &BTreeMap<String, JsonValue>, key: &str) -> Result<u32> {
    let raw = map
        .get(key)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| LeafMdError::InvalidJson(format!("missing or invalid integer '{key}'")))?;
    u32::try_from(raw)
        .map_err(|_| LeafMdError::InvalidJson(format!("integer '{key}' out of u32 range")))
}

fn opt_u32(map: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<u32>> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => {
            let raw = v.as_u64().ok_or_else(|| {
                LeafMdError::InvalidJson(format!("invalid optional integer '{key}'"))
            })?;
            let n = u32::try_from(raw).map_err(|_| {
                LeafMdError::InvalidJson(format!("integer '{key}' out of u32 range"))
            })?;
            Ok(Some(n))
        }
    }
}

const MAX_BATCH_BYTES: usize = 256 * 1024 * 1024;
const MAX_SYNTHETIC_IMAGES: usize = 1024;

fn opt_str<'a>(
    map: &'a BTreeMap<String, JsonValue>,
    key: &str,
    default: &'a str,
) -> Result<&'a str> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(default),
        Some(v) => v
            .as_str()
            .ok_or_else(|| LeafMdError::InvalidJson(format!("'{key}' must be a string"))),
    }
}

fn opt_u64(map: &BTreeMap<String, JsonValue>, key: &str, default: u64) -> Result<u64> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(default),
        Some(v) => v.as_u64().ok_or_else(|| {
            LeafMdError::InvalidJson(format!("'{key}' must be a non-negative integer"))
        }),
    }
}

fn opt_bool(map: &BTreeMap<String, JsonValue>, key: &str, default: bool) -> Result<bool> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| LeafMdError::InvalidJson(format!("'{key}' must be a boolean"))),
    }
}

fn parse_f32_triple(val: &JsonValue, name: &str) -> Result<[f32; 3]> {
    let arr = val
        .as_array()
        .ok_or_else(|| LeafMdError::InvalidJson(format!("{name} must be an array of 3 numbers")))?;
    if arr.len() != 3 {
        return Err(LeafMdError::InvalidJson(format!(
            "{name} must contain exactly 3 elements"
        )));
    }
    let mut out = [0.0_f32; 3];
    for (i, item) in arr.iter().enumerate() {
        let n = item
            .as_f64()
            .ok_or_else(|| LeafMdError::InvalidJson(format!("{name}[{i}] must be numeric")))?;
        let f = n as f32;
        if !f.is_finite() {
            return Err(LeafMdError::NonFiniteValue("normalization parameter"));
        }
        out[i] = f;
    }
    Ok(out)
}

fn parse_pad_mode(s: &str) -> Result<PadMode> {
    match s {
        "zero" => Ok(PadMode::Zero),
        "reflect" => Ok(PadMode::Reflect),
        "clamp" => Ok(PadMode::Clamp),
        _ => Err(LeafMdError::InvalidJson(format!(
            "unsupported pad_mode '{s}'"
        ))),
    }
}

fn parse_color_space(s: &str) -> Result<ColorSpace> {
    match s {
        "srgb" => Ok(ColorSpace::Srgb),
        "linear_rgb" => Ok(ColorSpace::LinearRgb),
        _ => Err(LeafMdError::InvalidJson(format!(
            "unsupported color_space '{s}'"
        ))),
    }
}

fn parse_request(
    root: &JsonValue,
    cli_threads: Option<usize>,
) -> Result<(Vec<ImageBuffer>, PipelineConfig)> {
    let map = req_obj(root, "request")?;
    let mode = opt_str(map, "mode", "pixels")?;

    let tile_obj = req_obj(
        map.get("tile")
            .ok_or_else(|| LeafMdError::InvalidJson("missing 'tile' object".to_string()))?,
        "tile",
    )?;
    let pad_mode = parse_pad_mode(opt_str(tile_obj, "pad_mode", "clamp")?)?;
    let tile_spec = TileSpec {
        tile_w: req_u32(tile_obj, "tile_w")?,
        tile_h: req_u32(tile_obj, "tile_h")?,
        stride_x: req_u32(tile_obj, "stride_x")?,
        stride_y: req_u32(tile_obj, "stride_y")?,
        pad_mode,
    };

    let (resize_w, resize_h) = match map.get("resize") {
        None | Some(JsonValue::Null) => (None, None),
        Some(rv) => {
            let rm = req_obj(rv, "resize")?;
            (opt_u32(rm, "width")?, opt_u32(rm, "height")?)
        }
    };

    let (norm_mean, norm_std) = match map.get("norm") {
        None | Some(JsonValue::Null) => ([0.0_f32; 3], [1.0_f32; 3]),
        Some(nv) => {
            let nm = req_obj(nv, "norm")?;
            let mean = match nm.get("mean") {
                Some(v) => parse_f32_triple(v, "norm.mean")?,
                None => [0.0; 3],
            };
            let std = match nm.get("std") {
                Some(v) => parse_f32_triple(v, "norm.std")?,
                None => [1.0; 3],
            };
            (mean, std)
        }
    };

    let calibration = match opt_str(map, "calibration", "minmax")? {
        "minmax" => CalibrationMethod::MinMax,
        "kl" => CalibrationMethod::KlDivergence,
        other => {
            return Err(LeafMdError::InvalidJson(format!(
                "unsupported calibration '{other}'"
            )));
        }
    };

    let json_threads_u64 = opt_u64(map, "threads", 0)?;
    let json_threads = usize::try_from(json_threads_u64)
        .map_err(|_| LeafMdError::InvalidJson("'threads' out of range".to_string()))?;
    let threads = cli_threads.unwrap_or(json_threads);
    let include_tiles = opt_bool(map, "include_tiles", false)?;

    let images = match mode {
        "synthetic" => {
            let seed = opt_u64(map, "seed", 42)?;
            let count_u64 = map
                .get("count")
                .and_then(JsonValue::as_u64)
                .ok_or_else(|| {
                    LeafMdError::InvalidJson("missing or invalid 'count'".to_string())
                })?;
            let count = usize::try_from(count_u64)
                .map_err(|_| LeafMdError::InvalidJson("'count' out of range".to_string()))?;
            if count > MAX_SYNTHETIC_IMAGES {
                return Err(LeafMdError::BufferTooLarge {
                    got: count,
                    max: MAX_SYNTHETIC_IMAGES,
                });
            }
            let width = req_u32(map, "width")?;
            let height = req_u32(map, "height")?;
            let ch_u32 = req_u32(map, "channels")?;
            let channels =
                u8::try_from(ch_u32).map_err(|_| LeafMdError::UnsupportedChannels(u8::MAX))?;
            let per_image = checked_buffer_len(width, height, channels)?;
            let total_bytes = count
                .checked_mul(per_image)
                .ok_or(LeafMdError::DimensionOverflow)?;
            if total_bytes > MAX_BATCH_BYTES {
                return Err(LeafMdError::BufferTooLarge {
                    got: total_bytes,
                    max: MAX_BATCH_BYTES,
                });
            }
            let mut out = Vec::new();
            out.try_reserve_exact(count)
                .map_err(|_| LeafMdError::Io("unable to reserve batch buffer".to_string()))?;
            for i in 0..count {
                out.push(generate_synthetic_image(seed, i, width, height, channels)?);
            }
            out
        }
        "pixels" => {
            let arr = map
                .get("images")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| LeafMdError::InvalidJson("missing 'images' array".to_string()))?;
            let mut out = Vec::with_capacity(arr.len());
            let mut total_bytes: usize = 0;
            for (i, item) in arr.iter().enumerate() {
                let im = req_obj(item, &format!("images[{i}]"))?;
                let width = req_u32(im, "width")?;
                let height = req_u32(im, "height")?;
                let ch_u32 = req_u32(im, "channels")?;
                let channels =
                    u8::try_from(ch_u32).map_err(|_| LeafMdError::UnsupportedChannels(u8::MAX))?;
                let expected = checked_buffer_len(width, height, channels)?;
                total_bytes = total_bytes
                    .checked_add(expected)
                    .ok_or(LeafMdError::DimensionOverflow)?;
                if total_bytes > MAX_BATCH_BYTES {
                    return Err(LeafMdError::BufferTooLarge {
                        got: total_bytes,
                        max: MAX_BATCH_BYTES,
                    });
                }
                let cs = parse_color_space(opt_str(im, "color_space", "srgb")?)?;
                let raw_data = im
                    .get("data")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| LeafMdError::InvalidJson(format!("images[{i}].data missing")))?;
                if raw_data.len() != expected {
                    return Err(LeafMdError::LengthMismatch {
                        expected,
                        got: raw_data.len(),
                    });
                }
                let mut bytes = Vec::with_capacity(expected);
                for (j, bv) in raw_data.iter().enumerate() {
                    let n = bv.as_u64().ok_or_else(|| {
                        LeafMdError::InvalidJson(format!("images[{i}].data[{j}] invalid byte"))
                    })?;
                    let b = u8::try_from(n).map_err(|_| {
                        LeafMdError::InvalidJson(format!("images[{i}].data[{j}] out of u8 range"))
                    })?;
                    bytes.push(b);
                }
                out.push(ImageBuffer::from_u8(width, height, channels, cs, bytes)?);
            }
            out
        }
        other => {
            return Err(LeafMdError::InvalidJson(format!(
                "unsupported mode '{other}'"
            )));
        }
    };

    Ok((
        images,
        PipelineConfig {
            resize_w,
            resize_h,
            tile_spec,
            norm_mean,
            norm_std,
            calibration,
            threads,
            include_tiles,
        },
    ))
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn f32_arr_to_json(values: &[f32]) -> JsonValue {
    JsonValue::Array(
        values
            .iter()
            .map(|&v| JsonValue::Number(f64::from(v)))
            .collect(),
    )
}

fn encode_response(batch: &BatchResult, include_tiles: bool, wall_ms: f64) -> JsonValue {
    let mut latencies: Vec<f64> = batch.images.iter().map(|i| i.elapsed_ms).collect();
    latencies.sort_by(|a, b| a.total_cmp(b));

    let mut imgs_json = Vec::with_capacity(batch.images.len());
    for img in &batch.images {
        let mut stats_map = BTreeMap::new();
        stats_map.insert("min".to_string(), f32_arr_to_json(&img.stats.min));
        stats_map.insert("max".to_string(), f32_arr_to_json(&img.stats.max));
        stats_map.insert("mean".to_string(), f32_arr_to_json(&img.stats.mean));
        stats_map.insert("std".to_string(), f32_arr_to_json(&img.stats.std));
        stats_map.insert(
            "scale".to_string(),
            JsonValue::Number(f64::from(img.stats.scale)),
        );
        stats_map.insert(
            "zero_point".to_string(),
            JsonValue::Number(f64::from(img.stats.zero_point)),
        );
        stats_map.insert(
            "hist".to_string(),
            JsonValue::Array(
                img.stats
                    .hist
                    .iter()
                    .map(|&h| JsonValue::Number(f64::from(h)))
                    .collect(),
            ),
        );

        let mut im_map = BTreeMap::new();
        im_map.insert("index".to_string(), JsonValue::Number(img.index as f64));
        im_map.insert("width".to_string(), JsonValue::Number(f64::from(img.width)));
        im_map.insert(
            "height".to_string(),
            JsonValue::Number(f64::from(img.height)),
        );
        im_map.insert(
            "channels".to_string(),
            JsonValue::Number(f64::from(img.channels)),
        );
        im_map.insert(
            "tile_count".to_string(),
            JsonValue::Number(img.tile_count as f64),
        );
        im_map.insert("gap_warning".to_string(), JsonValue::Bool(img.gap_warning));
        im_map.insert("elapsed_ms".to_string(), JsonValue::Number(img.elapsed_ms));
        im_map.insert(
            "checksum_fnv64".to_string(),
            JsonValue::String(format!("{:016x}", img.checksum_fnv64)),
        );
        im_map.insert(
            "kl_threshold".to_string(),
            match img.kl_threshold {
                Some(t) => JsonValue::Number(f64::from(t)),
                None => JsonValue::Null,
            },
        );
        im_map.insert("stats".to_string(), JsonValue::Object(stats_map));

        if include_tiles {
            let mut t_arr = Vec::with_capacity(img.tiles.len());
            for t in &img.tiles {
                let mut tm = BTreeMap::new();
                tm.insert("id".to_string(), JsonValue::Number(f64::from(t.id)));
                tm.insert("x".to_string(), JsonValue::Number(f64::from(t.x)));
                tm.insert("y".to_string(), JsonValue::Number(f64::from(t.y)));
                tm.insert("w".to_string(), JsonValue::Number(f64::from(t.w)));
                tm.insert("h".to_string(), JsonValue::Number(f64::from(t.h)));
                tm.insert(
                    "valid_w".to_string(),
                    JsonValue::Number(f64::from(t.valid_w)),
                );
                tm.insert(
                    "valid_h".to_string(),
                    JsonValue::Number(f64::from(t.valid_h)),
                );
                tm.insert("data".to_string(), f32_arr_to_json(&t.data));
                t_arr.push(JsonValue::Object(tm));
            }
            im_map.insert("tiles".to_string(), JsonValue::Array(t_arr));
        }

        imgs_json.push(JsonValue::Object(im_map));
    }

    let mut out = BTreeMap::new();
    out.insert("engine_ms".to_string(), JsonValue::Number(batch.total_ms));
    out.insert("wall_ms".to_string(), JsonValue::Number(wall_ms));
    out.insert(
        "mpix_per_sec".to_string(),
        JsonValue::Number(batch.mpix_per_sec),
    );
    out.insert(
        "threads_used".to_string(),
        JsonValue::Number(batch.threads_used as f64),
    );
    out.insert(
        "p50_ms".to_string(),
        JsonValue::Number(percentile(&latencies, 0.50)),
    );
    out.insert(
        "p95_ms".to_string(),
        JsonValue::Number(percentile(&latencies, 0.95)),
    );
    out.insert("images".to_string(), JsonValue::Array(imgs_json));
    JsonValue::Object(out)
}

fn read_bounded_utf8<R: Read>(reader: R, max_bytes: usize) -> Result<String> {
    let mut buf = Vec::new();
    let limit = u64::try_from(max_bytes)
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or(LeafMdError::DimensionOverflow)?;
    reader
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| LeafMdError::Io(e.to_string()))?;
    if buf.len() > max_bytes {
        return Err(LeafMdError::BufferTooLarge {
            got: buf.len(),
            max: max_bytes,
        });
    }
    String::from_utf8(buf).map_err(|_| LeafMdError::InvalidJson("input is not valid UTF-8".into()))
}

fn run_cli() -> Result<()> {
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut cli_threads: Option<usize> = None;
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input" => {
                input_path = Some(
                    args.next()
                        .ok_or_else(|| LeafMdError::Io("missing value for --input".to_string()))?,
                );
            }
            "--output" => {
                output_path =
                    Some(args.next().ok_or_else(|| {
                        LeafMdError::Io("missing value for --output".to_string())
                    })?);
            }
            "--threads" => {
                let raw = args
                    .next()
                    .ok_or_else(|| LeafMdError::Io("missing value for --threads".to_string()))?;
                let n = raw
                    .parse::<usize>()
                    .map_err(|_| LeafMdError::Io(format!("invalid --threads '{raw}'")))?;
                cli_threads = Some(n);
            }
            "--help" | "-h" => {
                println!("Usage: leafmd [--input PATH] [--output PATH] [--threads N]");
                return Ok(());
            }
            other => {
                return Err(LeafMdError::Io(format!("unknown argument '{other}'")));
            }
        }
    }

    let raw_input = match input_path {
        Some(path) => {
            let file = fs::File::open(&path).map_err(|e| LeafMdError::Io(e.to_string()))?;
            read_bounded_utf8(file, MAX_JSON_BYTES)?
        }
        None => read_bounded_utf8(io::stdin(), MAX_JSON_BYTES)?,
    };

    let wall_start = Instant::now();
    let parsed = parse_json(&raw_input)?;
    let (images, config) = parse_request(&parsed, cli_threads)?;
    let batch = process_batch(&images, &config)?;
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;

    let response = encode_response(&batch, config.include_tiles, wall_ms);
    let json = to_json_string(&response)?;

    match output_path {
        Some(path) => {
            fs::write(&path, format!("{json}\n")).map_err(|e| LeafMdError::Io(e.to_string()))?
        }
        None => {
            let mut stdout = io::stdout().lock();
            stdout
                .write_all(json.as_bytes())
                .and_then(|()| stdout.write_all(b"\n"))
                .map_err(|e| LeafMdError::Io(e.to_string()))?;
        }
    }
    Ok(())
}

fn main() {
    if let Err(err) = run_cli() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
