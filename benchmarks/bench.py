"""Pure-Python baseline, parity verifier, and benchmark harness for leafMD.

Uses only the Python standard library so results are reproducible without
external imaging or numeric packages.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import leafmd_py  # noqa: E402

NORM_EPSILON = 1e-6
HIST_BINS = 256
KL_BINS = 2048
QUANT_BINS = 128
KL_EPS = 1e-12

SRGB_TO_LINEAR_LUT: list[float] = [
    (i / 255.0) / 12.92
    if (i / 255.0) <= 0.04045
    else ((i / 255.0 + 0.055) / 1.055) ** 2.4
    for i in range(256)
]


def _build_linear_table(in_len: int, out_len: int) -> list[tuple[int, int, float]]:
    ratio = in_len / out_len
    max_idx = in_len - 1
    out: list[tuple[int, int, float]] = []
    for i in range(out_len):
        coord = min(max((i + 0.5) * ratio - 0.5, 0.0), float(max_idx))
        i0 = int(math.floor(coord))
        i1 = min(i0 + 1, max_idx)
        out.append((i0, i1, coord - i0))
    return out


def _build_box_table(in_len: int, out_len: int) -> list[list[tuple[int, float]]]:
    scale = in_len / out_len
    taps: list[list[tuple[int, float]]] = []
    for i in range(out_len):
        start = i * scale
        end = (i + 1) * scale
        lo = int(math.floor(start))
        hi = min(int(math.ceil(end)), in_len)
        items: list[tuple[int, float]] = []
        w_sum = 0.0
        for src_i in range(lo, hi):
            overlap = max(min(src_i + 1.0, end) - max(float(src_i), start), 0.0)
            if overlap > 0.0:
                items.append((src_i, overlap))
                w_sum += overlap
        if w_sum > 0.0:
            inv = 1.0 / w_sum
            items = [(idx, w * inv) for idx, w in items]
        taps.append(items)
    return taps


def resize_antialiased_py(
    src: list[float], src_w: int, src_h: int, ch: int, dst_w: int, dst_h: int
) -> list[float]:
    if src_w == dst_w and src_h == dst_h:
        return list(src)

    def horiz(buf: list[float], h: int) -> list[float]:
        if src_w == dst_w:
            return buf
        out = [0.0] * (dst_w * h * ch)
        if dst_w < src_w:
            table = _build_box_table(src_w, dst_w)
            for y in range(h):
                s_base = y * src_w * ch
                d_base = y * dst_w * ch
                for ox, span in enumerate(table):
                    for c in range(ch):
                        acc = 0.0
                        for sx, w in span:
                            acc += buf[s_base + sx * ch + c] * w
                        out[d_base + ox * ch + c] = acc
        else:
            table_l = _build_linear_table(src_w, dst_w)
            for y in range(h):
                s_base = y * src_w * ch
                d_base = y * dst_w * ch
                for ox, (i0, i1, w) in enumerate(table_l):
                    inv = 1.0 - w
                    for c in range(ch):
                        a = buf[s_base + i0 * ch + c]
                        b = buf[s_base + i1 * ch + c]
                        out[d_base + ox * ch + c] = inv * a + w * b
        return out

    def vert(buf: list[float], w: int) -> list[float]:
        if src_h == dst_h:
            return buf
        row_elems = w * ch
        out = [0.0] * (row_elems * dst_h)
        if dst_h < src_h:
            table = _build_box_table(src_h, dst_h)
            for oy, span in enumerate(table):
                d_base = oy * row_elems
                for sy, wt in span:
                    s_base = sy * row_elems
                    for k in range(row_elems):
                        out[d_base + k] += buf[s_base + k] * wt
        else:
            table_l = _build_linear_table(src_h, dst_h)
            for oy, (i0, i1, wt) in enumerate(table_l):
                inv = 1.0 - wt
                d_base = oy * row_elems
                s0 = i0 * row_elems
                s1 = i1 * row_elems
                for k in range(row_elems):
                    out[d_base + k] = inv * buf[s0 + k] + wt * buf[s1 + k]
        return out

    if src_w == dst_w:
        return vert(src, src_w)
    if src_h == dst_h:
        return horiz(src, src_h)
    if dst_w * src_h <= src_w * dst_h:
        return vert(horiz(src, src_h), dst_w)
    return horiz(vert(src, src_w), dst_h)


def map_coord_py(idx: int, length: int, pad_mode: str) -> int | None:
    if pad_mode == "zero":
        return None if (idx < 0 or idx >= length) else idx
    if pad_mode == "clamp":
        return min(max(idx, 0), length - 1)
    if length == 1:
        return 0
    period = 2 * (length - 1)
    rem = idx % period
    return period - rem if rem >= length else rem


def extract_tiles_py(
    src: list[float],
    width: int,
    height: int,
    ch: int,
    tile_spec: dict[str, Any],
) -> list[dict[str, Any]]:
    tw = int(tile_spec["tile_w"])
    th = int(tile_spec["tile_h"])
    sx = int(tile_spec["stride_x"])
    sy = int(tile_spec["stride_y"])
    mode = str(tile_spec["pad_mode"])

    nx = 1 if width <= tw else ((width - tw + sx - 1) // sx) + 1
    ny = 1 if height <= th else ((height - th + sy - 1) // sy) + 1
    tiles: list[dict[str, Any]] = []

    for ty in range(ny):
        oy = ty * sy
        valid_h = min(max(height - oy, 0), th)
        for tx in range(nx):
            ox = tx * sx
            valid_w = min(max(width - ox, 0), tw)
            x_map = [map_coord_py(ox + lx, width, mode) for lx in range(tw)]
            data = [0.0] * (tw * th * ch)
            for ly in range(th):
                src_y = map_coord_py(oy + ly, height, mode)
                if src_y is None:
                    continue
                s_row = src_y * width * ch
                d_row = ly * tw * ch
                for lx, src_x in enumerate(x_map):
                    if src_x is None:
                        continue
                    s_off = s_row + src_x * ch
                    d_off = d_row + lx * ch
                    data[d_off : d_off + ch] = src[s_off : s_off + ch]
            tiles.append(
                {
                    "id": ty * nx + tx,
                    "x": ox,
                    "y": oy,
                    "w": tw,
                    "h": th,
                    "valid_w": valid_w,
                    "valid_h": valid_h,
                    "data": data,
                }
            )
    return tiles


def calibrate_py(
    data: list[float], ch: int, method: str
) -> tuple[dict[str, Any], float | None]:
    if ch not in (1, 3, 4):
        raise ValueError(f"unsupported channel count {ch}; expected 1, 3, or 4")
    if not data or len(data) % ch != 0:
        raise ValueError("calibration buffer must be non-empty and aligned to channels")
    active = 1 if ch == 1 else 3
    px_count = len(data) // ch
    min_v = [math.inf] * 3
    max_v = [-math.inf] * 3
    sums = [0.0] * 3

    for i in range(0, len(data), ch):
        for c in range(active):
            v = data[i + c]
            if v < min_v[c]:
                min_v[c] = v
            if v > max_v[c]:
                max_v[c] = v
            sums[c] += v

    mean = [sums[c] / px_count if c < active else 0.0 for c in range(3)]
    sum_sq = [0.0] * 3
    hist = [0] * (HIST_BINS * 3)
    bin_scales = [
        (HIST_BINS - 1) / (max_v[c] - min_v[c])
        if c < active and (max_v[c] - min_v[c]) > 0.0
        else 0.0
        for c in range(3)
    ]

    for i in range(0, len(data), ch):
        for c in range(active):
            v = data[i + c]
            diff = v - mean[c]
            sum_sq[c] += diff * diff
            if bin_scales[c] > 0.0:
                idx = int(
                    min(max(round((v - min_v[c]) * bin_scales[c]), 0), HIST_BINS - 1)
                )
            else:
                idx = 0
            hist[c * HIST_BINS + idx] += 1

    std = [math.sqrt(sum_sq[c] / px_count) if c < active else 0.0 for c in range(3)]
    for c in range(active, 3):
        min_v[c] = 0.0
        max_v[c] = 0.0

    g_min = min(min_v[:active])
    g_max = max(max_v[:active])
    range_min = min(g_min, 0.0)
    range_max = max(g_max, 0.0)
    rng = range_max - range_min
    if rng <= 0.0:
        scale = 1.0
        zero_point = 0
    else:
        scale = rng / 255.0
        zero_point = int(min(max(round(-range_min / scale) - 128, -128), 127))

    kl_threshold: float | None = None
    if method == "kl":
        max_abs = max(max(abs(min_v[c]), abs(max_v[c])) for c in range(active))
        if max_abs <= 0.0:
            scale = 1.0
            zero_point = 0
            kl_threshold = 0.0
        else:
            kl_hist = [0] * KL_BINS
            inv_step = KL_BINS / max_abs
            total = 0.0
            for i in range(0, len(data), ch):
                for c in range(active):
                    idx = int(min(max(math.floor(abs(data[i + c]) * inv_step), 0), KL_BINS - 1))
                    kl_hist[idx] += 1
                    total += 1.0

            best_cutoff = KL_BINS
            best_div = math.inf
            for cutoff in range(QUANT_BINS, KL_BINS + 1):
                tail = sum(kl_hist[cutoff:])
                bucket_sum = [0.0] * QUANT_BINS
                bucket_nz = [0] * QUANT_BINS
                for k in range(cutoff):
                    val = float(kl_hist[k])
                    b = (k * QUANT_BINS) // cutoff
                    bucket_sum[b] += val
                    if val > 0.0:
                        bucket_nz[b] += 1
                q_total = sum(bucket_sum)
                if q_total <= 0.0:
                    continue
                inv_p = 1.0 / total
                inv_q = 1.0 / q_total
                q_raw = [
                    (bucket_sum[b] / bucket_nz[b]) * inv_q
                    if (bucket_nz[(k * QUANT_BINS) // cutoff] > 0 and kl_hist[k] > 0)
                    else 0.0
                    for k, b in ((k, (k * QUANT_BINS) // cutoff) for k in range(cutoff))
                ]
                q_smooth = [max(v, KL_EPS) for v in q_raw]
                q_norm = sum(q_smooth)
                div = 0.0
                for k in range(cutoff):
                    pk_raw = float(kl_hist[k]) + (tail if k == cutoff - 1 else 0.0)
                    if pk_raw <= 0.0:
                        continue
                    pk = pk_raw * inv_p
                    qk = q_smooth[k] / q_norm
                    div += pk * math.log(pk / qk)
                if div < best_div:
                    best_div = div
                    best_cutoff = cutoff
            kl_threshold = (best_cutoff - 0.5) * (max_abs / KL_BINS)
            scale = kl_threshold / 127.0 if kl_threshold > 0.0 else 1.0
            zero_point = 0

    return (
        {
            "min": min_v,
            "max": max_v,
            "mean": mean,
            "std": std,
            "hist": hist,
            "scale": scale,
            "zero_point": zero_point,
        },
        kl_threshold,
    )


def run_python_baseline(
    seed: int,
    count: int,
    width: int,
    height: int,
    ch: int,
    resize_w: int,
    resize_h: int,
    tile_spec: dict[str, Any],
    mean: list[float],
    std: list[float],
    method: str,
) -> dict[str, Any]:
    raw_images = [
        leafmd_py.generate_synthetic_srgb(seed, idx, width, height, ch)
        for idx in range(count)
    ]
    active_std = [std[c] > NORM_EPSILON for c in range(3)]
    inv_std = [1.0 / std[c] if active_std[c] else 0.0 for c in range(3)]

    t_batch0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    latencies: list[float] = []

    for idx, raw in enumerate(raw_images):
        t0 = time.perf_counter()
        if ch == 4:
            lin = [
                SRGB_TO_LINEAR_LUT[raw[i]] if (i & 3) != 3 else raw[i] / 255.0
                for i in range(len(raw))
            ]
        else:
            lin = [SRGB_TO_LINEAR_LUT[v] for v in raw]

        resized = resize_antialiased_py(lin, width, height, ch, resize_w, resize_h)
        norm_ch = 1 if ch == 1 else 3
        for i in range(0, len(resized), ch):
            for c in range(norm_ch):
                if active_std[c]:
                    resized[i + c] = (resized[i + c] - mean[c]) * inv_std[c]
                else:
                    resized[i + c] = 0.0

        stats, kl_th = calibrate_py(resized, ch, method)
        tiles = extract_tiles_py(resized, resize_w, resize_h, ch, tile_spec)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)
        results.append(
            {
                "index": idx,
                "stats": stats,
                "kl_threshold": kl_th,
                "tiles": tiles,
                "elapsed_ms": dt_ms,
            }
        )

    total_ms = (time.perf_counter() - t_batch0) * 1000.0
    total_mpix = (count * width * height) / 1_000_000.0
    return {
        "engine_ms": total_ms,
        "mpix_per_sec": total_mpix / (total_ms / 1000.0) if total_ms > 0 else 0.0,
        "p50_ms": _percentile(latencies, 0.50),
        "p95_ms": _percentile(latencies, 0.95),
        "images": results,
    }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = p * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _l2_diff(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def verify_parity(binary: Path, parity_images: int, parity_size: int) -> dict[str, Any]:
    dst = max(parity_size - max(parity_size // 4, 1), 1)
    tile = {
        "tile_w": max(dst // 3, 1),
        "tile_h": max(dst // 3, 1),
        "stride_x": max(dst // 4, 1),
        "stride_y": max(dst // 4, 1),
        "pad_mode": "reflect",
    }
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    req = {
        "mode": "synthetic",
        "seed": 42,
        "count": parity_images,
        "width": parity_size,
        "height": parity_size,
        "channels": 3,
        "resize": {"width": dst, "height": dst},
        "tile": tile,
        "norm": {"mean": mean, "std": std},
        "calibration": "kl",
        "include_tiles": True,
    }

    py_out = run_python_baseline(
        42, parity_images, parity_size, parity_size, 3, dst, dst, tile, mean, std, "kl"
    )
    rs_1 = leafmd_py.run_batch(req, bin_path=binary, threads=1)
    rs_4 = leafmd_py.run_batch(req, bin_path=binary, threads=4)

    max_l2 = 0.0
    max_kl_diff = 0.0
    max_scale_diff = 0.0
    for py_im, r1, r4 in zip(py_out["images"], rs_1["images"], rs_4["images"]):
        if r1["checksum_fnv64"] != r4["checksum_fnv64"]:
            raise AssertionError("single-thread vs multi-thread checksum mismatch")
        if len(py_im["tiles"]) != len(r1["tiles"]):
            raise AssertionError("tile count mismatch between Python and Rust")
        for pt, rt in zip(py_im["tiles"], r1["tiles"]):
            max_l2 = max(max_l2, _l2_diff(pt["data"], rt["data"]))
        max_kl_diff = max(max_kl_diff, abs((py_im["kl_threshold"] or 0.0) - (r1["kl_threshold"] or 0.0)))
        max_scale_diff = max(max_scale_diff, abs(py_im["stats"]["scale"] - r1["stats"]["scale"]))

    if max_l2 >= 1e-5:
        raise AssertionError(f"Rust vs Python L2 diff {max_l2:.3e} >= 1e-5")

    return {
        "parity_images": parity_images,
        "parity_size": parity_size,
        "resize_to": dst,
        "max_tile_l2_diff": max_l2,
        "max_kl_threshold_diff": max_kl_diff,
        "max_scale_diff": max_scale_diff,
        "threads_bit_exact": True,
        "passed": True,
    }


def bench_rust(
    binary: Path, images: int, size: int, threads: int, tile_size: int = 256
) -> dict[str, Any]:
    stride = max((tile_size * 3) // 4, 1)
    req = {
        "mode": "synthetic",
        "seed": 42,
        "count": images,
        "width": size,
        "height": size,
        "channels": 3,
        "tile": {
            "tile_w": tile_size,
            "tile_h": tile_size,
            "stride_x": stride,
            "stride_y": stride,
            "pad_mode": "reflect",
        },
        "norm": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "calibration": "kl",
        "include_tiles": False,
    }
    t0 = time.perf_counter()
    res = leafmd_py.run_batch(req, bin_path=binary, threads=threads)
    subprocess_ms = (time.perf_counter() - t0) * 1000.0
    total_mpix = (images * size * size) / 1_000_000.0
    return {
        "images": images,
        "size": size,
        "tile_size": tile_size,
        "stride": stride,
        "threads_used": res["threads_used"],
        "engine_ms": round(res["engine_ms"], 3),
        "wall_ms": round(res["wall_ms"], 3),
        "subprocess_ms": round(subprocess_ms, 3),
        "engine_mpix_per_sec": round(res["mpix_per_sec"], 3),
        "subprocess_mpix_per_sec": round(total_mpix / (subprocess_ms / 1000.0), 3),
        "p50_ms": round(res["p50_ms"], 3),
        "p95_ms": round(res["p95_ms"], 3),
        "checksums": [im["checksum_fnv64"] for im in res["images"]],
    }


def bench_python(images: int, size: int, tile_size: int = 256) -> dict[str, Any]:
    stride = max((tile_size * 3) // 4, 1)
    tile = {
        "tile_w": tile_size,
        "tile_h": tile_size,
        "stride_x": stride,
        "stride_y": stride,
        "pad_mode": "reflect",
    }
    res = run_python_baseline(
        42,
        images,
        size,
        size,
        3,
        size,
        size,
        tile,
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
        "kl",
    )
    return {
        "images": images,
        "size": size,
        "tile_size": tile_size,
        "stride": stride,
        "engine_ms": round(res["engine_ms"], 3),
        "engine_mpix_per_sec": round(res["mpix_per_sec"], 3),
        "p50_ms": round(res["p50_ms"], 3),
        "p95_ms": round(res["p95_ms"], 3),
    }


def write_results(summary: dict[str, Any]) -> None:
    out_dir = ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    p = summary["parity"]
    r1 = summary["rust_1t_full"]
    ra = summary["rust_auto_full"]
    rp = summary["rust_1t_py_size"]
    py = summary["python_1t_py_size"]
    speedup = round(py["engine_ms"] / rp["engine_ms"], 1) if rp["engine_ms"] > 0 else 0.0
    md = f"""# Benchmark & Parity Results

## Parity Verification

- Workload: `{p["parity_images"]} x {p["parity_size"]}x{p["parity_size"]}x3 -> {p["resize_to"]}x{p["resize_to"]}x3` with overlap-tiling (`Reflect`), sRGB LUT normalization, and 2048-bin KL-divergence INT8 calibration.
- Max tile L2 diff (Rust vs pure Python): `{p["max_tile_l2_diff"]:.3e}` (threshold `< 1e-5`)
- Max KL threshold diff: `{p["max_kl_threshold_diff"]:.3e}`
- Max scale diff: `{p["max_scale_diff"]:.3e}`
- Single-thread vs multi-thread checksums bit-exact: `{p["threads_bit_exact"]}`

## Measured Throughput & Latency

| Engine | Workload | Engine MPix/s | Subprocess MPix/s | p50 (ms) | p95 (ms) | Total (ms) |
|---|---|---:|---:|---:|---:|---:|
| Rust (release, 1t) | `{r1["images"]}x{r1["size"]}x{r1["size"]}x3` | {r1["engine_mpix_per_sec"]} | {r1["subprocess_mpix_per_sec"]} | {r1["p50_ms"]} | {r1["p95_ms"]} | {r1["engine_ms"]} |
| Rust (release, {ra["threads_used"]}t) | `{ra["images"]}x{ra["size"]}x{ra["size"]}x3` | {ra["engine_mpix_per_sec"]} | {ra["subprocess_mpix_per_sec"]} | {ra["p50_ms"]} | {ra["p95_ms"]} | {ra["engine_ms"]} |
| Rust (release, 1t) | `{rp["images"]}x{rp["size"]}x{rp["size"]}x3` | {rp["engine_mpix_per_sec"]} | {rp["subprocess_mpix_per_sec"]} | {rp["p50_ms"]} | {rp["p95_ms"]} | {rp["engine_ms"]} |
| Pure Python (stdlib, 1t) | `{py["images"]}x{py["size"]}x{py["size"]}x3` | {py["engine_mpix_per_sec"]} | n/a | {py["p50_ms"]} | {py["p95_ms"]} | {py["engine_ms"]} |

- Single-thread Rust vs pure-Python speedup on `{py["images"]}x{py["size"]}x{py["size"]}x3`: **{speedup}x** (in-engine time).
- Full `16x1024x1024x3` Rust `1t` vs `{ra["threads_used"]}t` checksums identical: `{r1["checksums"] == ra["checksums"]}`.
"""
    (out_dir / "BENCHMARK.md").write_text(md, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="leafMD benchmark and parity harness")
    parser.add_argument("--verify-parity", action="store_true")
    parser.add_argument("--write-results", action="store_true")
    parser.add_argument("--images", type=int, default=16)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--parity-images", type=int, default=2)
    parser.add_argument("--parity-size", type=int, default=64)
    parser.add_argument("--py-images", type=int, default=2)
    parser.add_argument("--py-size", type=int, default=128)
    parser.add_argument("--full-python", action="store_true")
    args = parser.parse_args()

    try:
        binary = leafmd_py.find_leafmd_binary(ROOT)
    except FileNotFoundError:
        subprocess.run(["cargo", "build", "--release"], cwd=ROOT, check=True)
        binary = leafmd_py.find_leafmd_binary(ROOT)

    parity = (
        verify_parity(binary, args.parity_images, args.parity_size)
        if args.verify_parity
        else {"passed": False, "skipped": True}
    )

    rust_1t_full = bench_rust(binary, args.images, args.size, threads=1)
    rust_auto_full = bench_rust(binary, args.images, args.size, threads=0)
    if rust_1t_full["checksums"] != rust_auto_full["checksums"]:
        raise AssertionError("full-size 1t vs auto-thread checksum mismatch")

    py_images = args.images if args.full_python else args.py_images
    py_size = args.size if args.full_python else args.py_size
    py_tile = 256 if py_size >= 256 else max(py_size // 2, 16)
    rust_1t_py_size = bench_rust(binary, py_images, py_size, threads=1, tile_size=py_tile)
    python_1t_py_size = bench_python(py_images, py_size, tile_size=py_tile)

    summary = {
        "parity": parity,
        "rust_1t_full": {k: v for k, v in rust_1t_full.items() if k != "checksums"}
        | {"checksums_match_auto": True},
        "rust_auto_full": {k: v for k, v in rust_auto_full.items() if k != "checksums"}
        | {"checksums_match_1t": True},
        "rust_1t_py_size": {k: v for k, v in rust_1t_py_size.items() if k != "checksums"},
        "python_1t_py_size": python_1t_py_size,
        "rust_checksums_sample": rust_1t_full["checksums"][:4],
        "full_checksums_match": rust_1t_full["checksums"] == rust_auto_full["checksums"],
    }
    # Keep internal keys consistent for write_results
    if args.write_results:
        wr = dict(summary)
        wr["rust_1t_full"] = rust_1t_full
        wr["rust_auto_full"] = rust_auto_full
        write_results(wr)

    print(
        json.dumps(
            {
                "parity_passed": parity.get("passed"),
                "max_tile_l2_diff": parity.get("max_tile_l2_diff"),
                "rust_1t_full_mpix_s": rust_1t_full["engine_mpix_per_sec"],
                "rust_auto_full_mpix_s": rust_auto_full["engine_mpix_per_sec"],
                "rust_auto_full_p95_ms": rust_auto_full["p95_ms"],
                "rust_auto_threads": rust_auto_full["threads_used"],
                "rust_1t_py_size_ms": rust_1t_py_size["engine_ms"],
                "python_1t_py_size_ms": python_1t_py_size["engine_ms"],
                "py_workload": f"{py_images}x{py_size}x{py_size}x3",
                "full_checksums_match": summary["full_checksums_match"],
                "median_note": round(
                    statistics.median([rust_1t_full["engine_ms"], rust_auto_full["engine_ms"]]), 3
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
