"""Unit tests for python/leafmd_py.py subprocess adapter."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import leafmd_py  # noqa: E402


class TestLeafMdAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        subprocess.run(["cargo", "build"], cwd=ROOT, check=True)
        cls.binary = ROOT / "target" / "debug" / "leafmd"

    def test_synthetic_matches_explicit_pixels(self) -> None:
        seed, width, height, channels = 123, 16, 12, 3
        tile = {
            "tile_w": 8,
            "tile_h": 8,
            "stride_x": 4,
            "stride_y": 4,
            "pad_mode": "reflect",
        }
        norm = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}

        syn_req = {
            "mode": "synthetic",
            "seed": seed,
            "count": 2,
            "width": width,
            "height": height,
            "channels": channels,
            "resize": {"width": 12, "height": 10},
            "tile": tile,
            "norm": norm,
            "calibration": "kl",
            "include_tiles": True,
        }
        pix_req = {
            "mode": "pixels",
            "images": [
                {
                    "width": width,
                    "height": height,
                    "channels": channels,
                    "color_space": "srgb",
                    "data": leafmd_py.generate_synthetic_srgb(
                        seed, idx, width, height, channels
                    ),
                }
                for idx in range(2)
            ],
            "resize": {"width": 12, "height": 10},
            "tile": tile,
            "norm": norm,
            "calibration": "kl",
            "include_tiles": True,
        }

        r_syn = leafmd_py.run_batch(syn_req, bin_path=self.binary, threads=1)
        r_pix = leafmd_py.run_batch(pix_req, bin_path=self.binary, threads=2)
        self.assertEqual(len(r_syn["images"]), 2)
        for a, b in zip(r_syn["images"], r_pix["images"]):
            self.assertEqual(a["checksum_fnv64"], b["checksum_fnv64"])
            self.assertEqual(a["stats"], b["stats"])
            self.assertEqual(a["kl_threshold"], b["kl_threshold"])

    def test_invalid_request_raises_runtime_error(self) -> None:
        with self.assertRaises(RuntimeError):
            leafmd_py.run_batch({"mode": "unknown"}, bin_path=self.binary)

    def test_benchmark_calibrate_channel_guard_and_sparse_tail(self) -> None:
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import bench

        with self.assertRaises(ValueError):
            bench.calibrate_py([0.1, 0.2], 2, "minmax")
        sparse = [0.0] * 100 + [0.01] * 20 + [10.0]
        stats, threshold = bench.calibrate_py(sparse, 1, "kl")
        self.assertIsNotNone(threshold)
        self.assertGreater(stats["scale"], 0.0)
        self.assertLess(threshold, 10.0)


if __name__ == "__main__":
    unittest.main()
