"""Thin stdlib-only subprocess JSON adapter for the leafmd Rust CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

MASK64 = 0xFFFFFFFFFFFFFFFF


def find_leafmd_binary(repo_root: Path | None = None) -> Path:
    """Locate a compiled leafmd binary in release, debug, or PATH."""
    base = repo_root or Path(__file__).resolve().parent.parent
    for candidate in (
        base / "target" / "release" / "leafmd",
        base / "target" / "debug" / "leafmd",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    found = shutil.which("leafmd")
    if found:
        return Path(found)
    raise FileNotFoundError("leafmd binary not found; run `cargo build --release` first")


def _splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def generate_synthetic_srgb(
    seed: int,
    index: int,
    width: int,
    height: int,
    channels: int,
) -> list[int]:
    """Generate byte-identical synthetic sRGB image data matching the Rust CLI."""
    total = width * height * channels
    state = (seed + index * 0x517CC1B727220A95) & MASK64
    buf = bytearray()
    while len(buf) < total:
        state, val = _splitmix64_next(state)
        chunk = val.to_bytes(8, "little")
        buf.extend(chunk[: min(8, total - len(buf))])
    return list(buf)


def run_batch(
    request: dict[str, Any],
    *,
    bin_path: Path | None = None,
    threads: int | None = None,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Invoke the leafmd CLI with a JSON request and return the parsed JSON response."""
    binary = bin_path or find_leafmd_binary()
    cmd = [str(binary)]
    if threads is not None:
        cmd.extend(["--threads", str(threads)])

    payload = json.dumps(request)
    proc = subprocess.run(
        cmd,
        input=payload,
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        msg = proc.stderr.strip() or f"leafmd exited with status {proc.returncode}"
        raise RuntimeError(msg)
    return json.loads(proc.stdout)
