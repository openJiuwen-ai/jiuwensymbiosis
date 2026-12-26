# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compare the live Nav2 OccupancyGrid to the raster underlying a frozen map binding."""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _normalize_map_yaml(raw: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical numeric/semantic parameters from a Nav2/ROS ``map.yaml``."""
    origin = raw.get("origin") or [0.0, 0.0, 0.0]
    norm_origin = [round(float(v), 6) for v in origin]
    return {
        "resolution": round(float(raw.get("resolution", 0.0)), 6),
        "origin": norm_origin,
        "negate": int(raw.get("negate", 0)),
        "occupied_thresh": round(float(raw.get("occupied_thresh", 0.65)), 6),
        "free_thresh": round(float(raw.get("free_thresh", 0.25)), 6),
        "mode": str(raw.get("mode", "trinary")),
    }


def compute_map_fingerprint(map_yaml_path: Path | str, map_pgm_path: Path | str) -> str:
    """Compute ``SHA-256(canonical map.yaml params + map.pgm bytes)[:16]``."""
    yaml_path = Path(map_yaml_path)
    pgm_path = Path(map_pgm_path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing map.yaml: {yaml_path}")
    if not pgm_path.is_file():
        raise FileNotFoundError(f"Missing map.pgm: {pgm_path}")
    raw_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw_yaml, dict):
        raise ValueError(f"Expected YAML mapping in {yaml_path}")
    return _artifact_fingerprint(raw_yaml, pgm_path.read_bytes())


def _artifact_fingerprint(raw_yaml: dict[str, Any], image_bytes: bytes) -> str:
    """Hash exactly the map parameters and encoded image used for the frozen snapshot."""
    canonical_yaml = json.dumps(_normalize_map_yaml(raw_yaml), sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical_yaml + b"\x00")
    digest.update(image_bytes)
    return digest.hexdigest()[:16]


def grid_digest(cells: np.ndarray, resolution: float, origin: tuple[float, float, float]) -> str:
    """Canonical bottom-up int8 grid, including dimensions and metric transform."""
    if cells.ndim != 2 or not cells.size:
        raise ValueError("expected a nonempty 2-D occupancy grid")
    if resolution <= 0 or not all(map(math.isfinite, (*origin, resolution))):
        raise ValueError("invalid occupancy grid geometry")
    x, y, yaw = origin
    # Nav2 transports resolution as float32 and yaw as a quaternion. Normalize the
    # latter across the +/-pi boundary, including signed zero, before hashing.
    orientation = tuple(round(v, 12) or 0.0 for v in (math.sin(yaw), math.cos(yaw)))
    digest = hashlib.sha256(struct.pack("<IIfdddd", *cells.shape, resolution, x, y, *orientation))
    digest.update(np.ascontiguousarray(cells, dtype=np.int8).data)
    return digest.hexdigest()


def read_map_reference(path: Path) -> tuple[str, str]:
    """Return both the existing artifact fingerprint and its Nav2 Jazzy grid digest."""
    from PIL import Image

    meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    image_path = (path.parent / meta["image"]).resolve()
    if not image_path.is_relative_to(path.parent.resolve()):
        raise ValueError("map image outside map directory")
    encoded = image_path.read_bytes()
    with Image.open(io.BytesIO(encoded)) as image:
        if image.mode != "L":
            raise ValueError("a grayscale occupancy map is required")
        gray = np.asarray(image)
    mode = str(meta.get("mode", "trinary")).lower()
    if mode == "raw":
        cells = np.where(gray <= 100, gray.astype(np.int16), -1)
    elif mode in ("trinary", "scale"):
        lo, hi = float(meta["free_thresh"]), float(meta["occupied_thresh"])
        if not 0 <= lo < hi <= 1:
            raise ValueError("invalid occupancy thresholds")
        prob = gray.astype(np.float32) / 255
        if not int(meta["negate"]):
            prob = 1 - prob
        mid = np.floor((prob - lo) / (hi - lo) * 100 + 0.5) if mode == "scale" else -1
        cells = np.where(prob <= lo, 0, np.where(prob >= hi, 100, mid))
    else:
        raise ValueError(f"unknown occupancy map mode: {mode}")
    x, y, yaw = meta["origin"]
    return _artifact_fingerprint(meta, encoded), grid_digest(cells[::-1], float(meta["resolution"]), (x, y, yaw))
