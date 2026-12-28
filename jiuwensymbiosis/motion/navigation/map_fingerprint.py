# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compare the live Nav2 OccupancyGrid to the raster underlying a frozen map binding."""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _number(value: Any, key: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"Expected finite number for map {key}")
    return float(value)


def normalize_map(meta: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(meta, Mapping):
        raise ValueError("Expected a map metadata mapping")
    origin = meta.get("origin", [0, 0, 0])
    if not isinstance(origin, (tuple, list)) or len(origin) != 3:
        raise ValueError("Expected map origin [x, y, yaw]")
    resolution = _number(meta.get("resolution"), "resolution")
    if resolution <= 0:
        raise ValueError("Map resolution must be positive")
    lo = _number(meta.get("free_thresh", 0.25), "free_thresh")
    hi = _number(meta.get("occupied_thresh", 0.65), "occupied_thresh")
    if not 0 <= lo < hi <= 1:
        raise ValueError("Invalid occupancy thresholds")
    negate = meta.get("negate", 0)
    if type(negate) not in (bool, int) or negate not in (0, 1):
        raise ValueError("Expected negate 0 or 1")
    mode = str(meta.get("mode", "trinary")).strip().lower()
    if mode not in ("trinary", "scale", "raw"):
        raise ValueError("Invalid occupancy map mode")
    return {
        "resolution": resolution,
        "origin": [_number(v, "origin") for v in origin],
        "negate": int(negate),
        "occupied_thresh": hi,
        "free_thresh": lo,
        "mode": mode,
    }


def _read_artifact(path: Path, image: Path | None = None) -> tuple[dict[str, Any], bytes]:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    meta = normalize_map(raw)
    name = raw.get("image")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a nonempty map image path")
    target = (path.parent / name).resolve()
    if not target.is_relative_to(path.parent):
        raise ValueError("Map image path escapes map directory")
    if image is not None and image.resolve() != target:
        raise ValueError("Explicit map image differs from YAML image")
    return meta, target.read_bytes()


def compute_map_fingerprint(map_yaml_path: Path | str, map_pgm_path: Path | str | None = None) -> str:
    """Hash the YAML parameters and the exact image referenced by that YAML."""
    return _artifact_fingerprint(*_read_artifact(Path(map_yaml_path), Path(map_pgm_path) if map_pgm_path else None))


def _artifact_fingerprint(raw_yaml: dict[str, Any], image_bytes: bytes) -> str:
    """Hash exactly the map parameters and encoded image used for the frozen snapshot."""
    canonical = {key: round(v, 6) if isinstance(v, float) else v for key, v in raw_yaml.items()}
    canonical["origin"] = [round(v, 6) for v in raw_yaml["origin"]]
    canonical_yaml = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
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


def decode_cells(gray: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
    """Nav2 Jazzy occupancy values, bottom-up. Thresholds include their endpoints."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError("Expected a nonempty 8-bit grayscale raster")
    if meta["mode"] == "raw":
        cells = np.where(gray <= 100, gray.astype(np.int16), -1)
    else:
        lo, hi = meta["free_thresh"], meta["occupied_thresh"]
        prob = gray.astype(np.float32) / 255
        if not meta["negate"]:
            prob = 1 - prob
        mid = np.floor((prob - lo) / (hi - lo) * 100 + 0.5) if meta["mode"] == "scale" else -1
        cells = np.where(prob <= lo, 0, np.where(prob >= hi, 100, mid))
    return np.ascontiguousarray(cells[::-1], dtype=np.int8)


def read_grid(path: Path, image_path: Path | None = None) -> tuple[dict[str, Any], np.ndarray, str]:
    from PIL import Image

    meta, encoded = _read_artifact(path, image_path)
    with Image.open(io.BytesIO(encoded)) as image:
        if image.mode != "L":
            raise ValueError("A grayscale occupancy map is required")
        cells = decode_cells(np.asarray(image), meta)
    return meta, cells, _artifact_fingerprint(meta, encoded)


def read_map_reference(path: Path) -> tuple[str, str]:
    """Return both the artifact fingerprint and its Nav2 Jazzy grid digest."""
    meta, cells, fingerprint = read_grid(path)
    x, y, yaw = meta["origin"]
    return fingerprint, grid_digest(cells, meta["resolution"], (x, y, yaw))
