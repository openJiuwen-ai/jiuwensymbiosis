# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Shared 2-D ROS/Nav2 occupancy grid primitive with yawed origins and inflated reachability."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.ndimage import label as nd_label

from jiuwensymbiosis.perception.grid_geometry import disk_kernel, eroded_free_mask
from jiuwensymbiosis.utils.geometry import points_in_polygon_2d as points_in_polygon_2d

DEFAULT_FREE_THRESH = 0.196
DEFAULT_OCCUPIED_THRESH = 0.65


def world_to_grid_xy(
    x_m: float, y_m: float, origin_xy: tuple[float, float], resolution_m: float, origin_yaw_rad: float = 0.0
) -> tuple[float, float]:
    """Transform map/world ``(x_m, y_m)`` into continuous grid coordinates ``(gx, gy)``."""
    dx, dy = float(x_m) - origin_xy[0], float(y_m) - origin_xy[1]
    if abs(origin_yaw_rad) > 1e-9:
        c, s = math.cos(-origin_yaw_rad), math.sin(-origin_yaw_rad)
        dx, dy = c * dx - s * dy, s * dx + c * dy
    return dx / resolution_m, dy / resolution_m


def grid_to_world_xy(
    gx: float, gy: float, origin_xy: tuple[float, float], resolution_m: float, origin_yaw_rad: float = 0.0
) -> tuple[float, float]:
    """Transform continuous grid coordinates ``(gx, gy)`` back into map/world ``(x_m, y_m)``."""
    lx, ly = gx * resolution_m, gy * resolution_m
    if abs(origin_yaw_rad) > 1e-9:
        c, s = math.cos(origin_yaw_rad), math.sin(origin_yaw_rad)
        lx, ly = c * lx - s * ly, s * lx + c * ly
    return origin_xy[0] + lx, origin_xy[1] + ly


class OccupancyGrid2D:
    """2-D occupancy grid in canonical bottom-up layout (row 0 = ``origin_y``)."""

    def __init__(
        self,
        grid_free: np.ndarray,
        *,
        resolution_m: float,
        origin_xy: tuple[float, float],
        origin_yaw_rad: float = 0.0,
        grid_occupied: np.ndarray | None = None,
    ) -> None:
        self.grid_free = np.asarray(grid_free, dtype=bool)
        self.grid_occupied = np.asarray(grid_occupied, dtype=bool) if grid_occupied is not None else ~self.grid_free
        self.height, self.width = self.grid_free.shape
        self.resolution_m = float(resolution_m)
        self.origin_x = float(origin_xy[0])
        self.origin_y = float(origin_xy[1])
        self.origin_yaw_rad = float(origin_yaw_rad)
        if not (math.isfinite(self.resolution_m) and self.resolution_m > 0.0):
            raise ValueError(f"resolution_m must be finite and positive, got {resolution_m!r}")
        if not all(math.isfinite(v) for v in (self.origin_x, self.origin_y, self.origin_yaw_rad)):
            raise ValueError("OccupancyGrid2D origin must be finite")

    @property
    def grid_free_top_down(self) -> np.ndarray:
        return np.flipud(self.grid_free)

    @property
    def grid_occupied_top_down(self) -> np.ndarray:
        return np.flipud(self.grid_occupied)

    @property
    def grid_unknown(self) -> np.ndarray:
        return np.asarray((~self.grid_free) & (~self.grid_occupied), dtype=bool)

    @classmethod
    def from_pgm_and_meta(cls, pgm_u8: np.ndarray, meta: Mapping[str, Any]) -> OccupancyGrid2D:
        pgm_arr = np.asarray(pgm_u8)
        if pgm_arr.ndim == 3:
            pgm_arr = pgm_arr[..., 0]
        img = pgm_arr.astype(np.float32)
        negate = int(meta.get("negate", 0))
        occ_prob = (img / 255.0) if negate else (255.0 - img) / 255.0
        free_th = float(meta.get("free_thresh", DEFAULT_FREE_THRESH))
        occ_th = float(meta.get("occupied_thresh", DEFAULT_OCCUPIED_THRESH))
        mode = str(meta.get("mode", "trinary")).strip().lower()
        # ROS map_saver writes 205 ((255-205)/255 = 0.196078) for unknown cells in trinary mode while
        # often emitting free_thresh=0.25 in map.yaml; never classify trinary 205 unknown sentinel as free!
        trinary_unknown = (pgm_arr == 205) if (mode == "trinary" and not negate) else np.zeros_like(pgm_arr, dtype=bool)
        origin = meta.get("origin") or [0.0, 0.0, 0.0]
        return cls(
            np.flipud((occ_prob < free_th) & ~trinary_unknown),
            resolution_m=float(meta["resolution"]),
            origin_xy=(float(origin[0]), float(origin[1])),
            origin_yaw_rad=float(origin[2]) if len(origin) >= 3 else 0.0,
            grid_occupied=np.flipud((occ_prob > occ_th) & ~trinary_unknown),
        )

    @classmethod
    def from_map_files(cls, map_yaml_path: Path | str, map_pgm_path: Path | str | None = None) -> OccupancyGrid2D:
        from PIL import Image

        yaml_path = Path(map_yaml_path).resolve()
        meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if map_pgm_path is not None:
            pgm_path = Path(map_pgm_path)
        else:
            raw_image = str(meta["image"])
            if not raw_image or "\x00" in raw_image:
                raise ValueError(f"Invalid map image path in {yaml_path}: {raw_image!r}")
            pgm_path = (yaml_path.parent / raw_image).resolve()
            if not pgm_path.is_relative_to(yaml_path.parent):
                raise ValueError(f"Map image path escapes map directory: {raw_image!r}")
        return cls.from_pgm_and_meta(np.asarray(Image.open(pgm_path).convert("L"), dtype=np.uint8), meta)

    def world_to_cell(self, x_m: float, y_m: float) -> tuple[int, int]:
        gx, gy = world_to_grid_xy(x_m, y_m, (self.origin_x, self.origin_y), self.resolution_m, self.origin_yaw_rad)
        return int(math.floor(gy)), int(math.floor(gx))

    def world_points_to_cells(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(xy, dtype=np.float64)
        dx, dy = pts[:, 0] - self.origin_x, pts[:, 1] - self.origin_y
        if abs(self.origin_yaw_rad) > 1e-9:
            c, s = math.cos(-self.origin_yaw_rad), math.sin(-self.origin_yaw_rad)
            dx, dy = c * dx - s * dy, s * dx + c * dy
        return np.floor(dy / self.resolution_m).astype(np.int64), np.floor(dx / self.resolution_m).astype(np.int64)

    def cell_to_world(self, row: float, col: float) -> tuple[float, float]:
        return grid_to_world_xy(
            col + 0.5, row + 0.5, (self.origin_x, self.origin_y), self.resolution_m, self.origin_yaw_rad
        )

    def world_to_top_down_rc(self, x_m: float, y_m: float) -> tuple[int, int]:
        row, col = self.world_to_cell(x_m, y_m)
        return self.height - 1 - row, col

    def top_down_rc_to_world(self, r: float, c: float) -> tuple[float, float]:
        return self.cell_to_world(self.height - 1 - r, c)

    def in_bounds(self, row: int, col: int) -> bool:
        return bool(0 <= row < int(self.height) and 0 <= col < int(self.width))

    def _disk_kernel(self, robot_radius_m: float) -> tuple[int, np.ndarray]:
        return disk_kernel(robot_radius_m, self.resolution_m)

    def eroded_free_mask(self, robot_radius_m: float) -> np.ndarray:
        """Free cells whose entire circular footprint stays free and in bounds."""
        return eroded_free_mask(self.grid_free, self.resolution_m, robot_radius_m)

    def is_footprint_free(self, x_m: float, y_m: float, robot_radius_m: float) -> bool:
        r0, c0 = self.world_to_cell(x_m, y_m)
        rad, disk = self._disk_kernel(robot_radius_m)
        rows = slice(r0 - rad, r0 + rad + 1)
        cols = slice(c0 - rad, c0 + rad + 1)
        if rows.start < 0 or rows.stop > self.height:
            return False
        if cols.start < 0 or cols.stop > self.width:
            return False
        return bool(np.all(self.grid_free[rows, cols][disk]))

    def has_line_of_sight(self, x0: float, y0: float, x1: float, y1: float, *, stop_short_m: float = 0.30) -> bool:
        dist = math.hypot(x1 - x0, y1 - y0)
        eff = max(0.0, dist - stop_short_m)
        steps = max(2, int(math.ceil(eff / (0.5 * self.resolution_m))))
        scale = eff / max(dist, 1e-6)
        for i in range(1, steps + 1):
            t = (i / steps) * scale
            rr, cc = self.world_to_cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            if not self.in_bounds(rr, cc) or not bool(self.grid_free[rr, cc]):
                return False
        return True

    def reachable_mask(self, start_xy: tuple[float, float], robot_radius_m: float) -> np.ndarray:
        """Connected obstacle-inflated free-space component reachable by a ``robot_radius_m`` robot."""
        sr, sc = self.world_to_cell(start_xy[0], start_xy[1])
        visited = np.zeros((self.height, self.width), dtype=bool)
        if not self.in_bounds(sr, sc) or not self.grid_free[sr, sc]:
            return visited
        passable = self.eroded_free_mask(robot_radius_m)
        if not passable[sr, sc]:
            return visited
        labels, _ = nd_label(passable)
        seed_label = int(labels[sr, sc])
        return np.asarray(labels == seed_label, dtype=bool) if seed_label > 0 else visited
