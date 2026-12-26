# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Pure NumPy/SciPy circular footprint geometry for 2-D occupancy grids in metres.

Kept free of ROS 2, Agent SDK, and simulator imports so both ``perception.grid2d``
and isolated ``python -I`` simulator workers share a single implementation.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import binary_erosion


def disk_kernel(radius_m: float, resolution_m: float) -> tuple[int, np.ndarray]:
    radius = max(1, math.ceil(radius_m / resolution_m))
    squared = np.square(np.arange(-radius, radius + 1))
    return radius, np.add.outer(squared, squared) <= radius * radius


def eroded_free_mask(free: np.ndarray, resolution_m: float, radius_m: float) -> np.ndarray:
    if radius_m <= 0:
        return free.copy()
    _, disk = disk_kernel(radius_m, resolution_m)
    return np.asarray(binary_erosion(free, structure=disk, border_value=0), dtype=bool)
