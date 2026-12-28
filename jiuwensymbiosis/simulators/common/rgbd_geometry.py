"""Base-frame geometry for RGB-D captures, shared by the worker and every engine.

An engine sampler returns pixels, depth and the world-from-camera transform of
the camera that produced them. Binding that observation to the robot is engine
neutral: it only needs the measured base sample from ``base_motion.measure``.
"""

from __future__ import annotations

import math
from itertools import product

import numpy as np


def base_from_camera(world_from_camera: np.ndarray, base_state: dict) -> np.ndarray:
    """Gravity-aligned MOZ1 forward/left/up frame; translations in millimetres."""
    yaw = base_state["body_yaw_rad"]
    c, s = math.cos(yaw), math.sin(yaw)
    world_from_base = np.eye(4)
    world_from_base[:3, :3] = np.asarray([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
    world_from_base[:3, 3] = base_state["position_m"]
    transform = np.asarray(np.linalg.inv(world_from_base) @ world_from_camera, dtype=float)
    transform[:3, 3] *= 1000
    return transform


def base_body_bounds(world_bounds: np.ndarray, base_state: dict) -> np.ndarray:
    """Enclose this robot's live physical AABB in its forward/left/up frame.

    Rotating an already axis-aligned world box can enlarge it. That is deliberate:
    this observation guard requires a conservative body envelope, not scene truth.
    """
    bounds = np.asarray(world_bounds, dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError("Robot body bounds unavailable")
    corners = np.array(list(product(*bounds.T)))
    transform = base_from_camera(np.eye(4), base_state)
    points = corners @ transform[:3, :3].T + transform[:3, 3] / 1000
    return np.stack([points.min(axis=0), points.max(axis=0)])
