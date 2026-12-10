"""Project and downsample observed depth surfaces."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion

from jiuwensymbiosis.spatial.evidence.observation import Detection, Observation
from jiuwensymbiosis.spatial.evidence.policy import MemoryPolicy
from jiuwensymbiosis.utils.geometry import pixels_and_depths_to_camera_xyz


def downsample(points: np.ndarray, policy: MemoryPolicy) -> np.ndarray:
    if points.size == 0:
        return points
    _, indices = np.unique(np.floor(points / policy.voxel_m).astype(np.int64), axis=0, return_index=True)
    selected = points[np.sort(indices)]
    if len(selected) > policy.max_points:
        selected = selected[np.linspace(0, len(selected) - 1, policy.max_points, dtype=int)]
    return selected


def project(
    observation: Observation, detection: Detection, policy: MemoryPolicy
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Reject mixed boundary pixels; sparse depth stays sparse."""
    if detection.mask.shape != observation.depth_m.shape:
        raise ValueError("Mask must match original RGB-D dimensions")
    inside = binary_erosion(detection.mask, iterations=1)
    v, u = np.nonzero(inside & np.isfinite(observation.depth_m))
    z = observation.depth_m[v, u]
    quality = {
        "mask_pixels": int(detection.mask.sum()),
        "interior_pixels": int(inside.sum()),
        "valid_depth_pixels": len(z),
        "depth_coverage_fraction": len(z) / max(1, int(inside.sum())),
        "retained_depth_pixels": 0,
        "surface_voxels": 0,
        "depth_range_m": [float(z.min()), float(z.max())] if len(z) else None,
        "material_depth_verified": False,
    }
    if len(z) < policy.min_points:
        return np.empty((0, 3)), np.zeros(24), quality
    lo, hi = np.quantile(z, [0.02, 0.98])
    keep = (z >= lo) & (z <= hi)
    u, v, z = u[keep], v[keep], z[keep]
    k, t = observation.intrinsics, observation.map_from_camera
    camera = pixels_and_depths_to_camera_xyz(u, v, z, k) / 1000.0
    points = downsample(camera @ t[:3, :3].T + t[:3, 3], policy)
    quality.update(retained_depth_pixels=len(z), surface_voxels=len(points))
    colors = observation.rgb[v, u]
    histogram = np.concatenate(
        [np.histogram(colors[:, channel], bins=8, range=(0, 256))[0] for channel in range(3)]
    ).astype(float)
    histogram /= np.linalg.norm(histogram)
    return points, histogram, quality


def detect_sparse_depth_stride(depth_m: np.ndarray) -> int:
    """Detect regular sparse depth sampling stride (e.g., 4 or 8) without inventing values.

    Uses the GCD of valid sample coordinates so entire missing rows/columns (e.g. glass
    or out-of-range regions) do not inflate the step or create an X/Y mismatch.
    Returns 1 for dense depth or irregular missing-depth patterns.
    """
    ys, xs = np.nonzero(np.isfinite(depth_m) & (depth_m > 0))
    if len(xs) < 16:
        return 1
    height, width = depth_m.shape
    ux = np.unique(xs)
    uy = np.unique(ys)
    # Exclude the trailing edge pixel that sample_depth() appends (width-1 / height-1).
    ux_inner = ux[ux < width - 1]
    uy_inner = uy[uy < height - 1]
    if len(ux_inner) < 4 or len(uy_inner) < 4:
        return 1
    dx = int(np.gcd.reduce(np.diff(ux_inner)))
    dy = int(np.gcd.reduce(np.diff(uy_inner)))
    if dx != dy or dx <= 1 or dx > 32:
        return 1
    if np.all(ux_inner % dx == 0) and np.all(uy_inner % dy == 0):
        return dx
    return 1
