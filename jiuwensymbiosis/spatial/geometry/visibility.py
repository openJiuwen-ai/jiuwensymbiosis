"""Evaluate surface visibility against captured depth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jiuwensymbiosis.spatial.evidence.observation import Observation
from jiuwensymbiosis.spatial.geometry.projection import detect_sparse_depth_stride


@dataclass(frozen=True)
class FrustumVisibilityResult:
    """Unified 3-D frustum visibility & sparse-depth foreground occlusion summary."""

    status: str  # "clear_in_view" | "out_of_view" | "invalid_depth" | "occluded"
    in_view_ratio: float
    valid_depth_ratio: float
    occluded_ratio: float
    visible_points: np.ndarray
    unoccluded_points: np.ndarray
    valid_ray_cells: int = 0
    cleared_ray_cells: int = 0
    supported_ray_cells: int = 0

    @property
    def supports_absence(self) -> bool:
        """Require positive free-space evidence on a majority of independently sampled rays."""
        return (
            self.status == "clear_in_view"
            and self.cleared_ray_cells >= 6
            and 2 * self.cleared_ray_cells > self.valid_ray_cells
        )


def _evaluate_depth_occlusion(
    uv: np.ndarray,
    cam_z: np.ndarray,
    depth_m: np.ndarray,
    *,
    occlusion_margin_m: float,
    min_depth_m: float,
    max_depth_m: float,
    sparse_stride_px: int | None = None,
    prefer_direct_pixel: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate valid-depth, foreground-occlusion and cleared-surface masks for projected integer ``uv`` pixels."""
    height, width = depth_m.shape[:2]
    measured = depth_m[uv[:, 1], uv[:, 0]]
    stride = sparse_stride_px if sparse_stride_px is not None else detect_sparse_depth_stride(depth_m)
    if stride > 1:
        u0, v0 = (uv[:, 0] // stride) * stride, (uv[:, 1] // stride) * stride
        u1, v1 = np.minimum(width - 1, u0 + stride), np.minimum(height - 1, v0 + stride)
        corners = np.stack((depth_m[v0, u0], depth_m[v0, u1], depth_m[v1, u0], depth_m[v1, u1]), axis=1)
        valid_c = np.isfinite(corners) & (corners > min_depth_m) & (corners < max_depth_m)
        valid_mask = np.any(valid_c, axis=1)
        max_corner = np.max(np.where(valid_c, corners, np.inf), axis=1)
        sparse_occ = np.all(valid_c, axis=1) & (cam_z > (max_corner + occlusion_margin_m))
        # A single background sample beside an object edge does not clear a sparse cell.
        cleared = np.all(valid_c & (corners > cam_z[:, None] + occlusion_margin_m), axis=1)
        if not prefer_direct_pixel:
            return valid_mask, sparse_occ, cleared
        d_valid = np.isfinite(measured) & (measured > min_depth_m) & (measured < max_depth_m)
        return (
            d_valid | valid_mask,
            np.where(np.isfinite(measured), d_valid & (cam_z > measured + occlusion_margin_m), sparse_occ),
            cleared,
        )
    valid_mask = np.isfinite(measured) & (measured > min_depth_m) & (measured < max_depth_m)
    return (
        valid_mask,
        valid_mask & (cam_z > measured + occlusion_margin_m),
        valid_mask & (measured > cam_z + occlusion_margin_m),
    )


def evaluate_surface_visibility(
    points_map_m: np.ndarray,
    t_map_camera: np.ndarray,
    intrinsics_k: np.ndarray,
    depth_m: np.ndarray,
    *,
    occlusion_margin_m: float = 0.12,
    min_in_view_ratio: float = 0.35,
    min_valid_depth_ratio: float = 0.40,
    max_occluded_ratio: float = 0.45,
    min_depth_m: float = 0.1,
    max_depth_m: float = 15.0,
    sparse_stride_px: int | None = None,
) -> FrustumVisibilityResult:
    """Project 3-D map points into a camera frustum and classify sparse-depth visibility/occlusion."""
    pts = np.asarray(points_map_m, dtype=np.float64).reshape(-1, 3)
    t_mc, k, depth_arr = (
        np.asarray(t_map_camera, dtype=np.float64),
        np.asarray(intrinsics_k, dtype=np.float64),
        np.asarray(depth_m, dtype=np.float64),
    )
    pts_cam = (pts - t_mc[:3, 3]) @ t_mc[:3, :3]
    height, width = depth_arr.shape[:2]
    in_front = pts_cam[:, 2] > min_depth_m
    safe_z = np.where(in_front, pts_cam[:, 2], 1.0)
    u = np.where(in_front, k[0, 0] * pts_cam[:, 0] / safe_z + k[0, 2], -1.0)
    v = np.where(in_front, k[1, 1] * pts_cam[:, 1] / safe_z + k[1, 2], -1.0)
    in_bounds = in_front & (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
    in_view_ratio = float(np.mean(in_bounds)) if len(pts) > 0 else 0.0
    if in_view_ratio < min_in_view_ratio:
        return FrustumVisibilityResult("out_of_view", in_view_ratio, 0.0, 0.0, pts, np.empty((0, 3)))

    visible_pts = pts[in_bounds]
    uv = np.column_stack(
        (
            np.clip(np.floor(u[in_bounds]).astype(int), 0, width - 1),
            np.clip(np.floor(v[in_bounds]).astype(int), 0, height - 1),
        )
    )
    stride = sparse_stride_px if sparse_stride_px is not None else detect_sparse_depth_stride(depth_arr)
    valid_mask, occluded_mask, cleared_mask = _evaluate_depth_occlusion(
        uv,
        pts_cam[in_bounds, 2],
        depth_arr,
        occlusion_margin_m=occlusion_margin_m,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        sparse_stride_px=stride,
    )
    valid_r = float(np.mean(valid_mask)) if len(valid_mask) > 0 else 0.0
    occ_r = float(np.mean(occluded_mask[valid_mask])) if np.any(valid_mask) else 0.0
    unocc_pts = visible_pts[~occluded_mask]
    if valid_r < min_valid_depth_ratio:
        return FrustumVisibilityResult("invalid_depth", in_view_ratio, valid_r, 0.0, visible_pts, unocc_pts)
    status = "occluded" if occ_r >= max_occluded_ratio else "clear_in_view"
    # Count each native ray cell once, including when several depths project to it. A return
    # beyond the nearest historical surface is evidence that this surface is no longer there.
    cell_ids = (uv[:, 1] // stride) * width + uv[:, 0] // stride
    # An actual return at the old depth is affirmative surface evidence. Use a measured
    # native pixel (never interpolate across a foreground edge) nearest the projection.
    sample_x, sample_y = uv.T
    if stride > 1:
        sample_x = np.clip(np.rint(u[in_bounds] / stride).astype(int) * stride, 0, width - 1)
        sample_y = np.clip(np.rint(v[in_bounds] / stride).astype(int) * stride, 0, height - 1)
    native_ids = sample_y * width + sample_x
    measured = depth_arr[sample_y, sample_x]
    expected = pts_cam[in_bounds, 2]
    # Compare only the nearest historical layer on each measured ray.
    order = np.lexsort((expected, native_ids))
    first = order[np.unique(native_ids[order], return_index=True)[1]]
    supported = (
        valid_mask[first]
        & np.isfinite(measured[first])
        & (measured[first] > min_depth_m)
        & (measured[first] < max_depth_m)
        & (np.abs(measured[first] - expected[first]) <= occlusion_margin_m)
    )
    # Count support in the same cells as clear/valid below.
    supported_count = int(np.unique(cell_ids[first[supported]]).size)
    return FrustumVisibilityResult(
        status,
        in_view_ratio,
        valid_r,
        occ_r,
        visible_pts,
        unocc_pts,
        int(np.unique(cell_ids[valid_mask]).size),
        int(np.unique(cell_ids[cleared_mask]).size),
        supported_count,
    )


def surface_in_view(
    points: np.ndarray,
    observation: Observation,
    *,
    occlusion_margin_m: float | None = None,
    sparse_stride_px: int | None = None,
) -> np.ndarray:
    """Exclude remembered points outside the current camera, never outside a mask."""
    transform, k = observation.map_from_camera, observation.intrinsics
    camera = (points - transform[:3, 3]) @ transform[:3, :3]
    front = camera[:, 2] > 1e-6
    selected = points[front]
    camera = camera[front]
    pixels = camera[:, :2] / camera[:, 2, None] * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
    height, width = observation.depth_m.shape
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    selected = selected[inside]
    if occlusion_margin_m is not None and len(selected):
        uv = np.floor(pixels[inside]).astype(int)
        _, occluded, _ = _evaluate_depth_occlusion(
            uv,
            camera[inside, 2],
            observation.depth_m,
            occlusion_margin_m=occlusion_margin_m,
            min_depth_m=0.0,
            max_depth_m=float("inf"),
            sparse_stride_px=sparse_stride_px,
            prefer_direct_pixel=True,
        )
        selected = selected[~occluded]
    return np.asarray(selected)


def sample_aabb_surface_points(
    bbox_min: tuple[float, float, float],
    bbox_max: tuple[float, float, float],
    grid_n: int = 3,
) -> np.ndarray:
    xs = np.linspace(bbox_min[0], bbox_max[0], grid_n)
    ys = np.linspace(bbox_min[1], bbox_max[1], grid_n)
    zs = np.linspace(bbox_min[2], bbox_max[2], grid_n)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float32)
