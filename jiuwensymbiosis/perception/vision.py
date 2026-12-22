# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Cross-vendor vision helpers used by RobotApi.get_grasp_info_simple
(and reusable by future adapters with detector + RGB-D + back-projection).

Three building blocks:

* :func:`detect_and_centroid` — detector detect + median pixel centroid +
  median depth in a small window. Hardware-agnostic.
* :func:`apply_xy_correction` — apply a multi-point xy_transform or
  legacy xy_correction_mm to a back-projected base-frame XYZ. The
  preference order matches the existing robot behavior verbatim.
* :func:`dump_grasp_debug` — write raw RGB + detector overlay + a JSON snapshot
  to disk, for offline correlation with the live test_detector_live.py output.
  Takes an ``extra_info`` dict so adapters can stuff any kinematic details
  the detector detection didn't see (e.g. joint angles at projection time).

Per-vendor projection stays in the
per-vendor api module; this module deliberately knows nothing about it.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from jiuwensymbiosis.errors import InferenceServiceError
from jiuwensymbiosis.perception.detector_client import check_detection_completion, segment_image
from jiuwensymbiosis.perception.object_geometry import _resize_mask_nearest

logger = logging.getLogger(__name__)

# Depth at an image point is the median of the valid depths within this many pixels of it, each
# way: an 11 x 11 window.
_DEPTH_WINDOW_HALF_PX = 5

# Per-run detection index. Each run gets its own output directory (see
# jiuwensymbiosis.utils.logging.current_run_dir), so the counter resets to 1
# whenever the target directory changes — every run's artifacts number from 001.
_GRASP_DEBUG_COUNTER = itertools.count(1)
_GRASP_DEBUG_COUNTER_DIR: Path | None = None


def _next_grasp_index(debug_dir: Path) -> int:
    """Next 1-based artifact index for ``debug_dir``; resets when the dir changes."""
    global _GRASP_DEBUG_COUNTER, _GRASP_DEBUG_COUNTER_DIR
    if debug_dir != _GRASP_DEBUG_COUNTER_DIR:
        _GRASP_DEBUG_COUNTER = itertools.count(1)
        _GRASP_DEBUG_COUNTER_DIR = debug_dir
    return next(_GRASP_DEBUG_COUNTER)


def _run_detect_pick_best(
    rgb: np.ndarray,
    seg_fn: Callable[..., list[dict]],
    object_name: str,
    score_threshold: float,
    log_prefix: str,
) -> dict:
    """Run detector, log every candidate, and return the highest-score result.

    Returns the chosen detector result dict on success, or a ``{"ok": False, ...}``
    failure dict when nothing scores above ``score_threshold``.
    """
    results_raw = seg_fn(rgb, text_prompt=object_name)
    results = [r for r in results_raw if r.get("score", 0.0) >= score_threshold]
    logger.info(
        "%s detector returned %d raw → %d after score>=%.2f",
        log_prefix,
        len(results_raw),
        len(results),
        score_threshold,
    )
    if logger.isEnabledFor(logging.DEBUG):
        for i, r in enumerate(results):
            m = r["mask"]
            logger.debug(
                "%s   cand[%d] score=%.3f label=%r mask_shape=%s n_pixels=%d coverage=%.1f%% box=%s",
                log_prefix,
                i,
                float(r.get("score", 0.0)),
                r.get("label", ""),
                tuple(m.shape),
                int(m.sum()),
                100.0 * float(m.sum()) / (m.shape[0] * m.shape[1]),
                [round(float(b), 1) for b in r["box"][:4]],
            )
    if not results:
        # Carry the below-threshold candidates out with the failure. "Nothing at all" and "an
        # 0.28 hit against a 0.35 gate" call for different next moves — retry closer vs. go look
        # elsewhere — and only the score distinguishes them. Logging it wasn't enough: the caller
        # (and the diagnosis handed to the next LLM turn) got a bare string.
        near = sorted(
            ({"label": str(r.get("label", "")), "score": round(float(r.get("score", 0.0)), 3)} for r in results_raw),
            key=lambda c: -c["score"],
        )[:5]
        return {"ok": False, "reason": "no_detection", "object": object_name, "candidates": near}
    return max(results, key=lambda r: r["score"])


_COLOR_WORDS = (
    "white",
    "black",
    "gray",
    "grey",
    "silver",
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
)


def extract_color_word(text: str) -> str | None:
    """First color word appearing as a whole token in ``text`` (lowercased), else ``None``.

    Lets a caller color-verify a text-grounded detection so a false positive whose pixels
    contradict the prompt's color (e.g. ``"white table"`` grounded on a brown box) can be
    rejected. ``grey``/``silver`` normalise to ``gray``.
    """
    toks = text.lower().replace("-", " ").split()
    for w in _COLOR_WORDS:
        if w in toks:
            return "gray" if w in ("grey", "silver") else w
    return None


def region_color_matches(rgb: np.ndarray, mask: np.ndarray, color_word: str, *, min_pixels: int = 200) -> bool:
    """True if the masked region's mean color is consistent with ``color_word``.

    Rejects open-vocab detector false positives whose pixels contradict the requested
    color. Neutral words (white/black/gray) are judged by brightness + saturation;
    chromatic words by hue. Returns ``True`` (i.e. don't reject) for an unknown color word
    or a region too small to judge, so it can only ever *remove* a clear color contradiction.

    Debug bypass: set ``JIUWEN_SKIP_COLOR_VERIFY`` to disable the gate entirely (always match) —
    e.g. to test a grasp or confirm the face normal on a detection the color gate keeps rejecting.
    """
    if os.environ.get("JIUWEN_SKIP_COLOR_VERIFY"):
        return True
    import colorsys

    m = np.asarray(mask).astype(bool)
    if m.shape[:2] != rgb.shape[:2]:
        ys = (np.arange(rgb.shape[0]) * (m.shape[0] / rgb.shape[0])).astype(int).clip(0, m.shape[0] - 1)
        xs = (np.arange(rgb.shape[1]) * (m.shape[1] / rgb.shape[1])).astype(int).clip(0, m.shape[1] - 1)
        m = m[np.ix_(ys, xs)]
    px = rgb[m].astype(np.float64)
    if px.shape[0] < min_pixels:
        return True
    mean = px.mean(0)
    brightness = float(mean.mean()) / 255.0
    mx = px.max(1)
    mn = px.min(1)
    saturation = float(((mx - mn) / (mx + 1e-6)).mean())  # mean per-pixel saturation
    cw = color_word.lower()
    if cw == "white":
        return saturation < 0.25 and brightness > 0.35
    if cw == "black":
        return brightness < 0.22
    if cw == "gray":
        return saturation < 0.22 and 0.18 <= brightness <= 0.85
    if saturation < 0.20:  # a chromatic color was asked for but the region is neutral
        return False
    r, g, b = mean / 255.0
    hue = colorsys.rgb_to_hsv(r, g, b)[0] * 360.0
    if cw == "brown":  # dark, low-brightness orange/red
        return (hue < 60.0 or hue >= 342.0) and brightness < 0.55
    hue_ranges = {
        "red": [(0, 18), (342, 360)],
        "orange": [(18, 42)],
        "yellow": [(42, 70)],
        "green": [(70, 170)],
        "blue": [(170, 262)],
        "purple": [(262, 315)],
        "pink": [(315, 342)],
    }
    rng = hue_ranges.get(cw)
    return True if rng is None else any(lo <= hue < hi for lo, hi in rng)


def _mask_centroid(
    best: dict,
    img_w: int,
    img_h: int,
    log_prefix: str,
) -> dict:
    """Median mask-pixel centroid, scaled from mask coords to image coords.

    detector mask shape may not match the RGB shape; scaling to image coords keeps
    the caller's pixel→base back-projection (which uses image-resolution K)
    consistent. The caller guarantees ``best["mask"]`` is non-empty.
    """
    ys, xs = np.where(best["mask"])
    mask_h, mask_w = best["mask"].shape[:2]
    u_mask = float(np.median(xs))
    v_mask = float(np.median(ys))
    scale_x = img_w / mask_w
    scale_y = img_h / mask_h
    u = u_mask * scale_x
    v = v_mask * scale_y
    logger.debug(
        "%s centroid: mask=%dx%d (u,v)_mask=(%.1f, %.1f) scale=(%.3f, %.3f) (u,v)_img=(%.1f, %.1f)",
        log_prefix,
        mask_w,
        mask_h,
        u_mask,
        v_mask,
        scale_x,
        scale_y,
        u,
        v,
    )
    return {
        "u": u,
        "v": v,
        "u_mask": u_mask,
        "v_mask": v_mask,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "mask_h": mask_h,
        "mask_w": mask_w,
    }


def _median_depth_window(
    depth_img_m: np.ndarray,
    u: float,
    v: float,
    log_prefix: str,
) -> float | None:
    """Median of valid depths (m) in the 11 x 11 window around (u, v) (``_DEPTH_WINDOW_HALF_PX``); None if none."""
    h, w = depth_img_m.shape
    cu, cv, win = int(round(u)), int(round(v)), _DEPTH_WINDOW_HALF_PX
    x0, x1 = max(0, cu - win), min(w, cu + win + 1)
    y0, y1 = max(0, cv - win), min(h, cv + win + 1)
    patch = depth_img_m[y0:y1, x0:x1]
    valid = patch[(patch > 0) & np.isfinite(patch)]
    logger.debug(
        "%s depth window: x=[%d,%d) y=[%d,%d) patch_size=%d valid=%d depth_range=[%s, %s] median=%s",
        log_prefix,
        x0,
        x1,
        y0,
        y1,
        patch.size,
        int(valid.size),
        f"{float(valid.min()):.4f}" if valid.size else "n/a",
        f"{float(valid.max()):.4f}" if valid.size else "n/a",
        f"{float(np.median(valid)):.4f}" if valid.size else "n/a",
    )
    if valid.size == 0:
        return None
    return float(np.median(valid))


def _on_mask(mask: np.ndarray, u: float, v: float) -> bool:
    """Whether pixel (u, v) lies on ``mask`` (in the mask's own pixel grid)."""
    h, w = mask.shape[:2]
    cu, cv = int(round(u)), int(round(v))
    return 0 <= cu < w and 0 <= cv < h and bool(mask[cv, cu])


def _nearest_object_depth(mask: np.ndarray, depth_img_m: np.ndarray, u: float, v: float) -> float | None:
    """Depth (m) of the object's own surface nearest pixel (u, v), for a centre that is off the object.

    A silhouette's median pixel can fall off the object (the hole of a ring, the inside of a
    bend); whatever is seen there is something else, the table through the hole say. So the
    depth comes from the ``mask`` pixels (same grid as the depth image) with a valid depth: the
    median over those in the 11 x 11 window (``_DEPTH_WINDOW_HALF_PX``) around the one nearest
    (u, v), the window an on-object centre is measured over. None when the object has no valid
    depth at all.
    """
    valid = mask & (depth_img_m > 0) & np.isfinite(depth_img_m)
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return None
    i = int(np.argmin((xs - u) ** 2 + (ys - v) ** 2))
    near = (np.abs(xs - xs[i]) <= _DEPTH_WINDOW_HALF_PX) & (np.abs(ys - ys[i]) <= _DEPTH_WINDOW_HALF_PX)
    return float(np.median(depth_img_m[ys[near], xs[near]]))


def detect_all_object_geometry(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    tf_base_cam: np.ndarray,
    *,
    seg_fn: Callable[..., list[dict]] | None,
    object_name: str,
    score_threshold: float = 0.05,
    q_lo: float = 0.05,
    q_hi: float = 0.95,
    min_points: int = 50,
) -> list[dict]:
    """Detect EVERY instance of ``object_name`` and project each to base-frame 3D geometry.

    Generic, robot-agnostic, object-agnostic (open-vocab): reuses
    ``object_geometry_from_mask`` per instance. Adapters add a thin hook (grab a
    frame → call this). Returns per-instance dicts sorted **nearest-first** by
    forward-x distance (spec §8 Q1 default), or ``[]`` when nothing is detected.
    Each dict: ``{object, center_mm:[x,y,z], distance_mm, forward_mm, width_mm, height_mm,
    front_x_mm, back_x_mm, top_z_mm, score}`` — the bounds included so the result can be
    judged by ``scene3d.relation_holds`` without re-measuring.
    """
    from jiuwensymbiosis.perception.object_geometry import object_geometry_from_mask

    if seg_fn is None:
        return []
    raw = seg_fn(rgb, text_prompt=object_name) or []
    results = [r for r in raw if r.get("score", 0.0) >= score_threshold]
    objs: list[dict] = []
    for r in results:
        mask = r.get("mask")
        if mask is None:
            continue
        g = object_geometry_from_mask(
            np.asarray(mask),
            depth_m,
            np.asarray(intrinsics),
            np.asarray(tf_base_cam),
            q_lo=q_lo,
            q_hi=q_hi,
            min_points=min_points,
        )
        if not g.ok:
            continue
        objs.append(
            {
                "object": object_name,
                "center_mm": list(g.center_mm),
                "distance_mm": float(np.linalg.norm(g.center_mm)),  # Euclidean from base origin (always ≥ 0)
                "forward_mm": float(g.center_mm[0]),  # forward-x, for planners that need "how far in front"
                "width_mm": g.width_mm,
                "height_mm": g.height_mm,
                # The box a spatial relation is judged on (scene3d.extent_of). Emitted because
                # extent_of defaults absent bounds to 0.0, which would place every object at the
                # base origin and make "in"/"on" answer yes to things nowhere near each other.
                "front_x_mm": g.front_x_mm,
                "back_x_mm": g.back_x_mm,
                "top_z_mm": g.top_z_mm,
                "score": float(r.get("score", 0.0)),
            }
        )
    objs.sort(key=lambda obj: obj["distance_mm"])  # nearest-first
    logger.info("[scene] detect_all %r: %d raw → %d instances", object_name, len(raw), len(objs))
    return objs


def detect_and_centroid(
    *,
    rgb: np.ndarray,
    depth_img_m: np.ndarray,
    seg_fn: Callable[..., list[dict]] | None,
    object_name: str,
    tcp_at_grab: Any,
    score_threshold: float = 0.05,
    log_prefix: str = "[grasp-debug]",
    captured_monotonic_s: float | None = None,
    frame_id: str | None = None,
) -> dict:
    """Run detector, pick the best mask, compute median (u, v) and median depth.

    Returns one of:
      * ``{"ok": False, "reason": "no_detection"|"empty_mask"|"no_valid_depth"|"detector_unavailable", ...}``
      * ``{"ok": True, "u": float, "v": float, "depth_m": float, "best": <detector result dict>,
            "mask_shape": (h, w), "u_mask": float, "v_mask": float,
            "scale_x": float, "scale_y": float, "img_shape": (w, h)}``

    Every ``reason`` value is drawn from ``DETECTION_REASONS`` so callers and
    the LLM share a stable contract.

    ``tcp_at_grab`` is passed in only for the diagnostic log line that says
    where the arm was when the frame was grabbed; this module never reads
    or interprets the pose itself.
    """
    captured_monotonic_s = time.monotonic() if captured_monotonic_s is None else captured_monotonic_s
    img_h, img_w = rgb.shape[:2]
    dep_h, dep_w = depth_img_m.shape[:2]
    logger.debug(
        "%s grab: rgb=%dx%d depth=%dx%d tcp=(%.2f, %.2f, %.2f, %.2f) obj=%r",
        log_prefix,
        img_w,
        img_h,
        dep_w,
        dep_h,
        tcp_at_grab.x,
        tcp_at_grab.y,
        tcp_at_grab.z,
        tcp_at_grab.r,
        object_name,
    )
    if (img_w, img_h) != (dep_w, dep_h):
        logger.warning(
            "%s RGB / depth shapes differ — depth lookup at (u,v) assumes the same pixel grid. RGB=%dx%d depth=%dx%d",
            log_prefix,
            img_w,
            img_h,
            dep_w,
            dep_h,
        )

    if seg_fn is None:
        return {"ok": False, "reason": "detector_unavailable"}

    try:
        best = _run_detect_pick_best(
            rgb,
            lambda image, text_prompt: segment_image(
                seg_fn, image, text_prompt, captured_monotonic_s=captured_monotonic_s, frame_id=frame_id
            ),
            object_name,
            score_threshold,
            log_prefix,
        )
    except InferenceServiceError as exc:
        return {"ok": False, "reason": "detector_unavailable", "object": object_name, "error_code": exc.code}
    if best.get("ok") is False:
        return best
    if not best["mask"].any():
        return {"ok": False, "reason": "empty_mask"}

    centroid = _mask_centroid(best, img_w, img_h, log_prefix)
    mask = np.asarray(best["mask"]).astype(bool)
    if _on_mask(mask, centroid["u_mask"], centroid["v_mask"]):
        depth_m = _median_depth_window(depth_img_m, centroid["u"], centroid["v"], log_prefix)
    else:
        # The centre is off the object, so its depth would be whatever lies behind it.
        on_depth_grid = _resize_mask_nearest(mask, dep_h, dep_w)
        depth_m = _nearest_object_depth(on_depth_grid, depth_img_m, centroid["u"], centroid["v"])
    if depth_m is None:
        return {"ok": False, "reason": "no_valid_depth"}

    check_detection_completion(seg_fn, captured_monotonic_s)
    return {
        "ok": True,
        "u": centroid["u"],
        "v": centroid["v"],
        "depth_m": depth_m,
        "best": best,
        "mask_shape": (centroid["mask_h"], centroid["mask_w"]),
        "u_mask": centroid["u_mask"],
        "v_mask": centroid["v_mask"],
        "scale_x": centroid["scale_x"],
        "scale_y": centroid["scale_y"],
        "img_shape": (img_w, img_h),
    }


def apply_xy_correction(
    xyz_raw: np.ndarray,
    *,
    xy_transform: dict | None = None,
    xy_correction_mm: list[float] | None = None,
) -> tuple[np.ndarray, str]:
    """Apply a 2D linear xy correction to a back-projected base-frame XYZ.

    Preference (matches the existing robot behavior):
      1. ``xy_transform`` — multi-sample affine/similarity/translation fit
         from ``robot calibrate --correct``. Captures translation AND
         rotation/scale residuals in T_J3link_cam.
      2. ``xy_correction_mm`` — legacy single-point translation, kept for
         backward compatibility. Used only when ``xy_transform`` is None.

    Returns ``(xyz_final, corr_desc)`` where ``corr_desc`` is a short human
    string describing which correction (if any) was applied — useful for
    the debug log line.
    """
    xyz_final = xyz_raw.copy()
    if xy_transform is not None:
        a_mat = np.asarray(xy_transform["A"], dtype=np.float64)
        b_vec = np.asarray(xy_transform["b"], dtype=np.float64)
        xy_new = a_mat @ np.array([xyz_raw[0], xyz_raw[1]], dtype=np.float64) + b_vec
        xyz_final = np.array([xy_new[0], xy_new[1], xyz_raw[2]], dtype=np.float64)
        corr_desc = (
            f"xy_transform({xy_transform.get('method')}, "
            f"N={xy_transform.get('n_samples')}, "
            f"rms={xy_transform.get('rms_residual_mm'):.2f}mm, "
            f"Δ=({xyz_final[0] - xyz_raw[0]:+.2f}, "
            f"{xyz_final[1] - xyz_raw[1]:+.2f}))"
        )
    elif xy_correction_mm is not None:
        xyz_final[0] += float(xy_correction_mm[0])
        xyz_final[1] += float(xy_correction_mm[1])
        corr_desc = f"xy_correction_mm={list(xy_correction_mm)}"
    else:
        corr_desc = "none"
    return xyz_final, corr_desc


# ---------------------------------------------------------------------------
# Top-surface grasp point (opt-in; default off).
#
# The default pipeline picks ONE pixel (the mask centroid) and reads its depth,
# which for an oblique/side camera view lands on the middle of the object's
# visible FRONT face — a top-down gripper then collides with the top of the
# object. The helpers below instead project the WHOLE mask to a base-frame point
# cloud and model the object as a yaw-only bounding box (flat on the table, free
# rotation about base +Z): the top face height ``z_top`` and the top region's
# horizontal centre / short-axis yaw are viewpoint-independent. The result stands
# in for the adapter's projected ``xyz_raw`` as ``[centre_x, centre_y, z_top]`` so
# every downstream correction / offset keeps its exact meaning.
# ---------------------------------------------------------------------------


def _erode_mask_bool(mask: np.ndarray, px: int) -> np.ndarray:
    """4-connectivity binary erosion by ``px`` pixels (pure numpy, no scipy/cv2).

    Peels the mask boundary where SAM2 edges and RealSense depth edges are least
    reliable, so boundary flyers don't contaminate the point cloud.
    """
    m = np.asarray(mask, dtype=bool)
    for _ in range(max(0, int(px))):
        padded = np.pad(m, 1, mode="constant", constant_values=False)
        m = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return m


def mask_pixels_and_depths(
    best: dict,
    depth_img_m: np.ndarray,
    *,
    erode_px: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(us, vs, depths_m)`` for valid depth pixels inside the (eroded) mask.

    The detector mask may be a different resolution than the depth image; it is
    nearest-neighbour resampled to the depth grid (matching the centroid path's
    same-grid assumption) so the returned pixel coords index the depth image (and
    the image-resolution intrinsics) directly. Pixels with non-positive or
    non-finite depth are dropped.
    """
    mask = np.asarray(best["mask"], dtype=bool)
    depth = np.asarray(depth_img_m)
    dep_h, dep_w = depth.shape[:2]
    mask_h, mask_w = mask.shape[:2]
    if (mask_h, mask_w) != (dep_h, dep_w):
        row_idx = np.minimum(np.arange(dep_h) * mask_h // dep_h, mask_h - 1)
        col_idx = np.minimum(np.arange(dep_w) * mask_w // dep_w, mask_w - 1)
        mask = mask[np.ix_(row_idx, col_idx)]
    mask = _erode_mask_bool(mask, erode_px)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    depths = depth[ys, xs]
    valid = (depths > 0) & np.isfinite(depths)
    return xs[valid].astype(np.float64), ys[valid].astype(np.float64), depths[valid].astype(np.float64)


def select_top_surface_grasp(
    points_base_mm: np.ndarray,
    *,
    band_mm: float = 15.0,
    top_percentile: float = 90.0,
    min_points: int = 30,
) -> dict[str, float] | None:
    """Yaw-only bounding box of a base-frame object point cloud → top-surface grasp.

    Models the object as a box lying flat on the table with free rotation about
    base +Z. Returns ``{"x", "y", "z_top", "rz", "width_mm", "n_points"}`` (mm /
    deg), or ``None`` when there are too few points to trust (caller then falls
    back to the centroid path). Steps:

      1. Robust Z outlier rejection (MAD) so a few RealSense flyers can't lift
         ``z_top``.
      2. ``z_top`` = ``top_percentile`` of Z (robust "highest" surface).
      3. Fit the horizontal box on the TOP BAND (``z >= z_top - band_mm``) when it
         has enough points, else the whole cloud: centre = robust median XY, yaw =
         PCA short-axis (parallel-jaw closes across the short dimension), width =
         extent along that short axis.
    """
    pts = np.asarray(points_base_mm, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < min_points:
        return None

    z = pts[:, 2]
    med = float(np.median(z))
    mad = float(np.median(np.abs(z - med)))
    if mad > 0.0:
        pts = pts[np.abs(z - med) <= 5.0 * 1.4826 * mad]
        if pts.shape[0] < min_points:
            return None
        z = pts[:, 2]

    z_top = float(np.percentile(z, top_percentile))
    band = pts[z >= z_top - float(band_mm)]
    obb_pts = band if band.shape[0] >= min_points else pts
    xy = obb_pts[:, :2]

    centre = np.median(xy, axis=0)
    centred = xy - centre
    cov = np.cov(centred.T)
    # eigh → ascending eigenvalues; smallest-variance eigenvector is the short axis.
    _evals, evecs = np.linalg.eigh(np.atleast_2d(cov))
    minor = evecs[:, 0]
    rz = float(np.degrees(np.arctan2(minor[1], minor[0])))
    proj_minor = centred @ minor
    width_mm = float(proj_minor.max() - proj_minor.min())
    return {
        "x": float(centre[0]),
        "y": float(centre[1]),
        "z_top": z_top,
        "rz": rz,
        "width_mm": width_mm,
        "n_points": int(obb_pts.shape[0]),
    }


# ---------------------------------------------------------------------------
# Default eye-in-hand implementations.
#
# ``get_grasp_info_simple`` / ``pixel_to_base_xyz`` cannot have a *generic*
# default on the mixin because they depend on the adapter's hand-eye
# calibration — but the ~130-line pipeline (grab → detect → centroid → depth
# → project → xy-correct → grasp/place geometry) is identical for every
# eye-in-hand camera robot. These helpers factor it out; an adapter only
# supplies:
#   * its detector ``seg_fn`` (lazy-bound like PiperApi._ensure_detector),
#   * a ``pose_to_tf(flange_pose) -> 4x4`` callback (the one truly vendor-
#     specific piece: how the vendor's flange pose becomes a base-frame
#     transform; Piper uses FlangePose(...).to_tf_base_flange()).
# and reads calibration (``tf_flange_cam`` / ``intrinsics`` / ``calibration`` /
# ``grab_frames``) straight off ``api.env.low_level`` — already a VisionDriver
# Protocol surface.
# ---------------------------------------------------------------------------


def _resolve_intrinsics(ll: Any) -> np.ndarray | None:
    """Intrinsics from calibration (preferred) else live camera."""
    calib = getattr(ll, "calibration", None)
    intrinsics = calib.get("intrinsics") if calib is not None else None
    if intrinsics is None:
        intrinsics = getattr(ll, "intrinsics", None)
    return intrinsics


def default_pixel_to_base_xyz(
    api: Any, u: float, v: float, depth_m: float, *, pose_to_tf: Callable[[Any], np.ndarray]
) -> dict:
    """Back-project (u, v, depth_m) → base-frame XYZ (mm) via eye-in-hand math.

    Reads ``tf_flange_cam`` / ``intrinsics`` from ``api.env.low_level``; applies
    the calibration's ``xy_transform``/``xy_correction_mm`` when present.
    ``pose_to_tf`` converts the env's vendor flange pose to a 4x4 base←flange
    transform (the one vendor-specific step).
    """
    from jiuwensymbiosis.utils.geometry import (
        apply_transform,
        pixel_and_depth_to_camera_xyz,
    )

    ll = api.env.low_level
    if ll.tf_flange_cam is None:
        raise RuntimeError("pixel_to_base_xyz needs a loaded calibration (set calib_path in YAML).")
    intrinsics = _resolve_intrinsics(ll)
    if intrinsics is None:
        raise RuntimeError("camera intrinsics unavailable (no calibration, no live camera)")
    tf_base_flange = pose_to_tf(api.env.get_flange_pose())
    tf_base_cam = tf_base_flange @ ll.tf_flange_cam
    xyz = apply_transform(tf_base_cam, pixel_and_depth_to_camera_xyz((u, v), depth_m, intrinsics))
    calib = getattr(ll, "calibration", None)
    if calib is not None:
        xyz, _desc = apply_xy_correction(
            np.asarray(xyz, dtype=np.float64),
            xy_transform=calib.get("xy_transform"),
            xy_correction_mm=calib.get("xy_correction_mm"),
        )
    return {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}


def default_get_grasp_info_simple(
    api: Any,
    object_name: str,
    *,
    seg_fn: Callable[..., list[dict]] | None,
    pose_to_tf: Callable[[Any], np.ndarray],
    z_correction_mm: float = 0.0,
    grasp_z_offset_mm: float = -25.0,
    chip_thickness_mm: float = 75.0,
    score_threshold: float = 0.05,
) -> dict:
    """Default ``get_grasp_info_simple`` for an eye-in-hand camera robot.

    Runs the standard detect → centroid → depth → back-project → xy-correct →
    grasp/place-geometry pipeline, returning the same shape Piper does:
    ``{ok, object, position, grasp_z, grasp_position, place_z, place_position,
    score, pixel_uv, depth_m}``. On failure returns a ``GraspFailure`` whose
    ``reason`` is drawn from ``DETECTION_REASONS``.

    Args:
      api: an Api-like object exposing ``env`` (with ``low_level`` a
        VisionDriver and ``get_flange_pose``/``z_min_safe``).
      seg_fn: the detector segmentation callable (``None`` → detector_unavailable).
      pose_to_tf: vendor flange-pose → 4x4 base←flange transform.
      z_correction_mm / grasp_z_offset_mm / chip_thickness_mm: grasp geometry
        constants (see PiperConfig for semantics).
    """
    from types import SimpleNamespace

    from jiuwensymbiosis.utils.geometry import (
        apply_transform,
        pixel_and_depth_to_camera_xyz,
    )

    ll = api.env.low_level
    captured_monotonic_s = time.monotonic()
    frames = ll.grab_frames()
    if frames is None:
        return {"ok": False, "reason": "no_camera", "object": object_name}
    rgb, depth_img_m = frames

    det = detect_and_centroid(
        rgb=rgb,
        depth_img_m=depth_img_m,
        seg_fn=seg_fn,
        object_name=object_name,
        tcp_at_grab=SimpleNamespace(x=0.0, y=0.0, z=0.0, r=0.0),
        score_threshold=score_threshold,
        captured_monotonic_s=captured_monotonic_s,
    )
    if not det.get("ok"):
        return det

    if ll.tf_flange_cam is None:
        raise RuntimeError("get_grasp_info_simple needs a loaded calibration (set calib_path in YAML).")
    intrinsics = _resolve_intrinsics(ll)
    if intrinsics is None:
        raise RuntimeError("camera intrinsics unavailable (no calibration, no live camera)")

    u, v, depth_m = det["u"], det["v"], det["depth_m"]
    tf_base_flange = pose_to_tf(api.env.get_flange_pose())
    tf_base_cam = tf_base_flange @ ll.tf_flange_cam
    xyz_raw = apply_transform(tf_base_cam, pixel_and_depth_to_camera_xyz((u, v), depth_m, intrinsics))

    calib = getattr(ll, "calibration", None)
    xy_transform = calib.get("xy_transform") if calib is not None else None
    xy_corr = calib.get("xy_correction_mm") if (calib is not None and xy_transform is None) else None
    xyz_final, _corr_desc = apply_xy_correction(xyz_raw, xy_transform=xy_transform, xy_correction_mm=xy_corr)
    if z_correction_mm:
        xyz_final = np.asarray(xyz_final, dtype=np.float64).copy()
        xyz_final[2] += z_correction_mm

    top_z = float(xyz_final[2])
    z_floor = api.env.z_min_safe
    grasp_z = top_z + grasp_z_offset_mm
    if z_floor is not None:
        grasp_z = max(grasp_z, float(z_floor))
    place_z = top_z + chip_thickness_mm
    x_f, y_f = float(xyz_final[0]), float(xyz_final[1])
    best = det["best"]
    check_detection_completion(seg_fn, captured_monotonic_s, invalidate=getattr(api, "invalidate_sensing_cache", None))
    return {
        "ok": True,
        "object": object_name,
        "position": [x_f, y_f, top_z],
        "grasp_z": grasp_z,
        "grasp_position": [x_f, y_f, grasp_z],
        "place_z": place_z,
        "place_position": [x_f, y_f, place_z],
        "score": float(best["score"]),
        "pixel_uv": [u, v],
        "depth_m": depth_m,
    }


def _default_debug_dir() -> Path:
    """Resolve where ``dump_grasp_debug`` writes artifacts.

    Defaults to ``<per-run dir>/grasp_debug`` — the run directory established at
    ``RobotSession.connect()`` and shared with the command log (see
    ``jiuwensymbiosis.utils.logging.current_run_dir``). ``$JIUWEN_GRASP_DEBUG_DIR``
    (verbatim) overrides it for ad-hoc debugging. Detections accumulate in order
    inside the dir and number from ``001`` per run.
    """
    explicit = os.environ.get("JIUWEN_GRASP_DEBUG_DIR")
    if explicit:
        return Path(explicit)
    from jiuwensymbiosis.utils.logging import current_run_dir

    return current_run_dir() / "grasp_debug"


def _save_raw_and_depth(
    rgb: np.ndarray,
    depth_img: np.ndarray | None,
    debug_dir: Path,
    idx: int,
) -> None:
    """Save ``raw_{idx}.jpg`` and, best-effort, ``depth_{idx}.npy``."""
    from PIL import Image

    Image.fromarray(rgb).convert("RGB").save(debug_dir / f"raw_{idx:03d}.jpg")
    # Persist the depth frame (metres) so the slot post-processing — which now
    # keys the through-hole removal off depth — can be re-tuned offline against
    # recorded runs (RGB alone can't reproduce the depth path).
    if depth_img is not None:
        try:
            np.save(debug_dir / f"depth_{idx:03d}.npy", np.asarray(depth_img))
        except Exception:  # noqa: BLE001 - depth dump is best-effort
            pass


def _composite_red_mask(pil_img, mask: np.ndarray):
    """Composite a red translucent detector mask onto ``pil_img`` (returns a new image)."""
    from PIL import Image

    # PIL stub omits legacy module-level NEAREST constant (value 0); runtime-correct
    mask_pil = Image.fromarray(mask.astype(np.uint8)).resize(
        pil_img.size,
        Image.NEAREST,  # type: ignore[attr-defined]
    )
    overlay = Image.new("RGB", pil_img.size, (255, 0, 0))
    return Image.composite(overlay, pil_img, mask_pil.point(lambda p: int(p * 128)))


def _annotate_detection(
    draw,
    best: dict,
    uv: tuple[float, float],
    rejected: bool,
    box_color: tuple,
) -> None:
    """Draw the detection box, label, and yellow centroid crosshair."""
    x1, y1, x2, y2 = (int(round(float(b))) for b in best["box"][:4])
    draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)
    status_prefix = "REFINE REJECTED keep coarse  " if rejected else ""
    draw.text(
        (x1 + 2, max(y1 - 22, 2)),
        f"{status_prefix}{best.get('label', '')} {float(best['score']):.2f}",
        fill=box_color,
    )
    cu_i, cv_i = int(round(uv[0])), int(round(uv[1]))
    rad = 6
    draw.ellipse(
        [cu_i - rad, cv_i - rad, cu_i + rad, cv_i + rad],
        outline=(255, 255, 0),
        width=2,
    )
    draw.line([cu_i - rad - 4, cv_i, cu_i + rad + 4, cv_i], fill=(255, 255, 0), width=2)
    draw.line([cu_i, cv_i - rad - 4, cu_i, cv_i + rad + 4], fill=(255, 255, 0), width=2)


def _overlay_slot_surface(pil_img, draw, surface_mask):
    """Composite the cyan slot-surface overlay (best-effort); returns (img, draw)."""
    from PIL import Image, ImageDraw

    if surface_mask is None:
        return pil_img, draw
    try:
        surface_arr = np.asarray(surface_mask).astype(np.uint8)
        if surface_arr.size:
            surface_pil = Image.fromarray(surface_arr * 96).resize(
                pil_img.size,
                Image.NEAREST,
            )
            surface_overlay = Image.new("RGB", pil_img.size, (0, 220, 255))
            pil_img = Image.composite(
                surface_overlay,
                pil_img,
                surface_pil.point(int),
            )
            draw = ImageDraw.Draw(pil_img)
    except Exception as exc:  # noqa: BLE001 - surface overlay is best-effort
        logger.debug("[grasp-debug] slot-surface overlay skipped: %s", exc)
    return pil_img, draw


def _draw_core_markers(draw, core_metrics: dict, img_height: int) -> None:
    """Draw the cyan core box, orange raw-centroid dot, and the legend text."""
    core_box = core_metrics.get("surface_box") or core_metrics.get("dumbbell_box") or core_metrics.get("core_box")
    if isinstance(core_box, (list, tuple)) and len(core_box) >= 4:
        cx1, cy1, cx2, cy2 = (int(round(float(b))) for b in core_box[:4])
        draw.rectangle([cx1, cy1, cx2, cy2], outline=(0, 220, 255), width=3)
    mask_uv = core_metrics.get("raw_mask_centroid_uv") or core_metrics.get("mask_centroid_uv")
    if isinstance(mask_uv, (list, tuple)) and len(mask_uv) >= 2:
        mu, mv = int(round(float(mask_uv[0]))), int(round(float(mask_uv[1])))
        draw.ellipse(
            [mu - 5, mv - 5, mu + 5, mv + 5],
            outline=(255, 165, 0),
            width=2,
        )
    draw.text(
        (4, img_height - 18),
        ("red=detector mask  cyan=slot surface used  yellow=place uv  orange=raw center/status"),
        fill=(0, 220, 255),
    )


def _annotate_slot_core(pil_img, draw, extra: dict, rejected: bool, box_color: tuple):
    """Draw slot-core annotations; returns the (possibly recomposited) (img, draw)."""
    core_metrics = extra.get("slot_core_metrics")
    if isinstance(core_metrics, dict) and core_metrics.get("used"):
        pil_img, draw = _overlay_slot_surface(
            pil_img,
            draw,
            extra.get("slot_surface_mask"),
        )
        _draw_core_markers(draw, core_metrics, pil_img.height)
    elif rejected:
        draw.text(
            (4, pil_img.height - 18),
            "orange=rejected refine candidate; final placement keeps coarse slot",
            fill=box_color,
        )
    return pil_img, draw


def annotate_detection_overlay(
    rgb: np.ndarray,
    best: dict,
    *,
    centroid_uv: tuple[float, float],
    grasp_uv: tuple[float, float] | None = None,
) -> np.ndarray:
    """Return an RGB copy with mask + bbox + centroid (yellow) + grasp point (magenta).

    Diagnostic overlay for the GUI's per-step image: the detector box + its
    mask-centroid crosshair (reusing the same drawing as the debug dump), plus a
    distinct magenta marker at the actual grasp point when ``grasp_uv`` is given
    (in top-surface mode this differs from the mask centroid). Requires Pillow;
    raises ``ImportError`` if unavailable, so callers must guard.
    """
    from PIL import Image, ImageDraw

    pil = _composite_red_mask(Image.fromarray(np.asarray(rgb)).convert("RGB"), best["mask"])
    draw = ImageDraw.Draw(pil)
    _annotate_detection(draw, best, centroid_uv, False, (0, 255, 0))
    if grasp_uv is not None:
        gx, gy = int(round(float(grasp_uv[0]))), int(round(float(grasp_uv[1])))
        rad = 8
        draw.ellipse([gx - rad, gy - rad, gx + rad, gy + rad], outline=(255, 0, 255), width=3)
        draw.line([gx - rad - 5, gy, gx + rad + 5, gy], fill=(255, 0, 255), width=2)
        draw.line([gx, gy - rad - 5, gx, gy + rad + 5], fill=(255, 0, 255), width=2)
        draw.text((gx + rad + 3, gy + 2), "grasp", fill=(255, 0, 255))
    return np.asarray(pil)


def dump_grasp_debug(
    *,
    rgb: np.ndarray,
    object_name: str,
    best: dict,
    u: float,
    v: float,
    depth_m: float,
    tcp_grab: Any,
    tcp_proj: Any,
    xyz_raw: np.ndarray,
    xyz_final: np.ndarray,
    xy_corr: Any = None,
    xy_transform: Any = None,
    intrinsics_src: str = "",
    intrinsics: list | None = None,
    img_shape: tuple[int, int] = (0, 0),
    mask_shape: tuple[int, int] = (0, 0),
    extra_info: dict | None = None,
    debug_dir: Path | None = None,
    depth_img: np.ndarray | None = None,
) -> None:
    """Save raw + detector overlay + JSON snapshot for offline comparison.

    Adapter-specific debug payload (e.g. joint angles, T_J3link_cam) goes
    in ``extra_info`` and is merged into the JSON file.

    Never raises — failure to dump must not break the live pipeline.
    """
    try:
        from PIL import Image, ImageDraw  # local import: keep cold path cheap
    except ImportError:
        return
    if debug_dir is None:
        debug_dir = _default_debug_dir()
    try:
        debug_dir.mkdir(parents=True, exist_ok=True)
        idx = _next_grasp_index(debug_dir)
        _save_raw_and_depth(rgb, depth_img, debug_dir, idx)

        # Red translucent mask + status-coloured box + yellow centroid marker —
        # same style as scripts/test_detector_live.py for direct comparison.
        extra = extra_info or {}
        rejected = str(extra.get("debug_visual_state") or "").startswith("rejected")
        box_color = (255, 128, 0) if rejected else (0, 255, 0)
        pil_img = _composite_red_mask(
            Image.fromarray(rgb).convert("RGB"),
            best["mask"],
        )
        draw = ImageDraw.Draw(pil_img)
        _annotate_detection(draw, best, (u, v), rejected, box_color)
        pil_img, draw = _annotate_slot_core(pil_img, draw, extra, rejected, box_color)
        pil_img.save(debug_dir / f"det_{idx:03d}.jpg")

        info: dict[str, Any] = {
            "idx": idx,
            "object": object_name,
            "img_shape_wh": list(img_shape),
            "mask_shape_wh": list(mask_shape),
            "pixel_uv": [float(u), float(v)],
            "depth_m": float(depth_m),
            "score": float(best["score"]),
            "box": [float(b) for b in best["box"][:4]],
            "tcp_at_grab": [tcp_grab.x, tcp_grab.y, tcp_grab.z, tcp_grab.r],
            "tcp_at_proj": [tcp_proj.x, tcp_proj.y, tcp_proj.z, tcp_proj.r],
            "K_src": intrinsics_src,
            "K": list(intrinsics) if intrinsics is not None else None,
            "xyz_raw_mm": [float(c) for c in xyz_raw],
            "xy_correction_mm": list(xy_corr) if xy_corr is not None else None,
            "xy_transform": xy_transform,
            "xy_correction_effective_mm": [
                float(xyz_final[0] - xyz_raw[0]),
                float(xyz_final[1] - xyz_raw[1]),
            ],
            "xyz_final_mm": [float(c) for c in xyz_final],
        }
        if extra_info:
            info.update({key: value for key, value in extra_info.items() if key != "slot_surface_mask"})
        info_path = debug_dir / f"info_{idx:03d}.json"
        info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False))
        logger.debug(
            "[grasp-debug] dumped #%d → raw_%03d.jpg / det_%03d.jpg / %s",
            idx,
            idx,
            idx,
            info_path.name,
        )
    except Exception as exc:  # noqa: BLE001 - never let debug saving break the pipeline
        logger.warning("[grasp-debug] dump failed: %s", exc)
