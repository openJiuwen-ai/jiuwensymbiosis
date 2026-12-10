"""Observable-surface association; labels never determine physical identity."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from jiuwensymbiosis.spatial.evidence.policy import MemoryPolicy


def bidirectional_coverage(first: np.ndarray, second: np.ndarray, distance: float) -> tuple[float, float]:
    """Fractions of each point set covered by the other within a strict distance."""
    if not first.size or not second.size:
        return 0.0, 0.0
    return (
        float(np.mean(cKDTree(second).query(first)[0] < distance)),
        float(np.mean(cKDTree(first).query(second)[0] < distance)),
    )


def compare_surfaces(
    points: np.ndarray, histogram: np.ndarray, entity_points: np.ndarray, gallery: list, policy: MemoryPolicy
) -> dict:
    """Expose rejected geometric candidates without relaxing identity gates."""
    gap = np.maximum(0, np.maximum(points.min(0) - entity_points.max(0), entity_points.min(0) - points.max(0)))
    evidence: dict = {"score": 0.0, "bbox_gap_m": float(np.linalg.norm(gap)), "overlap": None}
    if np.linalg.norm(gap) > policy.surface_distance_m:
        return {**evidence, "rejection": "separated_bounds"}
    forward, reverse = bidirectional_coverage(points, entity_points, policy.surface_distance_m)
    # A sofa mask can contain all points of a small pillow. Symmetric overlap
    # rejects that containment; a one-sided maximum would call it a perfect match.
    overlap = float(2 * forward * reverse / (forward + reverse)) if forward + reverse else 0.0
    evidence.update(overlap=overlap, forward_overlap=float(forward), reverse_overlap=float(reverse))
    if overlap < policy.min_overlap:
        return {**evidence, "rejection": "insufficient_surface_overlap"}
    invalid_gallery = {**evidence, "rejection": "invalid_appearance_gallery"}
    try:
        features = np.asarray(gallery, dtype=float)
    except (TypeError, ValueError):
        return invalid_gallery
    if features.ndim != 2 or features.size == 0 or features.shape[1:] != histogram.shape:
        return invalid_gallery
    if not np.isfinite(features).all():
        return invalid_gallery
    appearance = max(float(np.dot(histogram, row)) for row in features)
    weight = policy.appearance_weight
    return {**evidence, "score": (1 - weight) * overlap + weight * appearance, "appearance_similarity": appearance}


def different_view(first: list, current: np.ndarray, policy: MemoryPolicy) -> bool:
    first_array = np.asarray(first)
    translation = np.linalg.norm(first_array[:3, 3] - current[:3, 3])
    angle = np.arccos(np.clip((np.trace(first_array[:3, :3].T @ current[:3, :3]) - 1) / 2, -1, 1))
    return bool(translation >= policy.confirmation_translation_m or angle >= policy.confirmation_rotation_rad)
