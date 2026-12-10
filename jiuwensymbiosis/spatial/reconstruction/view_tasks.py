"""Evidence-backed revisit regions; task identity is not physical object identity."""

from __future__ import annotations

import uuid

import numpy as np

from jiuwensymbiosis.spatial.evidence.observation import Observation, canonical
from jiuwensymbiosis.spatial.evidence.policy import MemoryPolicy
from jiuwensymbiosis.spatial.geometry.surfaces import bidirectional_coverage, different_view
from jiuwensymbiosis.spatial.geometry.visibility import surface_in_view


def overlap(first: np.ndarray, second: np.ndarray, distance: float) -> float:
    if first.size == 0 or second.size == 0:
        return 0.0
    if np.linalg.norm(np.maximum(0, np.maximum(first.min(0) - second.max(0), second.min(0) - first.max(0)))) > distance:
        return 0.0
    a, b = bidirectional_coverage(first, second, distance)
    return 2 * a * b / (a + b) if a + b else 0.0


def _matches_prior_task(
    task: dict,
    *,
    reason: str,
    points: np.ndarray,
    point_center: np.ndarray | None,
    policy: MemoryPolicy,
) -> bool:
    if task["state"] not in {"open", "deferred"} or task["reason"] != reason:
        return False
    if task.get("resolution") == "no_supported_3d_target":
        # Depthless evidence has no 3-D target; aggregate it as one scope gap per reason.
        return point_center is None
    if point_center is None:
        return False
    surface = task.get("surface_m")
    if surface:
        return overlap(points, np.asarray(surface), policy.surface_distance_m) >= 0.65
    if task.get("center_m") is not None:
        return float(np.linalg.norm(point_center - np.asarray(task["center_m"]))) <= policy.surface_distance_m * 2
    return False


def update_tasks(
    tasks: list[dict],
    observation: Observation,
    assignments: list[dict],
    projected: list,
    policy: MemoryPolicy,
    stride: int | None = None,
) -> list[dict]:
    """Resolve only from an unambiguous later matched surface; exhaustion stays a gap.

    Three distinct frustum opportunities without resolution defer a region. This
    is a bounded revisit heuristic, not proof of visibility through occlusion.
    Deferred tasks retain new evidence counts but their exhausted attempt budget stays closed.
    Missing-depth events aggregate by reason as a scope gap without a 3-D target.
    """
    pose = observation.map_from_camera.tolist()
    for task in tasks:
        if task["state"] != "open":
            continue
        raw_surface = task.get("surface_m")
        if not raw_surface:
            continue
        points = np.asarray(raw_surface)
        visible = surface_in_view(
            points, observation, occlusion_margin_m=policy.surface_distance_m, sparse_stride_px=stride
        )
        if len(visible) < policy.min_points or not different_view(
            task["last_attempt_pose"], observation.map_from_camera, policy
        ):
            continue
        task["attempts"] += 1
        task["last_attempt_pose"] = pose
        task["last_attempt_observation"] = observation.observation_id
        candidates = [
            item
            for item, (surface, _, _) in zip(assignments, projected, strict=True)
            if item["status"] == "matched" and overlap(visible, surface, policy.surface_distance_m) >= 0.65
        ]
        if len(candidates) == 1:
            task.update(
                state="resolved",
                resolution="later_unique_surface_match",
                resolved_by={
                    "observation_id": observation.observation_id,
                    "local_id": candidates[0]["local_id"],
                    "entity_id": candidates[0]["entity_id"],
                },
                surface_m=[],
            )
        elif task["attempts"] >= 3:
            task.update(state="deferred", resolution="view_attempt_budget_exhausted", surface_m=[])
    for item, (points, _, _) in zip(assignments, projected, strict=True):
        if item["status"] != "needs_view":
            continue
        reference = {"observation_id": observation.observation_id, "local_id": item["local_id"]}
        point_center = np.median(points, axis=0) if len(points) >= policy.min_points else None
        prior = None
        for task in tasks:
            if _matches_prior_task(
                task, reason=item["reason"], points=points, point_center=point_center, policy=policy
            ):
                prior = task
                break
        if prior is not None:
            prior["evidence_count"] += 1
            prior["last_evidence"] = reference
            continue
        localizable = len(points) >= policy.min_points
        sampled = (
            points[np.linspace(0, len(points) - 1, min(512, len(points)), dtype=int)]
            if localizable and len(points)
            else np.empty((0, 3))
        )
        tasks.append(
            {
                "task_id": str(uuid.uuid5(uuid.NAMESPACE_URL, canonical([observation.scene_epoch, reference]))),
                "state": "open" if localizable else "deferred",
                "reason": item["reason"],
                "resolution": None if localizable else "no_supported_3d_target",
                "first_evidence": reference,
                "last_evidence": reference,
                "evidence_count": 1,
                "surface_m": sampled.tolist() if localizable else [],
                "center_m": np.median(points, axis=0).tolist() if localizable else None,
                "last_attempt_pose": pose,
                "attempts": 0,
                "semantics": "revisit_region_not_object_identity",
            }
        )
    return tasks
