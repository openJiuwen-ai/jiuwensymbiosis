"""Associate detections with observed entity surfaces inside a frame transaction."""

from __future__ import annotations

import uuid

import numpy as np
from scipy.optimize import linear_sum_assignment

from jiuwensymbiosis.spatial.evidence.observation import (
    Detections,
    Observation,
    canonical,
)
from jiuwensymbiosis.spatial.evidence.survey_store import (
    SCOPE_ENTITY_FIELDS,
    SurveyEvidenceStore,
    pack_appearance_gallery,
)
from jiuwensymbiosis.spatial.geometry.projection import downsample, project
from jiuwensymbiosis.spatial.geometry.surfaces import compare_surfaces, different_view
from jiuwensymbiosis.spatial.geometry.visibility import surface_in_view


def associate_entities(store: SurveyEvidenceStore, observation: Observation, detections: Detections, stride: int):
    entities = store.association_entities()
    projected: list[tuple[np.ndarray, np.ndarray, dict | None]] = [
        project(observation, d, store.policy) if d.kind == "object" else (np.empty((0, 3)), np.zeros(24), None)
        for d in detections.instances
    ]
    projected = [
        (points, detection.embedding if detection.embedding is not None else histogram, quality)
        for detection, (points, histogram, quality) in zip(detections.instances, projected, strict=True)
    ]
    scores = np.zeros((len(projected), len(entities)))
    visible = [
        surface_in_view(
            entity["points"], observation, occlusion_margin_m=store.policy.surface_distance_m, sparse_stride_px=stride
        )
        for entity in entities
    ]
    comparisons: list[dict[int, dict]] = [{} for _ in projected]
    reasons: dict[int, str] = {}
    for i, (points, histogram, quality) in enumerate(projected):
        if detections.instances[i].kind != "object":
            reasons[i] = "non_object"
        elif len(points) < store.policy.min_points:
            reasons[i] = (
                "insufficient_surface_support"
                if quality is not None and quality["valid_depth_pixels"] >= store.policy.min_points
                else "insufficient_depth"
            )
        else:
            for j, entity in enumerate(entities):
                if visible[j].size == 0:
                    continue
                comparison = compare_surfaces(points, histogram, visible[j], entity["gallery"], store.policy)
                if comparison.get("rejection") == "invalid_appearance_gallery":
                    # A geometrically plausible candidate with unreadable appearance is still ambiguous.
                    reasons[i] = "invalid_appearance_gallery"
                comparison.update(entity_point_count=len(entity["points"]), visible_entity_point_count=len(visible[j]))
                scores[i, j] = comparison["score"]
                comparisons[i][j] = comparison
    # Near-identical masks share one association attempt, never two votes.
    # Use a direct representative comparison (not transitive union-find), so
    # a chain of overlaps cannot merge distinct endpoints. Labels are evidence,
    # not identity; raw detections remain intact in the immutable observation.
    aliases: dict[int, int] = {}
    representatives: list[int] = []
    for i in sorted(
        range(len(projected)), key=lambda i: (-detections.instances[i].score, detections.instances[i].local_id)
    ):
        det_item = detections.instances[i]
        if det_item.kind != "object" or i in reasons:
            continue
        for j in representatives:
            prior = detections.instances[j]
            union = np.count_nonzero(det_item.mask | prior.mask)
            if union and np.count_nonzero(det_item.mask & prior.mask) / union >= 0.90:
                aliases[i] = j
                reasons[i] = "redundant_mask"
                break
        else:
            representatives.append(i)
    # Near-duplicate masks are not independent object evidence. Keep both raw outputs.
    eligible = set(representatives)
    for i, first in enumerate(detections.instances):
        if i not in eligible:
            continue
        for j in range(i):
            second = detections.instances[j]
            if j in eligible:
                intersection = np.count_nonzero(first.mask & second.mask)
                union = np.count_nonzero(first.mask | second.mask)
                if intersection / union > 0.65:
                    reasons[i] = reasons[j] = "overlapping_masks"
    for i in range(len(projected)):
        ranked = np.sort(scores[i])[::-1]
        if len(ranked) > 1 and ranked[1] > 0 and ranked[0] - ranked[1] < store.policy.ambiguity_margin:
            reasons.setdefault(i, "ambiguous_identity")
        elif len(ranked) and 0 < ranked[0] < store.policy.min_score:
            reasons.setdefault(i, "weak_identity")
    # Competing detections for one entity can be over-segmentation. Don't pick a winner by row order.
    for j in range(len(entities)):
        contenders = [i for i in range(len(projected)) if i not in reasons and scores[i, j] >= store.policy.min_score]
        if len(contenders) > 1:
            best = sorted(contenders, key=lambda i: scores[i, j], reverse=True)
            if scores[best[0], j] - scores[best[1], j] < store.policy.ambiguity_margin:
                for i in contenders:
                    reasons[i] = "competing_instances"
    # Each detection has its own zero-score rejection slot, so matching is never forced.
    augmented = np.column_stack((scores, np.zeros((len(projected), len(projected)))))
    for i in reasons:
        augmented[i] = 0
    matches = dict(zip(*linear_sum_assignment(-augmented), strict=True)) if len(projected) else {}
    assignments = []
    for i, detection in enumerate(detections.instances):
        points, histogram, quality = projected[i]
        candidates = [
            {"entity_id": entities[j]["record"]["entity_id"], **comparisons[i][j]}
            for j in np.argsort(-scores[i])
            if scores[i, j] > 0
        ][:5]
        item = {
            **detection.metadata(include_embedding=False),
            "entity_id": None,
            "candidates": candidates,
            "point_count": len(points),
            "geometry_quality": quality,
        }
        if store.debug_evidence:
            item["rejected_candidates"] = [
                {"entity_id": entities[j]["record"]["entity_id"], **comparison}
                for j, comparison in sorted(comparisons[i].items(), key=lambda pair: pair[1]["bbox_gap_m"])
                if comparison.get("rejection") in {"insufficient_surface_overlap", "invalid_appearance_gallery"}
            ][:5]
        if i in reasons:
            item.update(status="excluded" if reasons[i] == "non_object" else "needs_view", reason=reasons[i])
        else:
            j = matches.get(i, len(entities))
            if j < len(entities) and scores[i, j] >= store.policy.min_score:
                record = entities[j]["record"]
                record.pop("appearance_gallery", None)
                for key in (*SCOPE_ENTITY_FIELDS, "geometry_kind"):
                    record.pop(key, None)
                merged = downsample(np.concatenate((entities[j]["points"], points)), store.policy)
                if different_view(record["first_camera_pose"], observation.map_from_camera, store.policy):
                    record["state"] = "confirmed"
                record["observation_count"] += 1
                record["labels"][detection.label] = record["labels"].get(detection.label, 0) + 1
                prior_gallery = np.asarray(entities[j]["gallery"])
                if prior_gallery.ndim == 1:
                    prior_gallery = prior_gallery.reshape(1, -1)
                gallery_arr = pack_appearance_gallery(np.vstack((prior_gallery, histogram.reshape(1, -1)))[-8:])
                item.update(status="matched", association_score=float(scores[i, j]))
            elif candidates:
                item.update(status="needs_view", reason="assignment_conflict")
                assignments.append(item)
                continue
            else:
                entity_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        canonical([observation.scene_epoch, observation.observation_id, detection.local_id]),
                    )
                )
                record = {
                    "entity_id": entity_id,
                    "state": "provisional",
                    "labels": {detection.label: 1},
                    "observation_count": 1,
                    "first_observation": observation.observation_id,
                    "first_camera_pose": observation.map_from_camera.tolist(),
                }
                gallery_arr = pack_appearance_gallery(histogram.reshape(1, -1))
                merged = points
                item.update(status="created")
            record.update(
                last_observation=observation.observation_id,
                last_seen_s=observation.timestamp_s,
                bounds_m=[merged.min(0).tolist(), merged.max(0).tolist()],
                observed_center_m=np.median(merged, axis=0).tolist(),
                point_count=len(merged),
            )
            item["entity_id"] = record["entity_id"]
            store.save_entity(record, merged, gallery_arr)
        assignments.append(item)
    for i, j in aliases.items():
        # Assignments are emitted once per detection, in input order.
        item = assignments[i]
        representative = assignments[j]
        item.update(
            status="duplicate_detection",
            reason="redundant_mask",
            duplicate_of=representative["local_id"],
            entity_id=representative["entity_id"],
        )
    return assignments, projected
