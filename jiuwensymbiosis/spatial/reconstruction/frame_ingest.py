"""Commit one complete survey observation."""

from __future__ import annotations

from pathlib import Path

from jiuwensymbiosis.spatial.evidence.observation import (
    Detections,
    Observation,
    evidence_fingerprint,
)
from jiuwensymbiosis.spatial.evidence.survey_store import SurveyEvidenceStore
from jiuwensymbiosis.spatial.geometry.projection import detect_sparse_depth_stride
from jiuwensymbiosis.spatial.reconstruction.entity_association import associate_entities
from jiuwensymbiosis.spatial.reconstruction.view_tasks import update_tasks


def ingest_frame(
    store: SurveyEvidenceStore,
    observation: Observation,
    detections: Detections,
    *,
    observation_dir: Path | None = None,
    detections_dir: Path | None = None,
    inline_payload: bool | None = None,
) -> dict:
    """Commit a successful inference atomically; identical retries are idempotent."""
    if any(d.mask.shape != observation.depth_m.shape for d in detections.instances):
        raise ValueError("Detection mask must match original RGB-D dimensions")
    external_paths = store.resolve_payload_paths(observation_dir, detections_dir, inline_payload)
    fingerprint = evidence_fingerprint(observation, detections)
    with store.write_frame(observation.observation_id):
        existing = store.existing_receipt(observation.observation_id, fingerprint)
        if existing is not None:
            return existing
        store.validate_scope(observation, detections)
        stride = detect_sparse_depth_stride(observation.depth_m)
        assignments, projected = associate_entities(store, observation, detections, stride)
        tasks = update_tasks(
            store.get_view_tasks(include_surfaces=True), observation, assignments, projected, store.policy, stride
        )
        store.save_view_tasks(tasks)
        receipt = {
            "observation_id": observation.observation_id,
            "assignments": assignments,
            "needs_view": [a for a in assignments if a["status"] == "needs_view"],
            "duplicate": False,
            "inventory_complete": False,
            "evidence_fingerprint": fingerprint,
        }
        store.persist_observation(observation, detections, receipt, external_paths)
        return receipt
