"""Portable immutable RGB-D bundles and successful-inference replay records."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from jiuwensymbiosis.spatial.evidence.observation import (
    Detection,
    Detections,
    Observation,
    canonical,
    observation_from_arrays,
    pack,
    unpack,
)


def resolve_observation_payload_path(directory: Path, *, allowed_root: Path | None = None) -> tuple[dict, Path]:
    """Load ``observation.json`` and resolve its ``rgbd.npz`` (inline or ``payload_ref``)."""
    resolved_dir = directory.resolve()
    root = allowed_root.resolve() if allowed_root is not None else resolved_dir
    metadata_path = (resolved_dir / "observation.json").resolve()
    if not metadata_path.is_relative_to(root):
        raise ValueError("Observation metadata escapes allowed root")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1:
        raise ValueError("Observation bundle schema or digest mismatch")
    payload_ref = metadata.get("payload_ref")
    if payload_ref is None:
        payload_ref = "rgbd.npz"
    if not isinstance(payload_ref, str) or not payload_ref or Path(payload_ref).is_absolute():
        raise ValueError("Observation payload_ref must be a nonempty relative path")
    payload_path = (resolved_dir / payload_ref).resolve()
    if not payload_path.is_relative_to(root):
        raise ValueError(f"Observation payload_ref escapes allowed root: {payload_ref}")
    return metadata, payload_path


def write_observation(
    directory: Path,
    observation: Observation,
    *,
    payload_ref: Path | str | None = None,
    allowed_root: Path | None = None,
) -> None:
    """Persist an observation bundle, optionally referencing an existing ``rgbd.npz`` zero-copy."""
    directory.mkdir(parents=True, exist_ok=False)
    resolved_dir = directory.resolve()
    if payload_ref is None:
        payload = pack(**observation.arrays())
        (resolved_dir / "rgbd.npz").write_bytes(payload)
        record: dict = {
            "schema_version": 1,
            "observation": observation.metadata(),
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        }
    else:
        ref_candidate = Path(payload_ref)
        target = (ref_candidate if ref_candidate.is_absolute() else (resolved_dir / ref_candidate)).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Referenced observation payload not found: {target}")
        root = allowed_root.resolve() if allowed_root is not None else resolved_dir
        if not target.is_relative_to(root) or not resolved_dir.is_relative_to(root):
            raise ValueError(f"Observation payload_ref escapes allowed root: {target}")
        rel_ref = Path(os.path.relpath(target, resolved_dir)).as_posix()
        payload_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        record = {
            "schema_version": 1,
            "observation": observation.metadata(),
            "payload_ref": rel_ref,
            "payload_sha256": payload_sha,
            "map_from_camera": observation.map_from_camera.tolist(),
            "intrinsics": observation.intrinsics.tolist(),
        }
    (resolved_dir / "observation.json").write_text(canonical(record) + "\n", encoding="utf-8")


def read_observation(directory: Path, *, allowed_root: Path | None = None) -> Observation:
    metadata, payload_path = resolve_observation_payload_path(directory, allowed_root=allowed_root)
    payload = payload_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != metadata["payload_sha256"]:
        raise ValueError("Observation bundle schema or digest mismatch")
    arrays = unpack(payload)
    if "map_from_camera" in metadata:
        arrays["map_from_camera"] = np.asarray(metadata["map_from_camera"], dtype=np.float64)
    if "intrinsics" in metadata:
        arrays["intrinsics"] = np.asarray(metadata["intrinsics"], dtype=np.float64)
    return observation_from_arrays(metadata["observation"], arrays)


def write_detections(directory: Path, detections: Detections, shape: tuple[int, int]) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    payload = pack(
        masks=np.stack([d.mask for d in detections.instances]) if detections.instances else np.empty((0, *shape), bool)
    )
    (directory / "masks.npz").write_bytes(payload)
    (directory / "detections.json").write_text(
        canonical(
            {
                "schema_version": 1,
                "instances": [d.metadata() for d in detections.instances],
                "provenance": json.loads(detections.provenance_json),
                "payload_sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
        + "\n"
    )


def read_detections(directory: Path) -> Detections:
    root = directory.resolve()
    metadata_path = (root / "detections.json").resolve()
    masks_path = (root / "masks.npz").resolve()
    if not metadata_path.is_relative_to(root) or not masks_path.is_relative_to(root):
        raise ValueError("Detection payload escapes allowed root")
    metadata = json.loads(metadata_path.read_text())
    payload = masks_path.read_bytes()
    if metadata["schema_version"] != 1 or hashlib.sha256(payload).hexdigest() != metadata["payload_sha256"]:
        raise ValueError("Detection bundle schema or digest mismatch")
    masks = unpack(payload)["masks"]
    return Detections(
        tuple(Detection(**record, mask=mask) for record, mask in zip(metadata["instances"], masks, strict=True)),
        canonical(metadata["provenance"]),
    )
