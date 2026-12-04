"""Transactional persistent objects, with immutable frame evidence and read-only queries."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from jiuwensymbiosis.spatial.evidence.frame_files import (
    read_detections,
    read_observation,
    resolve_observation_payload_path,
)
from jiuwensymbiosis.spatial.evidence.observation import (
    Detection,
    Detections,
    Observation,
    canonical,
    evidence_fingerprint,
    observation_from_arrays,
    pack,
    unpack,
)
from jiuwensymbiosis.spatial.evidence.policy import (
    ASSOCIATION_VERSION,
    READONLY_ASSOCIATION_VERSIONS,
    SCHEMA_VERSION,
    SUPPORTED_READONLY_SCHEMAS,
    MemoryPolicy,
)

SCOPE_ENTITY_FIELDS = ("pose_source", "map_frame", "scene_epoch", "clock_id")


def _appearance_prototype(gallery: np.ndarray) -> np.ndarray:
    mean_vec = np.asarray(gallery, dtype=np.float64).mean(axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm > 1e-12:
        mean_vec = mean_vec / norm
    return np.asarray(mean_vec, dtype=np.float16)


def pack_appearance_gallery(gallery: list[np.ndarray] | np.ndarray) -> np.ndarray:
    arr = np.asarray(gallery)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    # Keep 24-d RGB histograms exact in float64; high-dim embeddings are natively float32.
    dtype = np.float64 if arr.shape[1] <= 32 else np.float32
    return np.asarray(arr, dtype=dtype)


class SurveyEvidenceStore:
    """Single-threaded owner; SQLite serializes concurrent writers at ingestion.

    One database describes one static scene epoch / map / clock / calibration.
    Queries expose observed surfaces, never grasp poses or complete inventories.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        policy: MemoryPolicy | None = None,
        readonly: bool = False,
        debug_evidence: bool = False,
        allowed_external_root: str | Path | None = None,
    ):
        self.path = Path(path).resolve()
        self.readonly = readonly
        self.debug_evidence = bool(debug_evidence)
        self.allowed_external_root = (
            Path(allowed_external_root).resolve() if allowed_external_root is not None else self.path.parent
        )
        self.policy = policy or MemoryPolicy()
        if readonly:
            self.connection = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=30)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path, timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        try:
            if not readonly:
                self.connection.executescript("""
                    CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS observations (
                        id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, metadata TEXT NOT NULL,
                        detections TEXT NOT NULL, payload BLOB NOT NULL, receipt TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS entities (id TEXT PRIMARY KEY, record TEXT NOT NULL, points BLOB NOT NULL);
                    CREATE TABLE IF NOT EXISTS view_tasks (id TEXT PRIMARY KEY, record TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS assignments (
                        observation_id TEXT NOT NULL REFERENCES observations(id), local_id TEXT NOT NULL,
                        entity_id TEXT REFERENCES entities(id), record TEXT NOT NULL,
                        PRIMARY KEY(observation_id, local_id));
                """)
                with self.connection:
                    self.connection.execute(
                        "INSERT OR IGNORE INTO metadata VALUES ('schema', ?)", (str(SCHEMA_VERSION),)
                    )
                    self.connection.execute(
                        "INSERT OR IGNORE INTO metadata VALUES ('policy', ?)", (canonical(asdict(self.policy)),)
                    )
                    self.connection.execute(
                        "INSERT OR IGNORE INTO metadata VALUES ('association', ?)", (ASSOCIATION_VERSION,)
                    )
            tables = {row[0] for row in self.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"metadata", "observations", "entities", "assignments"} <= tables:
                raise ValueError("Unsupported memory schema: missing required tables")
            stored_schema = self._meta("schema")
            schema_ok = stored_schema == str(SCHEMA_VERSION) or (
                readonly and stored_schema in SUPPORTED_READONLY_SCHEMAS
            )
            association = self._meta("association")
            compatible = association == ASSOCIATION_VERSION or (
                readonly and association in READONLY_ASSOCIATION_VERSIONS
            )
            if not schema_ok or not compatible:
                raise ValueError("Unsupported memory schema or association version")
            if stored_schema is None:
                raise ValueError("Missing memory schema")
            self.schema_version = int(stored_schema)
            root_key = "external_root_relative_to_database"
            declared = self._meta(root_key)
            if declared is not None:
                declared_root = (self.path.parent / declared).resolve()
                if declared_root.is_relative_to(self.allowed_external_root):
                    self.allowed_external_root = declared_root
                elif not self.allowed_external_root.is_relative_to(declared_root):
                    raise ValueError("Selected evidence root is outside the declared scope")
            elif not readonly:
                with self.connection:
                    self.connection.execute(
                        "INSERT OR IGNORE INTO metadata VALUES (?, ?)",
                        (root_key, os.path.relpath(self.allowed_external_root, self.path.parent)),
                    )
            stored_policy_text = self._meta("policy")
            if stored_policy_text is None:
                raise ValueError("Missing memory policy")
            stored_policy = json.loads(stored_policy_text)
            if policy is None:
                self.policy = MemoryPolicy(**stored_policy)
            elif stored_policy != asdict(policy):
                raise ValueError("Policy changed; rebuild into a new database")
        except Exception:
            self.connection.close()
            raise

    def _meta(self, key: str) -> str | None:
        row = self.connection.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> SurveyEvidenceStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @contextlib.contextmanager
    def write_frame(self, observation_id: str):
        """Serialize an entire frame, including reads that drive association."""
        if self.readonly:
            raise ValueError("Cannot ingest into a read-only memory")
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            yield

    def existing_receipt(self, observation_id: str, fingerprint: str) -> dict | None:
        row = self.connection.execute("SELECT fingerprint FROM observations WHERE id=?", (observation_id,)).fetchone()
        if row is None:
            return None
        if row["fingerprint"] != fingerprint:
            raise ValueError("Observation ID conflicts with immutable evidence")
        return {**self.get_receipt(observation_id), "duplicate": True}

    def validate_scope(self, observation: Observation, detections: Detections) -> None:
        scope = canonical(
            {
                k: observation.metadata()[k]
                for k in ("scene_epoch", "map_frame", "clock_id", "calibration_id", "pose_source")
            }
        )
        provenance = json.loads(detections.provenance_json)
        model_fields = (
            "model_id",
            "weights_sha256",
            "vocabulary_sha256",
            "inference",
            "kind_policy",
            "ultralytics_version",
            "appearance",
        )
        model = canonical({key: provenance.get(key) for key in model_fields})
        for key, value in (("scope", scope), ("model", model)):
            existing = self._meta(key)
            if existing is not None and existing != value:
                raise ValueError(f"Incompatible {key}; start a separate memory")
            self.connection.execute("INSERT OR IGNORE INTO metadata VALUES (?, ?)", (key, value))
        previous = self._meta("timestamp")
        if previous is not None and observation.timestamp_s < float(previous):
            raise ValueError("Out-of-order capture; replay observations in capture order")

    def resolve_payload_paths(
        self, observation_dir: Path | None, detections_dir: Path | None, inline_payload: bool | None
    ) -> tuple[str, str] | None:
        if inline_payload is False and (observation_dir is None or detections_dir is None):
            raise ValueError("External payload mode requires observation_dir and detections_dir")
        use_external = (inline_payload is not True) and (observation_dir is not None) and (detections_dir is not None)
        if use_external:
            if observation_dir is None or detections_dir is None:
                raise ValueError("Missing external bundle path")
            obs_dir_res = Path(observation_dir).resolve()
            det_dir_res = Path(detections_dir).resolve()
            if not obs_dir_res.is_relative_to(self.allowed_external_root) or not det_dir_res.is_relative_to(
                self.allowed_external_root
            ):
                raise ValueError(
                    f"External observation/detection bundle escapes allowed root ({self.allowed_external_root})"
                )
            if not (obs_dir_res / "observation.json").is_file():
                raise FileNotFoundError(f"Missing observation bundle for external ref: {obs_dir_res}")
            if not (det_dir_res / "detections.json").is_file():
                raise FileNotFoundError(f"Missing detection bundle for external ref: {det_dir_res}")
            resolve_observation_payload_path(obs_dir_res, allowed_root=self.allowed_external_root)
            obs_rel = Path(os.path.relpath(obs_dir_res, self.path.parent)).as_posix()
            det_rel = Path(os.path.relpath(det_dir_res, self.path.parent)).as_posix()

            return obs_rel, det_rel
        return None

    def persist_observation(
        self, observation: Observation, detections: Detections, receipt: dict, external_paths: tuple[str, str] | None
    ) -> None:
        provenance = json.loads(detections.provenance_json)
        fingerprint = receipt["evidence_fingerprint"]
        obs_meta = observation.metadata()
        if external_paths is not None:
            obs_rel, det_rel = external_paths
            obs_meta["_storage"] = {
                "mode": "external",
                "observation_relpath": obs_rel,
                "detections_relpath": det_rel,
            }
            payload_bytes = pack(intrinsics=observation.intrinsics, map_from_camera=observation.map_from_camera)
        else:
            arrays = observation.arrays()
            arrays["masks"] = (
                np.stack([d.mask for d in detections.instances])
                if detections.instances
                else np.empty((0, *observation.depth_m.shape), dtype=bool)
            )
            if detections.instances and all(d.embedding is not None for d in detections.instances):
                arrays["embeddings"] = np.stack(
                    [d.embedding for d in detections.instances if d.embedding is not None]
                ).astype(np.float32, copy=False)
            obs_meta["_storage"] = {"mode": "inline"}
            payload_bytes = pack(**arrays)

        detection_metadata = canonical(
            {
                "instances": [d.metadata(include_embedding=False) for d in detections.instances],
                "provenance": provenance,
            }
        )
        receipt_summary = {
            "observation_id": observation.observation_id,
            "evidence_fingerprint": fingerprint,
            "status_counts": dict(Counter(a["status"] for a in receipt["assignments"])),
            "needs_view_local_ids": [a["local_id"] for a in receipt["assignments"] if a["status"] == "needs_view"],
            "inventory_complete": False,
        }
        self.connection.execute(
            "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?)",
            (
                observation.observation_id,
                fingerprint,
                canonical(obs_meta),
                detection_metadata,
                payload_bytes,
                canonical(receipt_summary),
            ),
        )
        for assignment in receipt["assignments"]:
            self.connection.execute(
                "INSERT INTO assignments VALUES (?, ?, ?, ?)",
                (
                    observation.observation_id,
                    assignment["local_id"],
                    assignment["entity_id"],
                    canonical(assignment),
                ),
            )
        self.connection.execute(
            "INSERT OR REPLACE INTO metadata VALUES ('timestamp', ?)", (str(observation.timestamp_s),)
        )
        self.connection.execute(
            "INSERT OR REPLACE INTO metadata VALUES ('last_observation', ?)", (observation.observation_id,)
        )

    def association_entities(self) -> list[dict]:
        entities = []
        for row in self.connection.execute("SELECT * FROM entities ORDER BY id"):
            record = json.loads(row["record"])
            blob = unpack(row["points"])
            if "appearance_gallery" in blob:
                gallery = blob["appearance_gallery"]
            else:
                # Legacy inline records; compare_surfaces rejects unreadable galleries.
                gallery = record.get("appearance_gallery", [])
                with contextlib.suppress(TypeError, ValueError):
                    gallery = np.asarray(gallery, dtype=np.float64)
            entities.append(
                {
                    "record": record,
                    "points": blob["points"].astype(np.float64, copy=False),
                    "gallery": gallery,
                }
            )
        return entities

    def save_entity(self, record: dict, merged: np.ndarray, gallery_arr: np.ndarray) -> None:
        entity_blob = pack(
            points=np.asarray(merged, dtype=np.float32),
            appearance_gallery=gallery_arr,
            appearance_prototype=_appearance_prototype(gallery_arr),
        )
        self.connection.execute(
            "INSERT INTO entities VALUES (?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET record=excluded.record, points=excluded.points",
            (record["entity_id"], canonical(record), entity_blob),
        )

    def save_view_tasks(self, tasks: list[dict]) -> None:
        for task in tasks:
            self.connection.execute(
                """INSERT INTO view_tasks (id, record) VALUES (?, ?)
                ON CONFLICT(id) DO UPDATE SET record=excluded.record WHERE view_tasks.record != excluded.record""",
                (task["task_id"], canonical(task)),
            )

    def _scope_dict(self) -> dict | None:
        raw = self._meta("scope")
        return json.loads(raw) if raw else None

    @staticmethod
    def _hydrate_entity_record(record: dict, scope: dict | None) -> dict:
        record.setdefault("geometry_kind", "observed_surface")
        if scope:
            for key in SCOPE_ENTITY_FIELDS:
                if key in scope and key not in record:
                    record[key] = scope[key]
        for key in ("appearance_gallery", "first_camera_pose"):
            record.pop(key, None)
        record["location_semantics"] = "observed surface estimate; not a grasp or navigation target"
        record["semantic_status"] = "unverified_model_labels"
        return record

    def get_view_tasks(self, *, include_surfaces: bool = False) -> list[dict]:
        """Return current revisit state, separately from immutable per-frame failures."""
        if not self.connection.execute("SELECT 1 FROM sqlite_master WHERE name='view_tasks'").fetchone():
            return []
        tasks = [json.loads(row[0]) for row in self.connection.execute("SELECT record FROM view_tasks ORDER BY rowid")]
        if not include_surfaces:
            for task in tasks:
                task.pop("surface_m", None)
                task.pop("last_attempt_pose", None)
        return tasks

    def query_objects(
        self,
        *,
        label: str | None = None,
        near: tuple[float, float, float] | None = None,
        radius_m: float = 1.0,
        limit: int | None = 100,
    ) -> list[dict]:
        """Case-insensitive label substring and distance to the observed surface centre."""
        if limit is not None and (type(limit) is not int or not 1 <= limit <= 1000):
            raise ValueError("limit must be in [1, 1000]")
        if near is not None:
            valid_radius = bool(np.isfinite(radius_m)) and radius_m > 0
            if len(near) != 3 or not np.isfinite(near).all() or not valid_radius:
                raise ValueError("near requires three finite metre coordinates and positive radius_m")
        scope = self._scope_dict()
        results = []
        for row in self.connection.execute("SELECT record FROM entities ORDER BY id"):
            record: dict = json.loads(row[0])
            if label and not any(label.casefold() in name.casefold() for name in record["labels"]):
                continue
            if near is not None:
                distance = float(np.linalg.norm(np.asarray(record["observed_center_m"]) - near))
                if distance > radius_m:
                    continue
                record["distance_m"] = distance
            results.append(self._hydrate_entity_record(record, scope))
        if near is not None:
            results.sort(key=lambda r: (r["distance_m"], r["entity_id"]))
        return results[:limit]

    def get_entity(self, entity_id: str) -> dict | None:
        row = self.connection.execute("SELECT record FROM entities WHERE id=?", (entity_id,)).fetchone()
        if row is None:
            return None
        record: dict = self._hydrate_entity_record(json.loads(row[0]), self._scope_dict())
        evidence = self.connection.execute(
            "SELECT observation_id, record FROM assignments WHERE entity_id=? ORDER BY rowid", (entity_id,)
        )
        record["evidence"] = [{"observation_id": row[0], **json.loads(row[1])} for row in evidence]
        return record

    def get_entity_points(self, entity_id: str) -> np.ndarray | None:
        """Return stored 3-D observed surface points ``(N, 3)`` for an entity."""
        row = self.connection.execute("SELECT points FROM entities WHERE id=?", (entity_id,)).fetchone()
        if row is None:
            return None
        return np.asarray(unpack(row["points"])["points"], dtype=np.float32)

    def get_entity_appearance_prototype(self, entity_id: str) -> np.ndarray | None:
        """Return normalized float16 appearance prototype vector for an entity."""
        row = self.connection.execute("SELECT record, points FROM entities WHERE id=?", (entity_id,)).fetchone()
        if row is None:
            return None
        blob = unpack(row["points"])
        if "appearance_prototype" in blob:
            return np.asarray(blob["appearance_prototype"], dtype=np.float16)
        if "appearance_gallery" in blob:
            return _appearance_prototype(blob["appearance_gallery"])
        record = json.loads(row["record"])
        gallery = record.get("appearance_gallery")
        if gallery:
            return _appearance_prototype(np.asarray(gallery, dtype=np.float64))
        return None

    def get_observation_assignments(self, observation_id: str) -> list[dict]:
        """Return ordered per-detection assignments for one observation (v1 & v2 compatible)."""
        rows = self.connection.execute(
            "SELECT record FROM assignments WHERE observation_id=? ORDER BY rowid", (observation_id,)
        ).fetchall()
        if rows:
            return [json.loads(row[0]) for row in rows]
        obs_row = self.connection.execute("SELECT receipt FROM observations WHERE id=?", (observation_id,)).fetchone()
        if obs_row is None:
            raise KeyError(observation_id)
        receipt = json.loads(obs_row["receipt"])
        if "assignments" in receipt:
            return list(receipt["assignments"])
        return []

    def get_receipt(self, observation_id: str) -> dict:
        """Return the full per-frame receipt dictionary (v1 & v2 compatible)."""
        obs_row = self.connection.execute(
            "SELECT fingerprint, receipt FROM observations WHERE id=?", (observation_id,)
        ).fetchone()
        if obs_row is None:
            raise KeyError(observation_id)
        stored = json.loads(obs_row["receipt"])
        if "assignments" in stored:
            return dict(stored)
        assignments = self.get_observation_assignments(observation_id)
        return {
            "observation_id": stored.get("observation_id", observation_id),
            "evidence_fingerprint": stored.get("evidence_fingerprint", obs_row["fingerprint"]),
            "duplicate": False,
            "assignments": assignments,
            "needs_view": [a for a in assignments if a["status"] == "needs_view"],
            "inventory_complete": bool(stored.get("inventory_complete", False)),
        }

    def get_detections(self, observation_id: str) -> Detections:
        """Read masks after checking their binding to the committed observation."""
        return self.get_observation(observation_id)[1]

    def get_observation(self, observation_id: str) -> tuple[Observation, Detections]:
        row = self.connection.execute("SELECT * FROM observations WHERE id=?", (observation_id,)).fetchone()
        if row is None:
            raise KeyError(observation_id)
        raw_meta = json.loads(row["metadata"])
        storage = raw_meta.pop("_storage", None)
        if isinstance(storage, dict) and storage.get("mode") == "external":
            obs_rel = storage.get("observation_relpath")
            det_rel = storage.get("detections_relpath")
            paths = (obs_rel, det_rel)
            if any(not isinstance(path, str) or not path or Path(path).is_absolute() for path in paths):
                raise ValueError("Invalid external storage reference in observation metadata")
            obs_dir = (self.path.parent / obs_rel).resolve()
            det_dir = (self.path.parent / det_rel).resolve()
            if not obs_dir.is_relative_to(self.allowed_external_root) or not det_dir.is_relative_to(
                self.allowed_external_root
            ):
                raise ValueError("External storage reference escapes allowed root")
            obs = read_observation(obs_dir, allowed_root=self.allowed_external_root)
            dets = read_detections(det_dir)
            if evidence_fingerprint(obs, dets) != row["fingerprint"]:
                raise ValueError(f"External observation evidence digest mismatch for {observation_id}")
            return obs, dets

        arrays = unpack(row["payload"])
        masks = arrays.pop("masks")
        embeddings = arrays.pop("embeddings", None)
        detection_metadata = json.loads(row["detections"])
        instances = []
        for idx, (meta, mask) in enumerate(zip(detection_metadata["instances"], masks, strict=True)):
            record = dict(meta)
            if embeddings is not None and "embedding" not in record:
                record["embedding"] = embeddings[idx]
            instances.append(Detection(**record, mask=mask))
        obs = observation_from_arrays(raw_meta, arrays)
        dets = Detections(tuple(instances), canonical(detection_metadata["provenance"]))
        if evidence_fingerprint(obs, dets) != row["fingerprint"]:
            raise ValueError(f"Inline observation evidence digest mismatch for {observation_id}")
        return obs, dets

    def get_status(self) -> dict:
        appearance = json.loads(self._meta("model") or "{}").get("appearance") or {}
        needs = [
            {"observation_id": row[0], **json.loads(row[1])}
            for row in self.connection.execute("SELECT observation_id, record FROM assignments ORDER BY rowid")
            if json.loads(row[1])["status"] == "needs_view"
        ]
        last_observation = self._meta("last_observation")
        latest_needs = [item for item in needs if item["observation_id"] == last_observation]
        tasks = self.get_view_tasks()
        return {
            "schema_version": self.schema_version,
            "association_version": self._meta("association"),
            "appearance_kind": appearance.get("kind", "rgb-histogram"),
            "scope": json.loads(self._meta("scope") or "null"),
            "policy": asdict(self.policy),
            "observation_count": self.connection.execute("SELECT count(*) FROM observations").fetchone()[0],
            "entity_count": self.connection.execute("SELECT count(*) FROM entities").fetchone()[0],
            "last_observation": last_observation,
            "needs_view": needs,
            "needs_view_semantics": "historical_per_detection_records_not_unique_objects_or_open_tasks",
            "needs_view_history_count": len(needs),
            "view_tasks": tasks,
            "view_task_counts": {
                state: sum(task["state"] == state for task in tasks) for state in ("open", "resolved", "deferred")
            },
            "needs_view_history_by_reason": dict(Counter(item["reason"] for item in needs)),
            "latest_observation_needs_view": latest_needs,
            "latest_observation_needs_view_count": len(latest_needs),
            "confirmed_semantics": "multi_view_identity_support_not_semantic_accuracy_or_complete_geometry",
        }
