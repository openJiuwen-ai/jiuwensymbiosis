# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Unit tests for PR-1 storage slimming, SQLite Schema v2, and Schema v1 read compatibility."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jiuwensymbiosis.spatial.evidence.frame_files import (
    read_observation,
    resolve_observation_payload_path,
    write_detections,
    write_observation,
)
from jiuwensymbiosis.spatial.evidence.observation import canonical, evidence_fingerprint, pack, unpack
from jiuwensymbiosis.spatial.evidence.policy import MemoryPolicy
from jiuwensymbiosis.spatial.evidence.survey_store import ASSOCIATION_VERSION, SCHEMA_VERSION, SurveyEvidenceStore
from jiuwensymbiosis.spatial.geometry.projection import project
from jiuwensymbiosis.spatial.inspection.visualization import write_viewer
from jiuwensymbiosis.spatial.reconstruction.frame_ingest import ingest_frame
from jiuwensymbiosis.spatial.reconstruction.replay import replay
from jiuwensymbiosis.spatial.reconstruction.view_tasks import update_tasks
from tests.unit_tests.spatial_memory.test_memory import sample
from tests.unit_tests.spatial_memory.test_spatial_appearance import enrich


def test_observation_payload_ref_zero_copy_and_containment(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    orig_dir = run_root / "capture" / "000"
    ref_dir = run_root / "capture_refined" / "000"
    obs, _ = sample()
    write_observation(orig_dir, obs)

    new_pose = obs.map_from_camera.copy()
    new_pose[0, 3] = 0.42
    refined_obs = replace(obs, pose_source="ros2_slam_posegraph_refined", map_from_camera=new_pose)
    write_observation(ref_dir, refined_obs, payload_ref=orig_dir / "rgbd.npz", allowed_root=run_root)

    assert not (ref_dir / "rgbd.npz").exists()
    raw_json = json.loads((ref_dir / "observation.json").read_text(encoding="utf-8"))
    assert raw_json["payload_ref"] == "../../capture/000/rgbd.npz"

    reloaded = read_observation(ref_dir, allowed_root=run_root)
    assert reloaded.pose_source == "ros2_slam_posegraph_refined"
    assert np.array_equal(reloaded.rgb, obs.rgb)
    assert np.array_equal(reloaded.depth_m, obs.depth_m, equal_nan=True)
    assert np.array_equal(reloaded.map_from_camera, new_pose)

    # Corrupting referenced payload fails digest check.
    (orig_dir / "rgbd.npz").write_bytes((orig_dir / "rgbd.npz").read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        read_observation(ref_dir, allowed_root=run_root)

    # Path traversal outside allowed_root is strictly rejected (both explicit and default root).
    outside = tmp_path / "outside"
    write_observation(outside, obs)
    escape_dir = run_root / "capture_refined" / "001"
    with pytest.raises(ValueError, match="escapes allowed root"):
        write_observation(escape_dir, refined_obs, payload_ref=outside / "rgbd.npz", allowed_root=run_root)
    escape_default_dir = run_root / "capture_refined" / "003"
    with pytest.raises(ValueError, match="escapes allowed root"):
        write_observation(escape_default_dir, refined_obs, payload_ref=outside / "rgbd.npz")

    # Malicious observation.json payload_ref escaping root is rejected on read.
    bad_dir = run_root / "capture_refined" / "002"
    bad_dir.mkdir(parents=True)
    (bad_dir / "observation.json").write_text(
        canonical(
            {
                "schema_version": 1,
                "observation": obs.metadata(),
                "payload_ref": "../../../outside/rgbd.npz",
                "payload_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes allowed root"):
        resolve_observation_payload_path(bad_dir, allowed_root=run_root)
    with pytest.raises(ValueError, match="escapes allowed root"):
        read_observation(bad_dir)


def test_schema_v2_external_refs_compact_receipt_entities_and_debug_evidence(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    obs0, raw0 = sample(0, boxes=((15, 35), (65, 85)))
    obs1, raw1 = sample(1, shift=5, boxes=((15, 35), (65, 85)))
    batch0 = enrich(raw0)
    batch1 = enrich(raw1)

    write_observation(run_root / "capture" / "000", obs0)
    write_observation(run_root / "capture" / "001", obs1)
    write_detections(run_root / "detections" / "000", batch0, obs0.depth_m.shape)
    write_detections(run_root / "detections" / "001", batch1, obs1.depth_m.shape)

    db_path = run_root / "memory.sqlite"
    with SurveyEvidenceStore(db_path) as memory:
        r0 = ingest_frame(
            memory,
            obs0,
            batch0,
            observation_dir=run_root / "capture" / "000",
            detections_dir=run_root / "detections" / "000",
        )
        r0_dup = ingest_frame(
            memory,
            obs0,
            batch0,
            observation_dir=run_root / "capture" / "000",
            detections_dir=run_root / "detections" / "000",
        )
        assert r0_dup["duplicate"] is True
        assert r0_dup["assignments"] == r0["assignments"]
        assert "rejected_candidates" not in r0["assignments"][0]

        r1 = ingest_frame(
            memory,
            obs1,
            batch1,
            observation_dir=run_root / "capture" / "001",
            detections_dir=run_root / "detections" / "001",
        )
        assert all(a["status"] == "matched" for a in r1["assignments"])

    # Inspect raw SQLite v2 layout directly.
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    assert con.execute("SELECT value FROM metadata WHERE key='schema'").fetchone()[0] == str(SCHEMA_VERSION)
    obs_row = con.execute("SELECT * FROM observations WHERE id='0'").fetchone()
    payload_arrays = unpack(obs_row["payload"])
    assert set(payload_arrays.keys()) == {"intrinsics", "map_from_camera"}
    assert "rgb" not in payload_arrays and "depth_m" not in payload_arrays and "masks" not in payload_arrays
    obs_meta = json.loads(obs_row["metadata"])
    assert obs_meta["_storage"]["mode"] == "external"
    assert obs_meta["_storage"]["observation_relpath"] == "capture/000"
    assert obs_meta["_storage"]["detections_relpath"] == "detections/000"

    det_meta = json.loads(obs_row["detections"])
    assert all("embedding" not in inst for inst in det_meta["instances"])

    receipt_stored = json.loads(obs_row["receipt"])
    assert "assignments" not in receipt_stored
    assert receipt_stored["status_counts"] == {"created": 2}
    assert receipt_stored["needs_view_local_ids"] == []

    ent_row = con.execute("SELECT record, points FROM entities ORDER BY id LIMIT 1").fetchone()
    ent_record = json.loads(ent_row["record"])
    for omitted in ("appearance_gallery", "scene_epoch", "map_frame", "clock_id", "pose_source", "geometry_kind"):
        assert omitted not in ent_record
    ent_blob = unpack(ent_row["points"])
    assert ent_blob["points"].dtype == np.float32
    assert ent_blob["appearance_prototype"].dtype == np.float16
    assert np.isclose(np.linalg.norm(ent_blob["appearance_prototype"].astype(np.float32)), 1.0, atol=1e-2)
    con.close()

    # Verify transparent read-only reload (hydrated scope fields, external RGB-D + embeddings, viewer).
    with SurveyEvidenceStore(db_path, readonly=True) as mem:
        assert mem.get_status()["schema_version"] == 2
        objs = mem.query_objects()
        assert len(objs) == 2
        assert all(o["scene_epoch"] == "epoch" and o["geometry_kind"] == "observed_surface" for o in objs)
        eid = objs[0]["entity_id"]
        ent_detail = mem.get_entity(eid)
        assert ent_detail is not None and ent_detail["map_frame"] == "map"
        pts_arr = mem.get_entity_points(eid)
        assert pts_arr is not None and pts_arr.dtype == np.float32
        proto_arr = mem.get_entity_appearance_prototype(eid)
        assert proto_arr is not None and proto_arr.dtype == np.float16
        loaded_obs, loaded_dets = mem.get_observation("0")
        assert np.array_equal(loaded_obs.rgb, obs0.rgb)
        assert loaded_dets.instances[0].embedding is not None and batch0.instances[0].embedding is not None
        assert np.array_equal(loaded_dets.instances[0].embedding, batch0.instances[0].embedding)

    viewer_res = write_viewer(db_path, run_root / "viewer.html")
    assert viewer_res["frames"] == 2 and viewer_res["objects"] == 2

    # External root containment blocks out-of-root ingest and tampered DB relpaths on read.
    outside_bundle = tmp_path / "outside_ext"
    write_observation(outside_bundle / "obs", obs0)
    write_detections(outside_bundle / "det", batch0, obs0.depth_m.shape)
    nested_db = run_root / "nested" / "sub" / "memory.sqlite"
    with SurveyEvidenceStore(nested_db) as bounded_mem, pytest.raises(ValueError, match="escapes allowed root"):
        ingest_frame(
            bounded_mem,
            obs0,
            batch0,
            observation_dir=outside_bundle / "obs",
            detections_dir=outside_bundle / "det",
        )

    tampered_db = run_root / "nested" / "sub" / "tampered.sqlite"
    tampered_db.parent.mkdir(parents=True, exist_ok=True)
    tampered_db.write_bytes(db_path.read_bytes())
    t_con = sqlite3.connect(str(tampered_db))
    bad_meta = json.loads(t_con.execute("SELECT metadata FROM observations WHERE id='0'").fetchone()[0])
    bad_meta["_storage"]["observation_relpath"] = "../../../../outside_ext/obs"
    t_con.execute("UPDATE observations SET metadata=? WHERE id='0'", (canonical(bad_meta),))
    t_con.commit()
    t_con.close()
    with (
        SurveyEvidenceStore(tampered_db, readonly=True) as bad_mem,
        pytest.raises(ValueError, match="escapes allowed root"),
    ):
        bad_mem.get_observation("0")

    # debug_evidence=True restores rejected_candidates on assignments.
    with SurveyEvidenceStore(tmp_path / "debug.sqlite", debug_evidence=True) as dbg_mem:
        r_dbg = ingest_frame(dbg_mem, obs0, batch0)
        assert "rejected_candidates" in r_dbg["assignments"][0]


def test_schema_v1_readonly_compatibility_and_write_rejection(tmp_path: Path) -> None:
    obs, raw_batch = sample(0, boxes=((15, 35),))
    batch = enrich(raw_batch)
    v1_db = tmp_path / "legacy_v1.sqlite"
    policy = MemoryPolicy()
    pts, _, quality = project(obs, batch.instances[0], policy)
    fp = evidence_fingerprint(obs, batch)
    eid = "legacy-entity-1"
    assignment = {
        **batch.instances[0].metadata(include_embedding=False),
        "entity_id": eid,
        "status": "created",
        "candidates": [],
        "rejected_candidates": [],
        "point_count": len(pts),
        "geometry_quality": quality,
    }
    receipt = {
        "observation_id": obs.observation_id,
        "evidence_fingerprint": fp,
        "duplicate": False,
        "assignments": [assignment],
        "needs_view": [],
        "inventory_complete": False,
    }
    entity_rec = {
        "entity_id": eid,
        "state": "provisional",
        "labels": {"chair": 1},
        "observation_count": 1,
        "first_observation": obs.observation_id,
        "first_camera_pose": obs.map_from_camera.tolist(),
        "appearance_gallery": [batch.instances[0].embedding.tolist()],
        "geometry_kind": "observed_surface",
        "pose_source": obs.pose_source,
        "map_frame": obs.map_frame,
        "scene_epoch": obs.scene_epoch,
        "clock_id": obs.clock_id,
        "last_observation": obs.observation_id,
        "last_seen_s": obs.timestamp_s,
        "bounds_m": [pts.min(0).tolist(), pts.max(0).tolist()],
        "observed_center_m": np.median(pts, axis=0).tolist(),
        "point_count": len(pts),
    }

    con = sqlite3.connect(str(v1_db))
    con.executescript("""
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE observations (
            id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, metadata TEXT NOT NULL,
            detections TEXT NOT NULL, payload BLOB NOT NULL, receipt TEXT NOT NULL);
        CREATE TABLE entities (id TEXT PRIMARY KEY, record TEXT NOT NULL, points BLOB NOT NULL);
        CREATE TABLE view_tasks (id TEXT PRIMARY KEY, record TEXT NOT NULL);
        CREATE TABLE assignments (
            observation_id TEXT NOT NULL REFERENCES observations(id), local_id TEXT NOT NULL,
            entity_id TEXT REFERENCES entities(id), record TEXT NOT NULL,
            PRIMARY KEY(observation_id, local_id));
    """)
    scope = {k: obs.metadata()[k] for k in ("scene_epoch", "map_frame", "clock_id", "calibration_id", "pose_source")}
    prov = json.loads(batch.provenance_json)
    con.execute("INSERT INTO metadata VALUES ('schema', '1')")
    con.execute("INSERT INTO metadata VALUES ('association', ?)", (ASSOCIATION_VERSION,))
    con.execute("INSERT INTO metadata VALUES ('policy', ?)", (canonical(policy.__dict__),))
    con.execute("INSERT INTO metadata VALUES ('scope', ?)", (canonical(scope),))
    con.execute("INSERT INTO metadata VALUES ('model', ?)", (canonical(prov),))
    con.execute("INSERT INTO metadata VALUES ('timestamp', '0.0')")
    con.execute("INSERT INTO metadata VALUES ('last_observation', ?)", (obs.observation_id,))
    arrays = obs.arrays()
    arrays["masks"] = np.stack([batch.instances[0].mask])
    con.execute(
        "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?)",
        (
            obs.observation_id,
            fp,
            canonical(obs.metadata()),
            canonical({"instances": [batch.instances[0].metadata()], "provenance": prov}),
            pack(**arrays),
            canonical(receipt),
        ),
    )
    con.execute("INSERT INTO entities VALUES (?, ?, ?)", (eid, canonical(entity_rec), pack(points=pts)))
    con.execute(
        "INSERT INTO assignments VALUES (?, ?, ?, ?)",
        (obs.observation_id, "0", eid, canonical(assignment)),
    )
    con.commit()
    con.close()

    with SurveyEvidenceStore(v1_db, readonly=True) as v1_mem:
        assert v1_mem.get_status()["schema_version"] == 1
        assert len(v1_mem.query_objects()) == 1
        v1_ent = v1_mem.get_entity(eid)
        assert v1_ent is not None and v1_ent["entity_id"] == eid
        proto = v1_mem.get_entity_appearance_prototype(eid)
        assert proto is not None and proto.dtype == np.float16
        loaded_obs, loaded_dets = v1_mem.get_observation(obs.observation_id)
        assert np.array_equal(loaded_obs.rgb, obs.rgb)
        assert loaded_dets.instances[0].embedding is not None and batch.instances[0].embedding is not None
        assert np.array_equal(loaded_dets.instances[0].embedding, batch.instances[0].embedding)
        assert len(v1_mem.get_observation_assignments(obs.observation_id)) == 1
        assert v1_mem.get_receipt(obs.observation_id)["assignments"][0]["entity_id"] == eid

    viewer_res = write_viewer(v1_db, tmp_path / "v1_viewer.html")
    assert viewer_res["frames"] == 1

    # Writable open of a Schema v1 DB must be rejected.
    with pytest.raises(ValueError, match="Unsupported memory schema"):
        SurveyEvidenceStore(v1_db, readonly=False)


def test_view_tasks_clear_surface_points_on_terminal_states() -> None:
    policy = MemoryPolicy()
    obs0, batch0 = sample(0, boxes=((15, 35),))
    pts0, _, _ = project(obs0, batch0.instances[0], policy)

    # 1. Non-localizable needs_view creates deferred task with empty surface_m.
    tasks = update_tasks(
        [],
        obs0,
        [{"local_id": "0", "status": "needs_view", "reason": "insufficient_depth", "entity_id": None}],
        [(np.empty((0, 3)), np.zeros(24), None)],
        policy,
    )
    assert len(tasks) == 1
    assert tasks[0]["state"] == "deferred"
    assert tasks[0]["surface_m"] == []

    # 2. Open task transitions to resolved -> surface_m cleared while center_m and resolved_by remain.
    obs1, batch1 = sample(1, shift=5, boxes=((15, 35),))
    pts1, _, _ = project(obs1, batch1.instances[0], policy)
    open_task = {
        "task_id": "t-resolve",
        "state": "open",
        "reason": "weak_identity",
        "resolution": None,
        "surface_m": pts0.tolist(),
        "center_m": np.median(pts0, axis=0).tolist(),
        "last_attempt_pose": obs0.map_from_camera.tolist(),
        "attempts": 0,
    }
    updated = update_tasks(
        [open_task],
        obs1,
        [{"local_id": "0", "status": "matched", "entity_id": "ent-1"}],
        [(pts1, np.zeros(24), None)],
        policy,
    )
    assert updated[0]["state"] == "resolved"
    assert updated[0]["surface_m"] == []
    assert updated[0]["center_m"] is not None
    assert updated[0]["resolved_by"]["entity_id"] == "ent-1"

    # 3. Open task exhausting attempts -> deferred with surface_m cleared.
    exhaust_task = {
        "task_id": "t-defer",
        "state": "open",
        "reason": "weak_identity",
        "resolution": None,
        "surface_m": pts0.tolist(),
        "center_m": np.median(pts0, axis=0).tolist(),
        "last_attempt_pose": obs0.map_from_camera.tolist(),
        "attempts": 2,
    }
    deferred = update_tasks([exhaust_task], obs1, [], [], policy)
    assert deferred[0]["state"] == "deferred"
    assert deferred[0]["surface_m"] == []
    assert deferred[0]["center_m"] is not None


def test_replay_detection_frame_map_and_skip_duplicate_writes(tmp_path: Path) -> None:
    obs0, batch0 = sample(0)
    obs1, batch1 = sample(1, shift=5)
    seq = tmp_path / "sequence"
    write_observation(seq / "000", obs0)
    write_observation(seq / "001", obs1)
    (seq / "sequence.json").write_text(canonical({"schema_version": 1, "frames": ["000", "001"]}), encoding="utf-8")

    # Store frozen detections under non-sequential folder names.
    dets = tmp_path / "dets"
    write_detections(dets / "005", batch0, obs0.depth_m.shape)
    write_detections(dets / "009", batch1, obs1.depth_m.shape)

    out = tmp_path / "out"
    summary = replay(
        seq,
        out,
        frozen_detections=dets,
        detection_frame_map={"000": "005", "001": "009"},
        write_frozen_detections=False,
    )
    assert not (out / "detections").exists()
    assert (out / "review.html").is_file()
    assert len(summary["objects"]) == 2


@pytest.mark.parametrize("inline", [False, True])
def test_replay_default_root_reads_sibling_payload_including_report(tmp_path, inline):
    obs, batch = sample()
    original = tmp_path / "original"
    sequence = tmp_path / "refined"
    write_observation(original, obs)
    write_observation(sequence / "000", obs, payload_ref=original / "rgbd.npz", allowed_root=tmp_path)
    (sequence / "sequence.json").write_text(json.dumps({"schema_version": 1, "frames": ["000"]}))
    frozen = tmp_path / "detections"
    write_detections(frozen / "000", batch, obs.depth_m.shape)
    result = replay(sequence, tmp_path / "result", frozen_detections=frozen, inline_payload=inline)
    assert "report_error" not in result
    assert len(result["receipts"]) == 1


def test_inline_read_checks_committed_fingerprint(tmp_path):
    obs, batch = sample()
    with SurveyEvidenceStore(tmp_path / "memory.sqlite") as store:
        ingest_frame(store, obs, batch, inline_payload=True)
        assert len(store.get_detections(obs.observation_id).instances) == len(batch.instances)
        store.connection.execute("UPDATE observations SET fingerprint = ? WHERE id = ?", ("stale", obs.observation_id))
        with pytest.raises(ValueError, match="Inline observation evidence digest mismatch"):
            store.get_detections(obs.observation_id)


def test_replay_sequence_outside_default_root(tmp_path: Path) -> None:
    obs, batch = sample()
    sequence = tmp_path / "capture"
    write_observation(sequence / "000", obs)
    (sequence / "sequence.json").write_text(canonical({"schema_version": 1, "frames": ["000"]}), encoding="utf-8")
    frozen = tmp_path / "prepared" / "detections"
    write_detections(frozen / "000", batch, obs.depth_m.shape)
    output = tmp_path / "results" / "trial"

    with pytest.raises(ValueError, match="Sequence escapes allowed evidence root"):
        replay(sequence, output, frozen_detections=frozen)
    assert not output.exists()

    external = replay(sequence, output, frozen_detections=frozen, allowed_external_root=tmp_path)
    inline = replay(sequence, output.with_name("inline"), frozen_detections=frozen, inline_payload=True)
    assert len(external["receipts"]) == 1
    assert inline["evidence_sha256"] == external["evidence_sha256"]
    assert "report_error" not in external and "report_error" not in inline
