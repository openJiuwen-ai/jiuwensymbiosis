"""Capture coordinate semantics and optional model failure behavior."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from jiuwensymbiosis.simulators.backends.genesis.exploration.spatial_capture import (
    GenesisMemoryRecorder,
    observation_from_capture,
)
from jiuwensymbiosis.spatial.evidence.frame_files import write_observation
from jiuwensymbiosis.spatial.evidence.survey_store import SurveyEvidenceStore
from jiuwensymbiosis.spatial.reconstruction.replay import replay
from tests.unit_tests.spatial_memory.test_memory import sample


def capture():
    obs, _ = sample()
    return {
        "id": "frame",
        "scene_instance_id": "epoch",
        "config_revision": 3,
        "captured_at": 42.0,
        "camera_name": "head_cam",
        "rgb": obs.rgb,
        "depth_m": obs.depth_m,
        "base_sample": {"linear_velocity_m_s": [0, 0, 0], "angular_velocity_rad_s": [0, 0, 0]},
        "camera": {
            "K": obs.intrinsics.tolist(),
            "D": [0] * 5,
            "width": 100,
            "height": 60,
            "T_world_camera": obs.map_from_camera.tolist(),
            "T_base_camera_mm": (obs.map_from_camera * 1000).tolist(),
            "depth_type": "optical_z",
            "depth_unit": "m",
            "distortion_model": "rectified_pinhole",
        },
    }


def test_genesis_capture_uses_frozen_world_camera_in_metres():
    raw = capture()
    raw["camera"]["T_world_camera"][0][3] = 2.5
    obs = observation_from_capture(raw, map_frame="room")
    assert obs.map_from_camera[0, 3] == 2.5
    assert obs.timestamp_s == 42 and obs.scene_epoch == "epoch:3"
    assert obs.pose_source == "simulator_readback"
    raw["camera"]["T_world_camera"][0][3] = 100
    assert obs.map_from_camera[0, 3] == 2.5


def test_moz1_recorder_publishes_replayable_sequence_and_rejects_reset(tmp_path):
    raw = capture()
    raw["step"] = 10
    recorder = GenesisMemoryRecorder(tmp_path / "capture", map_frame="room")
    recorder(raw)
    manifest = json.loads((tmp_path / "capture/sequence.json").read_text())
    assert manifest["capture_mode"] == "head_cam"
    assert manifest["frames"] == ["000"]
    with pytest.raises(ValueError, match="Duplicate"):
        recorder(raw)
    raw["id"] = "second"
    raw["config_revision"] += 1
    with pytest.raises(ValueError, match="scope"):
        recorder(raw)
    assert json.loads((tmp_path / "capture/sequence.json").read_text()) == manifest


@pytest.mark.parametrize("failure", ["moving", "distortion", "units"])
def test_capture_rejects_incompatible_or_moving_data(failure):
    raw = capture()
    if failure == "moving":
        raw["base_sample"]["linear_velocity_m_s"][0] = 0.1
    elif failure == "units":
        raw["camera"]["depth_unit"] = "mm"
    else:
        raw["camera"]["D"][0] = 0.1
    with pytest.raises(ValueError):
        observation_from_capture(raw, map_frame="room")


def test_real_replay_path_records_failure_instead_of_an_empty_frame(tmp_path):
    sequence = tmp_path / "sequence"
    obs, batch = sample()
    write_observation(sequence / "000", obs)
    (sequence / "sequence.json").write_text(json.dumps({"schema_version": 1, "frames": ["000"]}))

    class Failing:
        def detect(self, rgb):
            raise RuntimeError("unavailable")

    with pytest.raises(RuntimeError, match="unavailable"):
        replay(sequence, tmp_path / "failed", detector=Failing())
    with SurveyEvidenceStore(tmp_path / "failed/memory.sqlite", readonly=True) as memory:
        assert memory.get_status()["observation_count"] == 0
    assert json.loads((tmp_path / "failed/failure.json").read_text())["committed_frames"] == 0

    class Detector:
        def detect(self, rgb):
            return batch

    first = replay(sequence, tmp_path / "live", detector=Detector())
    second = replay(sequence, tmp_path / "replay", frozen_detections=tmp_path / "live/detections")
    assert first["objects"] == second["objects"]
    assert (tmp_path / "live/review.html").is_file()

    from jiuwensymbiosis.spatial.inspection.visualization import write_viewer

    database = tmp_path / "replay/memory.sqlite"
    viewer = tmp_path / "viewer.html"
    with pytest.raises(ValueError, match="escapes"):
        write_viewer(database, viewer, sequence=sequence)
    exported = write_viewer(database, viewer, sequence=sequence, evidence_root=tmp_path)
    assert exported["frames"] == 1 and viewer.is_file()


def test_cli_stdout_is_json_even_during_sdk_initialization(tmp_path):
    database = tmp_path / "memory.sqlite"
    with SurveyEvidenceStore(database):
        pass
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, str(root / "scripts/spatial_memory.py"), "status", str(database)],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(result.stdout)["observation_count"] == 0


def test_replay_streams_frames_and_preserves_commits_when_report_fails(tmp_path, monkeypatch):
    import weakref
    from importlib import import_module

    module = import_module("jiuwensymbiosis.spatial.reconstruction.replay")
    sequence = tmp_path / "sequence"
    frames = [f"{index:03d}" for index in range(8)]
    for index, name in enumerate(frames):
        observation, batch = sample(index)
        write_observation(sequence / name, observation)
    (sequence / "sequence.json").write_text(json.dumps({"schema_version": 1, "frames": frames}))
    original = module.read_observation
    references = []

    def tracked(*args, **kwargs):
        assert sum(ref() is not None for ref in references) <= 1
        frame = original(*args, **kwargs)
        references.append(weakref.ref(frame))
        return frame

    def unavailable(*args, **kwargs):
        raise ImportError("fixture missing report renderer")

    from types import SimpleNamespace

    monkeypatch.setattr(module, "read_observation", tracked)
    monkeypatch.setattr(module, "_report", unavailable)
    output = tmp_path / "result"
    result = replay(sequence, output, detector=SimpleNamespace(detect=lambda rgb: batch))
    assert result["status"]["observation_count"] == len(frames)
    assert "fixture missing report renderer" in result["report_error"]
    assert not (output / "failure.json").exists()
    assert len(json.loads((output / "receipts.json").read_text())) == len(frames)
