# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Parent-side one-shot exchanges: send, wait by id, clean only our own slot."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from jiuwensymbiosis.simulators.common import preview as preview_module
from jiuwensymbiosis.simulators.common.preview import SimulationPreview
from jiuwensymbiosis.simulators.common.protocol import (
    build_base_command_request,
    build_capture_reply,
    build_pick_reply,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0
        self.step = 0.02

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, self.step)


class _Harness:
    """A ready status whose replies are produced by the test callback."""

    def __init__(self, preview: SimulationPreview, clock: _Clock) -> None:
        self.preview = preview
        self.clock = clock
        self.state = {
            "state": "ready",
            "scene": {"instance_id": "scene"},
            "cameras": [{"name": "wrist"}],
            "camera": {"pos": [0, 0, 0]},
            "selection": None,
            "camera_fov_y": 60.0,
        }
        self.on_request = lambda request: None

    def status(self) -> dict:
        request = self.preview._capture_request or self.preview._pick_request or self.preview._scene_query
        if request is not None:
            self.on_request(request)
        self.state["measured_at"] = self.clock.now
        return {**self.state}


def _make_preview(tmp_path: Path, monkeypatch) -> tuple[SimulationPreview, _Harness]:
    preview = SimulationPreview(state_dir=tmp_path)
    clock = _Clock()
    monkeypatch.setattr(preview_module, "time", clock)
    preview._camera = SimpleNamespace(revision=5, snapshot=lambda: {"pos": [0, 0, 0]})
    harness = _Harness(preview, clock)
    monkeypatch.setattr(preview, "status", harness.status)
    return preview, harness


def test_capture_success_returns_the_reply_and_cleans_its_files(tmp_path, monkeypatch):
    preview, harness = _make_preview(tmp_path, monkeypatch)

    def reply(request):
        path = preview.state_dir / f"capture-{request['id']}.jpg"
        path.write_bytes(b"jpeg-bytes")
        harness.state["capture_result"] = build_capture_reply(
            request["id"],
            captured_at=harness.clock.now,
            captured_utc="2026-01-01T00:00:00.000+00:00",
            scene_instance_id="scene",
            config_revision=0,
            camera_revision=5,
            camera_name="observer",
            camera={"pos": [0, 0, 0]},
            step=1,
            width=2,
            height=2,
            capture_duration_ms=1.0,
        )
        harness.on_request = lambda _request: None

    harness.on_request = reply
    observation = preview.capture_image()

    assert observation["jpeg"] == b"jpeg-bytes"
    assert preview._capture_request is None
    assert not (preview.state_dir / f"capture-{observation['id']}.jpg").exists()
    assert not preview._streaming


def test_failed_control_clear_still_cleans_capture_files(tmp_path, monkeypatch):
    preview, _ = _make_preview(tmp_path, monkeypatch)
    paths = [tmp_path / "capture-test.jpg", tmp_path / "capture-test.npz"]

    def send_control():
        if preview._capture_request is None:
            raise OSError("control clear failed")

    def cleanup():
        for path in paths:
            path.unlink()

    monkeypatch.setattr(preview, "_send_control", send_control)
    with pytest.raises(OSError, match="control clear failed"):
        with preview._one_shot_request("_capture_request", lambda: {"id": "test"}, cleanup=cleanup):
            for path in paths:
                path.touch()
    assert preview._capture_request is None
    assert not any(path.exists() for path in paths)


def test_capture_failures_stay_request_scoped(tmp_path, monkeypatch):
    preview, harness = _make_preview(tmp_path, monkeypatch)

    def fail(request):
        harness.state["capture_result"] = {"id": request["id"], "error": "capture_failed"}
        harness.on_request = lambda _request: None

    harness.on_request = fail
    with pytest.raises(RuntimeError, match="相机采样失败"):
        preview.capture_image()
    assert preview._capture_request is None

    # A reply for another id never completes this call.
    preview, harness = _make_preview(tmp_path, monkeypatch)
    harness.clock.step = 13.0
    harness.on_request = lambda request: harness.state.update(
        capture_result={"id": "another-request", "captured_at": harness.clock.now}
    )
    with pytest.raises(RuntimeError, match="相机采样超时"):
        preview.capture_image()
    assert preview._capture_request is None

    # A stopped worker aborts the wait through the same admission check.
    preview, harness = _make_preview(tmp_path, monkeypatch)
    harness.on_request = lambda _request: harness.state.update(state="stopped")
    with pytest.raises(RuntimeError, match="场景或视角已变化"):
        preview.capture_image()


def test_capture_cancel_scene_change_and_observer_view_abort_the_wait(tmp_path, monkeypatch):
    preview, harness = _make_preview(tmp_path, monkeypatch)
    cancelled = threading.Event()
    harness.on_request = lambda _request: cancelled.set()
    with pytest.raises(RuntimeError, match="已取消"):
        preview.capture_image(cancelled=cancelled)

    preview, harness = _make_preview(tmp_path, monkeypatch)
    harness.on_request = lambda _request: harness.state.update(scene={"instance_id": "other"})
    with pytest.raises(RuntimeError, match="场景或视角已变化"):
        preview.capture_image()

    preview, harness = _make_preview(tmp_path, monkeypatch)
    harness.on_request = lambda _request: setattr(preview._camera, "revision", 6)
    with pytest.raises(RuntimeError, match="场景或视角已变化"):
        preview.capture_image()


def test_named_capture_is_independent_of_observer_navigation(monkeypatch, tmp_path):
    preview, harness = _make_preview(tmp_path, monkeypatch)

    def reply(request):
        assert request["camera_name"] == "wrist"
        (preview.state_dir / f"capture-{request['id']}.jpg").write_bytes(b"wrist")
        preview._camera.revision = 6
        harness.state["capture_result"] = build_capture_reply(
            request["id"],
            captured_at=harness.clock.now,
            captured_utc="2026-01-01T00:00:00.000+00:00",
            scene_instance_id="scene",
            config_revision=0,
            camera_revision=5,
            camera_name="wrist",
            camera={"pos": [0, 0, 0]},
            step=1,
            width=2,
            height=2,
            capture_duration_ms=1.0,
        )
        harness.on_request = lambda _request: None

    harness.on_request = reply
    assert preview.capture_image("wrist")["jpeg"] == b"wrist"
    with pytest.raises(ValueError, match="没有相机"):
        preview.capture_image("missing_cam")
    assert preview._capture_request is None


def test_capture_busy_and_a_later_request_are_not_touched(tmp_path, monkeypatch):
    preview, harness = _make_preview(tmp_path, monkeypatch)
    preview._capture_request = {"id": "busy"}
    with pytest.raises(RuntimeError, match="另一张画面正在采样"):
        preview.capture_image()
    assert preview._capture_request == {"id": "busy"}

    preview, harness = _make_preview(tmp_path, monkeypatch)
    harness.clock.step = 13.0
    newer = {"id": "newer"}

    def replace(request):
        preview._capture_request = newer
        harness.state["capture_result"] = {"id": "another-request"}

    harness.on_request = replace
    with pytest.raises(RuntimeError, match="相机采样超时"):
        preview.capture_image()
    assert preview._capture_request is newer


def test_pick_success_and_clear(tmp_path, monkeypatch):
    preview, harness = _make_preview(tmp_path, monkeypatch)

    def reply(request):
        harness.state["pick_result"] = build_pick_reply(request["id"], duration_ms=2.0)
        harness.state["selection"] = {"name": "cup"}
        harness.state["camera"] = {"pos": [1, 2, 3]}
        harness.on_request = lambda _request: None

    harness.on_request = reply
    result = preview.select(
        action="pick", u=0.5, v=0.5, scene_instance_id="scene", config_revision=0, camera_revision=5
    )
    assert result == {"selection": {"name": "cup"}, "camera": {"pos": [1, 2, 3]}, "camera_fov_y": 60.0}
    assert preview._pick_request is None

    preview, harness = _make_preview(tmp_path, monkeypatch)

    def clear_reply(request):
        harness.state["pick_result"] = build_pick_reply(request["id"], duration_ms=1.0)
        harness.state["selection"] = None
        harness.on_request = lambda _request: None

    harness.on_request = clear_reply
    result = preview.select(
        action="clear", u=0.5, v=0.5, scene_instance_id="scene", config_revision=0, camera_revision=4
    )
    assert result["selection"] is None


@pytest.mark.parametrize(
    "override,error",
    [
        pytest.param({"scene_instance_id": "other"}, "场景已经切换", id="scene"),
        pytest.param({"config_revision": 1}, "场景已经切换", id="config"),
        pytest.param({"camera_revision": 4}, "视角已经变化", id="camera"),
    ],
)
def test_pick_rejects_stale_binding_before_sending_to_worker(tmp_path, monkeypatch, override, error):
    preview, _ = _make_preview(tmp_path, monkeypatch)
    send = Mock()
    monkeypatch.setattr(preview, "_send_control", send)
    binding = {"scene_instance_id": "scene", "config_revision": 0, "camera_revision": 5, **override}

    with pytest.raises(ValueError, match=error):
        preview.select(action="pick", u=0.5, v=0.5, **binding)

    send.assert_not_called()
    assert preview._pick_request is None
    assert not list(tmp_path.iterdir())


def test_pick_worker_error_timeout_and_later_request(tmp_path, monkeypatch):
    preview, harness = _make_preview(tmp_path, monkeypatch)

    def fail(request):
        harness.state["pick_result"] = {**build_pick_reply(request["id"], duration_ms=1.0), "error": "no surface"}
        harness.on_request = lambda _request: None

    harness.on_request = fail
    with pytest.raises(ValueError, match="no surface"):
        preview.select(action="pick", u=0.5, v=0.5, scene_instance_id="scene", config_revision=0, camera_revision=5)

    preview, harness = _make_preview(tmp_path, monkeypatch)
    harness.clock.step = 11.0
    newer = {"id": "newer-pick"}

    def replace(request):
        preview._pick_request = newer

    harness.on_request = replace
    with pytest.raises(RuntimeError, match="点选未在时限内确认"):
        preview.select(action="pick", u=0.5, v=0.5, scene_instance_id="scene", config_revision=0, camera_revision=5)
    assert preview._pick_request is newer


def test_query_scene_returns_data_and_handles_errors_timeouts_and_busy(tmp_path, monkeypatch):
    preview, harness = _make_preview(tmp_path, monkeypatch)
    snapshot = {"scene_instance_id": "scene", "objects": [], "snapshot_id": "fresh", "step": 17}

    def reply(request):
        path = preview.state_dir / f"query-{request['id']}.json"
        path.write_text(json.dumps(snapshot), encoding="utf-8")
        harness.state["scene_query_result"] = {"id": request["id"]}
        harness.on_request = lambda _request: None

    harness.on_request = reply
    assert preview.query_scene("objects", {"kind": "cup"}) == snapshot
    assert preview._motion_owner is None and preview._motion_request is None
    assert preview._scene_query is None
    assert not list(preview.state_dir.glob("query-*.json"))

    preview, harness = _make_preview(tmp_path, monkeypatch)

    def fail(request):
        harness.state["scene_query_result"] = {"id": request["id"], "error": "unknown operation"}
        harness.on_request = lambda _request: None

    harness.on_request = fail
    with pytest.raises(ValueError, match="unknown operation"):
        preview.query_scene("objects")

    preview, harness = _make_preview(tmp_path, monkeypatch)
    harness.clock.step = 61.0
    newer = {"id": "newer-query"}
    harness.on_request = lambda _request: setattr(preview, "_scene_query", newer)
    with pytest.raises(TimeoutError):
        preview.query_scene("objects")
    assert preview._scene_query is newer

    preview, harness = _make_preview(tmp_path, monkeypatch)
    preview._scene_query = {"id": "busy"}
    with pytest.raises(RuntimeError, match="already running"):
        preview.query_scene("objects")
    with pytest.raises(ValueError, match="bounded request budget"):
        preview.query_scene("objects", {"payload": "x" * 3000})


@pytest.mark.parametrize("interruption", ["scene-change", "cancelled"])
def test_interrupted_query_releases_slot_and_removes_reply(tmp_path, monkeypatch, interruption):
    preview, harness = _make_preview(tmp_path, monkeypatch)
    cancelled = threading.Event()

    def interrupt(request):
        (tmp_path / f"query-{request['id']}.json").write_text("{}", encoding="utf-8")
        harness.state["scene_query_result"] = {"id": request["id"]}
        if interruption == "scene-change":
            harness.state["scene"] = {"instance_id": "other"}
        else:
            cancelled.set()

    harness.on_request = interrupt
    with pytest.raises(RuntimeError, match="Scene changed" if interruption == "scene-change" else "任务已取消"):
        preview.query_scene("robot_state", cancelled=cancelled)

    assert preview._scene_query is None
    assert not list(tmp_path.glob("query-*.json"))


def test_query_enqueue_failure_and_oversized_parameters_release_slot(tmp_path, monkeypatch):
    preview, _ = _make_preview(tmp_path, monkeypatch)
    send = Mock(side_effect=ValueError("Mailbox budget"))
    monkeypatch.setattr(preview, "_send_control", send)

    with pytest.raises(ValueError, match="bounded request"):
        preview.query_scene("entity_state", {"entity_id": "x" * 3000})
    send.assert_not_called()
    assert preview._scene_query is None

    with pytest.raises(ValueError, match="Mailbox budget"):
        preview.query_scene("robot_state")
    assert preview._scene_query is None


def test_base_command_uses_the_shared_request_and_control_slots(tmp_path, monkeypatch):
    preview, harness = _make_preview(tmp_path, monkeypatch)
    preview._streaming = True
    harness.state["robot"] = {"control_mode": "wheel_velocity_physics", "command_limits": {}}

    accepted = preview.base_command(vx=0.1, vy=0.0, wz=0.0, scene_instance_id="scene", config_revision=0)

    assert accepted["queued_id"] == preview._base_request["id"]
    assert preview._base_request == build_base_command_request(
        preview._base_request["id"],
        vx=0.1,
        vy=0.0,
        wz=0.0,
        scene_instance_id="scene",
        config_revision=0,
        expires_at=preview._base_request["expires_at"],
    )

    class _Mailbox:
        control = None

        def write_control(self, value):
            self.control = value

    preview._mailbox = _Mailbox()
    preview._send_control()
    assert tuple(preview._mailbox.control) == (
        "streaming",
        "camera",
        "settings",
        "config_revision",
        "stream_epoch",
        "keyframe_request",
        "pick",
        "base_command",
        "base_motion",
        "capture",
        "scene_query",
        "reset",
    )
    assert preview._mailbox.control["base_command"] is preview._base_request


def test_capture_rgbd_reads_depth_arrays_and_cleans_both_files(tmp_path, monkeypatch):
    preview, harness = _make_preview(tmp_path, monkeypatch)

    def reply(request):
        (preview.state_dir / f"capture-{request['id']}.jpg").write_bytes(b"jpeg")
        np.savez(
            preview.state_dir / f"capture-{request['id']}.npz",
            rgb=np.zeros((2, 2, 3), dtype=np.uint8),
            depth_m=np.ones((2, 2), dtype=np.float32),
        )
        harness.state["capture_result"] = build_capture_reply(
            request["id"],
            captured_at=harness.clock.now,
            captured_utc="2026-01-01T00:00:00.000+00:00",
            scene_instance_id="scene",
            config_revision=0,
            camera_revision=5,
            camera_name="wrist",
            camera={"pos": [0, 0, 0]},
            step=1,
            width=2,
            height=2,
            capture_duration_ms=1.0,
            base_sample={"position_m": [0, 0, 0]},
            body_bounds_m=[[0, 0, 0], [1, 1, 1]],
            motion_id="motion-1",
        )
        harness.on_request = lambda _request: None

    harness.on_request = reply
    observation = preview.capture_image("wrist", include_depth=True, depth_stride=8)

    assert observation["rgb"].shape == (2, 2, 3)
    assert observation["depth_m"].dtype == np.float32
    assert not list(preview.state_dir.glob("capture-*"))


def test_failed_control_write_releases_the_reserved_slot(tmp_path, monkeypatch):
    preview, harness = _make_preview(tmp_path, monkeypatch)
    harness.state["robot"] = {"control_mode": "wheel_velocity_physics", "command_limits": {}}

    class _Boom:
        def write_control(self, value):
            raise RuntimeError("mailbox budget exceeded")

    preview._mailbox = _Boom()
    with pytest.raises(RuntimeError, match="mailbox budget exceeded"):
        preview.capture_image()
    assert preview._capture_request is None


@pytest.mark.parametrize("changed", [None, "camera", "scene", "config", "stopped", "name", "expired"])
def test_capture_requires_matching_fresh_camera_without_video(monkeypatch, tmp_path, changed):
    preview = SimulationPreview(state_dir=tmp_path)
    preview._config_revision = 2
    state = {
        "state": "ready",
        "measured_at": time.monotonic(),
        "scene": {"instance_id": "scene"},
        "cameras": [{"name": "head_cam"}],
    }
    monkeypatch.setattr(preview, "status", lambda: state)

    def deliver():
        request = preview._capture_request
        if request is None:
            return
        result = {**request, "captured_at": time.monotonic()}
        if changed == "camera":
            result["camera_revision"] += 1
        elif changed == "scene":
            state["scene"] = {"instance_id": "other"}
        elif changed == "config":
            preview._config_revision += 1
        elif changed == "stopped":
            state["state"] = "stopped"
        elif changed == "name":
            result["camera_name"] = "left_gripper_cam"
        elif changed == "expired":
            result["captured_at"] -= 10
        state["capture_result"] = result
        (tmp_path / f"capture-{request['id']}.jpg").write_bytes(b"fresh-pixels")

    monkeypatch.setattr(preview, "_send_control", deliver)
    if changed:
        error = "场景或视角已变化" if changed in {"scene", "config", "stopped"} else "采样已过期"
        with pytest.raises(RuntimeError, match=error):
            preview.capture_image("head_cam")
    else:
        assert preview.capture_image("head_cam")["jpeg"] == b"fresh-pixels"
    assert preview._capture_request is None
    assert not list(tmp_path.glob("capture-*.jpg"))
    assert not preview._streaming


@pytest.mark.parametrize("cancel", [False, True])
def test_stop_releases_capture_and_concurrent_names_are_rejected(monkeypatch, tmp_path, cancel):
    preview = SimulationPreview(state_dir=tmp_path)
    state = {
        "state": "ready",
        "measured_at": time.monotonic(),
        "scene": {"instance_id": "scene"},
        "cameras": [{"name": "head_cam"}, {"name": "left_gripper_cam"}],
    }
    monkeypatch.setattr(preview, "status", lambda: state)
    requested = threading.Event()
    cancelled = threading.Event()
    monkeypatch.setattr(preview, "_send_control", requested.set)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(preview.capture_image, "head_cam", cancelled=cancelled)
        try:
            assert requested.wait(timeout=2)
            with pytest.raises(RuntimeError, match="另一张画面"):
                preview.capture_image("left_gripper_cam")
        finally:
            if cancel:
                cancelled.set()
            else:
                with preview._lock:
                    state["state"] = "stopped"
        with pytest.raises(RuntimeError, match="取消" if cancel else "采样期间"):
            pending.result(timeout=2)
    assert preview._capture_request is None
    assert not list(tmp_path.glob("capture-*.jpg"))


@pytest.mark.parametrize("busy", ["_motion_owner", "_capture_request", "_scene_query"])
def test_host_rejects_reset_while_work_is_owned(tmp_path, busy, monkeypatch):
    preview = SimulationPreview(state_dir=tmp_path)
    monkeypatch.setattr(preview, "status", lambda: {"state": "ready"})
    setattr(preview, busy, "active")
    with pytest.raises(RuntimeError, match="当前有任务"):
        preview.reset_scene()
    assert preview._reset_request is None


@pytest.fixture
def host(tmp_path):
    preview = SimulationPreview(state_dir=tmp_path)
    observed = {"state": "ready", "scene": {"instance_id": "old"}, "config_revision": 0}
    preview._mailbox = SimpleNamespace(read_status=lambda: observed.copy(), write_control=Mock())
    return preview, observed


@pytest.mark.parametrize("error", [None, "复位前未确认停车，保留当前世界。"])
def test_host_releases_completed_reset_and_preserves_result(host, error):
    preview, observed = host

    def respond(control):
        if control["reset"]:
            observed["reset_result"] = {"id": control["reset"]["id"], "complete": True, "error": error}

    preview._mailbox.write_control.side_effect = respond
    if error:
        with pytest.raises(RuntimeError, match="未确认停车"):
            preview.reset_scene()
    else:
        assert preview.reset_scene()["state"] == "ready"
    assert preview._reset_request is None
    assert preview._mailbox.write_control.call_args.args[0]["reset"] is None
    assert preview.status()["state"] == "ready"
    # A rejected reset keeps the world available for a later explicit retry.
    if error:
        with pytest.raises(RuntimeError, match="未确认停车"):
            preview.reset_scene()


def test_reset_timeout_stays_isolated_until_matching_completion(host, monkeypatch):
    from jiuwensymbiosis.simulators.common import preview as module

    preview, observed = host
    clock = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "sleep", lambda _: clock.__setitem__(0, clock[0] + 16))
    with pytest.raises(TimeoutError, match="复位未确认"):
        preview.reset_scene()
    request = preview._reset_request
    assert preview.status()["state"] == "resetting"
    with pytest.raises(RuntimeError, match="不可用"):
        preview.acquire_motion()
    observed["reset_result"] = {"id": "another-request", "complete": True}
    assert preview.status()["state"] == "resetting"
    observed["reset_result"] = {"id": request["id"], "complete": True}
    assert preview.status()["state"] == "ready"
    assert preview._reset_request is None


def test_completed_reset_does_not_hide_a_failed_worker(host):
    preview, observed = host

    def respond(control):
        if control["reset"]:
            observed.update(state="failed", message="worker failed")
            observed["reset_result"] = {"id": control["reset"]["id"], "complete": True, "error": "worker failed"}

    preview._mailbox.write_control.side_effect = respond
    with pytest.raises(RuntimeError, match="worker failed"):
        preview.reset_scene()
    assert preview._reset_request is None
    assert preview.status()["state"] == "failed"


def test_preview_binds_pulse_to_live_scene_and_clears_on_disconnect(tmp_path):
    preview = SimulationPreview(state_dir=tmp_path)
    scene_id = "a" * 32
    preview._state = {
        "state": "ready",
        "scene": {"instance_id": scene_id},
        "robot": {"control_mode": "wheel_velocity_physics"},
    }
    args = {"vx": 0.15, "vy": 0, "wz": 0, "scene_instance_id": scene_id, "config_revision": 0}
    with pytest.raises(RuntimeError):
        preview.base_command(**args)
    preview.set_streaming(True)
    first = preview.base_command(**args)
    with pytest.raises(ValueError, match="场景已切换"):
        preview.base_command(**{**args, "config_revision": 1})
    assert preview._base_request["id"] == first["queued_id"]
    preview.set_streaming(False)
    assert preview._base_request is None


@pytest.mark.parametrize("limits", [None, {"linear_m_s": 0.4, "angular_rad_s": 1.5}])
def test_manual_pulse_enforces_current_robot_envelope(tmp_path, limits):
    preview = SimulationPreview(state_dir=tmp_path)
    scene_id = "a" * 32
    preview._state = {
        "state": "ready",
        "scene": {"instance_id": scene_id},
        "robot": {"control_mode": "policy_locomotion", "command_limits": limits},
    }
    preview.set_streaming(True)
    linear = limits["linear_m_s"] if limits else 0.3
    angular = limits["angular_rad_s"] if limits else 0.6
    binding = {"scene_instance_id": scene_id, "config_revision": 0}
    for command in ((linear, 0, 0), (0, -linear, 0), (0, 0, angular), (0, 0, 0)):
        accepted = preview.base_command(vx=command[0], vy=command[1], wz=command[2], **binding)
        assert accepted["max_duration_s"] == 1
    last = preview._base_request.copy()
    for command in ((linear + 0.001, 0, 0), (linear, linear, 0), (0, 0, angular + 0.001), (True, 0, 0)):
        with pytest.raises(ValueError):
            preview.base_command(vx=command[0], vy=command[1], wz=command[2], **binding)
        assert preview._base_request == last
