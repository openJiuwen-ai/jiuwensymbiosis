"""Visual tracking, servo dispatch, descent and safe closure on the Fast runner."""

from __future__ import annotations

import types
from unittest.mock import Mock

import numpy as np
import pytest

from jiuwensymbiosis.agent.cancel import CancelToken
from jiuwensymbiosis.agent.fast import runner as runner_module
from jiuwensymbiosis.agent.fast.realtime.binding import ServoBinding
from jiuwensymbiosis.agent.fast.realtime.mask_tracking import MaskTargetFilter, MaskTrackingConfig, MaskTrackingState
from jiuwensymbiosis.agent.fast.realtime.servo import ServoConfig, ServoResult
from jiuwensymbiosis.agent.fast.runner import TrackingConfig, run_sequence
from jiuwensymbiosis.agent.fast.sequence import parse_sequence
from tests.unit_tests.fast.runner_helpers import _GRASP_OBJ, _FakeApi, _index, _session


class _EyeToHandEnv:
    capabilities = frozenset(
        {"motion.servo", "vision.camera", "vision.depth", "vision.detection", "vision.eye_to_hand"}
    )
    z_min_safe = 10.0
    workspace_bounds = (-500.0, -500.0, 500.0, 500.0)

    def __init__(self, api):
        self.api = api

    def servo_to_flange(self, pose):
        self.api.pose = {
            "x": float(pose["x"]),
            "y": float(pose["y"]),
            "z": float(pose["z"]),
            "rx": float(pose.get("rx", 180.0)),
            "ry": float(pose.get("ry", 0.0)),
            "rz": float(pose.get("rz", 0.0)),
        }


class _EyeToHandApi(_FakeApi):
    def __init__(self, objects):
        super().__init__(objects)
        self.env = _EyeToHandEnv(self)
        self.pose = {"x": 0.0, "y": 0.0, "z": 100.0, "rx": 180.0, "ry": 0.0, "rz": 0.0}

    def get_pose(self):
        return dict(self.pose)

    def servo_to_tip(self, pose):
        self.env.servo_to_flange(pose)


def test_track_grasp_uses_absolute_grasp_target_for_both_phases():
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
    raw = [
        {"op": "track_grasp", "params": {"object_name": "banana", "approach_mm": 40.0}, "bind": "banana"},
        {"op": "close_gripper"},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops={"track_grasp"})
    cfg = TrackingConfig(
        detect_hz=100.0,
        first_target_timeout_s=1.0,
        servo=ServoConfig(control_hz=100.0, max_lin_step_mm=1000.0, settle_ticks=1, timeout_s=1.0),
    )
    res = run_sequence(types.SimpleNamespace(api=api, env=api.env), steps, config=cfg, action_index=_index(api))

    assert res["ok"] is True
    assert api.pose["x"] == 200.0 and api.pose["y"] == 150.0 and api.pose["z"] == 50.0
    assert ("close",) in api.calls


class _ContactAwareApi(_FakeApi):
    def __init__(self, close_states):
        super().__init__({})
        self._close_states = iter(close_states)

    def close_gripper(self):
        state = next(self._close_states)
        self.calls.append(("close", state))
        return {"ok": True, "state": state}

    def is_grasp_confirmed(self, result):
        return isinstance(result, dict) and result.get("state") == "contact"


def test_unconfirmed_track_grasp_homes_redetects_and_retries_once(monkeypatch):
    api = _ContactAwareApi(["closed", "contact"])
    detections = iter(
        [
            {"x": 100.0, "y": 50.0, "z": 70.0, "position": [100.0, 50.0, 70.0], "grasp_z": 40.0},
            {"x": 120.0, "y": 55.0, "z": 70.0, "position": [120.0, 55.0, 70.0], "grasp_z": 40.0},
        ]
    )
    track_calls: list[tuple[str, float]] = []

    def fake_track(_session, object_name, approach_mm, _cfg):
        track_calls.append((object_name, approach_mm))
        return next(detections)

    monkeypatch.setattr(runner_module, "_track_grasp", fake_track)
    raw = [
        {"op": "track_grasp", "params": {"object_name": "banana", "approach_mm": 40.0}, "bind": "banana"},
        {"op": "close_gripper"},
        {"op": "goto_xyzr", "params": {"x": "banana.x", "y": "banana.y", "z": "banana.grasp_z"}},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops={"track_grasp"})

    result = run_sequence(
        _session(api),
        steps,
        config=TrackingConfig(settle_grip_s=0.0),
        action_index=_index(api),
    )

    assert result["ok"] is True
    assert track_calls == [("banana", 40.0), ("banana", 40.0)]
    assert api.calls[:4] == [("close", "closed"), ("open",), ("home",), ("close", "contact")]
    assert ("goto", 120.0, 55.0, 40.0) in api.calls
    assert result["steps"][1]["result"]["grasp_retry_attempts"] == 1


def test_unconfirmed_grasp_fails_a_plain_detect_and_goto_sequence():
    api = _ContactAwareApi(["closed"])
    api.objects = _GRASP_OBJ
    raw = [
        {"op": "open_gripper"},
        {"op": "get_grasp_info_simple", "params": {"object_name": "box"}, "bind": "b"},
        {"op": "goto_xyzr", "params": {"x": "b.x", "y": "b.y", "z": "b.grasp_z"}},
        {"op": "close_gripper"},
        {"op": "goto_xyzr", "params": {"x": "b.x", "y": "b.y", "z": "b.place_z"}},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops=frozenset())

    result = run_sequence(_session(api), steps, config=TrackingConfig(settle_grip_s=0.0), action_index=_index(api))

    assert result["ok"] is False
    assert result["steps"][-1]["op"] == "close_gripper"
    assert "grasp_not_confirmed" in result["steps"][-1]["reason"]
    assert ("goto", 250.0, 90.0, 80.0) not in api.calls


def test_second_unconfirmed_grasp_returns_home_and_fails(monkeypatch):
    api = _ContactAwareApi(["closed", "closed"])
    detection = {"x": 100.0, "y": 50.0, "z": 70.0, "position": [100.0, 50.0, 70.0], "grasp_z": 40.0}
    track_calls: list[str] = []

    def fake_track(_session, object_name, _approach_mm, _cfg):
        track_calls.append(object_name)
        return dict(detection)

    monkeypatch.setattr(runner_module, "_track_grasp", fake_track)
    steps = parse_sequence(
        _track_grasp_sequence(),
        allowed_ops=set(_index(api)),
        special_ops={"track_grasp"},
    )

    result = run_sequence(
        _session(api),
        steps,
        config=TrackingConfig(settle_grip_s=0.0),
        action_index=_index(api),
    )

    assert result["ok"] is False
    assert "grasp_not_confirmed" in result["steps"][-1]["reason"]
    assert track_calls == ["banana", "banana"]
    assert api.calls.count(("close", "closed")) == 2
    # First open/home starts the retry; second open/home is final safe retreat.
    assert api.calls.count(("open",)) == 2
    assert api.calls.count(("home",)) == 2


def test_track_grasp_uses_private_mask_hook_only_when_adapter_opts_in():
    class _MaskApi(_EyeToHandApi):
        def __init__(self):
            super().__init__({})
            self.public_calls = 0
            self.private_calls = 0
            self.mask = np.zeros((40, 50), dtype=bool)
            self.mask[10:30, 15:35] = True

        def get_grasp_info_simple(self, object_name):
            self.public_calls += 1
            return {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}

        def get_grasp_tracking_sample(self, object_name):
            self.private_calls += 1
            return {
                "ok": True,
                "position": [200.0, 150.0, 70.0],
                "grasp_z": 50.0,
                "score": 0.9,
                "depth_m": 0.5,
                "_tracking_mask": self.mask,
                "_tracking_depth_span_mm": 5.0,
                "_tracking_valid_depth_ratio": 1.0,
            }

    api = _MaskApi()
    cfg = TrackingConfig(
        detect_hz=100.0,
        first_target_timeout_s=1.0,
        servo=ServoConfig(control_hz=100.0, max_lin_step_mm=1000.0, settle_ticks=1, timeout_s=1.0),
    )

    result = _run_track_grasp(api, cfg)

    assert result["ok"] is True
    assert api.private_calls >= 2
    assert api.public_calls == 0
    assert ("close",) in api.calls


def test_mask_tracking_detector_miss_yields_last_trusted_blind_target():
    mask = np.zeros((40, 50), dtype=bool)
    mask[10:30, 15:35] = True
    samples = iter(
        [
            {
                "ok": True,
                "position": [200.0, 150.0, 70.0],
                "grasp_z": 50.0,
                "score": 0.9,
                "depth_m": 0.5,
                "_tracking_mask": mask,
                "_tracking_depth_span_mm": 5.0,
                "_tracking_valid_depth_ratio": 1.0,
            },
            {"ok": False, "reason": "not_detected"},
        ]
    )
    target_filter = MaskTargetFilter()

    first = runner_module._detect_mask_tracking_once(lambda _name: next(samples), "banana", target_filter)
    blind = runner_module._detect_mask_tracking_once(lambda _name: next(samples), "banana", target_filter)

    assert first is not None and blind is not None
    assert blind["position"] == first["position"]
    assert blind["_tracking_state"] == MaskTrackingState.BLIND_LAST_TARGET


def test_track_grasp_can_disable_private_mask_hook():
    class _OptionalMaskApi(_EyeToHandApi):
        def __init__(self):
            super().__init__({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
            self.private_calls = 0

        def get_grasp_tracking_sample(self, object_name):
            self.private_calls += 1
            raise AssertionError("disabled private hook must not be called")

    api = _OptionalMaskApi()
    cfg = TrackingConfig(
        detect_hz=100.0,
        first_target_timeout_s=1.0,
        mask_tracking=MaskTrackingConfig(enabled=False),
        servo=ServoConfig(control_hz=100.0, max_lin_step_mm=1000.0, settle_ticks=1, timeout_s=1.0),
    )

    result = _run_track_grasp(api, cfg)

    assert result["ok"] is True
    assert api.private_calls == 0


def test_track_grasp_real_controller_follows_moving_detection():
    class _MovingApi(_EyeToHandApi):
        def __init__(self):
            super().__init__({})
            self.detection_calls = 0

        def get_grasp_info_simple(self, object_name):
            self.detection_calls += 1
            x = min(10.0 * self.detection_calls, 30.0)
            return {"ok": True, "position": [x, 0.0, 50.0], "grasp_z": 50.0}

    class _RecordingEnv(_EyeToHandEnv):
        def __init__(self, api):
            super().__init__(api)
            self.servo_x: list[float] = []

        def servo_to_flange(self, pose):
            self.servo_x.append(float(pose["x"]))
            super().servo_to_flange(pose)

    api = _MovingApi()
    api.env = _RecordingEnv(api)
    cfg = TrackingConfig(
        detect_hz=50.0,
        first_target_timeout_s=1.0,
        servo=ServoConfig(control_hz=200.0, max_lin_step_mm=5.0, settle_ticks=2, timeout_s=1.0),
    )

    result = _run_track_grasp(api, cfg)

    assert result["ok"] is True
    assert api.detection_calls >= 3
    # The controller is allowed to finish inside its configured Cartesian
    # tolerance once the moving detector stabilises at x=30.
    assert api.pose["x"] == pytest.approx(30.0, abs=1.0)
    assert len(set(api.env.servo_x)) >= 3
    assert ("close",) in api.calls


def test_track_grasp_requires_post_descend_detection_before_close():
    class _SingleUpdateApi(_EyeToHandApi):
        def __init__(self):
            super().__init__({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
            self._detection_calls = 0

        def get_grasp_info_simple(self, object_name):
            self._detection_calls += 1
            # Early live frames arrive (approach/descend); no frame arrives
            # after descend, so the post-descend barrier must fail closed.
            if self._detection_calls <= 2:
                return self.objects[object_name]
            return {"ok": False, "reason": "detector_stalled"}

    api = _SingleUpdateApi()
    raw = [
        {"op": "track_grasp", "params": {"object_name": "banana", "approach_mm": 40.0}, "bind": "banana"},
        {"op": "close_gripper"},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops={"track_grasp"})
    cfg = TrackingConfig(
        detect_hz=100.0,
        first_target_timeout_s=0.1,
        servo=ServoConfig(control_hz=100.0, max_lin_step_mm=1000.0, settle_ticks=1, timeout_s=1.0),
    )
    result = run_sequence(types.SimpleNamespace(api=api, env=api.env), steps, config=cfg, action_index=_index(api))

    assert result["ok"] is False
    assert "post-descend" in result["steps"][-1]["reason"]
    assert ("close",) not in api.calls


def test_track_detect_servo_failure_aborts_before_close(monkeypatch):
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})

    servo = Mock()
    servo.run.return_value = ServoResult(False, "timeout", 3, 0.1, api.pose, None)
    monkeypatch.setattr(runner_module, "ServoController", lambda *args, **kwargs: servo)
    raw = [
        {"op": "track_detect", "params": {"object_name": "banana"}, "bind": "banana"},
        {"op": "close_gripper"},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops={"track_detect"})
    result = run_sequence(
        types.SimpleNamespace(api=api, env=api.env),
        steps,
        config=TrackingConfig(first_target_timeout_s=1.0),
        action_index=_index(api),
    )

    assert result["ok"] is False
    assert result["steps"][-1]["op"] == "track_detect"
    assert "timeout" in result["steps"][-1]["reason"]
    assert ("close",) not in api.calls


def test_track_detect_rejects_first_detection_that_is_already_stale(monkeypatch):
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})

    tracker = Mock()
    tracker.start.return_value = tracker
    tracker.wait_first.return_value = True
    tracker.latest_target.return_value = None
    monkeypatch.setattr(runner_module, "BackgroundTracker", lambda *args, **kwargs: tracker)
    raw = [
        {"op": "track_detect", "params": {"object_name": "banana"}, "bind": "banana"},
        {"op": "close_gripper"},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops={"track_detect"})
    result = run_sequence(
        types.SimpleNamespace(api=api, env=api.env),
        steps,
        config=TrackingConfig(first_target_timeout_s=1.0),
        action_index=_index(api),
    )

    assert result["ok"] is False
    assert "first detection was already stale" in result["steps"][-1]["reason"]
    assert ("close",) not in api.calls


def test_track_detect_stall_watchdog_beats_eight_second_cached_target(monkeypatch):
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
    tracker = Mock()
    tracker.start.return_value = tracker
    tracker.wait_first.return_value = True
    tracker.latest_target.return_value = {"x": 200.0, "y": 150.0, "z": 70.0, "position": [200.0, 150.0, 70.0]}
    tracker.target_is_live.return_value = False
    monkeypatch.setattr(runner_module, "BackgroundTracker", lambda *args, **kwargs: tracker)
    steps = parse_sequence(
        [
            {"op": "track_detect", "params": {"object_name": "banana"}, "bind": "banana"},
            {"op": "close_gripper"},
        ],
        allowed_ops=set(_index(api)),
        special_ops={"track_detect"},
    )
    cfg = TrackingConfig(
        servo=ServoConfig(control_hz=100.0, timeout_s=1.0, lost_target_grace_s=0.03),
    )

    result = run_sequence(
        types.SimpleNamespace(api=api, env=api.env),
        steps,
        config=cfg,
        action_index=_index(api),
    )

    assert result["ok"] is False
    assert "target_lost" in result["steps"][-1]["reason"]
    tracker.target_is_live.assert_called_once_with(
        no_update_grace_s=0.03, max_image_age_s=runner_module._MAX_TRACKING_IMAGE_AGE_S
    )
    assert ("close",) not in api.calls


class _ScriptedServo:
    """A ServoController mock that returns scripted results in order.

    Each ``run()`` call pops the next result. This lets a single test exercise
    approach-then-descend (and optional re-align) with controlled outcomes.
    """

    script: list[ServoResult] = []

    def __init__(self, *args, **kwargs):
        pass

    def run(self):
        return self.script.pop(0)


def _track_grasp_sequence(object_name="banana", approach_mm=40.0):
    return [
        {"op": "track_grasp", "params": {"object_name": object_name, "approach_mm": approach_mm}, "bind": "banana"},
        {"op": "close_gripper"},
    ]


def _run_track_grasp(api, cfg):
    steps = parse_sequence(_track_grasp_sequence(), allowed_ops=set(_index(api)), special_ops={"track_grasp"})
    return run_sequence(
        types.SimpleNamespace(api=api, env=api.env),
        steps,
        config=cfg,
        action_index=_index(api),
    )


@pytest.mark.parametrize(
    ("outcomes", "failed_phase"),
    [
        pytest.param([("timeout", 3, 0.1), ("reached", 1, 0.01)], "approach", id="approach"),
        pytest.param([("reached", 1, 0.01), ("target_lost", 3, 0.1)], "descend", id="descend"),
        pytest.param([("target_lost", 2, 0.1)], "approach", id="lost-target"),
    ],
)
def test_servo_failure_prevents_close(monkeypatch, outcomes, failed_phase):
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
    _ScriptedServo.script = [
        ServoResult(reason == "reached", reason, ticks, duration, api.pose, None)
        for reason, ticks, duration in outcomes
    ]
    monkeypatch.setattr(runner_module, "ServoController", _ScriptedServo)
    result = _run_track_grasp(api, TrackingConfig(first_target_timeout_s=1.0))
    assert not result["ok"]
    assert f"{failed_phase} failed" in result["steps"][-1]["reason"]
    assert ("close",) not in api.calls
    assert len(_ScriptedServo.script) == (len(outcomes) - 1 if failed_phase == "approach" else 0)


def test_track_grasp_re_aligns_then_fails_closed_when_target_keeps_jumping(monkeypatch):
    # The post-descend detection jumps beyond the reach tolerance on every
    # generation. The runner must (a) attempt a re-align descend (proving the
    # post-descend check fired) and (b) fail-closed once the re-align budget
    # is exhausted, rather than close on a stale position. The servo mock does
    # NOT move the arm, so the tip-vs-target gap never closes.
    class _JumpingBanana(_EyeToHandApi):
        def __init__(self):
            super().__init__({})
            self._x = 200.0
            self.run_count = 0

        def get_grasp_info_simple(self, object_name):
            x = self._x
            self._x += 100.0  # +100mm per detection — always beyond tolerance
            return {"ok": True, "position": [x, 150.0, 70.0], "grasp_z": 50.0}

    api = _JumpingBanana()
    runs: list[str] = []

    class _CountingNoOpServo:
        def __init__(self, read_pose, servo_to, target_provider, *, config=None, **kwargs):
            pass

        def run(self):
            runs.append("run")
            return ServoResult(True, "reached", 1, 0.01, api.pose, None)

    monkeypatch.setattr(runner_module, "ServoController", _CountingNoOpServo)
    cfg = TrackingConfig(first_target_timeout_s=1.0, max_re_align_iters=1)
    result = _run_track_grasp(api, cfg)
    assert result["ok"] is False
    # approach + descend + at least one re-align attempt (proves the
    # post-descend gap check fired before close).
    assert len(runs) >= 3
    assert ("close",) not in api.calls


class _DeterministicTracker:
    script: list[dict] = []

    def __init__(self, *args, **kwargs):
        targets = [dict(target) for target in self.script]
        self._latest = targets.pop(0)
        self._remaining = targets
        self._detections = 1

    @property
    def detections(self):
        return self._detections

    def start(self):
        return self

    def stop(self):
        return None

    def raise_if_failed(self):
        return None

    def wait_first(self, timeout_s, *, cancel_token=None):
        return True

    def latest_target(self):
        return dict(self._latest)

    def wait_for_next(self, previous_detections, timeout_s):
        if not self._remaining:
            return None, 0.0
        self._latest = self._remaining.pop(0)
        self._detections += 1
        return dict(self._latest), runner_module.time.monotonic()

    def wait_for_capture_after(self, capture_threshold_t, *, timeout_s=5.0, cancel_token=None):
        # Pop the next scripted frame. Its capture time is "now" (monotonic),
        # which is >= any earlier descend_finished_t, so it is accepted —
        # mirroring how the real tracker stamps a freshly-grabbed frame.
        if not self._remaining:
            return None
        self._latest = self._remaining.pop(0)
        self._detections += 1
        return dict(self._latest), runner_module.time.monotonic()


def test_track_grasp_grasp_z_jump_re_aligns_then_fails_closed(monkeypatch):
    initial = {"x": 200.0, "y": 150.0, "z": 50.0, "position": [200.0, 150.0, 50.0], "grasp_z": 50.0}
    post = {**initial, "grasp_z": 70.0}
    final = {**initial, "grasp_z": 90.0}
    _DeterministicTracker.script = [initial, post, final]
    monkeypatch.setattr(runner_module, "BackgroundTracker", _DeterministicTracker)

    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 50.0], "grasp_z": 50.0}})
    api.pose.update(x=200.0, y=150.0, z=50.0)
    runs: list[str] = []

    class _NoOpServo:
        def __init__(self, *args, **kwargs):
            pass

        def run(self):
            runs.append("run")
            return ServoResult(True, "reached", 1, 0.01, api.pose, None)

    monkeypatch.setattr(runner_module, "ServoController", _NoOpServo)
    result = _run_track_grasp(api, TrackingConfig(max_re_align_iters=1))

    assert result["ok"] is False
    assert len(runs) == 3
    assert ("close",) not in api.calls


def test_track_grasp_successful_re_align_allows_close(monkeypatch):
    initial = {"x": 200.0, "y": 150.0, "z": 50.0, "position": [200.0, 150.0, 50.0], "grasp_z": 50.0}
    moved = {**initial, "grasp_z": 70.0}
    _DeterministicTracker.script = [initial, moved, moved]
    monkeypatch.setattr(runner_module, "BackgroundTracker", _DeterministicTracker)

    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 50.0], "grasp_z": 50.0}})
    api.pose.update(x=200.0, y=150.0, z=50.0)

    class _MoveToTargetServo:
        def __init__(self, read_pose, servo_to, target_provider, *, config=None, **kwargs):
            self._read_pose = read_pose
            self._servo_to = servo_to
            self._target_provider = target_provider

        def run(self):
            target = self._target_provider()
            assert target is not None
            self._servo_to(target)
            return ServoResult(True, "reached", 1, 0.01, self._read_pose(), target)

    monkeypatch.setattr(runner_module, "ServoController", _MoveToTargetServo)
    result = _run_track_grasp(api, TrackingConfig(max_re_align_iters=1))

    assert result["ok"] is True
    assert api.pose["z"] == 70.0
    assert ("close",) in api.calls


def test_post_descend_barrier_passes_capture_threshold_timeout_and_cancel_token():
    fresh = ({"x": 4.0, "y": 5.0, "z": 6.0}, 11.0)
    tracker = Mock(spec=["wait_for_capture_after"])
    tracker.wait_for_capture_after.return_value = fresh
    token = CancelToken()

    assert runner_module._wait_post_descend_target(tracker, 10.0, timeout_s=0.1, cancel_token=token) == fresh
    tracker.wait_for_capture_after.assert_called_once_with(10.0, timeout_s=0.1, cancel_token=token)


def test_servo_binding_applies_safety_rail_policy_before_dispatch():
    api = _EyeToHandApi({})
    binding = ServoBinding(types.SimpleNamespace(api=api, env=api.env))

    with pytest.raises(ValueError, match="below z_floor"):
        binding.servo_to({"x": 0.0, "y": 0.0, "z": 5.0, "rz": 0.0})
    assert api.pose["z"] == 100.0


def test_servo_binding_dispatches_after_safety_passes():
    api = _EyeToHandApi({})
    binding = ServoBinding(types.SimpleNamespace(api=api, env=api.env))

    binding.servo_to({"x": 10.0, "y": 20.0, "z": 80.0, "rz": 12.0})

    assert api.pose == {"x": 10.0, "y": 20.0, "z": 80.0, "rx": 180.0, "ry": 0.0, "rz": 12.0}


def test_servo_binding_logs_each_tick_only_for_opted_in_adapter(caplog):
    api = _EyeToHandApi({})
    api.servo_log_ticks = True
    binding = ServoBinding(types.SimpleNamespace(api=api, env=api.env))
    callback = binding.make_tick_logger("track_grasp.approach")
    assert callback is not None

    caplog.set_level("DEBUG", logger="jiuwensymbiosis.agent.fast.realtime.binding")
    callback(
        {
            "tick": 7,
            "pose": {"x": 1.23456, "y": 2.0, "z": 3.0},
            "target": {"x": 4.0, "y": 5.0, "z": 6.0},
            "position_error_mm": 5.12345,
            "angular_error_deg": 0.0,
            "in_tol": 0,
        }
    )

    assert "phase=track_grasp.approach tick=7" in caplog.text
    assert "live={'x': 1.235, 'y': 2.0, 'z': 3.0}" in caplog.text
    assert "pos_err_mm=5.123" in caplog.text
