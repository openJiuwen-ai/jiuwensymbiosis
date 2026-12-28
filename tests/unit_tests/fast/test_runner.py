# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Unit tests for the C1 fast-path generic action-sequence runner.

Detection here uses the direct ``get_grasp_info_simple`` op (bound via ``bind``)
rather than the threaded ``track_detect``, so the core execution loop — param
resolution, detection binding, gripper-occlusion bookkeeping, failure retreat —
is tested deterministically. ``track_detect`` end-to-end (servo threads) is
covered by the mock smoke script.

A custom ``action_index`` is passed so no action-index plumbing is needed; the
runner is task-agnostic, so the ops are just whatever the index provides.
"""

from __future__ import annotations

import types
from unittest.mock import Mock

import numpy as np
import pytest

from jiuwensymbiosis.agent.cancel import RunCancelled
from jiuwensymbiosis.agent.fast import runner as runner_module
from jiuwensymbiosis.agent.fast.realtime.binding import ServoBinding
from jiuwensymbiosis.agent.fast.realtime.mask_tracking import MaskTargetFilter, MaskTrackingConfig, MaskTrackingState
from jiuwensymbiosis.agent.fast.realtime.servo import ServoConfig, ServoResult
from jiuwensymbiosis.agent.fast.runner import TrackingConfig, run_sequence
from jiuwensymbiosis.agent.fast.sequence import TRACK_DETECT, TRACK_GRASP, ActionStep, LoopStep, parse_sequence
from jiuwensymbiosis.api.actions import CLOSE_GRIPPER, GET_GRASP_INFO_SIMPLE, HOME, implements
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.api.world_state import current_tokens
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.env.protocol import MotionSample
from jiuwensymbiosis.errors import error_code
from jiuwensymbiosis.tools import robot_control_tool
from jiuwensymbiosis.tools.robot_control_tool import record_action
from tests.mocks.mock_suction import make_suction_session
from tests.mocks.scripted_agent import counts, robot


class _FakeApi:
    """Records arm calls; returns canned detections."""

    def __init__(self, objects, fail_goto_at=None):
        self.calls = []
        self.objects = objects
        self.fail_goto_at = fail_goto_at  # raise on the Nth goto (1-based) if set
        self._n_goto = 0

    def home(self):
        self.calls.append(("home",))

    def goto_xyzr(self, x, y, z, r=None, orientation_policy="top_down"):
        self._n_goto += 1
        if self.fail_goto_at is not None and self._n_goto == self.fail_goto_at:
            raise RuntimeError("EXCEEDS_LIMIT")
        self.calls.append(("goto", round(x, 1), round(y, 1), round(z, 1)))

    def open_gripper(self):
        self.calls.append(("open",))
        return {"ok": True}

    def close_gripper(self):
        self.calls.append(("close",))
        return {"ok": True, "grasp_confirmed": True}

    def get_grasp_info_simple(self, object_name):
        return self.objects.get(object_name, {"ok": False, "reason": "not_found"})


def _session(api):
    return types.SimpleNamespace(api=api, env=None)


@pytest.mark.parametrize("enabled", [False, True])
def test_recovery_switch_controls_runner_owned_failure(enabled):
    api = _FakeApi({}, fail_goto_at=1)
    steps = parse_sequence([{"op": "goto_xyzr", "params": {"x": 0, "y": 0, "z": 10}}], allowed_ops={"goto_xyzr"})
    result = run_sequence(_session(api), steps, action_index={"goto_xyzr": api.goto_xyzr}, recovery_enabled=enabled)
    assert not result["ok"]
    assert (("home",) in api.calls) is enabled
    assert (("open",) in api.calls) is enabled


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
        self.pose = {"x": 0.0, "y": 0.0, "z": 100.0, "rx": 180.0, "ry": 0.0, "rz": 0.0}

    def get_pose(self):
        return dict(self.pose)

    def servo_to_tip(self, pose):
        self.env.servo_to_flange(pose)


def _index(api):
    return {
        "home": api.home,
        "goto_xyzr": api.goto_xyzr,
        "open_gripper": api.open_gripper,
        "close_gripper": api.close_gripper,
        "get_grasp_info_simple": api.get_grasp_info_simple,
    }


_GRASP_OBJ = {"box": {"ok": True, "position": [250.0, 90.0, 70.0], "grasp_z": 50.0, "place_z": 80.0, "score": 0.9}}


@pytest.mark.parametrize("route", ["direct", "tool", "awaitable"])
async def test_grasp_confirmation_probes_once_and_preserves_result(route):
    result = {"ok": True, "width_mm": 15}

    async def completed():
        return result

    class Gripper(BaseRobotApi):
        is_grasp_confirmed = Mock(return_value=True)

        @implements(CLOSE_GRIPPER)
        def grip(self, force_n=None, *, effector=None):
            return completed() if route == "awaitable" else result

    api = Gripper(MockArmEnv())
    params = {"effector": "left"}
    if route == "direct":
        response = runner_module.direct_executor(api)("close_gripper", params)
        assert response == {"ok": True, "result": result}
    else:
        output = await robot_control_tool.RobotControlTool(api).invoke({"action": "close_gripper", "params": params})
        assert output.success and output.data == {"action": "close_gripper", "result": result}
    api.is_grasp_confirmed.assert_called_once_with(result)
    assert "payload.held:left" in api.memory.self_state


def test_record_without_memory_never_probes_the_gripper():
    api = types.SimpleNamespace(is_grasp_confirmed=Mock())

    @implements(CLOSE_GRIPPER)
    def close(force_n=None, *, effector=None):
        return None

    record_action(api, close, {}, None)
    api.is_grasp_confirmed.assert_not_called()


@pytest.mark.parametrize("failure", ["missed", "unreadable", "raised"])
def test_home_dispatch_forgets_previous_success_even_when_it_fails(failure):
    env = MockArmEnv()
    api = BaseRobotApi(env)
    session = _session(api)
    execute = runner_module.direct_executor(api)
    assert execute("home", {})["ok"]
    assert "body.home" in current_tokens(session)

    during_dispatch = []

    def home():
        during_dispatch.append(current_tokens(session))
        if failure == "raised":
            raise OSError("stalled")
        pose = None if failure == "unreadable" else env.home_pose
        return MotionSample(pose, goal_reached=False, dispatched=True)

    env.home = home
    assert not execute("home", {})["ok"]
    (tokens,) = during_dispatch
    assert "body.home" not in tokens
    assert "body.home" not in current_tokens(session)


class TestPrescanRecordsWhatItDid:
    """The pre-scan homes the body and senses positions before the first step dispatches.

    It calls the api directly rather than through the executor, so nothing else is in a
    position to record it. A sensing the memory never hears about leaves the memory
    looking empty to ``_location_drift``, which reads emptiness as "every earlier
    sensing was invalidated" — a re-plan asked for on the strength of a reading we
    actually have.
    """

    class _Api(BaseRobotApi):
        def __init__(self, env, *, found: bool = True) -> None:
            super().__init__(env)
            self.found = found

        @implements(GET_GRASP_INFO_SIMPLE)
        def get_grasp_info_simple(self, object_name: str) -> dict:
            if not self.found:
                return {"ok": False, "reason": "not_found"}
            return {"ok": True, "position": [120.0, 0.0, 40.0], "grasp_z": 40.0}

    def _prescan(self, *, found: bool = True, object_name: str = "banana"):
        api = self._Api(MockArmEnv(), found=found)
        session = types.SimpleNamespace(api=api, env=api.env)
        steps = [ActionStep(op=TRACK_DETECT, params={"object_name": object_name}, bind="banana")]
        cache = runner_module._prescan(session, steps)
        return api, cache

    def test_a_prescanned_sensing_reaches_the_memory(self):
        api, cache = self._prescan()
        assert "banana" in cache
        record = api.memory.get("banana")
        assert record is not None, "the pre-scan sensed a position the memory never heard about"
        assert record.op == "get_grasp_info_simple"

    def test_the_prescan_home_reaches_the_memory(self):
        api, _ = self._prescan()
        assert "body.home" in api.memory.self_state

    def test_prescan_preserves_a_returned_home_failure(self):
        result = {"ok": False, "reason": "goal_not_reached", "goal_reached": False}

        class NotHome(TestPrescanRecordsWhatItDid._Api):
            @implements(HOME)
            def home(self):
                return result

        api = NotHome(MockArmEnv(), found=False)
        runner_module._prescan(_session(api), [ActionStep(op=TRACK_DETECT, params={"object_name": "box"})])
        assert "body.home" not in api.memory.self_state

    def test_a_failed_prescan_home_still_invalidates_what_was_sensed_before(self):
        class HalfMovedEnv(MockArmEnv):
            def home(self) -> None:
                raise RuntimeError("half-moved")

        api = self._Api(HalfMovedEnv())
        # Sensed before the pre-scan, from wherever the body stood: a home that failed
        # mid-motion may already have moved it, so this must not survive the failure.
        record_action(api, api.get_grasp_info_simple, {"object_name": "box"}, api.get_grasp_info_simple("box"))
        assert api.memory.get("box") is not None
        session = types.SimpleNamespace(api=api, env=api.env)
        steps = [ActionStep(op=TRACK_DETECT, params={"object_name": "banana"}, bind="banana")]
        runner_module._prescan(session, steps)
        assert api.memory.get("box") is None, "a half-moved home left earlier positions trusted"

    def test_a_miss_establishes_nothing(self):
        # Same rule as every other dispatch: only a successful action tells us anything.
        api, cache = self._prescan(found=False)
        assert cache == {}
        assert api.memory.locations == {}


def _tracking_config(**kwargs):
    return TrackingConfig(**kwargs)


def test_runner_executes_grasp_like_sequence_descends_to_grasp_z():
    api = _FakeApi(_GRASP_OBJ)
    raw = [
        {"op": "home"},
        {"op": "open_gripper"},
        {"op": "get_grasp_info_simple", "params": {"object_name": "box"}, "bind": "b"},
        {"op": "goto_xyzr", "params": {"x": "b.x", "y": "b.y", "z": "b.grasp_z"}},  # direct, no offset
        {"op": "close_gripper"},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops=frozenset())
    res = run_sequence(_session(api), steps, action_index=_index(api))

    assert res["ok"] is True and res["steps_done"] == 5
    assert ("goto", 250.0, 90.0, 50.0) in api.calls  # straight to grasp_z=50, no approach/lift
    assert api.calls.count(("close",)) == 1


def test_track_grasp_uses_absolute_grasp_target_for_both_phases():
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
    api.env = _EyeToHandEnv(api)
    raw = [
        {"op": "track_grasp", "params": {"object_name": "banana", "approach_mm": 40.0}, "bind": "banana"},
        {"op": "close_gripper"},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops={"track_grasp"})
    cfg = _tracking_config(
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
        if state == "unknown":  # the close ran, but its reading does not tell whether it holds anything
            return {"ok": True, "state": "closed", "holding_payload": None}
        return {"ok": True, "state": state}

    def is_grasp_confirmed(self, result):
        return isinstance(result, dict) and result.get("state") == "contact"


def test_grasp_lost_during_settle_requires_redetection_and_retry(monkeypatch):
    session = robot()
    # The initial close loses contact at settle time. The retry gains it.
    confirm = Mock(side_effect=[True, False, False, True, True])
    session.api.is_grasp_confirmed = confirm
    track = Mock(return_value={"position": [100, 20, 70], "grasp_z": 40})
    monkeypatch.setattr(runner_module, "_track_grasp", track)
    steps = [ActionStep(TRACK_GRASP, {"object_name": "box", "approach_mm": 30}), ActionStep("close_gripper")]
    with session:
        result = run_sequence(session, steps, config=TrackingConfig(settle_grip_s=0, max_grasp_retries=1))
    assert result["ok"] and result["steps_done"] == 2
    assert result["steps"][1]["result"] == {"ok": True, "state": "closed", "grasp_retry_attempts": 1}
    assert counts(session) == (0, 3, 1)
    assert track.call_count == 2 and confirm.call_count == 5


@pytest.mark.parametrize("settled", [None, RuntimeError("sensor offline"), RunCancelled()])
def test_suction_recheck_cannot_reuse_immediate_success(settled):
    session = make_suction_session()
    session.api.trust_command_grasp = False
    session.api.is_grasp_confirmed = Mock(side_effect=[True, settled])
    with session:

        def run():
            return run_sequence(
                session,
                [ActionStep("activate_suction")],
                config=TrackingConfig(settle_grip_s=0),
                recovery_enabled=False,
            )

        if isinstance(settled, RunCancelled):
            with pytest.raises(RunCancelled):
                run()
        else:
            result = run()
            assert not result["ok"]
            if settled is not None:
                assert "sensor offline" in result["steps"][0]["reason"]
    assert session.api.is_grasp_confirmed.call_count == 2
    assert session.api._call_log == ["activate_suction"]
    assert "payload.held" in session.api.memory.self_state


def test_unconfirmed_track_grasp_homes_redetects_and_retries_once(monkeypatch):
    api = _ContactAwareApi(["closed", "contact"])
    detections = iter(
        [
            {"x": 100.0, "y": 50.0, "z": 70.0, "position": [100.0, 50.0, 70.0], "grasp_z": 40.0},
            {"x": 120.0, "y": 55.0, "z": 70.0, "position": [120.0, 55.0, 70.0], "grasp_z": 40.0},
        ]
    )
    track_calls: list[tuple[str, float]] = []

    def fake_track(_session, object_name, approach_mm, _cfg, _motion):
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
        config=_tracking_config(settle_grip_s=0.0),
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

    result = run_sequence(_session(api), steps, config=_tracking_config(settle_grip_s=0.0), action_index=_index(api))

    assert result["ok"] is False
    assert result["steps"][-1]["op"] == "close_gripper"
    assert "grasp_not_confirmed" in result["steps"][-1]["reason"]
    assert ("goto", 250.0, 90.0, 80.0) not in api.calls


def test_second_unconfirmed_grasp_returns_home_and_fails(monkeypatch):
    api = _ContactAwareApi(["closed", "closed"])
    detection = {"x": 100.0, "y": 50.0, "z": 70.0, "position": [100.0, 50.0, 70.0], "grasp_z": 40.0}
    track_calls: list[str] = []

    def fake_track(_session, object_name, _approach_mm, _cfg, _motion):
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
        config=_tracking_config(settle_grip_s=0.0),
        action_index=_index(api),
    )

    assert result["ok"] is False
    assert "grasp_not_confirmed" in result["steps"][-1]["reason"]
    assert result["steps"][-1]["error_code"] == "grasp_not_confirmed"  # every close found nothing
    assert track_calls == ["banana", "banana"]
    assert api.calls.count(("close", "closed")) == 2
    # First open/home starts the retry; second open/home is final safe retreat.
    assert api.calls.count(("open",)) == 2
    assert api.calls.count(("home",)) == 2


def test_a_retry_close_that_does_not_tell_ends_the_retries_as_unconfirmed(monkeypatch):
    # The first close found nothing; the retry's close cannot tell, so the object may be held:
    # neither "closed on nothing" nor another open-and-retry, which would drop it.
    api = _ContactAwareApi(["closed", "unknown", "contact"])
    detection = {"x": 100.0, "y": 50.0, "z": 70.0, "position": [100.0, 50.0, 70.0], "grasp_z": 40.0}
    track_calls: list[str] = []

    def fake_track(_session, object_name, _approach_mm, _cfg, _motion):
        track_calls.append(object_name)
        return dict(detection)

    monkeypatch.setattr(runner_module, "_track_grasp", fake_track)
    steps = parse_sequence(_track_grasp_sequence(), allowed_ops=set(_index(api)), special_ops={"track_grasp"})

    result = run_sequence(
        _session(api),
        steps,
        config=_tracking_config(settle_grip_s=0.0, max_grasp_retries=2),
        action_index=_index(api),
        recovery_enabled=False,
    )

    assert result["ok"] is False
    assert result["steps"][-1]["error_code"] == "grasp_unconfirmed"
    assert "grasp_confirmation_unknown" in result["steps"][-1]["reason"]
    assert track_calls == ["banana", "banana"]
    assert api.calls == [("close", "closed"), ("open",), ("home",), ("close", "unknown")]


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
    api.env = _EyeToHandEnv(api)
    steps = parse_sequence(_track_grasp_sequence(), allowed_ops=set(_index(api)), special_ops={"track_grasp"})
    cfg = _tracking_config(
        detect_hz=100.0,
        first_target_timeout_s=1.0,
        servo=ServoConfig(control_hz=100.0, max_lin_step_mm=1000.0, settle_ticks=1, timeout_s=1.0),
    )

    result = run_sequence(
        types.SimpleNamespace(api=api, env=api.env),
        steps,
        config=cfg,
        action_index=_index(api),
    )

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
    api.env = _EyeToHandEnv(api)
    steps = parse_sequence(_track_grasp_sequence(), allowed_ops=set(_index(api)), special_ops={"track_grasp"})
    cfg = _tracking_config(
        detect_hz=100.0,
        first_target_timeout_s=1.0,
        mask_tracking=MaskTrackingConfig(enabled=False),
        servo=ServoConfig(control_hz=100.0, max_lin_step_mm=1000.0, settle_ticks=1, timeout_s=1.0),
    )

    result = run_sequence(
        types.SimpleNamespace(api=api, env=api.env),
        steps,
        config=cfg,
        action_index=_index(api),
    )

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
    steps = parse_sequence(_track_grasp_sequence(), allowed_ops=set(_index(api)), special_ops={"track_grasp"})
    cfg = _tracking_config(
        detect_hz=50.0,
        first_target_timeout_s=1.0,
        servo=ServoConfig(control_hz=200.0, max_lin_step_mm=5.0, settle_ticks=2, timeout_s=1.0),
    )

    result = run_sequence(
        types.SimpleNamespace(api=api, env=api.env),
        steps,
        config=cfg,
        action_index=_index(api),
    )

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
    api.env = _EyeToHandEnv(api)
    raw = [
        {"op": "track_grasp", "params": {"object_name": "banana", "approach_mm": 40.0}, "bind": "banana"},
        {"op": "close_gripper"},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops={"track_grasp"})
    cfg = _tracking_config(
        detect_hz=100.0,
        first_target_timeout_s=0.1,
        servo=ServoConfig(control_hz=100.0, max_lin_step_mm=1000.0, settle_ticks=1, timeout_s=1.0),
    )
    result = run_sequence(types.SimpleNamespace(api=api, env=api.env), steps, config=cfg, action_index=_index(api))

    assert result["ok"] is False
    assert "post-descend" in result["steps"][-1]["reason"]
    assert api.calls.count(("home",)) == 1
    assert ("close",) not in api.calls


def test_track_detect_servo_failure_aborts_before_close(monkeypatch):
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
    api.env = _EyeToHandEnv(api)

    class _FailedServo:
        def __init__(self, *args, **kwargs):
            pass

        def run(self):
            return ServoResult(False, "timeout", 3, 0.1, api.pose, None)

    monkeypatch.setattr(runner_module, "ServoController", _FailedServo)
    raw = [
        {"op": "track_detect", "params": {"object_name": "banana"}, "bind": "banana"},
        {"op": "close_gripper"},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops={"track_detect"})
    result = run_sequence(
        types.SimpleNamespace(api=api, env=api.env),
        steps,
        config=_tracking_config(first_target_timeout_s=1.0),
        action_index=_index(api),
    )

    assert result["ok"] is False
    assert result["steps"][-1]["op"] == "track_detect"
    assert "timeout" in result["steps"][-1]["reason"]
    assert ("close",) not in api.calls


def test_track_detect_rejects_first_detection_that_is_already_stale(monkeypatch):
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
    api.env = _EyeToHandEnv(api)

    class _AlreadyStaleTracker:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            return self

        def stop(self):
            return None

        def raise_if_failed(self):
            return None

        def wait_first(self, timeout_s, *, cancel_token=None):
            return True

        def latest_target(self):
            return None

    monkeypatch.setattr(runner_module, "BackgroundTracker", _AlreadyStaleTracker)
    raw = [
        {"op": "track_detect", "params": {"object_name": "banana"}, "bind": "banana"},
        {"op": "close_gripper"},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops={"track_detect"})
    result = run_sequence(
        types.SimpleNamespace(api=api, env=api.env),
        steps,
        config=_tracking_config(first_target_timeout_s=1.0),
        action_index=_index(api),
    )

    assert result["ok"] is False
    assert "first detection was already stale" in result["steps"][-1]["reason"]
    assert ("close",) not in api.calls


def test_track_detect_stall_watchdog_beats_eight_second_cached_target(monkeypatch):
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
    api.env = _EyeToHandEnv(api)
    health_args: list[tuple[float, float]] = []

    class _StalledButCachedTracker:
        def __init__(self, *args, **kwargs):
            self._target = {"x": 200.0, "y": 150.0, "z": 70.0, "position": [200.0, 150.0, 70.0]}

        def start(self):
            return self

        def stop(self):
            return None

        def raise_if_failed(self):
            return None

        def wait_first(self, timeout_s, *, cancel_token=None):
            return True

        def latest_target(self):
            return dict(self._target)

        def target_is_live(self, *, no_update_grace_s, max_image_age_s, latency_margin=1.5):
            health_args.append((no_update_grace_s, max_image_age_s))
            return False

    monkeypatch.setattr(runner_module, "BackgroundTracker", _StalledButCachedTracker)
    steps = parse_sequence(
        [
            {"op": "track_detect", "params": {"object_name": "banana"}, "bind": "banana"},
            {"op": "close_gripper"},
        ],
        allowed_ops=set(_index(api)),
        special_ops={"track_detect"},
    )
    cfg = _tracking_config(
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
    assert health_args == [(0.03, runner_module._MAX_TRACKING_IMAGE_AGE_S)]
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


def _run_track_grasp(api, cfg, monkeypatch=None):
    steps = parse_sequence(_track_grasp_sequence(), allowed_ops=set(_index(api)), special_ops={"track_grasp"})
    return run_sequence(
        types.SimpleNamespace(api=api, env=api.env),
        steps,
        config=cfg,
        action_index=_index(api),
    )


@pytest.mark.parametrize(
    "floor,step,sent,homes",
    [
        (95, 1000, [], 0),  # first approach tick refused
        (95, 4, [96], 1),  # later tick in the same approach
        (70, 1000, [90], 1),  # first descent tick refused after approach
        (70, 10, [90, 80, 70], 1),  # later tick in descent
    ],
)
def test_tracking_retains_motion_before_safety_refusal(floor, step, sent, homes):
    api = _EyeToHandApi({"banana": {"ok": True, "position": [0, 0, 70], "grasp_z": 50}})
    api.env = _EyeToHandEnv(api)
    api.env.z_min_safe = floor
    commands = []

    def send(pose):
        commands.append(pose["z"])
        api.env.servo_to_flange(pose)

    api.servo_to_tip = send
    servo = ServoConfig(control_hz=100, max_lin_step_mm=step, settle_ticks=1, timeout_s=1)
    result = _run_track_grasp(api, _tracking_config(servo=servo, first_target_timeout_s=1))
    assert not result["ok"] and result["steps"][-1]["error_code"] == "safety_rejected"
    assert commands == sent
    assert api.calls.count(("home",)) == homes
    assert ("close",) not in api.calls


@pytest.mark.parametrize("whole_attempt", [False, True])
def test_tracking_distinguishes_wrapped_command_refusal_from_adapter_opt_out(whole_attempt):
    from jiuwensymbiosis.errors import PreDispatchRefusal

    class SafeStop(RuntimeError):
        skip_recovery = True

    api = _EyeToHandApi({"banana": {"ok": True, "position": [0, 0, 70], "grasp_z": 50}})
    api.env = _EyeToHandEnv(api)

    def send(pose):
        if pose["z"] < 90:
            cause = SafeStop("hold position") if whole_attempt else PreDispatchRefusal("declined")
            raise RuntimeError("adapter") from cause
        api.env.servo_to_flange(pose)

    api.servo_to_tip = send
    servo = ServoConfig(control_hz=100, max_lin_step_mm=1000, settle_ticks=1, timeout_s=1)
    result = _run_track_grasp(api, _tracking_config(servo=servo, first_target_timeout_s=1))
    assert not result["ok"] and "descend failed" in result["steps"][-1]["reason"]
    assert api.calls.count(("home",)) == int(not whole_attempt)
    assert ("close",) not in api.calls


def test_tracking_refusal_during_post_descend_pose_read_keeps_prior_motion(monkeypatch):
    from jiuwensymbiosis.errors import PreDispatchRefusal

    api = _EyeToHandApi({"banana": {"ok": True, "position": [0, 0, 70], "grasp_z": 50}})
    api.env = _EyeToHandEnv(api)
    wait_for_target = runner_module._wait_post_descend_target

    def refuse_pose():
        raise PreDispatchRefusal("pose unavailable")

    def post_descend(*args, **kwargs):
        target = wait_for_target(*args, **kwargs)
        monkeypatch.setattr(api, "get_pose", refuse_pose)
        return target

    monkeypatch.setattr(runner_module, "_wait_post_descend_target", post_descend)
    servo = ServoConfig(control_hz=100, max_lin_step_mm=1000, settle_ticks=1, timeout_s=1)
    result = _run_track_grasp(api, _tracking_config(servo=servo, first_target_timeout_s=1))
    assert not result["ok"] and "pose unavailable" in result["steps"][-1]["reason"]
    assert api.calls.count(("home",)) == 1 and ("close",) not in api.calls


def test_track_grasp_approach_failure_skips_descend_and_close(monkeypatch):
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
    api.env = _EyeToHandEnv(api)
    _ScriptedServo.script = [
        ServoResult(False, "timeout", 3, 0.1, api.pose, None),
        ServoResult(True, "reached", 1, 0.01, api.pose, None),  # must NOT run
    ]
    monkeypatch.setattr(runner_module, "ServoController", _ScriptedServo)
    result = _run_track_grasp(api, _tracking_config(first_target_timeout_s=1.0), monkeypatch)
    assert result["ok"] is False
    assert "approach failed" in result["steps"][-1]["reason"]
    assert ("home",) not in api.calls
    assert ("close",) not in api.calls


@pytest.mark.parametrize("moved", [False, True])
def test_track_grasp_descend_failure_skips_close(monkeypatch, moved):
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
    api.env = _EyeToHandEnv(api)
    _ScriptedServo.script = [
        ServoResult(True, "reached", 1, 0.01, api.pose, None, dispatched=moved),  # approach ok
        ServoResult(False, "target_lost", 3, 0.1, api.pose, None),  # descend fails
    ]
    monkeypatch.setattr(runner_module, "ServoController", _ScriptedServo)
    result = _run_track_grasp(api, _tracking_config(first_target_timeout_s=1.0), monkeypatch)
    assert result["ok"] is False
    assert "descend failed" in result["steps"][-1]["reason"]
    assert api.calls.count(("home",)) == int(moved)
    assert ("close",) not in api.calls


def test_track_grasp_target_lost_aborts_before_close(monkeypatch):
    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 70.0], "grasp_z": 50.0}})
    api.env = _EyeToHandEnv(api)
    _ScriptedServo.script = [ServoResult(False, "target_lost", 2, 0.1, api.pose, None)]
    monkeypatch.setattr(runner_module, "ServoController", _ScriptedServo)
    result = _run_track_grasp(api, _tracking_config(first_target_timeout_s=1.0), monkeypatch)
    assert result["ok"] is False
    assert "approach failed" in result["steps"][-1]["reason"]
    assert ("home",) not in api.calls
    assert ("close",) not in api.calls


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
    api.env = _EyeToHandEnv(api)
    runs: list[str] = []

    class _CountingNoOpServo:
        def __init__(self, read_pose, servo_to, target_provider, *, config=None, **kwargs):
            pass

        def run(self):
            runs.append("run")
            return ServoResult(True, "reached", 1, 0.01, api.pose, None)

    monkeypatch.setattr(runner_module, "ServoController", _CountingNoOpServo)
    cfg = _tracking_config(first_target_timeout_s=1.0, max_re_align_iters=1)
    result = _run_track_grasp(api, cfg, monkeypatch)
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
    api.env = _EyeToHandEnv(api)
    api.pose.update(x=200.0, y=150.0, z=50.0)
    runs: list[str] = []

    class _NoOpServo:
        def __init__(self, *args, **kwargs):
            pass

        def run(self):
            runs.append("run")
            return ServoResult(True, "reached", 1, 0.01, api.pose, None)

    monkeypatch.setattr(runner_module, "ServoController", _NoOpServo)
    result = _run_track_grasp(api, _tracking_config(max_re_align_iters=1), monkeypatch)

    assert result["ok"] is False
    assert len(runs) == 3
    assert ("close",) not in api.calls


def test_track_grasp_successful_re_align_allows_close(monkeypatch):
    initial = {"x": 200.0, "y": 150.0, "z": 50.0, "position": [200.0, 150.0, 50.0], "grasp_z": 50.0}
    moved = {**initial, "grasp_z": 70.0}
    _DeterministicTracker.script = [initial, moved, moved]
    monkeypatch.setattr(runner_module, "BackgroundTracker", _DeterministicTracker)

    api = _EyeToHandApi({"banana": {"ok": True, "position": [200.0, 150.0, 50.0], "grasp_z": 50.0}})
    api.env = _EyeToHandEnv(api)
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
    result = _run_track_grasp(api, _tracking_config(max_re_align_iters=1), monkeypatch)

    assert result["ok"] is True
    assert api.pose["z"] == 70.0
    assert ("close",) in api.calls


def test_post_descend_barrier_skips_in_flight_detection():
    old = {"x": 1.0, "y": 2.0, "z": 3.0}
    fresh = {"x": 4.0, "y": 5.0, "z": 6.0}

    class _BarrierTracker:
        def __init__(self):
            self.detections = 1
            self._frames = [(old, 9.0), (fresh, 11.0)]

        def wait_for_capture_after(self, capture_threshold_t, *, timeout_s=5.0, cancel_token=None):
            # Pop scripted frames; accept only those whose capture time is
            # >= the threshold (mirroring the real tracker's stamp judgement).
            while self._frames:
                target, capture_t = self._frames.pop(0)
                self.detections += 1
                if capture_t >= capture_threshold_t:
                    return target, capture_t
            return None

    result = runner_module._wait_post_descend_target(_BarrierTracker(), 10.0, timeout_s=0.1)
    assert result == (fresh, 11.0)


def test_post_descend_barrier_accepts_frame_that_landed_in_baseline_gap():
    # Race regression: a frame grabbed *after* descend finished but whose
    # detection completed in the gap between recording ``descend_finished_t``
    # and the barrier reading a baseline counter. The old
    # ``wait_for_next(baseline)`` path would skip it (the baseline had already
    # advanced past it) and, on a subsequent detector stall, misread "no fresh
    # post-descend frame". The capture-time-keyed path accepts it directly.
    fresh = {"x": 4.0, "y": 5.0, "z": 6.0}

    class _AlreadyLandedTracker:
        # The fresh frame is already present (capture_t=11.0 >= threshold=10.0)
        # by the time the barrier runs — no new generation is needed.
        def __init__(self):
            self.detections = 2

        def wait_for_capture_after(self, capture_threshold_t, *, timeout_s=5.0, cancel_token=None):
            if 11.0 >= capture_threshold_t:
                return dict(fresh), 11.0
            return None

    result = runner_module._wait_post_descend_target(_AlreadyLandedTracker(), 10.0, timeout_s=0.1)
    assert result == (fresh, 11.0)


def test_safe_retreat_homes_when_release_raises():
    calls: list[str] = []

    class _FailingReleaseApi:
        def open_gripper(self):
            calls.append("open")
            raise RuntimeError("gripper jammed")

        def home(self):
            calls.append("home")

    runner_module._safe_retreat(types.SimpleNamespace(api=_FailingReleaseApi(), env=None))
    assert calls == ["open", "home"]


def test_safe_retreat_prefers_recovery_home():
    calls: list[str] = []

    class _RecoveryApi:
        def open_gripper(self):
            calls.append("open")

        def recovery_home(self):
            calls.append("recovery_home")

        def home(self):
            calls.append("home")

    runner_module._safe_retreat(types.SimpleNamespace(api=_RecoveryApi(), env=None))
    assert calls == ["open", "recovery_home"]


def test_safe_retreat_preserves_confirmed_payload():
    calls: list[str] = []

    class _PayloadApi:
        def open_gripper(self):
            calls.append("open")

        def recovery_home(self):
            calls.append("recovery_home")

    env = types.SimpleNamespace(holding_payload=True)
    runner_module._safe_retreat(types.SimpleNamespace(api=_PayloadApi(), env=env))
    assert calls == ["recovery_home"]


def test_safe_retreat_releases_when_payload_is_reported_empty():
    calls: list[str] = []

    class _ReportedEmptyApi:
        def open_gripper(self):
            calls.append("open")

        def recovery_home(self):
            calls.append("recovery_home")

    env = types.SimpleNamespace(holding_payload=False)
    runner_module._safe_retreat(types.SimpleNamespace(api=_ReportedEmptyApi(), env=env))
    assert calls == ["open", "recovery_home"]


def test_runner_does_not_repeat_recovery_managed_by_rails():
    api = _FakeApi({})
    steps = parse_sequence(
        [{"op": "goto_xyzr", "params": {"x": 1.0, "y": 2.0, "z": 3.0}}],
        allowed_ops={"goto_xyzr"},
        special_ops=frozenset(),
    )

    def managed_failure(_op, _params):
        return {"ok": False, "reason": "rail-managed failure", "recovery_managed": True}

    result = run_sequence(_session(api), steps, executor=managed_failure)

    assert result["ok"] is False
    assert api.calls == []


def test_servo_binding_respects_empty_effective_capabilities():
    api = _EyeToHandApi({})
    api.env = _EyeToHandEnv(api)
    api.env.effective_capabilities = frozenset()
    with pytest.raises(RuntimeError, match="motion.servo"):
        ServoBinding(types.SimpleNamespace(api=api, env=api.env))


def test_servo_binding_applies_safety_rail_policy_before_dispatch():
    api = _EyeToHandApi({})
    api.env = _EyeToHandEnv(api)
    binding = ServoBinding(types.SimpleNamespace(api=api, env=api.env))

    with pytest.raises(ValueError, match="below z_floor"):
        binding.servo_to({"x": 0.0, "y": 0.0, "z": 5.0, "rz": 0.0})
    assert api.pose["z"] == 100.0


def test_servo_binding_dispatches_after_safety_passes():
    api = _EyeToHandApi({})
    api.env = _EyeToHandEnv(api)
    binding = ServoBinding(types.SimpleNamespace(api=api, env=api.env))

    binding.servo_to({"x": 10.0, "y": 20.0, "z": 80.0, "rz": 12.0})

    assert api.pose == {"x": 10.0, "y": 20.0, "z": 80.0, "rx": 180.0, "ry": 0.0, "rz": 12.0}


def test_servo_binding_logs_each_tick_only_for_opted_in_adapter(caplog):
    api = _EyeToHandApi({})
    api.servo_log_ticks = True
    api.env = _EyeToHandEnv(api)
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


def test_runner_literal_offset_still_resolves():
    # No named constants exist, but a literal numeric offset in an expression
    # still evaluates — so a skill that DOES want a small clearance can write one.
    api = _FakeApi(_GRASP_OBJ)
    raw = [
        {"op": "get_grasp_info_simple", "params": {"object_name": "box"}, "bind": "b"},
        {"op": "goto_xyzr", "params": {"x": "b.x", "y": "b.y", "z": "b.grasp_z + 30"}},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops=frozenset())
    res = run_sequence(_session(api), steps, action_index=_index(api))
    assert res["ok"] is True
    assert ("goto", 250.0, 90.0, 80.0) in api.calls  # 50 + 30 literal


def test_runner_is_task_agnostic_position_only():
    # A detection with NO grasp_z/place_z — a generic "go to the object" task.
    api = _FakeApi({"thing": {"ok": True, "position": [100.0, 0.0, 30.0], "score": 0.8}})
    raw = [
        {"op": "get_grasp_info_simple", "params": {"object_name": "thing"}, "bind": "t"},
        {"op": "goto_xyzr", "params": {"x": "t.position[0]", "y": "t.position[1]", "z": "t.z"}},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops=frozenset())
    res = run_sequence(_session(api), steps, action_index=_index(api))
    assert res["ok"] is True
    assert ("goto", 100.0, 0.0, 30.0) in api.calls  # straight to detected z


def test_runner_stops_and_retreats_on_failure():
    api = _FakeApi(_GRASP_OBJ, fail_goto_at=1)  # first goto raises
    raw = [
        {"op": "get_grasp_info_simple", "params": {"object_name": "box"}, "bind": "b"},
        {"op": "goto_xyzr", "params": {"x": "b.x", "y": "b.y", "z": "b.grasp_z"}},
        {"op": "close_gripper"},  # must NOT run after the failure
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops=frozenset())
    res = run_sequence(_session(api), steps, action_index=_index(api))

    assert res["ok"] is False
    assert res["steps"][-1]["op"] == "goto_xyzr" and not res["steps"][-1]["ok"]
    assert "EXCEEDS_LIMIT" in res["steps"][-1]["reason"]
    assert ("close",) not in api.calls  # stopped before close
    assert ("home",) in api.calls  # best-effort safe retreat ran


def test_runner_reports_unknown_op_on_robot():
    api = _FakeApi(_GRASP_OBJ)
    # 'wave' is allowed by schema (vocab) but not in the runtime action_index.
    steps = parse_sequence([{"op": "wave"}], allowed_ops={"wave"}, special_ops=frozenset())
    res = run_sequence(_session(api), steps, action_index=_index(api))
    assert res["ok"] is False and "not available" in res["steps"][-1]["reason"]


@pytest.mark.parametrize(
    ("flags", "recover"),
    [
        ({}, False),
        ({"dispatched": False}, False),
        ({"dispatched": True}, True),
        ({"dispatched": True, "skip_recovery": True}, False),
        ({"dispatched": True, "stop_confirmation": "unknown"}, False),
        ({"dispatched": True, "recovery_managed": True}, False),
    ],
)
@pytest.mark.parametrize("loop", [False, True])
def test_legacy_executor_cannot_hide_failed_action(flags, recover, loop):
    api = _FakeApi({})
    step = LoopStep("get_grasp_info_simple", {"object_name": "box"}) if loop else ActionStep("goto_xyzr")

    def execute(op, params):
        assert op == ("get_grasp_info_simple" if loop else "goto_xyzr")
        return {"ok": True, "dispatched": True, "result": {"ok": False, "reason": "failed move", **flags}}

    result = run_sequence(_session(api), [step, ActionStep("close_gripper")], executor=execute)
    assert not result["ok"] and result["steps_done"] == 1
    assert "failed move" in result["steps"][0]["reason"]
    assert api.calls == ([("open",), ("home",)] if recover else [])


def test_runner_missing_detection_fails_cleanly():
    api = _FakeApi(_GRASP_OBJ)
    raw = [
        {"op": "get_grasp_info_simple", "params": {"object_name": "ghost"}, "bind": "g"},
        {"op": "goto_xyzr", "params": {"x": "g.x", "y": "g.y", "z": "g.z"}},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops=frozenset())
    res = run_sequence(_session(api), steps, action_index=_index(api))
    # detection returns ok=False → not bound → the goto referencing g.x fails clean
    assert res["ok"] is False


def test_runner_aborts_at_bind_step_when_detection_ran_but_returned_not_ok():
    # Mimics the REAL ability executor: the tool RAN (executor ok=True) but the
    # detection RESULT is ok=False (e.g. no valid depth at the target). Must abort
    # AT the detection step with the real cause — not skip the bind and let a later
    # goto reach the driver with an unresolved "<bind>.field" string.
    api = _FakeApi(_GRASP_OBJ)

    def executor(op, params):
        assert op == "get_grasp_info_simple", f"goto must not run after a failed detection, got {op!r}"
        return {"ok": True, "result": {"ok": False, "reason": "no_depth"}}

    raw = [
        {"op": "get_grasp_info_simple", "params": {"object_name": "white box"}, "bind": "w"},
        {"op": "goto_xyzr", "params": {"x": "w.position[0]", "y": "w.position[1]", "z": "w.place_z"}},
    ]
    steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops=frozenset())
    res = run_sequence(_session(api), steps, executor=executor)

    assert res["ok"] is False
    failed = res["steps"][-1]
    assert failed["op"] == "get_grasp_info_simple" and not failed["ok"]
    assert "white box" in failed["reason"] and "no_depth" in failed["reason"]
    assert api.calls == []  # no motion was dispatched by the failed detection


class TestFailedStepCarriesErrorCode:
    """A failed step records the machine code next to the human reason, so the GUI
    looks the cause up instead of re-deriving it by grepping the text."""

    def test_detection_reason_becomes_the_step_code(self):
        api = _FakeApi(_GRASP_OBJ)

        def executor(op, params):
            del op, params
            return {"ok": True, "result": {"ok": False, "reason": "no_valid_depth"}}

        raw = [{"op": "get_grasp_info_simple", "params": {"object_name": "white box"}, "bind": "w"}]
        steps = parse_sequence(raw, allowed_ops=set(_index(api)), special_ops=frozenset())
        res = run_sequence(_session(api), steps, executor=executor)

        assert res["steps"][-1]["error_code"] == "no_valid_depth"

    def test_executor_code_survives_the_step_boundary(self):
        api = _FakeApi(_GRASP_OBJ)

        def executor(op, params):
            del op, params
            return {"ok": False, "reason": "SafetyRail: refusing goto_xyzr", "error_code": "safety_rejected"}

        steps = parse_sequence([{"op": "home"}], allowed_ops=set(_index(api)), special_ops=frozenset())
        res = run_sequence(_session(api), steps, executor=executor)

        assert res["steps"][-1]["error_code"] == "safety_rejected"

    def test_step_without_a_code_reports_an_empty_one(self):
        api = _FakeApi(_GRASP_OBJ)

        def executor(op, params):
            del op, params
            return {"ok": False, "reason": "RuntimeError: something else"}

        steps = parse_sequence([{"op": "home"}], allowed_ops=set(_index(api)), special_ops=frozenset())
        res = run_sequence(_session(api), steps, executor=executor)

        assert res["steps"][-1]["error_code"] == ""

    def test_servo_failure_keeps_the_dispatch_code(self):
        # ServoResult already carries the typed rejection raised at dispatch; the
        # runner must not drop it when it turns the phase into a step failure.
        res = ServoResult(False, "stopped", 3, 0.5, None, None, "refused", "safety_rejected")
        err = runner_module._servo_failure("track_grasp descend", res)
        assert error_code(err) == "safety_rejected"
        assert "track_grasp descend failed: stopped: refused" in str(err)


class TestTrackMissError:
    """A track op that never saw its target must report a dead camera as
    no_camera (not a generic "not detected" that mis-advises about placement)."""

    def test_reports_no_camera_when_frame_missing(self):
        api = types.SimpleNamespace(
            get_grasp_info_simple=lambda name: {"ok": False, "reason": "no_camera", "object": name}
        )
        session = types.SimpleNamespace(api=api)
        err = runner_module._track_miss_error(session, "banana")
        assert "no_camera" in str(err)
        assert error_code(err) == "no_camera"

    def test_miss_without_camera_evidence_codes_as_no_detection(self):
        api = types.SimpleNamespace(get_grasp_info_simple=lambda name: {"ok": False, "reason": "no_detection"})
        err = runner_module._track_miss_error(types.SimpleNamespace(api=api), "banana")
        assert error_code(err) == "no_detection"

    def test_plain_not_detected_when_object_absent(self):
        api = types.SimpleNamespace(get_grasp_info_simple=lambda name: {"ok": False, "reason": "no_detection"})
        session = types.SimpleNamespace(api=api)
        err = runner_module._track_miss_error(session, "banana")
        assert "no_camera" not in str(err)
        assert "not detected" in str(err)

    def test_falls_back_when_probe_raises(self):
        def boom(_name):
            raise RuntimeError("detector down")

        session = types.SimpleNamespace(api=types.SimpleNamespace(get_grasp_info_simple=boom))
        err = runner_module._track_miss_error(session, "banana")
        assert "no_camera" not in str(err)
        assert "not detected" in str(err)


def test_unmeasured_close_cannot_continue_to_lift():
    class UnmeasuredApi(_FakeApi):
        def close_gripper(self):
            self.calls.append(("close",))
            return {"ok": True, "state": "closed"}

    api = UnmeasuredApi({})
    steps = [ActionStep(op="close_gripper", params={}), ActionStep(op="goto_xyzr", params={"x": 100, "y": 0, "z": 200})]
    result = run_sequence(_session(api), steps, action_index=_index(api), recovery_enabled=False)
    assert result["ok"] is False
    assert result["steps_done"] == 1
    assert "grasp_confirmation_unknown" in result["steps"][0]["reason"]
    assert result["steps"][0]["error_code"] == "grasp_unconfirmed"
    assert api.calls == [("close",)]


def test_declared_trust_lets_an_unmeasured_close_proceed():
    class TrustedApi(_FakeApi):
        # The body declares it has no measured channel: command success is its evidence.
        trust_command_grasp = True

        def close_gripper(self):
            self.calls.append(("close",))
            return {"ok": True, "state": "closed"}

    api = TrustedApi({})
    steps = [ActionStep(op="close_gripper", params={}), ActionStep(op="goto_xyzr", params={"x": 100, "y": 0, "z": 200})]
    result = run_sequence(_session(api), steps, action_index=_index(api), recovery_enabled=False)
    assert result["ok"] is True
    assert result["steps_done"] == 2
