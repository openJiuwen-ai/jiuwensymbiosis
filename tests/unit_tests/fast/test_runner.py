# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Fast sequence dispatch, recovery and guarded loop termination."""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.fast import runner as runner_module
from jiuwensymbiosis.agent.fast.realtime.servo import ServoResult
from jiuwensymbiosis.agent.fast.runner import run_sequence
from jiuwensymbiosis.agent.fast.sequence import TRACK_DETECT, ActionStep, LoopStep, parse_sequence
from jiuwensymbiosis.api.actions import GET_GRASP_INFO_SIMPLE, implements
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.errors import error_code
from jiuwensymbiosis.tools.robot_control_tool import record_action
from tests.unit_tests.fast.runner_helpers import _GRASP_OBJ, _FakeApi, _index, _session


@pytest.mark.parametrize("enabled", [False, True])
def test_recovery_switch_controls_runner_owned_failure(enabled):
    api = _FakeApi({}, fail_goto_at=1)
    steps = parse_sequence([{"op": "goto_xyzr", "params": {"x": 0, "y": 0, "z": 10}}], allowed_ops={"goto_xyzr"})
    result = run_sequence(_session(api), steps, action_index={"goto_xyzr": api.goto_xyzr}, recovery_enabled=enabled)
    assert not result["ok"]
    assert (("home",) in api.calls) is enabled
    assert (("open",) in api.calls) is enabled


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


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        (None, ["open", "recovery_home"]),
        (types.SimpleNamespace(holding_payload=True), ["recovery_home"]),
        (types.SimpleNamespace(holding_payload=False), ["open", "recovery_home"]),
    ],
    ids=["unknown", "held", "empty"],
)
def test_safe_retreat_selects_release_and_payload_aware_home(env, expected):
    calls = []
    api = types.SimpleNamespace(
        open_gripper=lambda: calls.append("open"),
        recovery_home=lambda: calls.append("recovery_home"),
        home=lambda: calls.append("home"),
    )
    runner_module._safe_retreat(types.SimpleNamespace(api=api, env=env))
    assert calls == expected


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
    assert ("home",) in api.calls  # safe retreat ran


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

    @pytest.mark.parametrize(
        ("failure", "expected"),
        [
            (
                {"ok": False, "reason": "SafetyRail: refusing goto_xyzr", "error_code": "safety_rejected"},
                "safety_rejected",
            ),
            ({"ok": False, "reason": "RuntimeError: something else"}, ""),
        ],
        ids=["typed-failure", "untyped-failure"],
    )
    def test_step_preserves_executor_code(self, failure, expected):
        api = _FakeApi(_GRASP_OBJ)
        steps = parse_sequence([{"op": "home"}], allowed_ops=set(_index(api)), special_ops=frozenset())
        result = run_sequence(_session(api), steps, executor=lambda op, params: failure)
        assert result["steps"][-1]["error_code"] == expected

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
        err = runner_module._track_miss_error(_session(api), "banana")
        assert error_code(err) == "no_detection"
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


_ALLOWED = {"locate_for_grasp", "dual_arm_grasp", "dual_arm_place"}


@pytest.mark.parametrize("outcome", ["exception", "failure", "empty", "success"])
def test_loop_cancellation_wins_over_detection_outcome(outcome):
    token = CancelToken()
    motions = []
    session = SimpleNamespace(
        api=SimpleNamespace(home=lambda: motions.append("home"), open_gripper=lambda: motions.append("release")),
        env=SimpleNamespace(holding_payload=False),
        cancel_token=token,
    )

    def detect(*args):
        token.set()
        if outcome == "exception":
            raise RuntimeError("interrupted detection")
        if outcome == "failure":
            return {"ok": False, "result": {"ok": False, "error_code": "inference_timeout"}}
        if outcome == "empty":
            return {"ok": True, "result": {"ok": False, "reason": "no_detection"}}
        return {"ok": True, "result": {"ok": True, "center_mm": [100.0, 0.0, 300.0]}}

    with pytest.raises(RunCancelled):
        run_sequence(session, parse_sequence(_loop_seq(), allowed_ops=_ALLOWED), executor=detect)
    assert motions == []


def _loop_seq():
    return [
        {
            "loop": {
                "detect": {"op": "locate_for_grasp", "params": {"object_name": "box"}},
                "bind": "t",
                "body": [{"op": "dual_arm_grasp", "params": {}}, {"op": "dual_arm_place", "params": {}}],
            }
        }
    ]


def test_parse_loop():
    steps = parse_sequence(_loop_seq(), allowed_ops=_ALLOWED)
    assert len(steps) == 1
    loop = steps[0]
    assert isinstance(loop, LoopStep)
    assert loop.detect_op == "locate_for_grasp"
    assert loop.bind == "t"
    assert len(loop.body) == 2


def _executor_for(n_targets, calls):
    def executor(op, params):
        if op == "locate_for_grasp":
            k = calls["detect"]
            calls["detect"] += 1
            if k < n_targets:
                return {"ok": True, "result": {"ok": True, "center_mm": [500.0 + k, 0.0, 300.0]}}
            return {"ok": True, "result": {"ok": False, "reason": "no_detection"}}
        if op == "dual_arm_grasp":
            calls["grasp"] += 1
            return {"ok": True, "result": {"ok": True}}
        if op == "dual_arm_place":
            calls["place"] += 1
            return {"ok": True, "result": {"ok": True}}
        return {"ok": True, "result": {"ok": True}}

    return executor


def _run(n_targets):
    calls = {"detect": 0, "grasp": 0, "place": 0}
    steps = parse_sequence(_loop_seq(), allowed_ops=_ALLOWED)
    session = SimpleNamespace(api=SimpleNamespace(home=lambda: None))
    res = run_sequence(session, steps, executor=_executor_for(n_targets, calls))
    return res, calls


@pytest.mark.parametrize("count", [3, 1, 0], ids=["three", "one", "empty"])
def test_loop_stops_on_first_empty_detection(count):
    result, calls = _run(count)
    assert result["ok"]
    assert calls == {"detect": count + 1, "grasp": count, "place": count}


def test_service_failure_cannot_terminate_as_scene_clear():
    steps = parse_sequence(_loop_seq(), allowed_ops=_ALLOWED)
    session = SimpleNamespace(api=SimpleNamespace(home=lambda: None))
    result = run_sequence(
        session,
        steps,
        executor=lambda op, params: {
            "ok": True,
            "result": {"ok": False, "reason": "detector_unavailable", "error_code": "inference_timeout"},
        },
    )
    assert result["ok"] is False
    assert result["steps"][-1]["error_code"] == "inference_timeout"


def test_direct_executor_normal_empty_detection_terminates():
    steps = parse_sequence(_loop_seq(), allowed_ops=_ALLOWED)
    session = SimpleNamespace(api=SimpleNamespace(home=lambda: None))
    # Both real executor implementations mirror result.ok at the outer level.
    result = run_sequence(
        session, steps, executor=lambda op, params: {"ok": False, "result": {"ok": False, "reason": "no_detection"}}
    )
    assert result["ok"]
    assert result["steps"][-1]["result"]["terminated"] == "no_more_target"
