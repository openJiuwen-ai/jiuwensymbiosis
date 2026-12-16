# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""StepReachRail: one instruction may not sweep the tip across the bench.

The rail is the conversation-only guard for targets computed from a sentence rather
than taught into a fixture. These tests pin the three things that decide whether it
protects or strangles a turn: which tools it judges, what it reads as "current", and
that a rejection actually aborts the tool call.
"""

import asyncio
from types import SimpleNamespace

import pytest
from openjiuwen.core.runner.callback.errors import AbortError

from jiuwensymbiosis.errors import SafetyViolationError
from jiuwensymbiosis.rails.step_reach import DEFAULT_MAX_STEP_MM, RAIL_NAME, StepReachRail
from tests.helpers import FakeCtx, RecordingRailSink


class _Api:
    def __init__(self, pose):
        self._pose = pose

    def get_pose(self):
        if isinstance(self._pose, Exception):
            raise self._pose
        return self._pose


def _rail(pose=None, *, max_step_mm=DEFAULT_MAX_STEP_MM):
    session = SimpleNamespace(api=_Api(pose or {"x": 0.0, "y": 0.0, "z": 0.0}))
    return StepReachRail(session, max_step_mm=max_step_mm)


def _call(rail, tool_name, tool_args):
    asyncio.run(rail.before_tool_call(FakeCtx(tool_name=tool_name, tool_args=tool_args)))


def test_short_absolute_step_passes():
    _call(_rail(), "goto_xyzr", {"x": 100.0, "y": 0.0, "z": 0.0})


def test_long_absolute_step_is_aborted_with_safety_cause():
    rail = _rail(max_step_mm=350.0)
    with pytest.raises(AbortError) as caught:
        _call(rail, "goto_xyzr", {"x": 800.0, "y": 0.0, "z": 0.0})
    # The cause stays a SafetyViolationError (a ValueError) so callers that branch on
    # the type are unaffected by the abort wrapper.
    assert isinstance(caught.value.cause, SafetyViolationError)
    assert isinstance(caught.value.cause, ValueError)


def test_goto_pose_reads_the_nested_pose():
    with pytest.raises(AbortError):
        _call(_rail(), "goto_pose", {"pose": {"x": 0.0, "y": 900.0, "z": 0.0}})


def test_relative_move_uses_its_own_distance():
    _call(_rail(), "move_direction", {"direction": "x", "distance_mm": 50.0})
    with pytest.raises(AbortError):
        _call(_rail(), "move_direction", {"direction": "x", "distance_mm": 5000.0})


def test_negated_overshoot_is_judged_by_magnitude():
    """A flipped sign is exactly the mistake this rail exists for."""
    with pytest.raises(AbortError):
        _call(_rail(), "goto_xyzr", {"x": -800.0, "y": 0.0, "z": 0.0})


def test_unreadable_current_pose_never_blocks_motion():
    """Not judging is the safe default; a failed read must not strangle the turn."""
    _call(_rail(RuntimeError("no pose")), "goto_xyzr", {"x": 9000.0, "y": 0.0, "z": 0.0})
    _call(_rail(SimpleNamespace(x=1.0)), "goto_xyzr", {"x": 9000.0, "y": 0.0, "z": 0.0})


def test_non_motion_tools_are_ignored():
    _call(_rail(), "get_grasp_info_simple", {"object_name": "box"})
    _call(_rail(), "home", {})


def test_robot_control_dispatch_is_unwrapped():
    """``RobotControlTool`` hides the action behind one entry point; rails must see through it."""
    rail = _rail()
    args = {"action": "goto_xyzr", "params": {"x": 0.0, "y": 2000.0, "z": 0.0}}
    with pytest.raises(AbortError):
        _call(rail, "robot_control", args)


def test_missing_distance_is_not_a_rejection():
    _call(_rail(), "move_direction", {"direction": "x"})


_HUGE = "1" + "0" * 400  # a JSON integer beyond float range: float() raises OverflowError


@pytest.mark.parametrize(
    "tool_args",
    [
        '{"direction": "x", "distance_mm": ' + _HUGE + "}",
        '{"direction": "x", "distance_mm": -' + _HUGE + "}",
        '{"direction": "x", "distance_mm": 1e400}',  # parsed as inf
    ],
)
def test_out_of_range_relative_steps_are_rejected_not_waved_through(tool_args):
    with pytest.raises(AbortError):
        _call(_rail(), "move_direction", tool_args)


def test_an_out_of_range_target_coordinate_is_rejected():
    with pytest.raises(AbortError):
        _call(_rail(), "goto_xyzr", '{"x": ' + _HUGE + ', "y": 0, "z": 0}')


@pytest.mark.parametrize(
    ("tool_name", "tool_args"),
    [
        ("goto_xyzr", '{"x": 900, "y": 0, "z": 0'),
        ("robot_control", '{"action": "goto_xyzr", "params": {"x": 900, "y": 0, "z": 0'),
        ("move_direction", '{"direction": "x", "distance_mm": 5000'),
    ],
    ids=["direct", "robot-control", "relative"],
)
def test_arguments_cut_short_are_judged_as_the_executor_repairs_them(tool_name, tool_args):
    """openjiuwen closes the open brackets and runs the call, so the rail must not read it as "no params"."""
    with pytest.raises(AbortError):
        _call(_rail(), tool_name, tool_args)


@pytest.mark.parametrize(
    ("tool_name", "tool_args"),
    [
        ("goto_xyzr", '{"x": NaN, "y": 0, "z": 0}'),
        ("move_direction", '{"direction": "x", "distance_mm": NaN}'),
    ],
)
def test_nan_is_rejected_not_waved_through(tool_name, tool_args):
    """A tool takes NaN as a float; leaving it unjudged would hand the motion a NaN target."""
    with pytest.raises(AbortError):
        _call(_rail(), tool_name, tool_args)


def test_a_pose_whose_fields_cannot_be_read_counts_as_unreadable():
    class _BrokenPose:
        @property
        def x(self):
            raise RuntimeError("stale reading")

    _call(_rail(_BrokenPose()), "goto_xyzr", {"x": 9000.0, "y": 0.0, "z": 0.0})


def test_a_rejection_is_reported_to_the_trace():
    sink = RecordingRailSink()
    rail = StepReachRail(SimpleNamespace(api=_Api({"x": 0.0, "y": 0.0, "z": 0.0})), trace_sink=sink)
    with pytest.raises(AbortError):
        _call(rail, "goto_xyzr", '{"x": 900, "y": 0, "z": 0}')
    assert [(name, kind, ok) for name, kind, _detail, ok in sink.events] == [(RAIL_NAME, "reject", False)]
    assert sink.events[0][2]["tool_name"] == "goto_xyzr"


def test_a_non_finite_current_pose_counts_as_unreadable():
    _call(_rail({"x": float("inf"), "y": 0.0, "z": 0.0}), "goto_xyzr", {"x": 0.0, "y": 0.0, "z": 0.0})


def test_an_unexpected_evaluation_error_rejects_instead_of_letting_the_call_run(monkeypatch):
    """openjiuwen only stops a call on AbortError; any other exception would let it run unchecked."""

    def boom(*_args):
        raise RuntimeError("boom")

    rail = _rail()
    monkeypatch.setattr(rail, "_displacement", boom)
    with pytest.raises(AbortError) as caught:
        _call(rail, "goto_xyzr", {"x": 1.0, "y": 0.0, "z": 0.0})
    assert isinstance(caught.value.cause, SafetyViolationError)


@pytest.mark.parametrize("cap", [0, -1, float("nan"), float("inf"), True, "350", 10**400])
def test_a_cap_that_is_not_a_positive_number_is_refused(cap):
    with pytest.raises(ValueError):
        StepReachRail(SimpleNamespace(api=_Api({"x": 0.0, "y": 0.0, "z": 0.0})), max_step_mm=cap)
