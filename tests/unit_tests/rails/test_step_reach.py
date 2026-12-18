# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""StepReachRail: one motion call may not sweep the tip across the bench.

The rail is the conversation-only guard for targets computed from a sentence rather
than taught into a fixture. These tests pin the three things that decide whether it
protects or strangles a turn: which tools it judges, what it reads as "current", and
that a rejection actually aborts the tool call.
"""

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from jiuwensymbiosis.agent.abstractions import AbortError
from jiuwensymbiosis.api.actions import ACTIONS, implements
from jiuwensymbiosis.errors import SafetyViolationError
from jiuwensymbiosis.rails.step_reach import DEFAULT_MAX_STEP_MM, RAIL_NAME, StepReachRail
from tests.helpers import FakeCtx, RecordingRailSink


def _implemented(spec):
    """``spec`` as a body method: ``@implements`` pins its tags where the tools and the rails find them."""

    def action(self, **_params):
        return {"ok": True}

    return implements(spec)(action)


class _PoseReading:
    def __init__(self, pose):
        self._pose = pose

    def get_pose(self):
        if isinstance(self._pose, Exception):
            raise self._pose
        return self._pose


# A body implementing the shared vocabulary, whose pose reads as ``pose`` (an exception is raised).
_Api = type("_Api", (_PoseReading,), {name: _implemented(spec) for name, spec in ACTIONS.items() if name != "get_pose"})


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


def test_a_refused_move_split_into_shorter_moves_is_refused_until_the_next_invocation():
    """The cap judges each call alone, so after a refusal no call that moves runs until the next sentence.

    Reads stay allowed (the model may still look and explain); a new invocation clears the refusal.
    """
    rail = _rail(max_step_mm=350.0)
    with pytest.raises(AbortError):
        _call(rail, "goto_xyzr", {"x": 800.0, "y": 0.0, "z": 0.0})

    for tool_name, tool_args in [
        ("goto_xyzr", {"x": 300.0, "y": 0.0, "z": 0.0}),
        ("move_direction", {"direction": "x+", "distance_mm": 100.0}),
        ("robot_control", {"action": "goto_xyzr", "params": {"x": 300.0, "y": 0.0, "z": 0.0}}),
        ("move_joint", {"q": [0.0] * 6}),
        ("close_gripper", {}),
    ]:
        with pytest.raises(AbortError) as caught:
            _call(rail, tool_name, tool_args)
        assert isinstance(caught.value.cause, SafetyViolationError), tool_name
    _call(rail, "get_pose", {})

    asyncio.run(rail.before_invoke(FakeCtx()))
    _call(rail, "goto_xyzr", {"x": 300.0, "y": 0.0, "z": 0.0})


def test_perception_and_reads_stay_allowed_after_a_refusal():
    """The model may still look and explain after a refused move: only calls that move are latched."""
    rail = _rail(max_step_mm=350.0)
    with pytest.raises(AbortError):
        _call(rail, "goto_xyzr", {"x": 800.0, "y": 0.0, "z": 0.0})

    for tool_name in (
        "locate_target",
        "locate_for_grasp",
        "locate_for_place",
        "analyze_scene",
        "search_target",
        "get_grasp_info_simple",
        "pixel_to_base_xyz",
        "get_image",
        "get_pose",
        "get_joint_positions",
    ):
        _call(rail, tool_name, {})
        _call(rail, "robot_control", {"action": tool_name, "params": {}})


@pytest.mark.parametrize("params", [None, "", 0, []])
def test_after_a_refusal_a_dispatched_move_with_no_params_is_refused(params):
    """``RobotControlTool`` runs ``open_gripper`` with ``params or {}``; a null payload must not slip past the latch."""
    rail = _rail(max_step_mm=350.0)
    with pytest.raises(AbortError):
        _call(rail, "goto_xyzr", {"x": 800.0, "y": 0.0, "z": 0.0})

    with pytest.raises(AbortError):
        _call(rail, "robot_control", {"action": "open_gripper", "params": params})
    _call(rail, "robot_control", {"action": "get_pose", "params": params})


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


# Every page that states the conversation's default step cap.
_DOCS_STATING_THE_DEFAULT_CAP = (
    "AGENTS.md",
    "docs/en/how-to/configure-gui.md",
    "docs/zh/how-to/configure-gui.md",
    "docs/en/reference/agent-config.md",
    "docs/zh/reference/agent-config.md",
    "docs/en/reference/feature-matrix.md",
    "docs/zh/reference/feature-matrix.md",
    "docs/en/explanation/architecture.md",
    "docs/zh/explanation/architecture.md",
)
# Where a sentence or clause ends: after "." / ";" / ":" and a space (not inside ``step_reach.py`` or 0.5), at a
# Chinese full stop or semicolon, a table cell border or a line end.
_CLAUSE_END = re.compile(r"(?<=[.;:])\s+|[。；|\n]")
_NAMES_THE_CAP = ("chat_max_step_mm", "StepReachRail")
_SAYS_DEFAULT = re.compile(r"default|默认", re.IGNORECASE)
# The ways the pages write the default; a clause naming the cap that says "default" otherwise is not read.
_STATED_DEFAULT = re.compile(r"默认 ?(\d+(?:\.\d+)?)|\bdefault (\d+(?:\.\d+)?)|(\d+(?:\.\d+)?) ?mm by default")


@pytest.mark.parametrize("page", _DOCS_STATING_THE_DEFAULT_CAP)
def test_the_documented_default_cap_is_the_rail_s_default(page):
    """Each page states, in the one clause that names the cap (its setting or its rail) together with a default,
    the cap the workbench uses when it sets none. Changing the constant or one page alone fails, and so does a page
    that no longer states it, or states it in words this test cannot read; a default stated in another clause of
    the same line is not mistaken for it."""
    text = (Path(__file__).resolve().parents[3] / page).read_text(encoding="utf-8")
    clauses = [
        clause
        for clause in _CLAUSE_END.split(text)
        if any(name in clause for name in _NAMES_THE_CAP) and _SAYS_DEFAULT.search(clause)
    ]
    stated = [
        float(next(group for group in found.groups() if group))
        for clause in clauses
        for found in _STATED_DEFAULT.finditer(clause)
    ]

    assert len(clauses) == 1 and stated == [DEFAULT_MAX_STEP_MM], (page, clauses, stated)
