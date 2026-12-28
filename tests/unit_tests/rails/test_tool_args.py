# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""coerce_tool_args: rails judge the arguments the executor will actually run."""

from __future__ import annotations

import re
from importlib import metadata

import pytest

from jiuwensymbiosis.agent.abstractions import CORE_BACKEND, AbilityManager
from jiuwensymbiosis.rails.tool_args import coerce_tool_args, dispatched_action

_SAMPLES = [
    '{"x": 1, "y": 2}',
    '{"x": 1, "y": 2',
    '{"action": "goto_xyzr", "params": {"x": 1',
    '{"pose": {"x": 1, "y": [1, 2',
    '  {"x": 1  ',
    '{"label": "a } b", "x": 1',
    '{"label": "quote \\\\" inside", "x": 1',
    '{"label": "unterminated',
    '{"x": 1}}',
    '{"x": [1}',
    "not-json{",
    "[1, 2",
    "",
    "   ",
]


@pytest.mark.skipif(CORE_BACKEND != "python", reason="Compares against Python Core's private argument repair parser")
@pytest.mark.parametrize("raw", _SAMPLES)
def test_matches_the_executor_parser(raw):
    """Drift guard: the rails must read exactly what openjiuwen's executor will run."""
    parse = getattr(AbilityManager, "_parse_tool_arguments_with_repair", None)
    if parse is None:
        # Seen on 0.1.15 and 0.1.17. If a newer release renames or drops it, the rails may no longer
        # read what the executor runs: re-check coerce_tool_args against that release, then update this.
        release = tuple(int(part) for part in re.findall(r"\d+", metadata.version("openjiuwen"))[:3])
        if release >= (0, 1, 15):
            pytest.fail("openjiuwen changed how it parses tool arguments; re-check coerce_tool_args")
        pytest.skip("this openjiuwen version does not repair tool arguments")
    try:
        executed, _repaired = parse(raw)
    except ValueError:
        executed = None  # the executor refuses to run it
    expected = executed if isinstance(executed, dict) else {}
    assert coerce_tool_args(raw) == expected


def test_arguments_cut_short_are_read_with_their_brackets_closed():
    assert coerce_tool_args('{"action": "goto_xyzr", "params": {"x": 900') == {
        "action": "goto_xyzr",
        "params": {"x": 900},
    }


@pytest.mark.parametrize("value", [None, "", "[1, 2]", '"text"', "not-json{", '{"a": "open', 42])
def test_anything_that_is_not_an_object_becomes_empty(value):
    assert coerce_tool_args(value) == {}


def test_deep_nesting_never_raises():
    assert coerce_tool_args("[" * 100_000) == {}


_CALLS: list[tuple[object, object]] = [
    ("open_gripper", params) for params in (None, "", 0, [], {}, {"width_mm": 40}, "not an object", ["x"], 5)
]
_CALLS += [(action, {}) for action in (None, "", 5, ["open_gripper"])]


@pytest.mark.parametrize(("action", "params"), _CALLS)
async def test_a_dispatch_is_read_as_the_tool_runs_it(action, params):
    """The rails judge a ``robot_control`` call as what ``RobotControlTool`` runs: the named action with those
    params, or nothing at all while it stays the ``robot_control`` call (the tool refuses it)."""
    from jiuwensymbiosis.api.actions import OPEN_GRIPPER, implements
    from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool

    class _Api:
        capabilities = frozenset({"grasp.parallel"})

        def __init__(self):
            self.ran: list[dict] = []

        @implements(OPEN_GRIPPER)
        def open_gripper(self, **params):
            self.ran.append(params)
            return {"ok": True}

    api = _Api()
    args = {"action": action, "params": params}

    name, judged = dispatched_action("robot_control", args)
    output = await RobotControlTool(api).invoke(args)

    if name == "robot_control":
        assert judged == args and api.ran == [] and output.success is False
    else:
        assert name == "open_gripper" and api.ran == [judged]
