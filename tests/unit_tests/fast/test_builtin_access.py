# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Built-in open_access / close_access, not a fixture-only flag.

A target behind a drawer has to be opened before it is grasped when the body
actually offers the action. A body whose index has no opener keeps the existing
fallback: weak "not seen" evidence does not reject the only plan it can run.
"""

from __future__ import annotations

import pytest

from jiuwensymbiosis.agent.fast.sequence import SequenceError, parse_sequence
from jiuwensymbiosis.api.actions import (
    CLOSE_ACCESS,
    CLOSE_GRIPPER,
    OPEN_ACCESS,
    OPEN_GRIPPER,
    ActionSpec,
    implements,
    planner_vocabulary,
)
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.env.base import BaseRobotEnv, RobotObservation
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.tools.robot_control_tool import _build_action_index
from tests.mocks.mock_api import MockApi


class _Env(BaseRobotEnv):
    capabilities = frozenset({"vision.detection", "grasp.parallel", "manipulation.access"})
    name = "access-fake"

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def home(self) -> None: ...

    def get_observation(self) -> RobotObservation:
        return RobotObservation(pose={}, joints=[])


class _Api(BaseRobotApi):
    @implements(OPEN_ACCESS)
    def open_access(self, object_name: str) -> dict:
        return {"ok": True, "object_name": object_name, "state": "open"}

    @implements(CLOSE_ACCESS)
    def close_access(self, object_name: str) -> dict:
        return {"ok": True, "object_name": object_name, "state": "closed"}

    @implements(OPEN_GRIPPER)
    def open_gripper(self, width_mm: float = 80.0, effector: str | None = None) -> dict:
        del width_mm, effector
        return {"ok": True, "state": "open"}

    @implements(CLOSE_GRIPPER)
    def close_gripper(self, force_n: float | None = None, effector: str | None = None) -> dict:
        del force_n, effector
        return {"ok": True, "state": "closed"}

    @implements(
        ActionSpec(
            name="locate_enclosed",
            description="Measure a thing that may sit inside a container.",
            capability="vision.detection",
            params=("object_name", "reference", "relation"),
        )
    )
    def locate_enclosed(
        self,
        object_name: str,
        reference: str | None = None,
        relation: str = "on",
    ) -> dict:
        del object_name, reference, relation
        return {"ok": True}


def _index():
    return _build_action_index(_Api(_Env()), planner_only=True)


def _parse(seq, index, **kwargs):
    return parse_sequence(seq, allowed_ops=index, initial_state=["payload.clear"], **kwargs)


def _reach_cup():
    return [
        {"op": "locate_enclosed", "params": {"object_name": "cup", "reference": "drawer", "relation": "in"}},
        {"op": "close_gripper"},
    ]


def test_planner_sees_access_actions_only_with_the_capability():
    visible = planner_vocabulary(["manipulation.access"])
    assert visible["open_access"].opens_access is True
    assert visible["close_access"].closes_access is True
    assert visible["open_access"].invalidates_locations is False
    hidden = planner_vocabulary(["grasp.parallel"])
    assert "open_access" not in hidden
    assert "close_access" not in hidden


def test_mock_declares_and_latches_access():
    api = MockApi(MockArmEnv())
    assert "manipulation.access" in api.capabilities
    assert "manipulation.access" in MockArmEnv.capabilities
    index = _build_action_index(api, api.env, planner_only=True)
    assert index["open_access"].__tool_meta__.opens_access is True
    assert index["close_access"].__tool_meta__.closes_access is True

    opened = api.open_access("drawer")
    assert opened["state"] == "open"
    assert api.access_open["drawer"] is True
    closed = api.close_access("drawer")
    assert closed["state"] == "closed"
    assert api.access_open["drawer"] is False


def test_opening_first_lets_a_blocked_grasp_through():
    index = _index()
    steps = _parse(
        [{"op": "open_access", "params": {"object_name": "drawer"}}, *_reach_cup()],
        index,
        blocked_access={"cup": "drawer"},
    )
    assert [step.op for step in steps] == ["open_access", "locate_enclosed", "close_gripper"]


def test_grasping_before_open_is_rejected():
    index = _index()
    with pytest.raises(SequenceError, match="only clears"):
        _parse(
            [
                *_reach_cup(),
                {"op": "open_access", "params": {"object_name": "drawer"}},
            ],
            index,
        )


def test_perception_block_rejects_when_the_body_can_open():
    index = _index()
    with pytest.raises(SequenceError, match="in the way"):
        _parse(_reach_cup(), index, blocked_access={"cup": "drawer"})


def test_without_an_opener_the_existing_fallback_still_allows_the_reach():
    index = {name: fn for name, fn in _index().items() if name not in {"open_access", "close_access"}}
    assert "open_access" not in index
    with pytest.raises(SequenceError, match="未知|unknown"):
        _parse([{"op": "open_access", "params": {"object_name": "drawer"}}], index)
    steps = _parse(_reach_cup(), index, blocked_access={"cup": "drawer"})
    assert [step.op for step in steps] == ["locate_enclosed", "close_gripper"]


def test_closing_then_reaching_is_rejected_and_release_before_close_is_accepted():
    index = _index()
    with pytest.raises(SequenceError, match="closed again"):
        _parse(
            [
                {"op": "open_access", "params": {"object_name": "drawer"}},
                {"op": "close_access", "params": {"object_name": "drawer"}},
                *_reach_cup(),
            ],
            index,
        )
    steps = _parse(
        [
            {"op": "open_access", "params": {"object_name": "drawer"}},
            *_reach_cup(),
            {"op": "open_gripper"},
            {"op": "close_access", "params": {"object_name": "drawer"}},
        ],
        index,
        blocked_access={"cup": "drawer"},
    )
    assert [step.op for step in steps][-1] == "close_access"
