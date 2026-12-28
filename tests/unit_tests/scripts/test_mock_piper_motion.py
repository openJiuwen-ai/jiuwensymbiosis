# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Core tool dispatch and bound signature checks using the Piper mock session."""

import ast
from argparse import Namespace
from unittest.mock import Mock, call

import pytest

from examples import run_task
from jiuwensymbiosis.agent import run_robot_task
from jiuwensymbiosis.tools.builder import build_robot_tools
from tests.mocks.scripted_agent import MOVE, Script


@pytest.fixture
def piper():
    with run_task._build_session(Namespace(mock=True, robot="piper"), {}) as session:
        yield session


def test_home_two_moves_then_pose_in_next_turns(piper, tmp_path):
    first = dict(MOVE, r=30)
    lift = dict(MOVE, z=200)
    script = Script(tmp_path, ("home", {}), ("goto_xyzr", first), ("goto_xyzr", lift), ("get_pose", {}))
    assert run_robot_task(piper, "test", script.config)["output"] == "done"

    expected = [piper.env.home_pose, first, {**lift, "r": 30}]
    assert piper.env._move_log == expected
    assert ast.literal_eval(script.requests[-1][-1]) == expected[-1]


def test_safety_rejection_reaches_next_model_turn(piper, tmp_path):
    script = Script(tmp_path, ("home", {}), ("goto_xyzr", dict(MOVE, z=-1)), ("goto_xyzr", MOVE))
    assert run_robot_task(piper, "test", script.config)["output"] == "done"
    assert "SafetyRail" in script.requests[2][-1]
    assert piper.env._move_log == [piper.env.home_pose, {**MOVE, "r": 0}]


@pytest.mark.parametrize(
    "close_args,open_args", [({}, {}), ({"force_n": 5.0}, {"width_mm": 40.0})], ids=["defaults", "explicit"]
)
def test_standalone_gripper_tools_dispatch_once(piper, tmp_path, monkeypatch, close_args, open_args):
    driver = Mock(wraps=piper.env.set_suction)
    monkeypatch.setattr(piper.env, "set_suction", driver)
    script = Script(tmp_path, ("close_gripper", close_args), ("open_gripper", open_args))
    assert run_robot_task(piper, "test", script.config)["output"] == "done"
    assert driver.call_args_list == [call(True), call(False)]
    assert [ast.literal_eval(turn[-1]) for turn in script.requests[1:]] == [
        {"ok": True, "state": "closed"},
        {"ok": True, "state": "open"},
    ]


async def test_standalone_gripper_rejects_named_effector(piper, monkeypatch):
    driver = Mock(wraps=piper.env.set_suction)
    monkeypatch.setattr(piper.env, "set_suction", driver)
    (tool,) = build_robot_tools(piper.api, env=piper.env, allow={"close_gripper"})
    with pytest.raises(ValueError, match="no named effector"):
        await tool.invoke({"effector": "left"})
    driver.assert_not_called()


def test_move_rejection_still_raises_before_dispatch(piper):
    with pytest.raises(RuntimeError, match="z_min_safe"):
        piper.api.goto_xyzr(200, 0, -1)
    assert piper.env._move_log == []
