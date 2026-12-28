# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Motion receipts from the Piper mock used by the task CLI."""

import ast
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from examples import run_task
from jiuwensymbiosis._cancel_context import RunCancelled
from jiuwensymbiosis.agent import run_robot_task
from jiuwensymbiosis.tools.builder import build_robot_tools
from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool
from tests.mocks.scripted_agent import MOVE, Script


@pytest.fixture
def piper():
    with run_task._build_session(Namespace(mock=True, robot="piper"), {}) as session:
        yield session


def test_next_model_turn_sees_each_motion_receipt(piper, tmp_path):
    script = Script(tmp_path, ("home", {}), ("goto_xyzr", dict(MOVE, z=-1)), ("goto_xyzr", MOVE))
    assert run_robot_task(piper, "test", script.config)["output"] == "done"
    home, rejected, move = (turn[-1] for turn in script.requests[1:])
    for receipt in (home, move):
        assert "simulated" in receipt and "actual_pose" in receipt
    assert "SafetyRail" in rejected
    assert piper.env._move_log == [piper.env.home_pose, {**MOVE, "r": 0}]


def test_home_two_moves_then_pose_in_next_turns(piper, tmp_path):
    first = dict(MOVE, r=30)
    lift = dict(MOVE, z=200)
    script = Script(tmp_path, ("home", {}), ("goto_xyzr", first), ("goto_xyzr", lift), ("get_pose", {}))
    assert run_robot_task(piper, "test", script.config)["output"] == "done"

    expected = [piper.env.home_pose, first, {**lift, "r": 30}]
    assert piper.env._move_log == expected
    # Check exactly what reached the next model request, including the retained yaw.
    replies = [ast.literal_eval(turn[-1]) for turn in script.requests[1:]]
    assert replies[:-1] == [
        {"ok": True, "goal_reached": True, "evidence": "simulated", "actual_pose": pose} for pose in expected
    ]
    assert replies[-1] == expected[-1]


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


async def test_motion_tools_report_simulated_pose_once_per_command(piper):
    tools = {t.card.name: t for t in build_robot_tools(piper.api, env=piper.env, planner_only=True)}
    first = {"x": 200, "y": 0, "z": 100, "r": 30}
    second = {"x": 200, "y": 0, "z": 200}
    home = await tools["home"].invoke({})
    assert "body.home" in piper.api.memory.self_state
    move = await tools["goto_xyzr"].invoke(first)
    assert "body.home" not in piper.api.memory.self_state
    lift = await tools["goto_xyzr"].invoke(second)

    expected = [piper.env.home_pose, first, {**second, "r": 30}]
    assert piper.env._move_log == expected
    for receipt, pose in zip((home, move, lift), expected, strict=True):
        assert receipt["ok"] is True and receipt["goal_reached"] is True
        assert receipt["evidence"] == "simulated"
        assert receipt["actual_pose"] == pose


@pytest.mark.parametrize("axis", ["z", "r"])
def test_move_reports_mismatch_instead_of_echoing_target(piper, monkeypatch, axis):
    old_pose = piper.env.get_flange_pose()
    monkeypatch.setattr(piper.env, "get_flange_pose", lambda: old_pose)
    target = piper.env.home_pose
    target[axis] += 30
    receipt = piper.api.goto_xyzr(**target)
    assert receipt["ok"] is False and receipt["goal_reached"] is False
    assert receipt["evidence"] == "simulated"
    assert receipt["actual_pose"] == piper.env.home_pose


@pytest.mark.parametrize(
    "sample", [None, RuntimeError("feedback lost"), SimpleNamespace(x=0, y=0, z=float("nan"), r=0)]
)
async def test_unusable_home_feedback_does_not_confirm_home_or_request_recovery(piper, monkeypatch, sample):
    monkeypatch.setattr(piper.env, "get_flange_pose", Mock(side_effect=[sample]))
    output = await RobotControlTool(piper.api, env=piper.env).invoke({"action": "home"})
    receipt = output.data["result"]
    assert receipt["ok"] is False and receipt["goal_reached"] is None
    assert receipt["reason"] == "feedback_unavailable" and receipt["evidence"] == "unknown"
    assert receipt["dispatched"] is True and receipt["skip_recovery"] is True
    assert "actual_pose" not in receipt
    assert "body.home" not in piper.api.memory.self_state
    assert piper.env._move_log == [piper.env.home_pose]


def test_move_rejection_still_raises_before_dispatch(piper):
    with pytest.raises(RuntimeError, match="z_min_safe"):
        piper.api.goto_xyzr(200, 0, -1)
    assert piper.env._move_log == []


def test_cancelled_mock_readback_propagates_after_one_command(piper, monkeypatch):
    monkeypatch.setattr(piper.env, "get_flange_pose", Mock(side_effect=RunCancelled))
    with pytest.raises(RunCancelled):
        piper.api.home()
    assert piper.env._move_log == [piper.env.home_pose]
