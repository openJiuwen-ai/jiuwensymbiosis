# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""MockSuctionEnv is a suction body, not a second gripper on MockArmEnv."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jiuwensymbiosis.api.actions import planner_vocabulary
from jiuwensymbiosis.env.mock import MockArmEnv, MockSuctionEnv
from jiuwensymbiosis.rails.recovery import RecoveryRail, recover_session
from jiuwensymbiosis.tools.builder import build_robot_tools
from jiuwensymbiosis.tools.robot_control_tool import _build_action_index
from tests.helpers import FakeCtx
from tests.mocks.mock_api import MockApi, MockSuctionApi


def _suction_pair():
    env = MockSuctionEnv()
    return env, MockSuctionApi(env)


class TestSuctionBodyIsSeparate:
    def test_class_capabilities_do_not_overlap_on_the_end_effector(self):
        assert "grasp.suction" in MockSuctionEnv.capabilities
        assert "grasp.parallel" not in MockSuctionEnv.capabilities
        assert "grasp.parallel" in MockArmEnv.capabilities
        assert "grasp.suction" not in MockArmEnv.capabilities

    def test_gripper_mock_planner_still_sees_jaws_only(self):
        env = MockArmEnv()
        api = MockApi(env)
        index = _build_action_index(api, planner_only=True)
        names = {tool.card.name for tool in build_robot_tools(api, env=env, planner_only=True)}
        assert "close_gripper" in index
        assert "open_gripper" in index
        assert "activate_suction" not in index
        assert "deactivate_suction" not in index
        assert names == set(index)
        assert "activate_suction" not in planner_vocabulary(env.capabilities)
        # Existing gripper mock still drives the in-memory cup flag directly.
        api.close_gripper()
        assert env._suction is True
        api.open_gripper()
        assert env._suction is False


class TestSuctionPlanner:
    def test_planner_sees_and_calls_both_suction_actions(self):
        env, api = _suction_pair()
        index = _build_action_index(api, planner_only=True)
        vocab = planner_vocabulary(env.capabilities)
        assert {"activate_suction", "deactivate_suction"} <= set(index)
        assert {"activate_suction", "deactivate_suction"} <= set(vocab)
        assert "close_gripper" not in index
        assert "open_gripper" not in index
        assert "grasp.suction" in api.capabilities
        assert "grasp.parallel" not in api.capabilities

        turned_on = index["activate_suction"]()
        assert turned_on == {"ok": True, "state": "on"}
        assert env._suction is True
        turned_off = index["deactivate_suction"]()
        assert turned_off == {"ok": True, "state": "off"}
        assert env._suction is False

        tool_names = {tool.card.name for tool in build_robot_tools(api, env=env, planner_only=True)}
        assert {"activate_suction", "deactivate_suction"} <= tool_names
        assert "close_gripper" not in tool_names

    def test_set_end_effector_toggles_suction_flag(self):
        env = MockSuctionEnv()
        assert env._suction is False
        env.set_end_effector(True)
        assert env._suction is True
        env.set_end_effector(False)
        assert env._suction is False
        # Motion still works, and reset releases the cup.
        env.set_end_effector(True)
        env.move(10.0, 20.0, 30.0, 5.0)
        env.reset()
        assert env._suction is False
        assert env._pose["x"] == pytest.approx(env.home_pose["x"])


class TestSuctionRecovery:
    def test_recover_session_releases_the_cup(self):
        env, api = _suction_pair()
        env.set_end_effector(True)
        released, homed = recover_session(
            SimpleNamespace(api=api, env=env),
            release=True,
            home=False,
            log_prefix="suction-test",
        )
        assert released is True
        assert homed is False
        assert env._suction is False
        assert "deactivate_suction" in api._call_log
        assert "open_gripper" not in api._call_log

    @pytest.mark.asyncio
    async def test_recovery_rail_calls_deactivate_suction(self):
        env, api = _suction_pair()
        env.set_end_effector(True)
        session = SimpleNamespace(api=api, env=env)
        rail = RecoveryRail(session)
        await rail.on_tool_exception(FakeCtx(tool_name="goto_xyzr", tool_args={"x": 1, "y": 0, "z": 2}))
        assert env._suction is False
        assert "deactivate_suction" in api._call_log
        assert "home" in api._call_log
