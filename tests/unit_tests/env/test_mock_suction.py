# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""MockSuctionEnv is a suction test double, not a second gripper on MockArmEnv."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jiuwensymbiosis.api.actions import planner_vocabulary
from jiuwensymbiosis.env import mock as env_mock
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.rails.recovery import RecoveryRail, recover_session
from jiuwensymbiosis.tools.builder import build_robot_tools
from jiuwensymbiosis.tools.dispatch import ActionDispatch, begin_dispatch
from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool, _build_action_index
from tests.helpers import FakeCtx, make_mock_session
from tests.mocks import MockApi, MockSuctionApi, MockSuctionEnv
from tests.mocks.mock_api import _MockArmApi


def _cup(env: MockSuctionEnv | MockArmEnv) -> bool:
    return bool(env.get_observation().extra["suction"])


def _suction_pair():
    env = MockSuctionEnv()
    return env, MockSuctionApi(env)


class TestSuctionBodyIsSeparate:
    def test_not_exported_from_the_package(self):
        assert not hasattr(env_mock, "MockSuctionEnv")
        import jiuwensymbiosis.env as env_pkg

        assert not hasattr(env_pkg, "MockSuctionEnv")

    def test_class_capabilities_do_not_overlap_on_the_end_effector(self):
        assert MockSuctionEnv.capabilities == (MockArmEnv.capabilities - {"grasp.parallel"}) | {"grasp.suction"}
        assert "grasp.suction" in MockSuctionEnv.capabilities
        assert "grasp.parallel" not in MockSuctionEnv.capabilities
        assert "grasp.parallel" in MockArmEnv.capabilities
        assert "grasp.suction" not in MockArmEnv.capabilities

    def test_shared_arm_api_has_no_end_effector(self):
        api = _MockArmApi(MockArmEnv())
        assert "motion.cartesian" in api.capabilities
        assert "vision.camera" in api.capabilities
        assert "vision.detection" in api.capabilities
        assert "grasp.parallel" not in api.capabilities
        assert "grasp.suction" not in api.capabilities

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
        assert _cup(env) is True
        api.open_gripper()
        assert _cup(env) is False

    def test_make_mock_session_selects_the_suction_api(self):
        session = make_mock_session(env=MockSuctionEnv())
        assert isinstance(session.api, MockSuctionApi)
        names = {tool.card.name for tool in build_robot_tools(session.api, env=session.env, planner_only=True)}
        assert {"activate_suction", "deactivate_suction"} <= names
        assert "close_gripper" not in names
        assert "open_gripper" not in names

    def test_make_mock_session_default_stays_on_the_gripper(self):
        session = make_mock_session()
        assert isinstance(session.api, MockApi)
        names = {tool.card.name for tool in build_robot_tools(session.api, env=session.env, planner_only=True)}
        assert "close_gripper" in names
        assert "activate_suction" not in names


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
        assert _cup(env) is True
        turned_off = index["deactivate_suction"]()
        assert turned_off == {"ok": True, "state": "off"}
        assert _cup(env) is False

        tool_names = {tool.card.name for tool in build_robot_tools(api, env=env, planner_only=True)}
        assert {"activate_suction", "deactivate_suction"} <= tool_names
        assert "close_gripper" not in tool_names

    def test_set_end_effector_toggles_suction_flag(self):
        env = MockSuctionEnv()
        assert _cup(env) is False
        env.set_end_effector(True)
        assert _cup(env) is True
        env.set_end_effector(False)
        assert _cup(env) is False
        # Motion still works, and reset releases the cup.
        env.set_end_effector(True)
        env.move(10.0, 20.0, 30.0, 5.0)
        env.reset()
        assert _cup(env) is False
        pose = env.get_observation().pose or {}
        assert pose["x"] == pytest.approx(env.home_pose["x"])

    async def test_dispatch_records_held_payload_and_audits_trust(self, caplog):
        env, api = _suction_pair()
        with caplog.at_level("WARNING", logger="jiuwensymbiosis.tools.robot_control_tool"):
            output = await RobotControlTool(api, env=env).invoke({"action": "activate_suction", "params": {}})
        assert output.success is True
        assert _cup(env) is True
        assert "payload.held" in api.memory.self_state
        assert "MockSuctionApi" in caplog.text
        assert "trust_command_grasp" in caplog.text
        assert "unmeasured activate_suction" in caplog.text

        output = await RobotControlTool(api, env=env).invoke({"action": "deactivate_suction", "params": {}})
        assert output.success is True
        assert _cup(env) is False
        assert "payload.held" not in api.memory.self_state
        assert "payload.clear" in api.memory.self_state

        env2, api2 = _suction_pair()
        tools = {tool.card.name: tool for tool in build_robot_tools(api2, env=env2)}
        with caplog.at_level("WARNING", logger="jiuwensymbiosis.tools.robot_control_tool"):
            await tools["activate_suction"].invoke({})
        assert _cup(env2) is True
        assert "payload.held" in api2.memory.self_state
        await tools["deactivate_suction"].invoke({})
        assert _cup(env2) is False
        assert "payload.held" not in api2.memory.self_state
        assert "payload.clear" in api2.memory.self_state


class TestSuctionRecovery:
    def test_recover_session_releases_the_cup(self, caplog):
        env, api = _suction_pair()
        env.set_end_effector(True)
        with caplog.at_level("INFO", logger="jiuwensymbiosis.rails.recovery"):
            released, homed = recover_session(
                SimpleNamespace(api=api, env=env),
                release=True,
                home=False,
                log_prefix="suction-test",
            )
        assert released is True
        assert homed is False
        assert _cup(env) is False
        assert "deactivate_suction succeeded" in caplog.text
        assert "open_gripper" not in caplog.text

    async def test_recovery_rail_calls_deactivate_suction(self, caplog):
        env, api = _suction_pair()
        env.set_end_effector(True)
        session = SimpleNamespace(api=api, env=env)
        rail = RecoveryRail(session)
        with caplog.at_level("INFO", logger="jiuwensymbiosis.rails.recovery"):
            ctx = FakeCtx(tool_name="goto_xyzr", tool_args={"x": 1, "y": 0, "z": 2})
            begin_dispatch(ctx, ActionDispatch(started=True, finished=True, failed=True))
            await rail.on_tool_exception(ctx)
        assert _cup(env) is False
        assert "deactivate_suction succeeded" in caplog.text
        assert "home() succeeded" in caplog.text
        assert "open_gripper" not in caplog.text
