# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The offline dual-arm body is a package entry, not only a test double.

The canonical implementation is ``jiuwensymbiosis/env/mock_dual_arm.py``.
``tests/mocks/mock_dual_arm.py`` only re-exports it.
"""

from __future__ import annotations

import pytest

import jiuwensymbiosis.env as env_pkg
from jiuwensymbiosis.env import (
    MockDualArmApi,
    MockDualArmEnv,
    MockDualArmSession,
    WorldBox,
    build_mock_dual_arm_session,
)
from jiuwensymbiosis.env import mock_dual_arm as impl

# Exact capability set from the feature matrix's offline dual-arm column.
_COVERED = frozenset(
    {
        "motion.base",
        "motion.lift",
        "motion.waist",
        "motion.goal",
        "motion.dual_arm",
        "grasp.paddle",
        "vision.depth",
        "vision.detection",
        "vision.search",
    }
)

_CRATE = WorldBox("crate", (1400.0, 0.0, 300.0), (400.0, 500.0, 600.0))


def test_package_exports_the_offline_body():
    assert MockDualArmEnv is impl.MockDualArmEnv
    assert MockDualArmApi is impl.MockDualArmApi
    assert MockDualArmSession is impl.MockDualArmSession
    assert WorldBox is impl.WorldBox
    assert build_mock_dual_arm_session is impl.build_mock_dual_arm_session
    assert env_pkg._DUAL_ARM_EXPORTS == {  # noqa: SLF001 - the lazy table is the export contract
        "MockDualArmApi",
        "MockDualArmEnv",
        "MockDualArmSession",
        "WorldBox",
        "build_mock_dual_arm_session",
    }
    assert "MockDualArmEnv" in dir(env_pkg)
    assert "build_mock_dual_arm_session" in dir(env_pkg)


def test_unknown_package_attribute_raises():
    with pytest.raises(AttributeError, match="no attribute 'NotADualArmExport'"):
        _ = env_pkg.NotADualArmExport


_ACTIONS = frozenset(
    {
        "analyze_scene",
        "approach_for_grasp",
        "approach_for_place",
        "drive_arc",
        "dual_arm_grasp",
        "dual_arm_place",
        "home",
        "lift_to_clearance",
        "locate_for_grasp",
        "locate_for_place",
        "navigate_relative",
        "rotate_base",
        "search_target",
        "set_lift_pose",
        "turn_waist",
    }
)


def test_capabilities_match_the_feature_matrix():
    from jiuwensymbiosis.tools.robot_control_tool import _build_action_index

    env = MockDualArmEnv([])
    assert env.capabilities == _COVERED
    api = MockDualArmApi(env)
    assert api.capabilities == _COVERED
    assert set(_build_action_index(api, env=env)) == _ACTIONS


def test_session_starts_disconnected_and_can_drive_after_connect():
    session = build_mock_dual_arm_session([_CRATE])
    assert session.env._connected is False
    assert session.name == "mock_dual_arm"
    described = session.describe()
    assert described["name"] == "mock_dual_arm"
    assert described["effective_capabilities"] == sorted(_COVERED)
    assert described["base_motion"] == {"supports_lateral": session.env.supports_lateral}
    session.connect()
    session.connect()
    assert session.env._connected is True
    moved = session.api.navigate_relative(0.3, 0.0, 0.0)
    assert moved["ok"] is True
    assert session.env.base_xy_mm[0] == pytest.approx(300.0)
    grasped = session.api.dual_arm_grasp({"ok": True, "front_x_mm": 400.0})
    assert grasped["ok"] is True
    assert grasped["front_x_mm"] == pytest.approx(400.0)
    assert session.env.holding_payload is True
    session.disconnect()
    session.disconnect()
    assert session.env._connected is False


def test_context_manager_connects_and_disconnects():
    with build_mock_dual_arm_session() as session:
        assert session.env._connected is True
    assert session.env._connected is False


def test_motion_and_sensing_require_connect():
    session = build_mock_dual_arm_session([_CRATE])
    with pytest.raises(RuntimeError, match="disconnected"):
        session.api.navigate_relative(0.1, 0.0, 0.0)
    with pytest.raises(RuntimeError, match="disconnected"):
        session.env.grab_calibrated_frame()
    session.connect()
    assert session.api.navigate_relative(0.1, 0.0, 0.0)["ok"] is True
    assert session._connected is session.env._connected is True


def test_drive_arc_follows_the_env_verb():
    session = build_mock_dual_arm_session()
    session.connect()
    moved = session.api.drive_arc(1.0, 0.4)
    assert moved == {"ok": True, "radius_m": 1.0, "dyaw_rad": 0.4}
    assert session.env.moves[-1]["radius_m"] == pytest.approx(1.0)
    assert session.env.base_yaw_rad == pytest.approx(0.4)


def test_empty_dict_falls_back_to_the_cached_record():
    session = build_mock_dual_arm_session()
    session.connect()
    session.api.last_detection = {"ok": True, "front_x_mm": 400.0}
    grasped = session.api.dual_arm_grasp({})
    assert grasped["ok"] is True
    assert grasped["front_x_mm"] == pytest.approx(400.0)
    refused = session.api.dual_arm_grasp({"ok": False})
    assert refused["reason"] == "no_detection"
    session.env.holding_payload = True
    session.api.last_surface = {"ok": True, "surface_z_mm": 120.0}
    placed = session.api.dual_arm_place(surface={})
    assert placed["ok"] is True
    assert placed["surface_z_mm"] == pytest.approx(120.0)


def test_segment_uses_the_image_it_is_given():
    session = build_mock_dual_arm_session([_CRATE])
    session.connect()
    frame = session.env.grab_calibrated_frame()
    found = session.env.segment(frame.rgb, "crate")
    assert found and found[0]["label"] == "crate"
    assert session.env.segment([[0]], "crate") == []


def test_empty_scene_locate_for_grasp_fails():
    session = build_mock_dual_arm_session()
    session.connect()
    located = session.api.locate_for_grasp("crate")
    assert located["ok"] is False


def test_place_and_lift_fail_without_payload_or_surface():
    session = build_mock_dual_arm_session([_CRATE])
    session.connect()
    assert session.api.dual_arm_place(surface={"ok": True, "surface_z_mm": 100.0}) == {
        "ok": False,
        "reason": "no_payload",
    }
    assert session.api.lift_to_clearance() == {"ok": False, "reason": "no_payload"}
    session.env.holding_payload = True
    placed = session.api.dual_arm_place()
    assert placed["ok"] is False
    assert placed["reason"] == "no_surface"


def test_two_builds_do_not_share_state():
    first = build_mock_dual_arm_session([_CRATE])
    second = build_mock_dual_arm_session()
    assert first.env is not second.env
    assert first.api is not second.api
    first.connect()
    second.connect()
    first.env.holding_payload = True
    first.api.navigate_relative(0.2, 0.0, 0.0)
    assert second.env.holding_payload is False
    assert second.env.base_xy_mm[0] == pytest.approx(0.0)
    assert second.env.boxes == []
    assert len(first.env.boxes) == 1


def test_session_is_not_a_build_robot_agent_input():
    """build_robot_agent needs hooks this session does not have.

    The default stepagent mode builds an in-process code tool from
    ``globals_provider``. Tracing later asks for ``attach_trace_rail``.
    """
    from jiuwensymbiosis.agent.builder import build_robot_agent
    from jiuwensymbiosis.agent.config import RobotAgentConfig

    session = build_mock_dual_arm_session()
    config = RobotAgentConfig(
        model=object(),
        execution={"mode": "stepagent"},
        modules={"skills": {"enabled": False}},
    )
    with pytest.raises(AttributeError, match="globals_provider"):
        build_robot_agent(session, config)
