# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The offline dual-arm body is a package entry, not only a test double.

The canonical implementation is ``jiuwensymbiosis/env/mock_dual_arm.py``.
``tests/mocks/mock_dual_arm.py`` only re-exports it.
"""

from __future__ import annotations

from pathlib import Path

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
    assert "MockDualArmEnv" in dir(env_pkg)
    assert "build_mock_dual_arm_session" in dir(env_pkg)


def test_unknown_package_attribute_raises():
    with pytest.raises(AttributeError, match="no attribute 'NotADualArmExport'"):
        _ = env_pkg.NotADualArmExport


def test_capabilities_match_the_feature_matrix():
    env = MockDualArmEnv([])
    assert env.capabilities == _COVERED
    api = MockDualArmApi(env)
    assert "vision.depth" in api.capabilities
    assert "grasp.paddle" in api.capabilities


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


def test_empty_scene_locate_for_grasp_fails():
    session = build_mock_dual_arm_session()
    located = session.api.locate_for_grasp("crate")
    assert located["ok"] is False


def test_place_and_lift_fail_without_payload_or_surface():
    session = build_mock_dual_arm_session([_CRATE])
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
    first.env.holding_payload = True
    first.api.navigate_relative(0.2, 0.0, 0.0)
    assert second.env.holding_payload is False
    assert second.env.base_xy_mm[0] == pytest.approx(0.0)
    assert second.env.boxes == []
    assert len(first.env.boxes) == 1


def test_implementation_does_not_import_an_adapter_package():
    text = Path(impl.__file__).read_text(encoding="utf-8")
    assert "jiuwensymbiosis.adapters" not in text
    assert "adapters" not in text


def test_session_is_not_a_build_robot_agent_input():
    """build_robot_agent reads describe(), then needs hooks this session does not have.

    name, effective_capabilities, and base_motion feed the system prompt.
    MockDualArmSession has no globals_provider or attach_trace_rail, so it is
    not a supported builder input.
    """
    session = build_mock_dual_arm_session()
    assert not hasattr(session, "globals_provider")
    assert not hasattr(session, "attach_trace_rail")
    doc = session.describe.__doc__ or ""
    assert "keys match the names" not in doc
    assert "system prompt" in doc
    assert "not a supported" in doc
    assert "globals_provider" in doc
    assert "attach_trace_rail" in doc
    assert "RobotSession" in doc
