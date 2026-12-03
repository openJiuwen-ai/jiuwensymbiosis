# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Piper tip frames tests."""

from __future__ import annotations

from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest

from jiuwensymbiosis.adapters.piper import env as env_module
from jiuwensymbiosis.adapters.piper import lowlevel
from jiuwensymbiosis.adapters.piper.api import PiperApi
from jiuwensymbiosis.adapters.piper.config import PiperConfig
from jiuwensymbiosis.adapters.piper.env import PiperEnv
from jiuwensymbiosis.agent.trace import _observation_snapshot
from jiuwensymbiosis.api.world_state import WorldState
from jiuwensymbiosis.calibration.adapters.piper import PiperCalibrationDevice
from jiuwensymbiosis.errors import SafetyViolationError
from jiuwensymbiosis.rails.recovery import recover_session


@pytest.fixture
def home_warnings(monkeypatch):
    calls, warnings = [], []
    original = lowlevel.logger.warning

    def capture(message, *args, **kwargs):
        if "home target" in message:
            warnings.append((list(calls), message % args))
        original(message, *args, **kwargs)

    monkeypatch.setattr(lowlevel.logger, "warning", capture)
    return calls, warnings


@pytest.mark.parametrize(
    "calibration, home, bounds, reason",
    [
        ("none", [200, 20, 100, 180, 30, 0], {}, "TIP z="),
        ("anchorless", [200, 20, 100, 180, 30, 0], {}, "TIP z="),
        ("none", [701, 20, 300, 180, 30, 0], {}, "FLANGE x="),
        ("none", [10, 20, 300, 180, 30, 0], {}, "TIP x="),
        ("none", [200, 20, 801, 180, 30, 0], {}, "FLANGE z="),
        ("none", [200.0007, 20, 300, 0, 90, 0], {"tool_offset_mm": 0, "x_max_mm": 200.0008}, "FLANGE x="),
    ],
)
def test_static_home_limits_warn_before_can_without_blocking_connection(
    piper_factory, home_warnings, calibration, home, bounds, reason
):
    calls, warnings = home_warnings
    robot = piper_factory(calibration=calibration, home_pose_xyzrxryrz_mm_deg=home, sdk_calls=calls, **bounds)
    assert len(warnings) == 1
    calls_at_warning, message = warnings[0]
    assert calls_at_warning == []
    assert "configured home target" in message
    assert reason in message
    assert "automatic recovery homing will be rejected" in message
    assert calls[:4] == ["can_precheck", "construct", "connect", "enable"]
    assert robot.env.home_pose.as_tuple() == tuple(home)
    assert robot.env.get_observation().pose is not None
    with pytest.raises(SafetyViolationError, match=reason):
        robot.env.home()
    assert robot.arm.commands == []


@pytest.mark.parametrize(
    "config, source",
    [
        ({"home_use_init_pose": True, "initial_pose": (200, 20, 100, 180, 30, 0)}, "startup"),
        ({"calibration": "anchored", "home_lift_mm": -95}, "anchor-derived"),
    ],
)
def test_live_home_limits_warn_after_readback_without_blocking_connection(piper_factory, home_warnings, config, source):
    calls, warnings = home_warnings
    robot = piper_factory(sdk_calls=calls, **config)
    assert len(warnings) == 1
    calls_at_warning, message = warnings[0]
    assert calls_at_warning[-1] == "read_pose"
    assert calls_at_warning.count("read_pose") == 1
    assert f"{source} home target" in message
    assert "TIP z=" in message
    assert robot.env.get_observation().pose is not None
    assert recover_session(robot, release=False, home=True, log_prefix="test") == (False, False)
    assert robot.arm.commands == []


@pytest.mark.parametrize(
    "calibration, home_use_init_pose, expected_flange, expected_tip_xyz",
    [
        pytest.param("none", False, (220, 40, 350, 0, 90, 0), (320, 40, 350), id="config"),
        pytest.param("anchorless", False, (220, 40, 350, 0, 90, 0), (320, 40, 350), id="anchorless-config"),
        pytest.param("anchored", False, (210, 30, 300, 180, 30, 90), (210, -20, 300 - 50 * sqrt(3)), id="anchor"),
        pytest.param("none", True, (200, 20, 400, 180, 30, 90), (200, -30, 400 - 50 * sqrt(3)), id="startup"),
        pytest.param(
            "anchorless", True, (200, 20, 400, 180, 30, 90), (200, -30, 400 - 50 * sqrt(3)), id="anchorless-startup"
        ),
        pytest.param(
            "anchored", True, (200, 20, 400, 180, 30, 90), (200, -30, 400 - 50 * sqrt(3)), id="anchor-startup"
        ),
    ],
)
def test_home_tip_readback_preserves_physical_target(
    piper_factory, calibration, home_use_init_pose, expected_flange, expected_tip_xyz, home_warnings
):
    # Distinct positions AND orientations expose selection of the wrong source.
    robot = piper_factory(
        calibration=calibration,
        initial_pose=(200, 20, 400, 180, 30, 90),
        anchor=(210, 30, 100),
        tool_offset_mm=100,
        home_pose_xyzrxryrz_mm_deg=[220, 40, 350, 0, 90, 0],
        home_lift_mm=100,
        home_use_init_pose=home_use_init_pose,
    )
    api, env, arm = robot.api, robot.env, robot.arm
    assert home_warnings[1] == []
    expected_tip = dict(zip(("x", "y", "z", "rx", "ry", "rz"), (*expected_tip_xyz, *expected_flange[3:]), strict=True))

    # Home inspection uses the stored orientation, not the current one, without motion.
    arm.pose = (300000, 60000, 450000, 0, 0, 0)
    home = api.get_home_pose()
    assert home == pytest.approx({**expected_tip, "r": expected_flange[5]})
    assert arm.commands == []
    assert env.home_pose.as_tuple() == pytest.approx(expected_flange)

    api.home()
    assert tuple(value / 1000 for value in arm.commands[-1]) == pytest.approx(expected_flange)
    assert api.get_pose() == pytest.approx(expected_tip)
    assert api.get_home_pose() == pytest.approx(home)


def test_get_home_pose_before_connect_reports_lifecycle_error():
    api = PiperApi(PiperEnv(PiperConfig()))
    with pytest.raises(RuntimeError, match="env not connected"):
        api.get_home_pose()


def test_get_home_pose_after_disconnect_reports_lifecycle_error(piper_factory):
    robot = piper_factory()
    robot.env.disconnect()
    with pytest.raises(RuntimeError, match="env not connected"):
        robot.api.get_home_pose()


@pytest.mark.parametrize(
    "direction, delta",
    [
        ("forward", (10, 0, 0)),
        ("back", (-10, 0, 0)),
        ("left", (0, 10, 0)),
        ("right", (0, -10, 0)),
        ("up", (0, 0, 10)),
        ("down", (0, 0, -10)),
    ],
)
@pytest.mark.parametrize(
    "angles, offset", [((180, 30, 90), (0, -50, -50 * sqrt(3))), ((0, 90, 45), (50 * sqrt(2), 50 * sqrt(2), 0))]
)
def test_relative_action_preserves_orientation_and_reports_tip(piper_factory, direction, delta, angles, offset):
    robot = piper_factory(tool_offset_mm=100, initial_pose=(200, 20, 300, *angles))
    robot.arm.calls.clear()

    result = robot.api.move_direction(direction, 10)

    flange_xyz = tuple(start + step for start, step in zip((200, 20, 300), delta, strict=True))
    expected_tip = {axis: coord + shift for axis, coord, shift in zip(("x", "y", "z"), flange_xyz, offset, strict=True)}
    assert robot.arm.commands == [tuple(round(value * 1000) for value in (*flange_xyz, *angles))]
    assert result["pose"] == pytest.approx(expected_tip)
    assert result["ok"] is True
    assert result["direction"] == direction
    assert result["distance_mm"] == 10
    # Read exactly one initial sample; later reads are driver completion polling.
    assert robot.arm.calls[: robot.arm.calls.index("end_pose")].count("read_pose") == 1
    assert {key: robot.api.get_pose()[key] for key in expected_tip} == pytest.approx(expected_tip)


@pytest.mark.parametrize(
    "initial_pose, direction, distance, message",
    [
        ((200, 20, 200, 180, 30, 0), "down", 40, "below z_min_safe"),
        ((75, 20, 300, 180, 30, 0), "back", 10, "x=.*out of"),
        ((200, -420, 300, 180, 30, 90), "right", 20, "y=.*out of"),
    ],
)
def test_tip_precheck_rejects_while_flange_is_still_in_bounds(
    piper_factory, initial_pose, direction, distance, message
):
    robot = piper_factory(tool_offset_mm=135.8, initial_pose=initial_pose)
    robot.arm.calls.clear()
    with pytest.raises(ValueError, match=message):
        robot.api.move_direction(direction, distance)
    assert robot.arm.commands == []
    assert robot.arm.calls == ["read_pose"]


def test_tip_precheck_allows_safe_flange_below_tip_floor(piper_factory):
    robot = piper_factory(tool_offset_mm=100, initial_pose=(200, 20, 60, 0, 0, 90))
    result = robot.api.move_direction("down", 20)
    assert robot.arm.commands[-1] == (200000, 20000, 40000, 0, 0, 90000)
    assert result["pose"] == pytest.approx({"x": 200, "y": 20, "z": 140})


def test_driver_still_rejects_flange_outside_bounds_when_tip_passes(piper_factory):
    robot = piper_factory(tool_offset_mm=100, initial_pose=(200, 490, 300, 180, 30, 90))
    with pytest.raises(SafetyViolationError, match="FLANGE y=.*out of bounds"):
        robot.api.move_direction("left", 20)
    assert robot.arm.commands == []


@pytest.mark.parametrize(
    "angles, offset",
    [((180, 30, 0), (-50, 0, -50 * sqrt(3))), ((180, 30, 90), (0, -50, -50 * sqrt(3))), ((0, 90, 0), (100, 0, 0))],
)
def test_observation_planning_and_trace_share_tip_coordinates(piper_factory, angles, offset):
    robot = piper_factory(tool_offset_mm=100, initial_pose=(200, 20, 300, *angles))
    robot.arm.calls.clear()
    obs = robot.env.get_observation()
    assert robot.arm.calls == ["read_pose"]
    tip = {key: coord + shift for key, coord, shift in zip(("x", "y", "z"), (200, 20, 300), offset, strict=True)}
    tip.update(zip(("rx", "ry", "rz"), angles, strict=True))
    flange = dict(zip(("x", "y", "z", "rx", "ry", "rz"), (200, 20, 300, *angles), strict=True))
    assert obs.pose == pytest.approx(tip)
    assert obs.extra["flange_pose"] == flange
    assert robot.api.get_pose() == pytest.approx(tip)
    world = WorldState.snapshot(robot)
    assert world.pose == pytest.approx(tip)
    assert world.describe()["pose"] == pytest.approx(tip)  # state CLI's payload
    trace = _observation_snapshot(robot.env, observation=obs)
    assert trace["pose"] == pytest.approx(tip)
    assert trace["extra"]["flange_pose"] == flange

    # Calibration keeps using raw flange geometry, independently of observations.
    tf = PiperCalibrationDevice(robot.env).get_flange_transform_mm()
    assert tf[:3, 3] == pytest.approx((200, 20, 300))
    assert robot.env.get_flange_pose().as_tuple() == (200, 20, 300, *angles)


def test_missing_pose_sample_does_not_report_stale_coordinates(piper_factory, monkeypatch):
    robot = piper_factory()

    def failed_read():
        raise OSError("CAN read failed")

    monkeypatch.setattr(robot.arm, "GetArmEndPoseMsgs", failed_read)
    obs = robot.env.get_observation()
    assert obs.pose is None
    assert obs.extra["flange_pose"] is None


def test_tip_conversion_failure_publishes_neither_pose_but_keeps_other_sensing(piper_factory, monkeypatch, caplog):
    robot = piper_factory()
    rgb, depth = np.zeros((2, 2, 3)), np.ones((2, 2))
    monkeypatch.setattr(robot.env.low_level, "grab_frames", lambda: (rgb, depth))
    monkeypatch.setattr(robot.env.low_level, "get_angles", lambda: SimpleNamespace(as_tuple=lambda: (1, 2, 3, 4, 5, 6)))

    def fail_conversion(*args):
        raise ValueError("TIP conversion failed")

    monkeypatch.setattr(env_module, "flange_pose_to_tip", fail_conversion)
    robot.arm.calls.clear()
    with caplog.at_level("DEBUG", logger=env_module.__name__):
        obs = robot.env.get_observation()
    assert robot.arm.calls == ["read_pose"]
    assert obs.pose is None
    assert obs.extra["flange_pose"] is None
    assert obs.rgb is rgb
    assert obs.depth is depth
    assert obs.joints == [1, 2, 3, 4, 5, 6]
    assert "TIP conversion failed" in caplog.text
