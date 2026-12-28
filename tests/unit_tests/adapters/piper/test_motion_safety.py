# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Exercise target safety through real Piper motion paths, with only CAN faked."""

import logging
from math import atan2, cos, degrees, radians, sqrt

import numpy as np
import pytest

from jiuwensymbiosis.adapters.piper import api as api_module
from jiuwensymbiosis.adapters.piper.geometry import FlangePose, tip_offset_in_base
from jiuwensymbiosis.agent.cancel import RunCancelled
from jiuwensymbiosis.agent.fast.realtime.binding import ServoBinding
from jiuwensymbiosis.agent.fast.realtime.servo import ServoConfig, ServoController
from jiuwensymbiosis.errors import PreDispatchRefusal, SafetyViolationError
from jiuwensymbiosis.rails.safety import SafetyRail


def _send_flange(robot, pose, mode):
    if mode == "blocking":
        robot.env.move_to_flange(FlangePose(*pose))
    else:
        robot.env.servo_to_flange(dict(zip(("x", "y", "z", "rx", "ry", "rz"), pose, strict=True)))


@pytest.mark.parametrize("mode", ["blocking", "servo"])
@pytest.mark.parametrize("angles, accepted", [((0, 0, 0), True), ((0, 90, 0), False), ((180, 0, 0), False)])
def test_floor_constrains_target_tip_instead_of_flange_height(piper_factory, mode, angles, accepted):
    robot = piper_factory(tool_offset_mm=135.8)
    target = (200, 20, 40, *angles)
    if accepted:
        _send_flange(robot, target, mode)
        assert robot.arm.commands[-1][2] == 40000
        assert robot.api.get_pose()["z"] == pytest.approx(175.8)
    else:
        with pytest.raises(SafetyViolationError, match="TIP z=.*below"):
            _send_flange(robot, target, mode)
        assert robot.arm.commands == []


@pytest.mark.parametrize("calibration", ["none", "anchorless", "anchored"])
@pytest.mark.parametrize("mode", ["blocking", "servo"])
def test_flange_floor_cannot_ignore_tool_extension(piper_factory, calibration, mode):
    robot = piper_factory(calibration=calibration, tool_offset_mm=95)
    assert robot.env.z_min_safe == 50
    assert robot.env.low_level.flange_z_min_safe == 145
    with pytest.raises(SafetyViolationError, match="TIP z=.*below") as exc:
        _send_flange(robot, (200, 20, 50, 180, 30, 0), mode)
    assert exc.value.code == "safety_rejected"
    assert robot.arm.commands == []


@pytest.mark.parametrize(
    "calibration, mode, length",
    [
        pytest.param("none", "blocking", 95, id="config-floor"),
        pytest.param("anchorless", "blocking", 95, id="anchorless-floor"),
        pytest.param("anchored", "blocking", 95, id="anchor-floor"),
        pytest.param("none", "servo", 135.8, id="servo-fractional-offset"),
        pytest.param("none", "blocking", 0, id="zero-offset"),
    ],
)
def test_tip_floor_is_commandable(piper_factory, calibration, mode, length):
    robot = piper_factory(calibration=calibration, tool_offset_mm=length)
    target = {"x": 200, "y": 20, "z": 50, "r": 90}
    SafetyRail(robot).validate_motion("goto_xyzr", target)
    if mode == "blocking":
        robot.api.goto_xyzr(**target)
    else:
        ServoBinding(robot).servo_to(target)
    x, y, z, rx, ry, rz = (v / 1000 for v in robot.arm.commands[-1])
    assert (x, y, rx, ry, rz) == pytest.approx((200, 20 + length / 2, 180, 30, 90))
    # Independently evaluate the encoded command: rounding may lift by < 1 micron.
    actual_tip_z = z - sqrt(3) * length / 2
    assert 50 <= actual_tip_z < 50.001
    assert robot.api.get_pose()["z"] == pytest.approx(actual_tip_z)


@pytest.mark.parametrize("mode", ["blocking", "servo"])
def test_floor_uses_target_orientation_instead_of_live_pose(piper_factory, mode):
    robot = piper_factory(tool_offset_mm=95, initial_pose=(200, 20, 400, 180, 30, 0))
    # A target pointing up is safe with the flange at the TIP floor.
    _send_flange(robot, (200, 20, 50, 0, 0, 0), mode)
    assert len(robot.arm.commands) == 1
    # The live pose now points up; turning down at the same height is unsafe.
    with pytest.raises(SafetyViolationError, match="TIP z=.*below"):
        _send_flange(robot, (200, 20, 50, 180, 30, 0), mode)
    assert len(robot.arm.commands) == 1


def test_servo_missing_orientation_uses_live_pose_for_safety(piper_factory):
    robot = piper_factory(tool_offset_mm=95)
    with pytest.raises(SafetyViolationError, match="TIP z=.*below"):
        robot.env.servo_to_flange({"x": 200, "y": 20, "z": 50})
    assert robot.arm.commands == []


@pytest.mark.parametrize("mode", ["blocking", "servo", "flange_servo"])
@pytest.mark.parametrize("failure", ["read_error", "invalid_yaw"])
def test_missing_orientation_requires_valid_feedback_before_dispatch(piper_factory, monkeypatch, mode, failure):
    robot = piper_factory(tool_offset_mm=95)

    def fail_read():
        raise OSError("CAN read failed")

    if failure == "read_error":
        monkeypatch.setattr(robot.arm, "GetArmEndPoseMsgs", fail_read)
    else:
        robot.arm.pose = (*robot.arm.pose[:-1], float("nan"))
    target = {"x": 200, "y": 20, "z": 100}
    expected_error = "failed to read end pose" if failure == "read_error" else "rz"
    with pytest.raises(PreDispatchRefusal, match=expected_error) as refused:
        if mode == "flange_servo":
            robot.env.servo_to_flange(target)
        else:
            _send_tip(robot, target, mode)
    assert refused.value.code == "pose_feedback_unavailable"
    assert refused.value.skip_recovery and refused.value.pre_dispatch_only
    assert robot.arm.commands == []
    # A complete safe target has all geometry needed even without readback.
    robot.env.servo_to_flange({"x": 200, "y": 20, "z": 50, "rx": 0, "ry": 0, "r": 90})
    assert robot.arm.commands == [(200000, 20000, 50000, 0, 0, 90000)]


@pytest.mark.parametrize("source", ["can", "flange"])
def test_boolean_orientation_is_rejected_before_servo(piper_factory, monkeypatch, source):
    robot = piper_factory()
    if source == "can":
        robot.arm.pose = (*robot.arm.pose[:-1], np.bool_(True))
    else:
        from types import SimpleNamespace

        monkeypatch.setattr(robot.env.low_level, "get_pose", lambda: SimpleNamespace(rz=np.bool_(True)))
    with pytest.raises(PreDispatchRefusal) as refused:
        robot.env.servo_to_flange({"x": 200, "y": 20, "z": 100, "rx": 180, "ry": 0})
    assert refused.value.code == "pose_feedback_unavailable"
    assert robot.arm.commands == []


def test_yaw_read_preserves_cancellation(piper_factory, monkeypatch):
    robot = piper_factory()

    def cancelled():
        raise RunCancelled()

    monkeypatch.setattr(robot.env, "get_flange_pose", cancelled)
    with pytest.raises(RunCancelled):
        robot.api.goto_xyzr(200, 20, 100)
    assert robot.arm.commands == []


def test_invalid_explicit_yaw_is_rejected_without_reading_feedback(piper_factory):
    robot = piper_factory()
    robot.arm.calls.clear()
    with pytest.raises(SafetyViolationError) as refused:
        robot.api.goto_xyzr(200, 20, 100, r=float("nan"))
    assert refused.value.code == "safety_rejected"
    assert robot.arm.calls == []


def test_feedback_loss_after_dispatch_remains_a_motion_failure(piper_factory, monkeypatch):
    robot = piper_factory()

    def fail_poll(*args, **kwargs):
        raise TimeoutError("lost feedback after dispatch")

    monkeypatch.setattr(robot.env.low_level, "_wait_pose_reached", fail_poll)
    with pytest.raises(TimeoutError, match="lost feedback after dispatch"):
        robot.api.goto_xyzr(200, 20, 100, r=90)
    assert len(robot.arm.commands) == 1


@pytest.mark.parametrize("action", ["goto_xyzr", "home"])
def test_receipt_uses_last_settled_flange_sample_in_tip_coordinates(piper_factory, monkeypatch, action):
    robot = piper_factory(tool_offset_mm=95, home_use_init_pose=True)
    read = robot.arm.GetArmEndPoseMsgs
    robot.arm.calls.clear()

    def feedback():
        frame = read()
        frame.time_stamp = robot.arm.calls.count("read_pose")
        # Each in-tolerance sample differs from both the target and the previous sample.
        frame.end_pose.X_axis += 50 * frame.time_stamp
        return frame

    monkeypatch.setattr(robot.arm, "GetArmEndPoseMsgs", feedback)
    receipt = robot.api.home() if action == "home" else robot.api.goto_xyzr(200.0004, 20, 100, r=90)
    assert len(robot.arm.commands) == 1 and robot.arm.calls.count("read_pose") == 4
    x, y, z, rx, ry, rz = (value / 1000 for value in robot.arm.commands[0])
    dx, dy, dz = tip_offset_in_base(rx, ry, rz, 95)
    assert receipt["actual_pose"] == pytest.approx(
        {"x": x + 0.2 + dx, "y": y + dy, "z": z + dz, "rx": rx, "ry": ry, "rz": rz}
    )
    assert receipt["ok"] is receipt["goal_reached"] is receipt["dispatched"] is True
    assert receipt["evidence"] == "measured"


@pytest.mark.parametrize("gap", ["missing", "position", "rotation", "nonfinite"])
def test_feedback_gap_restarts_settle_count(piper_factory, monkeypatch, gap):
    robot = piper_factory()
    read = robot.arm.GetArmEndPoseMsgs
    robot.arm.calls.clear()

    def feedback():
        frame = read()
        frame.time_stamp = robot.arm.calls.count("read_pose")
        if frame.time_stamp == 4:  # post-command baseline followed by two good samples
            if gap == "missing":
                raise OSError("dropped pose")
            if gap == "position":
                frame.end_pose.Z_axis += 50000
            elif gap == "rotation":
                frame.end_pose.RX_axis += 30000
            else:
                frame.end_pose.RY_axis = float("nan")
        return frame

    monkeypatch.setattr(robot.arm, "GetArmEndPoseMsgs", feedback)
    receipt = robot.api.goto_xyzr(200, 20, 100, r=90)
    assert robot.arm.calls.count("read_pose") == 7
    assert receipt["goal_reached"] is True and len(robot.arm.commands) == 1


@pytest.mark.parametrize("invalid", [None, True, 0, -1, float("nan"), float("inf"), "1", 2, 4])
def test_unproven_frame_progress_preserves_legacy_completion(piper_factory, monkeypatch, invalid):
    robot = piper_factory()
    read = robot.arm.GetArmEndPoseMsgs
    robot.arm.calls.clear()
    stamps = iter((invalid, 2, 3, 4))

    def feedback():
        frame = read()
        stamp = next(stamps)
        if stamp is not None:
            frame.time_stamp = stamp
        return frame

    monkeypatch.setattr(robot.arm, "GetArmEndPoseMsgs", feedback)
    assert robot.api.goto_xyzr(200, 20, 100, r=90) is None
    assert len(robot.arm.commands) == 1 and robot.arm.calls.count("read_pose") == 4


@pytest.mark.parametrize("broken", [True, False], ids=["unreadable", "changed_during_copy"])
def test_optional_stamp_cannot_invalidate_the_legacy_pose(piper_factory, monkeypatch, broken):
    robot = piper_factory()
    read = robot.arm.GetArmEndPoseMsgs
    robot.arm.calls.clear()

    class Frame:
        def __init__(self):
            self.end_pose = read().end_pose
            self.stamp = robot.arm.calls.count("read_pose") * 2

        @property
        def time_stamp(self):
            if broken:
                raise OSError("no frame clock")
            self.stamp += 1
            return self.stamp

    monkeypatch.setattr(robot.arm, "GetArmEndPoseMsgs", Frame)
    assert robot.api.goto_xyzr(200, 20, 100, r=90) is None
    assert len(robot.arm.commands) == 1 and robot.arm.calls.count("read_pose") == 4


@pytest.mark.parametrize("mode", ["blocking", "servo"])
@pytest.mark.parametrize("yaw, y", [(90, 480), (-90, -480)])
def test_yaw_offset_outside_flange_y_is_rejected_without_clamping(piper_factory, mode, yaw, y):
    robot = piper_factory(tool_offset_mm=95)
    target = {"x": 200, "y": y, "z": 100, "r": yaw}
    SafetyRail(robot).validate_motion("goto_xyzr", target)  # TIP itself is in bounds.
    with pytest.raises(SafetyViolationError, match="FLANGE y=.*out of bounds"):
        if mode == "blocking":
            robot.api.goto_xyzr(**target)
        else:
            ServoBinding(robot).servo_to(target)
    assert robot.arm.commands == []


def test_servo_reports_boundary_failure_instead_of_timing_out(piper_factory):
    robot = piper_factory(tool_offset_mm=100, initial_pose=(200, 500, 300, 180, 30, 90))
    binding = ServoBinding(robot)
    target = {**binding.read_pose(), "y": 480}
    result = ServoController(
        binding.read_pose,
        binding.servo_to,
        lambda: target,
        config=ServoConfig(max_lin_step_mm=6, timeout_s=1, absolute_timeout_s=2),
    ).run()
    assert not result.ok
    assert result.reason == "stopped"
    assert result.error_code == "safety_rejected"
    assert robot.arm.commands == []


@pytest.mark.parametrize("mode", ["blocking", "servo"])
@pytest.mark.parametrize(
    "pose, message",
    [
        ((10, 0, 200, 180, 30, 0), "TIP x=.*out of bounds"),
        ((200, -480, 200, 180, 30, 90), "TIP y=.*out of bounds"),
        ((701, 0, 200, 180, 30, 0), "FLANGE x=.*out of bounds"),
        ((200, 0, 801, 180, 30, 0), "FLANGE z=.*above"),
    ],
)
def test_driver_checks_both_frames_and_flange_ceiling(piper_factory, mode, pose, message):
    robot = piper_factory(tool_offset_mm=95)
    with pytest.raises(SafetyViolationError, match=message):
        _send_flange(robot, pose, mode)
    assert robot.arm.commands == []


@pytest.mark.parametrize("home_use_init_pose", [False, True])
def test_home_cannot_bypass_tip_floor(piper_factory, home_use_init_pose):
    robot = piper_factory(
        tool_offset_mm=95,
        home_use_init_pose=home_use_init_pose,
        initial_pose=(200, 20, 50, 180, 30, 0),
        home_pose_xyzrxryrz_mm_deg=[200, 20, 50, 180, 30, 0],
    )
    with pytest.raises(SafetyViolationError, match="TIP z=.*below"):
        robot.api.home()
    assert robot.arm.commands == []


@pytest.mark.parametrize("mode", ["blocking", "servo"])
@pytest.mark.parametrize("field", range(6))
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_pose_never_reaches_can(piper_factory, mode, field, value):
    robot = piper_factory(tool_offset_mm=95)
    pose = [200, 20, 300, 180, 30, 0]
    pose[field] = value
    with pytest.raises(SafetyViolationError, match="non-finite"):
        _send_flange(robot, pose, mode)
    assert robot.arm.commands == []


@pytest.mark.parametrize("mode", ["blocking", "servo"])
def test_encoded_orientation_is_used_when_rounding_z_at_floor(piper_factory, mode):
    robot = piper_factory(tool_offset_mm=135.8)
    ry = 30.00049  # rounds down, making the tool extend slightly farther downward
    z = 50 + 135.8 * cos(radians(ry))
    _send_flange(robot, (200, 20, z, 180, ry, 45), mode)
    encoded = robot.arm.commands[-1]
    assert encoded[4] == 30000
    actual_tip_z = encoded[2] / 1000 - 135.8 * sqrt(3) / 2
    assert 50 <= actual_tip_z < 50.001


def test_rounding_cannot_hide_an_unsafe_request(piper_factory):
    robot = piper_factory(tool_offset_mm=95)
    with pytest.raises(SafetyViolationError, match="TIP z=.*below"):
        robot.api.goto_xyzr(200, 20, 49.9999, 0)
    assert robot.arm.commands == []


def test_floor_rounding_that_exceeds_ceiling_is_rejected(piper_factory):
    robot = piper_factory(tool_offset_mm=95, z_max_mm=132.2725)
    # Raw legal flange Z = 132.272413...; no SDK Z can satisfy both boundaries.
    with pytest.raises(SafetyViolationError, match="FLANGE z=.*above"):
        robot.api.goto_xyzr(200, 20, 50, 0)
    assert robot.arm.commands == []


def test_quantized_xy_is_checked_before_sending(piper_factory):
    robot = piper_factory(tool_offset_mm=0, x_max_mm=200.0008)
    with pytest.raises(SafetyViolationError, match="FLANGE x=.*out of bounds"):
        robot.api.goto_xyzr(200.0007, 20, 100, 0)
    assert robot.arm.commands == []


def test_disabled_workspace_sides_allow_the_requested_target(piper_factory):
    robot = piper_factory(tool_offset_mm=95, y_max_mm=None, z_max_mm=None)
    robot.api.goto_xyzr(200, 600, 900, 90)
    assert robot.arm.commands[-1][1] == 647500
    assert robot.api.get_pose()["y"] == pytest.approx(600)


def test_grasp_height_clamped_to_floor_can_be_commanded(piper_factory, monkeypatch):
    robot = piper_factory(calibration="anchored", tool_offset_mm=95)
    monkeypatch.setattr(robot.env.low_level, "grab_frames", lambda: (np.zeros((2, 2, 3)), np.ones((2, 2))))
    monkeypatch.setattr(robot.api, "_ensure_detector", lambda: None)
    monkeypatch.setattr(
        api_module,
        "detect_and_centroid",
        lambda **kwargs: {
            "ok": True,
            "u": 0,
            "v": 0,
            "depth_m": 0.1,
            "best": {"score": 0.9},
            "img_shape": (2, 2),
            "mask_shape": (2, 2),
        },
    )
    monkeypatch.setattr(api_module, "pixel_and_depth_to_base_xyz", lambda *args: np.array([200.0, 20.0, 60.0]))
    monkeypatch.setattr(api_module, "dump_grasp_debug", lambda **kwargs: None)
    grasp = robot.api.get_grasp_info_simple("block")
    assert grasp["grasp_z"] == 50  # detected top 60 minus grasp offset 25, floored at 50
    robot.api.goto_xyzr(*grasp["grasp_position"], r=0)
    assert 50 <= robot.api.get_pose()["z"] < 50.001


# Floor plane z = 50 - 0.1*x: 30 mm at x=200, below the 15 mm constant floor beyond x=350.
_SLOPED_FLOOR = {"z_min_safe_mm": 15, "tip_floor_plane": [-0.1, 0.0, 50.0]}


def _send_tip(robot, target, mode):
    if mode == "blocking":
        robot.api.goto_xyzr(**target)
    else:
        ServoBinding(robot).servo_to(target)


def _detect_top_at(api, monkeypatch, top_xyz):
    """Make the next get_grasp_info_simple see an object whose top is at ``top_xyz`` (mm)."""
    monkeypatch.setattr(api.env.low_level, "grab_frames", lambda: (np.zeros((2, 2, 3)), np.ones((2, 2))))
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    detection = {"ok": True, "u": 0, "v": 0, "depth_m": 0.1, "best": {"score": 0.9}}
    detection.update(img_shape=(2, 2), mask_shape=(2, 2))
    monkeypatch.setattr(api_module, "detect_and_centroid", lambda **kwargs: detection)
    monkeypatch.setattr(api_module, "pixel_and_depth_to_base_xyz", lambda *args: np.array(top_xyz, dtype=float))
    monkeypatch.setattr(api_module, "dump_grasp_debug", lambda **kwargs: None)


@pytest.mark.parametrize("mode", ["blocking", "servo"])
def test_tip_floor_plane_raises_floor_where_plane_is_higher(piper_factory, mode):
    robot = piper_factory(tool_offset_mm=95, **_SLOPED_FLOOR)
    with pytest.raises(SafetyViolationError, match="TIP z=.*below TIP floor=30"):
        _send_tip(robot, {"x": 200, "y": 20, "z": 29, "r": 0}, mode)
    assert robot.arm.commands == []
    _send_tip(robot, {"x": 400, "y": 20, "z": 16, "r": 0}, mode)
    assert robot.api.get_pose()["z"] == pytest.approx(16, abs=1e-3)


def test_tip_floor_plane_target_on_local_floor_is_commandable(piper_factory):
    robot = piper_factory(tool_offset_mm=95, **_SLOPED_FLOOR)
    robot.api.goto_xyzr(200, 20, 30, 90)
    actual_tip_z = robot.arm.commands[-1][2] / 1000 - sqrt(3) * 95 / 2
    assert 30 <= actual_tip_z < 30.001


def test_tip_floor_plane_is_evaluated_at_tip_not_flange_xy(piper_factory):
    # Floor rises toward -y: 40 mm at TIP y=0, but only 30.5 mm at the flange's y=47.5.
    robot = piper_factory(tool_offset_mm=95, z_min_safe_mm=15, tip_floor_plane=[0.0, -0.2, 40.0])
    flange = np.array([200.0, 0.0, 35.0]) - tip_offset_in_base(180, 30, 90, 95)
    assert flange[1] == pytest.approx(47.5)
    with pytest.raises(SafetyViolationError, match="below TIP floor=40"):
        robot.env.move_to_flange(FlangePose(*flange, 180, 30, 90))
    assert robot.arm.commands == []


@pytest.mark.parametrize(
    "plane",
    [
        [1.0, 2.0],
        [0.0, 0.0, float("nan")],
        ["x", 0.0, 50.0],
        [2.0, 0.0, 0.0],
        [0.0, 0.0, "50"],
        [True, 0.0, 50.0],
        "abc",
    ],
)
def test_invalid_tip_floor_plane_is_rejected_before_can(piper_factory, plane):
    calls = []
    with pytest.raises(ValueError, match="tip_floor_plane"):
        piper_factory(tip_floor_plane=plane, sdk_calls=calls)
    assert "construct" not in calls


@pytest.mark.parametrize("mode", ["blocking", "servo"])
def test_a_tilted_rounded_fingertip_keeps_its_lowest_point_above_the_floor(piper_factory, mode):
    # A 20 mm fingertip radius at goto_xyzr's 30 deg tilt reaches 20 * sin(30) = 10 mm below the TIP.
    robot = piper_factory(tool_offset_mm=95, z_min_safe_mm=50, tool_tip_radius_mm=20)
    with pytest.raises(SafetyViolationError, match="below TIP floor=60"):
        _send_tip(robot, {"x": 200, "y": 20, "z": 59, "r": 0}, mode)
    _send_tip(robot, {"x": 200, "y": 20, "z": 60, "r": 0}, mode)
    assert 60 <= robot.api.get_pose()["z"] < 60.001
    # Pointing straight down, the TIP is the lowest point again.
    robot.env.move_to_flange(FlangePose(200, 20, 50 + 95, 180, 0, 0))
    assert robot.api.get_pose()["z"] == pytest.approx(50)


@pytest.mark.parametrize("mode", ["blocking", "servo"])
@pytest.mark.parametrize(
    "pitch, yaw, flat_floor, floor",
    [
        (0.0, 0.0, 15, 32.0),  # the +x edge of the horizontal disc rises 2 mm along the plane
        (30.0, 0.0, 15, 30.0 + 20.0 * (0.1 * cos(radians(30.0)) + 0.5)),
        (30.0, 180.0, 15, 30.0 + 20.0 * (0.5 - 0.1 * cos(radians(30.0)))),
        (30.0, 0.0, 35, 45.0),  # the horizontal floor sets the greater required height
    ],
)
def test_rounded_fingertip_clears_a_sloped_floor_at_its_edges(piper_factory, mode, pitch, yaw, flat_floor, floor):
    robot = piper_factory(
        tool_offset_mm=0, z_min_safe_mm=flat_floor, tool_tip_radius_mm=20, tip_floor_plane=[0.1, 0.0, 10]
    )

    with pytest.raises(SafetyViolationError, match="below TIP floor"):
        _send_flange(robot, (200, 20, floor - 0.1, 0, pitch, yaw), mode)
    assert robot.arm.commands == []

    _send_flange(robot, (200, 20, floor, 0, pitch, yaw), mode)
    encoded_z = robot.arm.commands[-1][2] / 1000.0
    assert floor <= encoded_z < floor + 0.001


def test_a_flange_at_its_floor_reference_clears_the_floor_at_every_tilt(piper_factory):
    robot = piper_factory(tool_offset_mm=95, z_min_safe_mm=50, tool_tip_radius_mm=20)
    reference = robot.env.low_level.flange_z_min_safe
    for tilt in range(0, 91, 5):
        robot.env.move_to_flange(FlangePose(200, 20, reference, 180, tilt, 0))
    lowest = degrees(atan2(20, 95))  # the tilt at which the rounded fingertip reaches lowest
    with pytest.raises(SafetyViolationError, match="below TIP floor"):
        robot.env.move_to_flange(FlangePose(200, 20, reference - 0.5, 180, lowest, 0))


def test_a_floor_plane_at_an_unusable_point_is_refused_not_ignored(piper_factory):
    robot = piper_factory(tool_offset_mm=95, **_SLOPED_FLOOR)
    with pytest.raises(SafetyViolationError, match="no TIP floor"):
        robot.env.tip_z_floor(float("nan"), 20.0, 180.0, 30.0, 0.0)


@pytest.mark.parametrize("radius", [-1.0, float("inf"), True, "5"])
def test_invalid_tool_tip_radius_is_rejected_before_can(piper_factory, radius):
    calls = []
    with pytest.raises(ValueError, match="tool_tip_radius_mm"):
        piper_factory(tool_tip_radius_mm=radius, sdk_calls=calls)
    assert "construct" not in calls


def test_floor_rejection_states_the_flange_height_once(piper_factory):
    robot = piper_factory(tool_offset_mm=95)
    with pytest.raises(SafetyViolationError) as exc:
        robot.env.move_to_flange(FlangePose(200, 20, 50, 180, 30, 0))
    assert str(exc.value).count("FLANGE z=") == 1


@pytest.mark.parametrize("radius, floor", [(0.0, 30.0), (20.0, 30.0 + 20.0 * (0.5 - 0.1 * cos(radians(30.0))))])
def test_grasp_height_clamped_to_local_tip_floor(piper_factory, monkeypatch, radius, floor):
    robot = piper_factory(calibration="anchorless", tool_offset_mm=95, tool_tip_radius_mm=radius, **_SLOPED_FLOOR)
    _detect_top_at(robot.api, monkeypatch, [200.0, 20.0, 45.0])
    grasp = robot.api.get_grasp_info_simple("pen")
    # top 45 - 25 = 20, raised to the plane floor at x=200 plus the tilted fingertip's drop
    assert grasp["grasp_z"] == pytest.approx(floor)
    robot.api.goto_xyzr(*grasp["grasp_position"], r=0)
    assert floor <= robot.api.get_pose()["z"] < floor + 0.001


def test_place_height_is_clamped_to_the_local_tip_floor_too(piper_factory, monkeypatch, caplog):
    robot = piper_factory(calibration="anchorless", tool_offset_mm=95, **_SLOPED_FLOOR)
    _detect_top_at(robot.api, monkeypatch, [200.0, 20.0, -60.0])
    with caplog.at_level(logging.WARNING, logger=api_module.__name__):
        grasp = robot.api.get_grasp_info_simple("tray")
    # top -60 + place offset 75 = 15, raised to the plane floor at x=200
    assert grasp["place_z"] == pytest.approx(30.0)
    assert grasp["place_z_clamped_from_mm"] == pytest.approx(15.0)  # the release is 15 mm higher than planned
    assert [r.levelno for r in caplog.records if r.name == api_module.__name__] == [logging.WARNING]
    robot.api.goto_xyzr(*grasp["place_position"], r=0)
    assert 30 <= robot.api.get_pose()["z"] < 30.001


@pytest.mark.parametrize("position_key", ["grasp_position", "place_position"])
def test_grasp_and_place_heights_stay_commandable_at_the_reported_yaw(piper_factory, monkeypatch, position_key):
    robot = piper_factory(calibration="anchorless", tool_offset_mm=95, tool_tip_radius_mm=20, **_SLOPED_FLOOR)
    _detect_top_at(robot.api, monkeypatch, [200.0, 20.0, -60.0])
    grasp = robot.api.get_grasp_info_simple("tray")
    yaw = grasp["tip_floor_yaw_deg"]
    assert yaw == pytest.approx(0.0)

    robot.api.goto_xyzr(200.0, 20.0, 180.0, r=180.0)
    sent = list(robot.arm.commands)
    target = grasp[position_key]

    with pytest.raises(SafetyViolationError, match="below TIP floor") as failure:
        robot.api.goto_xyzr(*target)
    assert failure.value.code == "safety_rejected"
    assert robot.arm.commands == sent

    robot.api.goto_xyzr(*target, r=yaw)
    assert robot.api.get_pose()["rz"] == pytest.approx(yaw)
    assert target[2] <= robot.api.get_pose()["z"] < target[2] + 0.001


def test_a_place_height_above_the_floor_is_not_reported_as_clamped(piper_factory, monkeypatch, caplog):
    robot = piper_factory(calibration="anchorless", tool_offset_mm=95, **_SLOPED_FLOOR)
    _detect_top_at(robot.api, monkeypatch, [200.0, 20.0, 45.0])
    with caplog.at_level(logging.WARNING, logger=api_module.__name__):
        grasp = robot.api.get_grasp_info_simple("pen")
    assert grasp["place_z"] == pytest.approx(120.0)
    assert grasp["grasp_z"] == pytest.approx(30.0)  # a raised grasp_z is routine, not a changed release
    assert "place_z_clamped_from_mm" not in grasp
    assert [r for r in caplog.records if r.name == api_module.__name__ and r.levelno >= logging.WARNING] == []


@pytest.mark.parametrize("mode", ["blocking", "servo"])
@pytest.mark.parametrize(
    "angles, encoded",
    [
        ((-180.0, 30.0, 180.0), (180_000, 30_000, 180_000)),  # the firmware refuses -180.000
        ((180.0, 0.0, 189.0), (180_000, 0, -171_000)),  # a slew across the seam
        ((179.9996, 0.0, -180.0004), (180_000, 0, 180_000)),  # rounding onto -180 is wrapped too
    ],
)
def test_angles_reach_the_firmware_within_its_accepted_range(piper_factory, mode, angles, encoded):
    robot = piper_factory(tool_offset_mm=100)
    _send_flange(robot, (200, 20, 300, *angles), mode)
    assert tuple(robot.arm.commands[-1][3:]) == encoded
