# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Cruzr lowlevel tests."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import jiuwensymbiosis.adapters.cruzr.lowlevel as ll_mod
from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
from jiuwensymbiosis.adapters.cruzr.env import CruzrEnv
from jiuwensymbiosis.adapters.cruzr.lowlevel import CruzrCamera, CruzrLowLevel, CruzrNav
from jiuwensymbiosis.kinematics import ik_pinocchio


def _fake_wrench():
    force = SimpleNamespace(x=1.0, y=2.0, z=2.0)  # |f| = sqrt(1+4+4) = 3
    torque = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    return SimpleNamespace(wrench=SimpleNamespace(force=force, torque=torque))


class _FakeNode:
    """Records the subscribed topic and delivers one wrench frame synchronously."""

    def __init__(self, wrench):
        self.topic = None
        self._wrench = wrench

    def create_subscription(self, msg_type, topic, cb, qos):
        self.topic = topic
        cb(self._wrench)
        return object()

    def destroy_subscription(self, sub):
        pass


def _stub_geometry_msgs(monkeypatch):
    # read_hand_ft does `from geometry_msgs.msg import WrenchStamped`; ROS is off the
    # unit-test path, so inject a stub module.
    geo = types.ModuleType("geometry_msgs")
    geo_msg = types.ModuleType("geometry_msgs.msg")
    geo_msg.WrenchStamped = object
    geo.msg = geo_msg
    monkeypatch.setitem(sys.modules, "geometry_msgs", geo)
    monkeypatch.setitem(sys.modules, "geometry_msgs.msg", geo_msg)


def test_read_hand_ft_selects_topic(monkeypatch):
    _stub_geometry_msgs(monkeypatch)
    ll = object.__new__(CruzrLowLevel)
    ll.cfg = CruzrConfig(left_hand_ft_topic="/mc/ft_states/L_hand_ft", right_hand_ft_topic="/mc/ft_states/R_hand_ft")
    ll._node = _FakeNode(_fake_wrench())

    out = ll.read_hand_ft("left")
    assert out["ok"] is True
    assert ll._node.topic == "/mc/ft_states/L_hand_ft"
    assert abs(out["fmag"] - 3.0) < 1e-9

    ll.read_hand_ft("right")
    assert ll._node.topic == "/mc/ft_states/R_hand_ft"


def _joint_driver(monkeypatch):
    """A CruzrLowLevel with NO __init__ (no rclpy on the test path)."""
    ll = object.__new__(CruzrLowLevel)
    ll.cfg = CruzrConfig()
    monkeypatch.setattr(ll_mod.time, "sleep", lambda *a, **k: None)
    return ll


def test_move_joints_blocking_ramps_then_publishes_targets(monkeypatch):
    ll = _joint_driver(monkeypatch)
    ramped = {}
    ll.get_joint_positions = lambda: {}  # open-loop (no live state)
    ll._targets_reached = lambda t: True  # break the hold loop immediately
    ll._ramp_to_targets_native = lambda t, **kw: (ramped.update(t), True)[1]
    ll.publish_joint_positions = lambda t: None

    out = ll.move_joints_blocking({"L_shoulder_pitch_joint": 0.2, "L_elbow_roll_joint": -0.3})
    assert out["ok"] and out["ramp_from_state"] is True
    # targets normalized to str/float and handed to the native ramp
    assert ramped == {"L_shoulder_pitch_joint": 0.2, "L_elbow_roll_joint": -0.3}


def test_set_lifter_uses_move_joints_robotcommand_path():
    # The lifter is driven by the same SDK RobotCommand path as the arms
    # (/mc/sdk/robot_command via move_joints_blocking), NOT a separate JointCommand topic.
    ll = object.__new__(CruzrLowLevel)
    seen = []
    ll.move_joints_blocking = lambda targets, **kw: (seen.append(dict(targets)), {"ok": True})[1]

    out = ll.set_lifter({"lifter_pitch_1_joint": -0.3, "lifter_pitch_2_joint": -0.3, "lifter_pitch_3_joint": 0.6})
    assert out["ok"]
    assert seen[0] == {"lifter_pitch_1_joint": -0.3, "lifter_pitch_2_joint": -0.3, "lifter_pitch_3_joint": 0.6}


def test_set_lifter_defaults_to_lifter_ramp_duration(monkeypatch):
    # set_lifter with no explicit ramp uses the dedicated cfg.lifter_ramp_duration_s knob.
    ll = _joint_driver(monkeypatch)
    seen = {}
    ll.move_joints_blocking = lambda targets, **kw: (seen.update(kw), {"ok": True})[1]
    ll.cfg.lifter_ramp_duration_s = 1.2
    ll.set_lifter({"lifter_pitch_1_joint": 0.0})
    assert seen["ramp_duration_s"] == 1.2


def test_set_lifter_explicit_ramp_overrides_cfg(monkeypatch):
    ll = _joint_driver(monkeypatch)
    seen = {}
    ll.move_joints_blocking = lambda targets, **kw: (seen.update(kw), {"ok": True})[1]
    ll.cfg.lifter_ramp_duration_s = 1.2
    ll.set_lifter({"lifter_pitch_1_joint": 0.0}, ramp_duration_s=0.5)
    assert seen["ramp_duration_s"] == 0.5


def _ramp_driver(monkeypatch):
    # No __init__ (no rclpy on the test path); the ramp helper under test only reads
    # cfg and calls get_joint_positions / publish_joint_positions, both stubbed below.
    ll = object.__new__(CruzrLowLevel)
    ll.cfg = CruzrConfig(control_rate_hz=250.0, ramp_duration_s=1.5)
    monkeypatch.setattr(ll_mod.time, "sleep", lambda *a, **k: None)
    return ll


def test_native_move_ramps_from_measured_no_jump(monkeypatch):
    ll = _ramp_driver(monkeypatch)
    start = {"j1": 0.0, "j2": 1.0}
    target = {"j1": 1.0, "j2": -0.5}
    setpoints: list[dict] = []
    monkeypatch.setattr(ll, "get_joint_positions", lambda: dict(start))
    monkeypatch.setattr(ll, "publish_joint_positions", lambda d: setpoints.append(dict(d)))

    assert ll._ramp_to_targets_native(dict(target)) is True
    assert len(setpoints) == 375  # ramp_duration_s * control_rate_hz = 1.5 * 250
    # eases from the measured start (no first-setpoint snap) to EXACTLY the target
    assert abs(setpoints[0]["j1"] - start["j1"]) < 0.02
    assert abs(setpoints[0]["j2"] - start["j2"]) < 0.02
    assert setpoints[-1] == target
    # every consecutive step is tiny — the signature of "no jump"
    maxstep = max(abs(setpoints[i][j] - setpoints[i - 1][j]) for i in range(1, len(setpoints)) for j in target)
    assert maxstep < 0.02


def test_native_move_ramp_duration_override_shortens_trajectory(monkeypatch):
    # The light head uses a short per-call ramp (head_ramp_duration_s) so a "look" is
    # quick, without touching the gentle box-carrying default. Override → fewer setpoints,
    # still eased from measured start to exactly the target (no jump).
    ll = _ramp_driver(monkeypatch)  # cfg default ramp_duration_s = 1.5 → 375 setpoints
    start = {"j1": 0.0, "j2": 1.0}
    target = {"j1": 1.0, "j2": -0.5}
    setpoints: list[dict] = []
    monkeypatch.setattr(ll, "get_joint_positions", lambda: dict(start))
    monkeypatch.setattr(ll, "publish_joint_positions", lambda d: setpoints.append(dict(d)))

    assert ll._ramp_to_targets_native(dict(target), ramp_duration_s=0.4) is True
    assert len(setpoints) == 100  # 0.4 * 250, not the 375 of the default
    assert abs(setpoints[0]["j1"] - start["j1"]) < 0.03
    assert setpoints[-1] == target
    maxstep = max(abs(setpoints[i][j] - setpoints[i - 1][j]) for i in range(1, len(setpoints)) for j in target)
    assert maxstep < 0.05  # still smooth, just fewer/larger-than-1.5s steps


def test_move_joints_blocking_passes_ramp_override(monkeypatch):
    # set_head relies on move_joints_blocking forwarding ramp_duration_s to the ramp helper.
    ll = _ramp_driver(monkeypatch)
    seen: dict = {}
    monkeypatch.setattr(
        ll, "_ramp_to_targets_native", lambda targets, *, ramp_duration_s=None: seen.update(dur=ramp_duration_s) or True
    )
    monkeypatch.setattr(ll, "get_joint_positions", lambda: {"h_yaw": 0.0})
    monkeypatch.setattr(ll, "publish_joint_positions", lambda d: None)
    monkeypatch.setattr(ll, "_targets_reached", lambda t: True)

    ll.move_joints_blocking({"h_yaw": 0.3}, ramp_duration_s=0.4)
    assert seen["dur"] == 0.4


def test_native_move_missing_state_holds_at_target(monkeypatch):
    # No live state -> we cannot know the start; ramping from 0.0 would itself jump.
    # The helper must hold at the target and report ramp_from_state=False.
    ll = _ramp_driver(monkeypatch)
    setpoints: list[dict] = []
    monkeypatch.setattr(ll, "get_joint_positions", lambda: {})
    monkeypatch.setattr(ll, "publish_joint_positions", lambda d: setpoints.append(dict(d)))

    target = {"j1": 0.3, "j2": -0.2}
    assert ll._ramp_to_targets_native(dict(target)) is False
    assert setpoints and all(sp == target for sp in setpoints)


def _new_ll():
    """A CruzrLowLevel with NO __init__ (no ROS), stubbed move I/O."""
    ll = object.__new__(CruzrLowLevel)
    calls = []
    ll.move_joints_blocking = lambda targets, **kw: (
        calls.append(dict(targets)),
        {"ok": True, "readback": dict(targets)},
    )[1]
    return ll, calls


def test_turn_waist_blocking_is_a_single_move_holding_arms():
    ll, calls = _new_ll()
    hold = {"L_shoulder_pitch_joint": 0.3, "R_shoulder_pitch_joint": -0.2}
    out = ll.turn_waist_blocking(0.5, hold=hold, waist_joint="waist_yaw_joint")

    assert len(calls) == 1  # ONE command, not per-degree chunks
    cmd = calls[0]
    assert cmd["waist_yaw_joint"] == 0.5  # waist commanded to the absolute target
    assert cmd["L_shoulder_pitch_joint"] == 0.3  # arms held (sent in the same command)
    assert cmd["R_shoulder_pitch_joint"] == -0.2
    assert out["ok"] and out["joint"] == "waist_yaw_joint" and out["target_rad"] == 0.5


def test_turn_waist_blocking_empty_hold():
    ll, calls = _new_ll()
    ll.turn_waist_blocking(-0.3, hold={}, waist_joint="waist_yaw_joint")
    assert len(calls) == 1
    assert calls[0] == {"waist_yaw_joint": -0.3}  # just the waist target when no arms to hold


# ---- optimization 2: connect-time warm-ups -------------------------------------------------


def test_ik_warm_is_noop_without_pinocchio(monkeypatch):
    monkeypatch.setattr(ik_pinocchio, "_PIN_OK", False)
    assert ik_pinocchio.warm("/nonexistent.urdf") is False


def test_warm_ik_async_calls_warm_with_urdf(monkeypatch):
    env = CruzrEnv(CruzrConfig())
    seen = {}
    monkeypatch.setattr(ik_pinocchio, "warm", lambda urdf: seen.setdefault("urdf", urdf))
    env._warm_ik_async()
    if env._warm_ik_thread is not None:
        env._warm_ik_thread.join(timeout=2.0)
    assert seen.get("urdf") == env.cfg.urdf_path


def test_warm_camera_async_grabs_waist_and_head():
    env = CruzrEnv(CruzrConfig())
    grabbed = []

    class _Inner:
        def grab_frames(self, camera="waist"):
            grabbed.append(("waist", camera))

        def grab_head_frame(self):
            grabbed.append(("head",))

    env._inner = _Inner()
    env._warm_camera_async()
    if env._warm_camera_thread is not None:
        env._warm_camera_thread.join(timeout=2.0)
    assert ("waist", "waist") in grabbed and ("head",) in grabbed


# ---- optimization 4: resident_workers routing ----------------------------------------------


class _FakeProc:
    returncode = 0
    stdout = '{"ok": true, "dist_traveled": 0.5}'
    stderr = ""


def _nav(cfg):
    nav = CruzrNav(cfg)
    nav._worker = Path("/tmp/wheel_worker.py")
    return nav


def test_navigate_relative_uses_resident_when_enabled():
    cfg = CruzrConfig()
    cfg.resident_workers = True
    nav = _nav(cfg)
    seen = {}
    nav._resident_move_request = lambda dx, dyaw, kr, krs, kf: (seen.update(dx=dx, dyaw=dyaw), {"ok": True})[1]
    out = nav.navigate_relative(0.5, 0.0, 0.2)
    assert out == {"ok": True}
    assert seen == {"dx": 0.5, "dyaw": 0.2}


def test_navigate_relative_uses_oneshot_when_disabled(monkeypatch):
    cfg = CruzrConfig()  # resident_workers defaults to False
    nav = _nav(cfg)
    called = {"resident": False, "run": False}
    nav._resident_move_request = lambda *a, **k: called.__setitem__("resident", True) or {"ok": True}
    monkeypatch.setattr(ll_mod.subprocess, "run", lambda *a, **k: (called.__setitem__("run", True), _FakeProc())[1])
    nav.navigate_relative(0.5, 0.0, 0.0)
    assert called["run"] is True and called["resident"] is False


def test_camera_grab_uses_resident_when_enabled():
    cfg = CruzrConfig()
    cfg.resident_workers = True
    cam = CruzrCamera.__new__(CruzrCamera)
    cam.cfg = cfg
    cam._resident = {}
    routed = {}
    cam._resident_grab = lambda build_cmd, reader: (routed.setdefault("hit", True), "frame")[1]
    r = cam._run_and_read_once(lambda out: ["cmd"], lambda o, m: "frame")
    assert routed.get("hit") is True and r == "frame"
