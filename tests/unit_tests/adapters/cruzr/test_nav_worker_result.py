# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tests for CruzrNav wheel-velocity base move (worker faked) + tool wiring."""

from __future__ import annotations

import errno
import io
import json
import signal
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from jiuwensymbiosis.adapters.cruzr import lowlevel as nav_mod
from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
from jiuwensymbiosis.adapters.cruzr.lowlevel import CruzrNav
from jiuwensymbiosis.agent.lifecycle import HardwareCleanupError


def _fake_proc(stdout: str, rc: int = 0):
    proc = MagicMock(returncode=rc)
    proc.communicate.return_value = (stdout, "")
    return proc


def test_navigate_relative_parses_result(monkeypatch):
    captured = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return _fake_proc(json.dumps({"ok": True, "dispatched": True, "yaw_reached": 0.1, "dist_traveled": 0.4}))

    monkeypatch.setattr(nav_mod.subprocess, "Popen", _fake_run)
    out = CruzrNav(CruzrConfig()).navigate_relative(0.4, 0.0, 0.1)
    assert out["ok"] is True
    assert out["dist_traveled"] == 0.4
    cmd = captured["cmd"]
    assert cmd[cmd.index("--dx") + 1] == "0.4"
    assert cmd[cmd.index("--dyaw") + 1] == "0.1"
    # wheel-velocity backend: SDK command topic + wheel joints, NOT nav2
    assert cmd[cmd.index("--command-topic") + 1] == "/mc/sdk/robot_command"
    assert cmd[cmd.index("--left-wheel-joint") + 1] == "driving_wheel_left_joint"
    assert "--frame" not in cmd
    # rotation deceleration params are wired through (accurate turn: slow near target)
    assert "--k-rot-min" in cmd and "--k-rot-slow-rad" in cmd
    # forward deceleration params too (approach the box without overshooting into it)
    assert cmd[cmd.index("--k-fwd-min") + 1] == str(CruzrConfig().base_k_fwd_min)
    assert cmd[cmd.index("--k-fwd-slow-m") + 1] == str(CruzrConfig().base_k_fwd_slow_m)


def test_navigate_relative_gain_overrides_reach_worker(monkeypatch):
    """approach fine-positioning passes gentle k_rot/k_rot_slow_rad/k_fwd overrides; they must land
    in the wheel-worker cmd. Omitted (None) → the global base_k_* defaults are used instead."""
    captured = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return _fake_proc(json.dumps({"ok": True, "dispatched": True, "yaw_reached": 0.0, "dist_traveled": 0.0}))

    monkeypatch.setattr(nav_mod.subprocess, "Popen", _fake_run)
    cfg = CruzrConfig()
    nav = CruzrNav(cfg)
    # overrides supplied → used verbatim
    nav.navigate_relative(0.4, 0.0, 0.1, k_rot=1.5, k_rot_slow_rad=0.5, k_fwd=0.8)
    cmd = captured["cmd"]
    assert cmd[cmd.index("--k-rot") + 1] == "1.5"
    assert cmd[cmd.index("--k-rot-slow-rad") + 1] == "0.5"
    assert cmd[cmd.index("--k-fwd") + 1] == "0.8"
    # omitted → fall back to the global config gains (search big-turn values)
    nav.navigate_relative(0.4, 0.0, 0.1)
    cmd = captured["cmd"]
    assert cmd[cmd.index("--k-rot") + 1] == str(cfg.base_k_rot)
    assert cmd[cmd.index("--k-fwd") + 1] == str(cfg.base_k_fwd)


def _wheel_results(monkeypatch, args, block_after=None, requests="", interrupt=False):
    """Run the real control loops with stationary odometry and scripted front lidar."""
    from jiuwensymbiosis.adapters.cruzr.ros2 import wheel_worker as worker

    modules = ("rclpy", "rclpy.qos", "mc_task_msgs.msg", "nav_msgs.msg", "sensor_msgs.msg")
    for name in modules:
        monkeypatch.setitem(sys.modules, name, MagicMock())
    ros, msgs = sys.modules["rclpy"], sys.modules["mc_task_msgs.msg"]
    msgs.RobotCommand.side_effect = lambda: SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace()), joint_cmd=[]
    )
    msgs.JointCmd.side_effect = SimpleNamespace
    node = ros.create_node.return_value
    node.get_clock.return_value.now.return_value.nanoseconds = 0
    commands = []
    node.create_publisher.return_value.publish.side_effect = lambda cmd: commands.append(
        tuple(j.velocity for j in cmd.joint_cmd)
    )
    pose = SimpleNamespace(orientation=SimpleNamespace(w=1, x=0, y=0, z=0), position=SimpleNamespace(x=0, y=0))
    odom = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)), pose=SimpleNamespace(pose=pose)
    )

    def tick(*a, **kw):
        if interrupt and len(commands) == 1:
            handlers[signal.SIGTERM](signal.SIGTERM, None)
        position, front, _ = node.create_subscription.call_args_list
        position.args[2](odom)
        blocked = block_after is not None and len(commands) >= block_after
        front.args[2](
            SimpleNamespace(
                ranges=[0.3 if blocked else 1.5], angle_min=0, angle_increment=0.1, range_min=0.01, range_max=4
            )
        )

    ros.spin_once.side_effect = tick
    clock = Mock()
    clock.time.side_effect = range(200)
    monkeypatch.setattr(worker, "time", clock)
    handlers = {}
    signals = SimpleNamespace(SIGTERM=signal.SIGTERM, SIGINT=signal.SIGINT, signal=handlers.__setitem__)
    monkeypatch.setattr(worker, "signal", signals)
    monkeypatch.setattr(worker, "sys", SimpleNamespace(stdin=io.StringIO(requests)))
    monkeypatch.setattr(worker, "select", Mock(select=Mock(return_value=([1] if requests else [], [], []))))
    results = []
    monkeypatch.setattr(worker, "_emit", results.append)
    assert worker.main(args) == 0
    assert commands[-1] == (0, 0)
    assert any(any(pair) for pair in commands) == any(r["dispatched"] for r in results)
    return results


def test_resident_worker_resets_dispatch_after_each_request(monkeypatch):
    first, second = _wheel_results(monkeypatch, ["--serve"], block_after=1, requests="0.2 0\n0.2 0\nstop\n")
    assert first["reason"] == second["reason"] == "lidar_blocked"
    assert first["dispatched"] is True and second["dispatched"] is False


@pytest.mark.parametrize(
    "args,reason",
    [
        (["--forward"], "drive_timeout"),
        (["--spin"], "spin_timeout"),
        (["--arc", "--arc-dyaw", "0.5"], "arc_timeout"),
        (["--dyaw", "0.5"], "rotate_timeout"),
        (["--dx", "0.2"], "forward_timeout"),
    ],
)
def test_wheel_timeout_after_dispatch(monkeypatch, args, reason):
    (result,) = _wheel_results(monkeypatch, [*args, "--timeout", "2"])
    assert result["ok"] is False and result["reason"] == reason and result["dispatched"] is True


def test_forward_sigterm_stops_and_preserves_dispatch(monkeypatch):
    (result,) = _wheel_results(monkeypatch, ["--forward"], interrupt=True)
    assert result["reason"] == "sigterm" and result["stopped"] and result["dispatched"] is True


@pytest.mark.parametrize("stage,expected", [("before", 0), ("during", 1), ("search", 1), ("spawn", 0), ("empty", 0)])
def test_fast_navigation_recovers_only_after_motion(tmp_path, monkeypatch, stage, expected):
    from jiuwensymbiosis.adapters.cruzr.api import CruzrApi
    from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig, run_robot_task
    from jiuwensymbiosis.agent.fast import PlanResult
    from jiuwensymbiosis.agent.mock_model import build_mock_model
    from jiuwensymbiosis.env.mock import MockArmEnv
    from tests.helpers import make_mock_session
    from tests.mocks.scripted_agent import stub_fast_plan

    env = MockArmEnv()
    env.capabilities = frozenset({"motion.base", "motion.goal"})
    env.cfg = CruzrConfig(resident_workers=False)
    env.low_level = CruzrNav(env.cfg)
    api = CruzrApi(env)
    api.recovery_home = Mock(return_value={"ok": True})
    api.release_effector = Mock(return_value={"ok": True})

    plan = [{"op": "navigate_relative", "params": {"dx_m": 0.2}}]
    if stage == "search":
        api.locate_for_grasp = Mock(return_value={"ok": False, "reason": "no_detection"})
        api.sweep_for_bearing = Mock(return_value={"found": False})
        api.reset_search_sensor = Mock()
        reply = {"ok": True, "dispatched": True}
        plan = [{"op": "approach_for_grasp", "params": {"object_name": "box"}}]
        reason = "object_not_found"
    elif stage in ("spawn", "empty"):
        reply = {}
        reason = "wheel_worker_error" if stage == "spawn" else "wheel_bad_output"
        plan.append({"op": "navigate_relative", "params": {"dx_m": 0.1}})
    else:
        (reply,) = _wheel_results(monkeypatch, ["--dx", "0.2"], block_after=expected)
        reason = "lidar_blocked"
    run_worker = Mock(return_value=_fake_proc(json.dumps(reply)))
    if stage == "spawn":
        run_worker.side_effect = OSError(errno.EMFILE, "open file limit")
    monkeypatch.setattr(nav_mod.subprocess, "Popen", run_worker)
    stub_fast_plan(monkeypatch, PlanResult(sequence=plan, tier="action"))
    config = RobotAgentConfig(model=build_mock_model(), model_spec=ModelSpec(), workspace=str(tmp_path))
    with make_mock_session(api=api, env=env) as session:
        result = run_robot_task(session, "move", config)
    run_worker.assert_called_once()
    assert not result["ok"] and reason in result["steps"][0]["reason"]
    assert api.recovery_home.call_count == api.release_effector.call_count == expected


@pytest.mark.parametrize("sent", [False, True])
def test_navigate_relative_lidar_blocked(monkeypatch, sent):
    reply = {"ok": False, "reason": "lidar_blocked", "range": 0.3, "dispatched": sent}
    monkeypatch.setattr(nav_mod.subprocess, "Popen", lambda cmd, **k: _fake_proc(json.dumps(reply)))
    out = CruzrNav(CruzrConfig()).navigate_relative(0.4)
    assert out["ok"] is False
    assert out["reason"] == "lidar_blocked"
    assert out["dispatched"] is sent


@pytest.mark.parametrize("code", [errno.EMFILE, errno.EAGAIN])
def test_launch_failure_allows_fallback_and_later_motion(monkeypatch, code):
    nav = CruzrNav(CruzrConfig(resident_workers=True))
    failure = OSError(code, "launch failed")
    success = _fake_proc('{"ok":true,"dispatched":true}')
    launch = Mock(side_effect=[FileNotFoundError(), failure, FileNotFoundError(), success])
    monkeypatch.setattr(nav_mod.subprocess, "Popen", launch)
    assert nav.navigate_relative(0.4) == {"ok": False, "reason": "wheel_worker_error", "dispatched": False}
    assert nav.navigate_relative(0.1)["ok"] is True
    nav.close()


@pytest.mark.parametrize(
    "reply,expected_dispatch",
    [
        ("bad json", None),
        ("[]", None),
        ("{}", None),
        ('{"ok":true}', None),
        ('{"ok":"false","dispatched":false}', False),
        ('{"ok":true,"dispatched":1}', None),
        (None, None),
        (OSError(errno.EAGAIN, "reply unavailable"), None),
    ],
)
def test_resident_bad_reply_never_replays_motion(monkeypatch, reply, expected_dispatch):
    nav = CruzrNav(CruzrConfig(resident_workers=True))
    proc = Mock(returncode=0)
    proc.poll.side_effect = [None, 0]
    launch = Mock(return_value=proc)
    monkeypatch.setattr(nav_mod.subprocess, "Popen", launch)
    monkeypatch.setattr(nav_mod.ros2_worker, "read_line", Mock(side_effect=[reply]))
    result = nav.navigate_relative(0.4)
    assert result["ok"] is False and result["reason"] == "wheel_bad_output"
    assert result["dispatched"] is expected_dispatch
    proc.stdin.write.assert_called_once()
    launch.assert_called_once()
    assert proc.communicate.called == (reply is None or isinstance(reply, OSError))
    nav.close()


@pytest.mark.parametrize("veto", ["skip_recovery", "recovery_managed"])
async def test_malformed_arc_preserves_dispatch_and_recovery_veto(monkeypatch, veto):
    from jiuwensymbiosis.rails.recovery import RecoveryRail
    from tests.helpers import FakeCtx

    proc = _fake_proc(json.dumps({"dispatched": True, veto: True}))
    monkeypatch.setattr(nav_mod.subprocess, "Popen", Mock(return_value=proc))
    result = CruzrNav(CruzrConfig()).navigate_arc(0.5, 0.2)
    assert result == {"ok": False, "reason": "wheel_bad_output", "dispatched": True, veto: True}
    rail = RecoveryRail(session=Mock())
    recover = AsyncMock()
    monkeypatch.setattr(rail, "_recover_after_failure", recover)
    await rail.after_tool_call(FakeCtx(tool_name="drive_arc", tool_result=result))
    recover.assert_not_awaited()


@pytest.mark.parametrize(
    "stop,reply,sent",
    [(CruzrNav.stop_spin, "{}", None), (CruzrNav.stop_drive, '{"ok":1,"dispatched":true}', True)],
)
def test_malformed_stop_preserves_dispatch(stop, reply, sent):
    result = stop(CruzrNav(CruzrConfig()), _fake_proc(reply))
    assert result == {"ok": False, "reason": "wheel_bad_output", "dispatched": sent}


def test_navigate_relative_worker_failure(monkeypatch):
    monkeypatch.setattr(nav_mod.subprocess, "Popen", lambda cmd, **k: _fake_proc("", rc=1))
    with pytest.raises(HardwareCleanupError, match="rc=1"):
        CruzrNav(CruzrConfig()).navigate_relative(0.4)


def test_navigate_relative_no_output(monkeypatch):
    monkeypatch.setattr(nav_mod.subprocess, "Popen", lambda cmd, **k: _fake_proc(""))
    with pytest.raises(HardwareCleanupError, match="no valid result"):
        CruzrNav(CruzrConfig()).navigate_relative(0.4)


def test_worker_help_runs_without_rclpy():
    import subprocess as sp
    import sys
    from importlib.util import find_spec
    from pathlib import Path

    worker = Path(find_spec("jiuwensymbiosis.adapters.cruzr.ros2.wheel_worker").origin)
    proc = sp.run([sys.executable, str(worker), "--help"], capture_output=True, text=True)
    assert proc.returncode == 0
    assert "--dx" in proc.stdout and "--dyaw" in proc.stdout
    # continuous-search spin flags are exposed (and importable without rclpy)
    assert "--spin" in proc.stdout and "--spin-max-rad" in proc.stdout
    # continuous-approach forward flags are exposed too
    assert "--forward" in proc.stdout and "--fwd-max-m" in proc.stdout
    # forward-drive deceleration flags (discrete approach: slow near target)
    assert "--k-fwd-min" in proc.stdout and "--k-fwd-slow-m" in proc.stdout


# ---------------------------------------------------------------- continuous-search spin


class _FakePopen:
    def __init__(self, cmd, **kw):
        self.cmd = cmd
        self.kw = kw
        self._polled = None  # None = running
        self.communicated = "unset"

    def poll(self):
        return self._polled

    def communicate(self, input=None, timeout=None):
        self.returncode = self._polled = 0
        self.communicated = input
        return (json.dumps({"ok": True, "dispatched": True, "stopped": True, "yaw_turned": 1.23}), "")

    def terminate(self):
        self._polled = 0

    def kill(self):
        self._polled = -9


def test_start_spin_builds_interruptible_worker(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        nav_mod.subprocess, "Popen", lambda cmd, **kw: captured.update(cmd=cmd, kw=kw) or _FakePopen(cmd, **kw)
    )
    CruzrNav(CruzrConfig()).start_spin(direction=1.0)
    cmd = captured["cmd"]
    assert "--spin" in cmd
    assert cmd[cmd.index("--dyaw") + 1] == "1.0"  # CCW/left
    assert cmd[cmd.index("--spin-max-rad") + 1] == str(CruzrConfig().search_spin_max_rad)
    assert cmd[cmd.index("--k-rot") + 1] == str(CruzrConfig().search_spin_wheel_rs)
    assert cmd[cmd.index("--command-topic") + 1] == "/mc/sdk/robot_command"
    # non-blocking with piped stdin so the parent can send the 'stop' sentinel
    assert captured["kw"].get("stdin") is nav_mod.subprocess.PIPE


def test_start_spin_direction_sign():
    captured = {}
    import unittest.mock as m

    with m.patch.object(
        nav_mod.subprocess, "Popen", side_effect=lambda cmd, **kw: captured.update(cmd=cmd) or _FakePopen(cmd)
    ):
        CruzrNav(CruzrConfig()).start_spin(direction=-2.0)
    cmd = captured["cmd"]
    assert cmd[cmd.index("--dyaw") + 1] == "-1.0"  # CW/right


def test_spin_running_reflects_poll():
    p = _FakePopen(["x"])
    p._polled = None
    assert CruzrNav.spin_running(p) is True
    p._polled = 0
    assert CruzrNav.spin_running(p) is False


def test_stop_spin_sends_sentinel_when_running():
    p = _FakePopen(["x"])
    p._polled = None  # still spinning
    out = CruzrNav(CruzrConfig()).stop_spin(p)
    assert p.communicated == "stop\n"  # clean stop via stdin sentinel
    assert out["ok"] and out["yaw_turned"] == 1.23


def test_stop_spin_drains_when_already_finished():
    p = _FakePopen(["x"])
    p._polled = 0  # worker already exited (full revolution, not found)
    out = CruzrNav(CruzrConfig()).stop_spin(p)
    assert p.communicated is None  # no sentinel needed
    assert out["yaw_turned"] == 1.23


def test_lowlevel_base_spin_delegates():
    from jiuwensymbiosis.adapters.cruzr.lowlevel import CruzrLowLevel

    ll = CruzrLowLevel.__new__(CruzrLowLevel)
    ll._nav_obj = None
    calls = {}

    class _FakeNav:
        def start_spin(self, direction=1.0):
            calls["start"] = direction
            return "H"

        def spin_running(self, h):
            calls["running"] = h
            return True

        def stop_spin(self, h):
            calls["stop"] = h
            return {"ok": True, "yaw_turned": 2.0}

    ll._nav_obj = _FakeNav()
    assert ll.start_base_spin(1.0) == "H" and calls["start"] == 1.0
    assert ll.base_spin_running("H") is True and calls["running"] == "H"
    assert ll.stop_base_spin("H")["yaw_turned"] == 2.0 and calls["stop"] == "H"


def test_lowlevel_navigate_relative_delegates():
    from jiuwensymbiosis.adapters.cruzr.lowlevel import CruzrLowLevel

    ll = CruzrLowLevel.__new__(CruzrLowLevel)
    ll._nav_obj = None

    class _FakeNav:
        def navigate_relative(self, dx, dy=0.0, dyaw=0.0, *, k_rot=None, k_rot_slow_rad=None, k_fwd=None):
            return {"ok": True, "args": [dx, dy, dyaw], "gains": [k_rot, k_rot_slow_rad, k_fwd]}

    ll._nav_obj = _FakeNav()
    out = ll.navigate_relative(0.5, 0.0, -0.2)
    assert out["ok"] and out["args"] == [0.5, 0.0, -0.2]
    assert out["gains"] == [None, None, None]  # no override → global base_k_* used downstream
    out = ll.navigate_relative(0.5, 0.0, -0.2, k_rot=1.5, k_rot_slow_rad=0.5, k_fwd=0.8)
    assert out["gains"] == [1.5, 0.5, 0.8]  # gentle approach gains threaded through


# ---------------------------------------------------------------- continuous-approach forward drive


class _FakeDrivePopen(_FakePopen):
    def communicate(self, input=None, timeout=None):
        self.returncode = self._polled = 0
        self.communicated = input
        return (json.dumps({"ok": True, "dispatched": True, "stopped": True, "dist_traveled": 0.9}), "")


def test_start_drive_builds_interruptible_worker(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        nav_mod.subprocess, "Popen", lambda cmd, **kw: captured.update(cmd=cmd, kw=kw) or _FakeDrivePopen(cmd, **kw)
    )
    CruzrNav(CruzrConfig()).start_drive()
    cmd = captured["cmd"]
    assert "--forward" in cmd
    assert cmd[cmd.index("--k-fwd") + 1] == str(CruzrConfig().approach_drive_wheel_rs)
    assert cmd[cmd.index("--fwd-max-m") + 1] == str(CruzrConfig().approach_drive_max_m)
    assert cmd[cmd.index("--timeout") + 1] == str(CruzrConfig().approach_drive_timeout_s)
    # steering (differential wheels toward the live head bearing) wired through
    assert cmd[cmd.index("--k-steer") + 1] == str(CruzrConfig().approach_drive_steer_gain)
    assert cmd[cmd.index("--steer-max") + 1] == str(CruzrConfig().approach_drive_steer_max_rs)
    assert cmd[cmd.index("--command-topic") + 1] == "/mc/sdk/robot_command"
    # front-lidar e-stop wired through for the forward creep
    assert cmd[cmd.index("--safe-dist") + 1] == str(CruzrConfig().base_safe_dist_m)
    # non-blocking with piped stdin so the parent can send the 'stop' sentinel
    assert captured["kw"].get("stdin") is nav_mod.subprocess.PIPE


def test_start_drive_overrides_creep_and_self_bound(monkeypatch):
    """The fine-grasp servo passes a slower creep (``k_fwd``) + a tighter forward self-bound
    (``fwd_max_m``); both must reach the worker cmd. Omitted (None) → the config approach-drive defaults
    (see test_start_drive_builds_interruptible_worker) are used, so the coarse approach is unchanged."""
    captured = {}
    monkeypatch.setattr(
        nav_mod.subprocess, "Popen", lambda cmd, **kw: captured.update(cmd=cmd, kw=kw) or _FakeDrivePopen(cmd, **kw)
    )
    CruzrNav(CruzrConfig()).start_drive(k_fwd=0.6, fwd_max_m=0.4)
    cmd = captured["cmd"]
    assert cmd[cmd.index("--k-fwd") + 1] == "0.6"  # slower creep than approach_drive_wheel_rs
    assert cmd[cmd.index("--fwd-max-m") + 1] == "0.4"  # tighter self-bound than approach_drive_max_m


def test_drive_running_reflects_poll():
    p = _FakeDrivePopen(["x"])
    p._polled = None
    assert CruzrNav.drive_running(p) is True
    p._polled = 0
    assert CruzrNav.drive_running(p) is False


class _StdinRec:
    """Records lines written to a fake worker stdin (for steer_drive)."""

    def __init__(self):
        self.lines = []

    def write(self, s):
        self.lines.append(s)

    def flush(self):
        pass


def test_steer_drive_feeds_bearing_to_running_worker():
    p = _FakeDrivePopen(["x"])
    p._polled = None  # still driving
    p.stdin = _StdinRec()
    CruzrNav.steer_drive(p, 0.3)
    assert p.stdin.lines == ["0.3000\n"]  # bearing forwarded over stdin, curves toward target


def test_steer_drive_noop_when_worker_finished():
    p = _FakeDrivePopen(["x"])
    p._polled = 0  # worker already exited (self-bound) → don't write
    p.stdin = _StdinRec()
    CruzrNav.steer_drive(p, 0.3)
    assert p.stdin.lines == []  # no write to a dead worker; drive self-bounds


def test_steer_drive_swallows_broken_pipe():
    class _DeadStdin:
        def write(self, s):
            raise BrokenPipeError("closed")

        def flush(self):
            pass

    p = _FakeDrivePopen(["x"])
    p._polled = None
    p.stdin = _DeadStdin()
    CruzrNav.steer_drive(p, 0.3)  # best-effort: broken pipe is swallowed, no raise


def test_forward_parser_accepts_steer_flags():
    from jiuwensymbiosis.adapters.cruzr.ros2.wheel_worker import _build_parser

    a = _build_parser().parse_args(["--forward", "--k-fwd", "0.5", "--k-steer", "0.6", "--steer-max", "0.4"])
    assert a.forward is True
    assert a.k_steer == 0.6 and a.steer_max == 0.4


def test_lowlevel_steer_base_drive_delegates():
    from jiuwensymbiosis.adapters.cruzr.lowlevel import CruzrLowLevel

    ll = CruzrLowLevel.__new__(CruzrLowLevel)
    ll._nav_obj = None
    calls = {}

    class _FakeNav:
        def steer_drive(self, handle, bearing_rad):
            calls["args"] = (handle, bearing_rad)

    ll._nav_obj = _FakeNav()
    ll.steer_base_drive("H", 0.25)
    assert calls["args"] == ("H", 0.25)


def test_stop_drive_sends_sentinel_when_running():
    p = _FakeDrivePopen(["x"])
    p._polled = None  # still driving
    out = CruzrNav(CruzrConfig()).stop_drive(p)
    assert p.communicated == "stop\n"  # clean stop via stdin sentinel
    assert out["ok"] and out["dist_traveled"] == 0.9


def test_stop_drive_drains_when_already_finished():
    p = _FakeDrivePopen(["x"])
    p._polled = 0  # worker already exited (hit its self-bound, parent late)
    out = CruzrNav(CruzrConfig()).stop_drive(p)
    assert p.communicated is None  # no sentinel needed
    assert out["dist_traveled"] == 0.9


def test_lowlevel_base_drive_delegates():
    from jiuwensymbiosis.adapters.cruzr.lowlevel import CruzrLowLevel

    ll = CruzrLowLevel.__new__(CruzrLowLevel)
    ll._nav_obj = None
    calls = {}

    class _FakeNav:
        def start_drive(self, *, k_fwd=None, fwd_max_m=None):
            calls["start"] = {"k_fwd": k_fwd, "fwd_max_m": fwd_max_m}
            return "H"

        def drive_running(self, h):
            calls["running"] = h
            return True

        def stop_drive(self, h):
            calls["stop"] = h
            return {"ok": True, "dispatched": True, "dist_traveled": 1.5}

    ll._nav_obj = _FakeNav()
    assert ll.start_base_drive() == "H" and calls["start"] == {"k_fwd": None, "fwd_max_m": None}
    # fine-grasp servo threads a slower creep + tighter forward self-bound through to the worker
    assert ll.start_base_drive(k_fwd=0.6, fwd_max_m=0.4) == "H"
    assert calls["start"] == {"k_fwd": 0.6, "fwd_max_m": 0.4}
    assert ll.base_drive_running("H") is True and calls["running"] == "H"
    assert ll.stop_base_drive("H")["dist_traveled"] == 1.5 and calls["stop"] == "H"


def test_api_navigate_relative_tool(monkeypatch):
    from jiuwensymbiosis.adapters.cruzr.api import CruzrApi
    from jiuwensymbiosis.tools.builder import list_tool_meta

    class _LL:
        def navigate_relative(self, dx_m, dy_m=0.0, dyaw_rad=0.0):
            return {"ok": True, "got": [dx_m, dy_m, dyaw_rad]}

    class _Env:
        low_level = _LL()

        class cfg:
            default_arm = "left"

    api = CruzrApi(_Env())
    out = api.navigate_relative(0.4, 0.0, 0.1)
    assert out["ok"] and out["got"] == [0.4, 0.0, 0.1]
    meta = {m["name"]: m for m in list_tool_meta(api)}
    assert "navigate_relative" in meta
    assert "motion" in meta["navigate_relative"].get("tags", [])


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("dy", [-0.2, 0.2, -1e-12, 1e-12])
def test_differential_driver_rejects_strafe_before_starting_worker(monkeypatch, resident, dy):
    from unittest.mock import Mock

    run = Mock()
    monkeypatch.setattr(nav_mod.subprocess, "Popen", run)
    nav = CruzrNav(CruzrConfig(resident_workers=resident))
    request = Mock()
    monkeypatch.setattr(nav, "_resident_move_request", request)
    assert nav.navigate_relative(0, dy) == {"ok": False, "reason": "lateral_unsupported", "dispatched": False}
    run.assert_not_called()
    request.assert_not_called()


def test_strafe_rejection_does_not_hide_unconfirmed_worker_stop(monkeypatch):
    monkeypatch.setattr(nav_mod.subprocess, "Popen", lambda cmd, **k: _fake_proc("", rc=1))
    nav = CruzrNav(CruzrConfig())
    with pytest.raises(HardwareCleanupError, match="rc=1"):
        nav.navigate_relative(0.4)
    with pytest.raises(HardwareCleanupError, match="rc=1"):
        nav.navigate_relative(0, 0.2)
