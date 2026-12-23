# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Piper gripper: clock-ramped close bounded by the effort limit, measured grasp evidence, guarded open.

The fake fingers move at a finite speed, may start late, not at all or stall in mid-air, press on
what is between them with a force that grows with how far the command lies inside them, up to the
commanded effort limit (an object may give way under it, at once or slowly), and publish feedback
frames at their own rate, stamped on a clock of their own with jitter. The driver's time is the
fake clock, so a close takes no real time; a host stall makes one sleep last longer, leaving a gap
in the command stream.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import threading
from contextvars import copy_context
from types import SimpleNamespace

import numpy as np
import pytest

from jiuwensymbiosis.adapters.piper import lowlevel
from jiuwensymbiosis.adapters.piper.api import PiperApi
from jiuwensymbiosis.adapters.piper.config import PiperConfig
from jiuwensymbiosis.adapters.piper.env import PiperEnv
from jiuwensymbiosis.agent import run as task_runner
from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled, bind_cancel_token, cancellable_call
from jiuwensymbiosis.agent.fast import runner
from jiuwensymbiosis.agent.fast.runner import TrackingConfig, run_sequence
from jiuwensymbiosis.agent.fast.sequence import ActionStep
from jiuwensymbiosis.agent.live import LiveConfig, LiveExecutor, TaskBelief, require_live_support
from jiuwensymbiosis.agent.session import RobotSession
from jiuwensymbiosis.api.actions import CLOSE_GRIPPER
from jiuwensymbiosis.api.world_state import WorldState
from jiuwensymbiosis.rails.recovery import RecoveryRail, read_holding_payload, recover_session
from jiuwensymbiosis.tools.dispatch import ActionDispatch, begin_dispatch, dispatch_scope
from jiuwensymbiosis.tools.robot_control_tool import record_action
from tests.helpers import FakeCtx, RecordingRailSink

_OPEN_MM = 70.0
_EFFORT = 1000  # gripper_effort, 0.001 N·m
_PRESSING = 0.5 * _EFFORT  # what a reading must press with to count as pressing
_SPEED = 40.0  # the default gripper_close_speed_mm_s
_SETTLE_S = 0.8  # the default gripper_settle_s
_EPOCH = 1.8e9  # CAN frames carry wall-clock receive times
_SUPERSEDED = {
    "ok": False,
    "state": "unknown",
    "holding_payload": None,
    "reason": "superseded by another gripper command or a cancelled run",
}


class _Clock:
    """The driver's clocks. A sleep that reaches a stall's start lasts the stall longer (a host stall).

    A gripper command still running after a minute of this time fails instead of hanging.
    """

    def __init__(self, stalls=()):
        self.t = 0.0
        self.stalls = sorted(stalls)

    def monotonic(self):
        return self.t

    def time(self):
        return _EPOCH + self.t

    def sleep(self, seconds):
        seconds = max(0.0, float(seconds))
        while self.stalls and self.t + seconds >= self.stalls[0][0]:
            seconds += self.stalls.pop(0)[1]
        self.t += seconds
        if self.t > 60.0:
            raise TimeoutError(f"still running at t={self.t:.1f} s")


class _Dither:
    """An rng whose noise draws alternate between the low and the high end: readings that never stand still."""

    def __init__(self, noise):
        self.noise, self.high = noise, False

    def uniform(self, lo, hi):
        if hi != self.noise:  # the time stamp jitter
            return 0.0
        self.high = not self.high
        return hi if self.high else lo


class _Fingers:
    """The fake arm's gripper.

    The fingers chase the last command at ``speed`` mm/s, ``start_delay`` s after a command that found
    them idle (never when ``responds`` is False, not during ``stuck`` (start, end)), and stop on an
    object of ``object_mm`` between them. Pressing on it they exert ``kp`` effort per mm the command
    lies inside them, up to the commanded limit; an object of finite ``stiffness`` (effort per mm) gives
    way under that, and one that ``creeps`` shrinks at that rate (mm/s) while pressed, down to
    ``object_min_mm``. Frames are published every ``frame_s`` s, none during ``silent`` (start, end),
    with up to ``noise`` mm of error, stamped ``stamp_offset`` s off this host's clock with up to
    ``jitter`` s of jitter; their effort carries ``effort_sign`` (the SDK's is a signed int16). Every
    command is recorded: its width (``commands``), effort limit (``efforts``) and time (``times``).
    """

    def __init__(self, arm, clock, *, speed=590.0, frame_s=1 / 60, kp=150.0):
        self.clock, self.speed, self.frame_s, self.kp = clock, speed, frame_s, kp
        self.start_delay, self.responds, self.noise, self.silent, self.stuck = 0.0, True, 0.0, None, None
        self.closed_mm = 0.0  # where fingers closing on nothing stop
        self.stroke_mm = math.inf  # where fingers opening stop
        self.object_mm: float | None = None
        self.stiffness = math.inf
        self.creeps, self.object_min_mm = 0.0, 0.0
        self.effort_field, self.effort_sign = True, 1
        self.rate = 60.0  # the SDK's frame-rate field; freshness must not depend on it
        self.stamp_offset, self.jitter = 0.0, 0.004
        self.width = self.target = _OPEN_MM
        self.limit = _EFFORT
        self.commands: list[float] = []
        self.efforts: list[int] = []
        self.times: list[float] = []
        self._t = clock.t
        self._moves_from = clock.t
        self._commanded_at = -1.0
        self._frame: tuple[float, float, float, float] | None = None  # (published at, stamp, width, effort)
        self._rng = random.Random(0)
        arm.GripperCtrl = self._command
        arm.GetArmGripperMsgs = self._read

    def clear(self) -> None:
        self.commands.clear()
        self.efforts.clear()
        self.times.clear()

    def _rest(self) -> float:
        """Where the fingers come to rest under the current command."""
        if self.object_mm is None or self.target >= self.object_mm:
            return min(max(self.target, self.closed_mm), self.stroke_mm)
        if math.isinf(self.stiffness):
            return self.object_mm
        give = min(self.kp * (self.object_mm - self.target) / (self.stiffness + self.kp), self.limit / self.stiffness)
        return self.object_mm - give

    def _advance(self) -> None:
        now = self.clock.t
        start = max(self._t, self._moves_from)
        if self.stuck is not None and self.stuck[0] <= now < self.stuck[1]:
            start = now
        elif self.stuck is not None and start < self.stuck[1] <= now:
            start = max(start, self.stuck[1])
        pressed = self.object_mm is not None and self.target < self.object_mm and self.width <= self.object_mm + 1e-6
        if pressed and self.creeps:
            self.object_mm = max(self.object_min_mm, self.object_mm - self.creeps * (now - self._t))
        self._t = now
        if not self.responds or now <= start:
            return
        goal, step = self._rest(), self.speed * (now - start)
        self.width = goal if abs(goal - self.width) <= step else self.width + math.copysign(step, goal - self.width)

    def effort(self) -> float:
        """What the fingers press with now (0.001 N·m)."""
        self._advance()
        touching = self.object_mm is not None and self.width <= self.object_mm + 1e-6
        return min(self.kp * max(0.0, self.width - self.target), float(self.limit)) if touching else 0.0

    def _command(self, width, effort, *_args):
        self._advance()
        idle = self.clock.t - self._commanded_at > 0.1 and abs(self.width - self._rest()) < 1e-6
        if idle:  # a new motion starts late
            self._moves_from = self.clock.t + self.start_delay
        self._commanded_at = self.clock.t
        self.target, self.limit = width / 1000.0, effort
        self.commands.append(self.target)
        self.efforts.append(effort)
        self.times.append(self.clock.t)

    def _read(self):
        now = self.clock.t
        published = math.floor(now / self.frame_s) * self.frame_s
        if self.silent is not None and self.silent[0] <= published < self.silent[1]:
            published = math.ceil(self.silent[0] / self.frame_s - 1.0) * self.frame_s  # the last one before
        if published >= 0.0 and (self._frame is None or published > self._frame[0]):
            stamp = _EPOCH + self.stamp_offset + published + self._rng.uniform(-self.jitter, self.jitter)
            width = self.width + self._rng.uniform(-self.noise, self.noise)
            self._frame = (published, stamp, width, self.effort())
        _, stamp, width, effort = self._frame if self._frame is not None else (0.0, 0.0, 0.0, 0.0)
        state = SimpleNamespace(grippers_angle=round(width * 1000.0))
        if self.effort_field:
            state.grippers_effort = round(self.effort_sign * effort)
        return SimpleNamespace(time_stamp=stamp, Hz=self.rate, gripper_state=state)


@pytest.fixture
def gripper_robot(piper_factory, monkeypatch):
    """A connected Piper with fake fingers, standing open at ``_OPEN_MM``.

    With ``opened`` (the default) the Env opened them once, so the command in force is that open
    width, as after the open every pick starts with, and that open settled: the hand is known
    empty. Without it the command in force is the one connect sent, and what is held is unknown.
    """

    def build(*, stalls=(), clock=None, config=None, opened=True, **fingers):
        robot = piper_factory(gripper_open_mm=_OPEN_MM, **(config or {}))
        clock = clock or _Clock(stalls)
        monkeypatch.setattr(lowlevel, "time", clock)
        fake = _Fingers(robot.arm, clock, **fingers)
        if opened:
            assert robot.env.open_gripper() is True
            fake.clear()
        return robot, fake

    return build


def _ramp(start, speed, times, t0):
    """The clock ramp's command (mm) at each of ``times``, for a close that began at ``t0``."""
    return [max(0.0, start - speed * (t - t0)) for t in times]


def _assert_clock_ramp(fingers, start=_OPEN_MM, speed=_SPEED, t0=None):
    """The commands of one close: the clock ramp from ``start`` at ``t0``, never wider, the last exactly 0."""
    t0 = fingers.times[0] if t0 is None else t0
    assert fingers.commands == pytest.approx(_ramp(start, speed, fingers.times, t0), abs=1e-3)
    assert np.diff([start, *fingers.commands]).max() <= 0.0
    assert fingers.commands[-1] == 0.0
    assert set(fingers.efforts) == {_EFFORT}


def _efforts(robot, fingers):
    """What the fingers press with at every command and every feedback read from now on."""
    found = []
    command, read = robot.arm.GripperCtrl, robot.arm.GetArmGripperMsgs

    def sent(*args):
        command(*args)
        found.append(fingers.effort())

    def readback():
        found.append(fingers.effort())
        return read()

    robot.arm.GripperCtrl, robot.arm.GetArmGripperMsgs = sent, readback
    return found


# --------------------------------------------------------------------------- the ramp
@pytest.mark.parametrize("speed", [10.0, _SPEED, 100.0])
@pytest.mark.parametrize("object_mm", [None, 30.0])
def test_a_close_is_the_clock_ramp_from_the_command_in_force_down_to_exactly_zero(gripper_robot, speed, object_mm):
    robot, fingers = gripper_robot(config={"gripper_close_speed_mm_s": speed})
    fingers.object_mm = object_mm
    began = fingers.clock.t

    robot.api.close_gripper()

    _assert_clock_ramp(fingers, speed=speed, t0=began)
    assert fingers.commands[0] == _OPEN_MM


def test_a_host_stall_makes_one_larger_step_to_where_the_clock_got(gripper_robot):
    robot, fingers = gripper_robot(stalls=[(0.5, 0.5)])
    fingers.object_mm = 30.0
    began = fingers.clock.t

    robot.api.close_gripper()

    _assert_clock_ramp(fingers, t0=began)
    assert -np.diff(fingers.commands).min() == pytest.approx(_SPEED * (0.5 + lowlevel._GRIPPER_POLL_S), abs=0.01)


def test_feedback_changes_no_command(gripper_robot):
    # The same close under the same clock: on nothing, on an object, on a soft one, and without feedback.
    sent = []
    for case in ("nothing", "object", "soft", "silent"):
        robot, fingers = gripper_robot()
        if case != "nothing":
            fingers.object_mm, fingers.stiffness = 30.0, (100.0 if case == "soft" else math.inf)
        if case == "silent":
            fingers.silent = (0.0, math.inf)
        began = fingers.clock.t
        robot.api.close_gripper()
        sent.append([(round(t - began, 9), width) for t, width in zip(fingers.times, fingers.commands, strict=True)])

    assert sent[1:] == [sent[0]] * 3


# --------------------------------------------------------------------------- one fixed deadline
def _deadline_s(start=_OPEN_MM, speed=_SPEED, settle=_SETTLE_S):
    return start / speed + settle


@pytest.mark.parametrize(
    "case",
    ["dithering closed", "noisy", "creeping object", "no feedback", "feedback stops", "slow fingers", "ignored"],
)
def test_a_close_ends_by_its_deadline_whatever_the_fingers_read(gripper_robot, case):
    config = {"gripper_close_speed_mm_s": 100.0} if case == "dithering closed" else {}
    speed = config.get("gripper_close_speed_mm_s", _SPEED)
    robot, fingers = gripper_robot(config=config, speed=20.0 if case == "slow fingers" else 590.0)
    if case == "dithering closed":  # stopped at 1.2 mm, readings 0.4 mm apart frame after frame
        fingers.closed_mm, fingers.noise, fingers._rng = 1.2, 0.2, _Dither(0.2)
    elif case == "noisy":
        fingers.noise = 0.5  # more than standing still allows
    elif case == "creeping object":  # fingers still sinking into it never stand still
        fingers.object_mm, fingers.creeps, fingers.object_min_mm = 50.0, 4.0, 5.0
    elif case == "no feedback":
        fingers.silent = (fingers.clock.t - 0.02, math.inf)
        fingers.clock.sleep(0.6)
    elif case == "feedback stops":
        fingers.silent = (fingers.clock.t + 0.5, math.inf)
    elif case == "ignored":
        fingers.responds = False
    began = fingers.clock.t

    result = robot.api.close_gripper()

    assert fingers.clock.t - began <= _deadline_s(speed=speed) + lowlevel._GRIPPER_POLL_S + 1e-9
    assert "contact" not in result and result["width_mm"] is None
    _assert_clock_ramp(fingers, speed=speed, t0=began)


def test_a_close_from_closed_fingers_waits_only_the_settle_time(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.noise = 0.5
    robot.api.close_gripper()
    began, sent = fingers.clock.t, len(fingers.commands)

    robot.api.close_gripper()

    assert fingers.commands[sent:] == [0.0]
    assert fingers.clock.t - began <= _SETTLE_S + lowlevel._GRIPPER_POLL_S + 1e-9


def test_the_verdict_reads_only_frames_from_after_the_last_command(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0  # the fingers stand on it long before the ramp reaches 0

    robot.api.close_gripper()

    zero_at = fingers.times[-1]
    assert fingers.clock.t - zero_at >= lowlevel._GRIPPER_STALL_WINDOW_S


def test_a_host_stall_at_the_end_of_the_ramp_does_not_extend_the_deadline(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.noise = 0.5  # never still: only the deadline ends the close
    began = fingers.clock.t
    stall_at, stall_s = _OPEN_MM / _SPEED - 0.01, 1.0  # just before the ramp reaches 0
    fingers.clock.stalls = [(began + stall_at, stall_s)]

    robot.api.close_gripper()

    assert fingers.commands[-1] == 0.0
    assert fingers.times[-1] - began >= stall_at + stall_s  # the 0 went out after the stall
    ended = fingers.clock.t - began
    assert ended <= max(_deadline_s(), stall_at + stall_s) + lowlevel._GRIPPER_POLL_S + 1e-9


# --------------------------------------------------------------------------- where the close starts
def test_after_connect_the_command_in_force_is_the_enable_commands_zero(gripper_robot):
    robot, fingers = gripper_robot(opened=False)
    assert robot.arm.gripper_commands == [(0, _EFFORT, lowlevel._GRIPPER_ENABLE, 0)]  # what connect sends
    # Something stayed held across the reconnect and the firmware acted on the enable command.
    fingers.object_mm, fingers.width = 30.0, 30.0
    fingers._command(*robot.arm.gripper_commands[0])
    pressed = fingers.effort()
    assert pressed == _EFFORT
    efforts = _efforts(robot, fingers)

    result = robot.api.close_gripper()

    assert fingers.commands[1:] == [0.0]  # never wider than the 0 in force: the hold is not loosened
    assert min(efforts) == pressed
    assert result["contact"] is True


@pytest.mark.parametrize(
    ("width", "object_mm", "effort_field", "expected"),
    [(0.0, None, True, False), (30.0, 30.0, True, True), (30.0, None, True, None), (0.0, None, False, None)],
)
def test_live_startup_reads_empty_gripper_without_sending_a_command(
    gripper_robot, width, object_mm, effort_field, expected
):
    robot, fingers = gripper_robot(opened=False)
    fingers.width = fingers.target = width
    fingers.object_mm, fingers.effort_field = object_mm, effort_field
    if object_mm is not None:
        fingers.target = 0.0  # still holding against the startup command
    assert robot.env.holding_payload is None
    assert robot.api.read_startup_holding_payload() is expected
    assert robot.env.holding_payload is expected
    assert not fingers.commands


@pytest.mark.parametrize("feedback", ["missing", "timeout"])
def test_live_startup_leaves_payload_unknown_without_stationary_feedback(gripper_robot, monkeypatch, feedback):
    robot, fingers = gripper_robot(opened=False, frame_s=2.0)
    fingers.width = fingers.target = 0.0
    if feedback == "missing":
        monkeypatch.setattr(robot.arm, "GetArmGripperMsgs", None)

    assert robot.api.read_startup_holding_payload() is None
    assert robot.env.holding_payload is None and not fingers.commands


def test_live_startup_does_not_replace_payload_state_after_a_gripper_command(gripper_robot):
    robot, fingers = gripper_robot(opened=False)
    fingers.width = fingers.target = 0.0
    assert robot.env.set_gripper_width(0.0) is True
    assert robot.env.holding_payload is None
    fingers.clear()

    assert robot.api.read_startup_holding_payload() is None
    assert robot.env.holding_payload is None and not fingers.commands


def test_live_startup_read_drops_verdict_if_superseded_before_recording(gripper_robot, monkeypatch):
    robot, fingers = gripper_robot(opened=False)
    fingers.width = fingers.target = 0.0
    driver = robot.env.low_level
    measured_close = driver._measured_close

    def measure_as_another_command_takes_over(frame):
        assert robot.env.set_gripper_width(0.0) is True
        return measured_close(frame)

    monkeypatch.setattr(driver, "_measured_close", measure_as_another_command_takes_over)

    assert robot.api.read_startup_holding_payload() is None
    assert robot.env.holding_payload is None and fingers.commands == [0.0]


def test_live_startup_empty_gripper_allows_recovery_after_first_observation_move_fails(gripper_robot, monkeypatch):
    robot, fingers = gripper_robot(opened=False, config={"home_use_init_pose": True})
    fingers.width = fingers.target = 0.0
    token, belief = CancelToken(), TaskBelief()
    errors, recoveries = [], []

    def fail_observation_move(*_args, **_kwargs):
        assert not fingers.commands
        raise RuntimeError("observation pose refused")

    def recover_home():
        recoveries.append("home")
        return {"ok": True}

    def emit(tag, payload):
        if tag == "live_error":
            errors.append(payload)
            token.set()

    session = RobotSession(env=robot.env, api=robot.api, name="piper")
    executor = LiveExecutor(
        session, belief, LiveConfig(), body=require_live_support(session), emit=emit, perceive=lambda: None, token=token
    )
    monkeypatch.setattr(executor, "_at_home", lambda: False)
    monkeypatch.setattr(executor, "_move", fail_observation_move)
    monkeypatch.setattr(robot.api, "home", recover_home)

    assert robot.env.holding_payload is None
    with pytest.raises(RunCancelled):
        executor.run()

    assert [(event["released"], event["homed"]) for event in errors] == [(True, True)]
    assert recoveries == ["home"] and fingers.commands == [_OPEN_MM]
    assert not belief.view.perception_needed and not executor.busy


def test_a_close_taking_over_an_opening_starts_from_the_command_in_force(gripper_robot):
    clock = _PausingClock(at=math.inf)
    robot, fingers = gripper_robot(clock=clock, frame_s=1 / 30)
    robot.api.close_gripper()  # closed on nothing
    clock.at = clock.t + 0.08  # the open is held 80 ms in, its fingers still opening
    thread, box = _close_in_a_thread(robot, clock, robot.api.open_gripper)
    widths, command = [], robot.arm.GripperCtrl

    def record(*args):
        fingers._advance()
        widths.append(fingers.width)
        command(*args)

    robot.arm.GripperCtrl = record
    sent = len(fingers.commands)
    began = clock.t
    robot.api.close_gripper()  # takes over from the open
    clock.released.set()
    thread.join(5.0)

    assert widths[0] < _OPEN_MM - 10.0  # the fingers were still well short of the open width
    assert fingers.commands[sent] == _OPEN_MM  # the open's command: not inside the moving fingers
    assert fingers.commands[sent:] == pytest.approx(_ramp(_OPEN_MM, _SPEED, fingers.times[sent:], began), abs=1e-3)
    assert box["result"] == _SUPERSEDED


@pytest.mark.parametrize(
    "stiffness, kp, effort_field",
    [
        (math.inf, 150.0, True),
        (math.inf, 150.0, False),  # the effort reading stopped
        (200.0, 150.0, True),
        (math.inf, 20.0, True),  # held with less than half the effort limit
    ],
)
def test_closing_again_on_a_held_object_never_widens_or_lowers_the_effort(gripper_robot, stiffness, kp, effort_field):
    robot, fingers = gripper_robot(kp=kp)
    fingers.object_mm, fingers.stiffness = 30.0, stiffness
    robot.api.close_gripper()
    hold, pressed = fingers.commands[-1], fingers.effort()
    assert pressed > 0.0
    fingers.effort_field = effort_field
    efforts, sent = _efforts(robot, fingers), len(fingers.commands)

    robot.api.close_gripper()

    assert max(fingers.commands[sent:]) <= hold
    assert set(fingers.efforts[sent:]) == {_EFFORT}
    assert min(efforts) >= pressed - 1e-6


def test_closing_on_an_object_a_width_command_holds_never_widens_it(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0
    assert robot.env.set_gripper_width(20.0) is None  # held back at 30, short of the width
    pressed = fingers.effort()
    efforts, sent = _efforts(robot, fingers), len(fingers.commands)
    began = fingers.clock.t

    robot.api.close_gripper()

    assert fingers.commands[sent:] == pytest.approx(_ramp(20.0, _SPEED, fingers.times[sent:], began), abs=1e-3)
    assert min(efforts) >= pressed - 1e-6


def test_a_width_command_with_its_own_effort_is_followed_by_a_close_at_the_configured_effort(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0
    robot.env.low_level.set_gripper_width(40.0, effort=3000)
    sent = len(fingers.commands)

    robot.api.close_gripper()

    assert fingers.efforts[sent - 1] == 3000
    assert set(fingers.efforts[sent:]) == {_EFFORT}


# --------------------------------------------------------------------------- the verdict
@pytest.mark.parametrize(
    "fingers_set, contact, width",
    [
        ({"object_mm": 30.0}, True, 30.0),
        ({"object_mm": 30.0, "stiffness": 200.0}, True, 25.0),  # pressed in until it bears the effort limit
        ({"object_mm": 30.0, "effort_sign": -1}, True, 30.0),  # the SDK's effort is signed
        ({"object_mm": 30.0, "kp": 20.0}, True, 30.0),  # 600 at 30 mm inside
        ({"object_mm": 30.0, "kp": 12.0}, None, None),  # 360 at 30 mm inside: apart without pressing
        ({"closed_mm": 0.6}, False, 0.6),  # closed on nothing they stop at 0-0.9 mm
        ({"object_mm": 1.5, "kp": 400.0}, None, None),  # pressing while closed
        ({"object_mm": 30.0, "effort_field": False}, None, None),
        ({"effort_field": False}, None, None),
        ({"stuck": (0.3, math.inf)}, None, None),  # stalled apart in mid-air
        ({"responds": False}, None, None),  # standing open, ignoring the close
    ],
)
def test_the_still_reading_after_the_close_decides_the_grasp(gripper_robot, fingers_set, contact, width):
    kp = fingers_set.pop("kp", 150.0)
    robot, fingers = gripper_robot(kp=kp)
    for name, value in fingers_set.items():
        setattr(fingers, name, value)

    result = robot.api.close_gripper()

    assert result.get("contact") is contact
    assert result["width_mm"] == (None if width is None else pytest.approx(width, abs=0.15))
    assert result["ok"] is True and result["state"] == "closed"
    if contact is None:  # the command ran, but whether anything is held is unknown, and says so
        assert result["holding_payload"] is None and "unknown" in result["reason"]
    else:
        assert "holding_payload" not in result and "reason" not in result
    assert set(result) <= set(CLOSE_GRIPPER.result_schema()["properties"])


@pytest.mark.parametrize("effort_field", [True, False])
def test_an_unknown_close_establishes_no_payload_in_the_execution_memory(gripper_robot, effort_field):
    robot, fingers = gripper_robot()
    fingers.object_mm, fingers.effort_field = 30.0, effort_field  # without an effort reading: unknown
    record_action(robot.api, robot.api.open_gripper, {}, robot.api.open_gripper())
    assert "payload.clear" in robot.api.memory.self_state

    result = robot.api.close_gripper()
    record_action(robot.api, robot.api.close_gripper, {}, result)

    payload = {token for token in robot.api.memory.self_state if token.startswith("payload.")}
    assert payload == ({"payload.held"} if effort_field else set())


@pytest.mark.parametrize("case", ["closed while pressing", "apart without pressing"])
def test_a_close_whose_effort_reading_does_not_tell_leaves_what_is_held_unknown(gripper_robot, case):
    # Both readings carry an effort; it is the opening and the effort disagreeing that leaves the
    # verdict, and with it what the hand holds, unknown.
    robot, fingers = gripper_robot(kp=2000.0)
    if case == "closed while pressing":
        fingers.object_mm = 1.5  # thinner than a grasp
    else:
        fingers.stuck = (fingers.clock.t + 0.3, math.inf)  # stalls in mid-air, nothing between the fingers

    assert "contact" not in robot.api.close_gripper()

    assert robot.env.holding_payload is None
    fingers.object_mm, fingers.stuck = None, None
    robot.api.open_gripper(40.0)
    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)  # unknown: it opens fully


# --------------------------------------------------------------------------- the effort ceiling
_CEILING = 2086  # the effort reading saturates here (bench, 2026-11-21: 2058-2086 at limits 3000 and 5000)


@pytest.mark.parametrize("effort", [4000, 5000])
def test_a_grasp_is_confirmed_at_an_effort_above_what_the_reading_can_show(gripper_robot, effort):
    robot, fingers = gripper_robot(config={"gripper_effort": effort}, kp=2000.0)
    fingers.object_mm = 30.0
    read = robot.arm.GetArmGripperMsgs

    def saturated():
        msg = read()
        msg.gripper_state.grippers_effort = min(msg.gripper_state.grippers_effort, _CEILING)
        return msg

    robot.arm.GetArmGripperMsgs = saturated

    result = robot.api.close_gripper()

    assert result["contact"] is True and result["width_mm"] == pytest.approx(30.0, abs=0.15)
    assert set(fingers.efforts) == {effort}  # the limit sent is still the configured one


def test_closed_fingers_pressing_at_the_reading_ceiling_are_not_taken_for_empty(gripper_robot):
    robot, fingers = gripper_robot(config={"gripper_effort": 5000}, kp=2000.0)
    fingers.object_mm = 1.5  # pressing on something thinner than a grasp, at what the reading can show
    read = robot.arm.GetArmGripperMsgs

    def saturated():
        msg = read()
        msg.gripper_state.grippers_effort = min(msg.gripper_state.grippers_effort, _CEILING)
        return msg

    robot.arm.GetArmGripperMsgs = saturated

    assert "contact" not in robot.api.close_gripper()


def test_above_the_ceiling_pressing_takes_half_of_the_ceiling_not_less(gripper_robot):
    # At gripper_effort 4000 the fingers can show 2000, so pressing takes 1000: closed fingers
    # reading 750 do not press, and so closed on nothing.
    robot, fingers = gripper_robot(config={"gripper_effort": 4000}, kp=500.0)
    fingers.object_mm = 1.5  # 750 at 1.5 mm inside the fingers

    result = robot.api.close_gripper()

    assert fingers.effort() == pytest.approx(750.0)
    assert result["contact"] is False


def test_without_any_feedback_the_close_ends_at_zero_within_the_effort_limit_and_reports_unknown(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.silent = (-1.0, math.inf)  # no frame since connect: the SDK's placeholder never proves fresh
    fingers.clock.sleep(0.6)
    began = fingers.clock.t

    result = robot.api.close_gripper()

    _assert_clock_ramp(fingers, t0=began)
    assert "contact" not in result and result["width_mm"] is None
    assert fingers.clock.t - began == pytest.approx(_deadline_s(), abs=lowlevel._GRIPPER_POLL_S)


def test_sparse_frames_still_give_a_verdict(gripper_robot):
    robot, fingers = gripper_robot(frame_s=0.25)  # 4 Hz
    fingers.object_mm = 30.0

    assert robot.api.close_gripper()["contact"] is True


def test_closing_fingers_already_closed_on_nothing_says_so_without_a_warning(gripper_robot, caplog):
    robot, fingers = gripper_robot()
    fingers.closed_mm = 0.6
    assert robot.api.close_gripper()["contact"] is False

    caplog.clear()  # an earlier test may have left the framework logger at INFO
    with caplog.at_level(logging.WARNING, logger=lowlevel.__name__):
        result = robot.api.close_gripper()

    assert result["contact"] is False and result["width_mm"] == pytest.approx(0.6, abs=0.1)
    assert caplog.records == []


# --------------------------------------------------------------------------- feedback freshness
def test_freshness_is_the_frame_age_not_the_sdk_rate_field(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.rate = 0.0  # the SDK's rate window reads 0 after a short pause; the frame is still fresh
    assert robot.env.gripper_width_mm() == pytest.approx(_OPEN_MM)
    fingers.silent = (0.0, 10.0)
    fingers.clock.sleep(0.6)
    assert robot.env.gripper_width_mm() is None


def test_a_frozen_frame_stamped_ahead_of_this_host_goes_stale(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.stamp_offset = 100.0
    assert robot.env.gripper_width_mm() == pytest.approx(_OPEN_MM)
    fingers.object_mm = 30.0
    fingers.silent = (0.0, 10.0)
    fingers.clock.sleep(0.6)

    assert robot.env.gripper_width_mm() is None
    assert "contact" not in robot.api.close_gripper()


def test_a_frame_first_read_after_a_long_idle_must_prove_itself_fresh(gripper_robot):
    robot, fingers = gripper_robot()
    assert robot.env.gripper_width_mm() == pytest.approx(_OPEN_MM)
    fingers.silent = (fingers.clock.t + 0.3, math.inf)  # frames for a while longer, unread, then none
    fingers.clock.sleep(2.0)

    assert robot.env.gripper_width_mm() is None  # its last frame came 1.7 s ago


def test_a_frame_first_read_after_a_long_idle_is_waited_for_while_frames_keep_coming(gripper_robot):
    robot, fingers = gripper_robot()
    assert robot.env.gripper_width_mm() == pytest.approx(_OPEN_MM)
    fingers.clock.sleep(2.0)  # the arm moves for a while; nobody reads the gripper

    assert robot.env.gripper_width_mm() == pytest.approx(_OPEN_MM)
    assert fingers.clock.t - 2.0 <= lowlevel._GRIPPER_FEEDBACK_MAX_AGE_S + lowlevel._GRIPPER_POLL_S


def test_a_failed_read_does_not_vouch_for_the_frame_read_after_it(gripper_robot):
    robot, fingers = gripper_robot()
    assert robot.env.gripper_width_mm() == pytest.approx(_OPEN_MM)
    fingers.silent = (fingers.clock.t + 0.2, math.inf)  # one more frame nobody reads, then none
    read = robot.arm.GetArmGripperMsgs

    def unreadable():
        raise OSError("CAN rx error")

    robot.arm.GetArmGripperMsgs = unreadable
    for _ in range(50):  # a second of reads that all fail
        assert robot.env.gripper_width_mm() is None
        fingers.clock.sleep(0.02)
    robot.arm.GetArmGripperMsgs = read

    assert robot.env.gripper_width_mm() is None  # the frame it now reads first came 0.8 s ago


def test_a_frame_from_before_a_time_does_not_count_after_it(gripper_robot):
    robot, fingers = gripper_robot(frame_s=0.1)
    driver = robot.env.low_level
    assert driver.gripper_width_mm() == pytest.approx(_OPEN_MM)
    fingers.clock.sleep(0.15)
    robot.arm.GetArmGripperMsgs()  # a frame arrives while the driver is not reading
    fingers.width = fingers.target = 50.0  # then the fingers stand elsewhere
    after = fingers.clock.t

    assert driver._frame_since(after) is None  # the frame it first reads now came before ``after``
    fingers.clock.sleep(0.1)
    assert driver._frame_since(after).width_mm == pytest.approx(50.0)


def test_a_frame_a_blocking_read_returns_is_not_taken_to_have_come_before_the_read_ended(gripper_robot):
    robot, fingers = gripper_robot()
    driver, read = robot.env.low_level, robot.arm.GetArmGripperMsgs
    driver.gripper_width_mm()

    def blocking():  # the SDK call blocks, and the frame it returns arrived meanwhile
        fingers.clock.sleep(0.1)
        return read()

    robot.arm.GetArmGripperMsgs = blocking
    frames = [driver._gripper_frame()]
    robot.arm.GetArmGripperMsgs = read
    for _ in range(4):
        fingers.clock.sleep(0.02)
        frames.append(driver._gripper_frame())

    assert not lowlevel._stood_still(frames)  # the frames are known to span 0.06 s, less than a stall window


@pytest.mark.parametrize("offset", [-100.0, 3600.0])
def test_frames_stamped_off_this_hosts_clock_count_while_they_keep_coming(gripper_robot, offset):
    robot, fingers = gripper_robot()
    fingers.stamp_offset, fingers.object_mm = offset, 30.0

    result = robot.api.close_gripper()

    assert result["contact"] is True and result["width_mm"] == pytest.approx(30.0, abs=0.1)


# --------------------------------------------------------------------------- another command, a cancelled run
class _PausingClock(_Clock):
    """Holds the closing thread in its first sleep past ``at`` until released: a close still running.

    ``after_release`` counts the sleeps that thread takes once released.
    """

    def __init__(self, at):
        super().__init__()
        self.at, self.closer, self.after_release = at, None, 0
        self.reached, self.released = threading.Event(), threading.Event()

    def sleep(self, seconds):
        if threading.get_ident() == self.closer:
            if self.released.is_set():
                self.after_release += 1
            elif self.t >= self.at:
                self.reached.set()
                assert self.released.wait(5.0)
        super().sleep(seconds)


def _close_in_a_thread(robot, clock, action=None):
    """Run ``action`` (the Api's close by default) in a thread held by ``clock``; (the thread, its result box)."""
    box = {}

    def run():
        clock.closer = threading.get_ident()
        box["result"] = (action or robot.api.close_gripper)()

    context = copy_context()
    thread = threading.Thread(target=context.run, args=(run,))
    thread.start()
    assert clock.reached.wait(5.0)
    return thread, box


@pytest.mark.parametrize("command", ["open", "width", "close"])
@pytest.mark.parametrize("at", [0.5, 1.85])  # on the ramp, or waiting for a still reading after it
def test_any_other_gripper_command_ends_a_running_close_at_once(gripper_robot, command, at):
    clock = _PausingClock(at=at)
    robot, fingers = gripper_robot(clock=clock)
    fingers.object_mm = 30.0
    thread, box = _close_in_a_thread(robot, clock)

    if command == "open":
        robot.api.open_gripper()
    elif command == "width":
        robot.env.set_gripper_width(60.0)
    else:
        robot.env.close_gripper()
    sent = list(fingers.commands)
    clock.released.set()
    thread.join(5.0)

    assert not thread.is_alive()
    assert fingers.commands == sent  # the abandoned close sent nothing after the other command
    assert clock.after_release == 0  # and ended without another poll
    assert box["result"] == _SUPERSEDED


def test_cancelling_the_run_ends_a_running_close(gripper_robot):
    clock = _PausingClock(at=0.5)
    robot, fingers = gripper_robot(clock=clock)
    fingers.object_mm = 30.0
    token = CancelToken()
    with bind_cancel_token(token):
        thread, box = _close_in_a_thread(robot, clock)

    token.set()
    sent = list(fingers.commands)
    clock.released.set()
    thread.join(5.0)

    assert not thread.is_alive() and fingers.commands == sent
    assert box["result"] == _SUPERSEDED
    assert clock.after_release == 0  # the watch ended it at its next poll, the one the sleep it was held in led to
    resumed = len(sent)
    robot.api.close_gripper()
    assert fingers.commands[resumed:]


@pytest.mark.parametrize("action", ["close", "open", "partial open", "env width", "driver close"])
def test_a_gripper_command_that_begins_after_the_run_was_cancelled_sends_nothing(gripper_robot, action):
    robot, fingers = gripper_robot()
    if action == "partial open":
        robot.api.close_gripper()  # on nothing: the width would be honoured
    token = CancelToken()
    token.set()
    sent, began = len(fingers.commands), fingers.clock.t

    with bind_cancel_token(token):
        if action == "close":
            result = robot.api.close_gripper()
        elif action == "open":
            result = robot.api.open_gripper()
        elif action == "partial open":
            result = robot.api.open_gripper(40.0)
        elif action == "env width":
            result = robot.env.set_gripper_width(40.0)
        else:
            result = robot.env.low_level.close_gripper_guarded()

    assert fingers.commands[sent:] == []
    assert fingers.clock.t == began  # ended at once, without a poll
    assert result == {"env width": False, "driver close": None}.get(action, _SUPERSEDED)


@pytest.mark.parametrize("what", ["close", "open"])
def test_a_cancel_while_waiting_after_the_last_command_ends_the_wait_at_the_next_poll(gripper_robot, what):
    # A close waiting for a still reading after its ramp, or an open waiting to settle: neither
    # sends anything more, but without the watch only the deadline would end the wait.
    clock = _PausingClock(at=1.85 if what == "close" else 0.05)
    robot, fingers = gripper_robot(clock=clock, opened=what == "close")
    fingers.noise = 0.5  # never still
    if what == "open":
        fingers.width = fingers.target = 20.0
        fingers.responds = False  # never gets there
    token = CancelToken()
    with bind_cancel_token(token):
        thread, box = _close_in_a_thread(robot, clock, None if what == "close" else robot.api.open_gripper)

    token.set()
    clock.released.set()
    thread.join(5.0)

    assert not thread.is_alive() and box["result"] == _SUPERSEDED
    assert clock.after_release <= 1


def test_an_abandoned_close_stops_after_run_robot_task_restores_the_session_token(gripper_robot, monkeypatch):
    clock = _PausingClock(at=0.5)
    robot, fingers = gripper_robot(clock=clock)
    session = RobotSession(env=robot.env, api=robot.api, name="piper")
    token = CancelToken()
    next_token = CancelToken()
    outcome = {}

    def run_fast_task(_session, _query, _config, _conversation_id, active_token):
        def close():
            clock.closer = threading.get_ident()
            outcome["gripper"] = robot.api.close_gripper()

        return cancellable_call(close, active_token, poll=0.01)

    monkeypatch.setattr(task_runner, "_run_fast_task", run_fast_task)

    def invoke():
        try:
            task_runner.run_robot_task(session, "close", cancel_token=token)
        except RunCancelled:
            outcome["cancelled"] = True

    task = threading.Thread(target=invoke)
    task.start()
    try:
        assert clock.reached.wait(5.0)
        token.set()
        task.join(5.0)
        assert not task.is_alive() and outcome["cancelled"]
        assert session.cancel_token is None and session.cleanup_report().pending_work
        with pytest.raises(RuntimeError, match="pending work"):
            with session.task_scope(next_token):
                pass
        sent = list(fingers.commands)
    finally:
        clock.released.set()
        task.join(5.0)
    assert token.wait_for_idle(5.0)

    assert outcome["gripper"] == _SUPERSEDED
    assert fingers.commands == sent
    with session.task_scope(next_token):
        assert robot.api.open_gripper()["settled"]
    assert fingers.commands[len(sent) :] == [pytest.approx(_OPEN_MM)]


@pytest.mark.parametrize("route", ["recover_session", "env"])
def test_a_release_the_driver_refuses_is_not_reported_as_released(gripper_robot, route):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0
    robot.api.close_gripper()
    token = CancelToken()
    token.set()
    sent = len(fingers.commands)

    with bind_cancel_token(token):
        if route == "env":
            with pytest.raises(RuntimeError, match="superseded"):
                robot.env.set_end_effector(False)
        else:
            session = SimpleNamespace(api=robot.api, env=robot.env)
            assert recover_session(session, release=True, home=False, log_prefix="test") == (False, False)
    assert fingers.commands[sent:] == []


@pytest.mark.parametrize("release_via_env", [False, True], ids=["api", "env-fallback"])
def test_recovery_release_stops_with_direct_session_token(gripper_robot, monkeypatch, release_via_env):
    clock = _PausingClock(at=math.inf)
    robot, fingers = gripper_robot(clock=clock, opened=False)
    fingers.width = fingers.target = 20.0
    fingers.responds = False
    assert robot.env.gripper_width_mm() == pytest.approx(20.0)
    clock.at = clock.t + 0.05

    # The chat host sets the session token and invokes the rail without a task scope.
    session = RobotSession(env=robot.env, api=robot.api, name="piper")
    session.cancel_token = token = CancelToken()
    if release_via_env:
        monkeypatch.setattr(robot.api, "open_gripper", None)
    sink = RecordingRailSink()
    rail = RecoveryRail(session, trace_sink=sink)
    ctx = FakeCtx(tool_name="goto_xyzr", exception=RuntimeError("move failed"))

    async def recover():
        with dispatch_scope():
            begin_dispatch(ctx, ActionDispatch(started=True, finished=True, failed=True))
            await rail.on_tool_exception(ctx)

    thread, _ = _close_in_a_thread(robot, clock, lambda: asyncio.run(recover()))

    try:
        assert fingers.commands == [_OPEN_MM]
        token.set()
    finally:
        clock.released.set()
        thread.join(5.0)

    assert not thread.is_alive()
    assert clock.after_release == 0
    assert fingers.commands == [_OPEN_MM] and robot.arm.commands == []
    ((_, _, detail, _),) = sink.events
    assert detail["released_ok"] is False and detail["home_ok"] is False


def test_closing_the_driver_ends_a_running_close_before_the_can_link_goes(gripper_robot):
    clock = _PausingClock(at=0.5)
    robot, fingers = gripper_robot(clock=clock)
    fingers.object_mm = 30.0
    thread, box = _close_in_a_thread(robot, clock)

    robot.env.low_level.close()
    sent = list(fingers.commands)
    clock.released.set()
    thread.join(5.0)

    assert not thread.is_alive() and fingers.commands == sent
    assert box["result"] == _SUPERSEDED


def test_an_open_a_cancelled_run_takes_over_is_not_reported_open(gripper_robot):
    clock = _PausingClock(at=math.inf)
    robot, fingers = gripper_robot(clock=clock)
    robot.api.close_gripper()  # on nothing: a partial open would be honoured
    token = CancelToken()
    clock.at = clock.t
    with bind_cancel_token(token):
        thread, box = _close_in_a_thread(robot, clock, lambda: robot.api.open_gripper(40.0))

    token.set()  # the run is cancelled while the open settles
    clock.released.set()
    thread.join(5.0)

    assert box["result"] == _SUPERSEDED
    robot.api.open_gripper(45.0)  # what is held is unknown again: this opens fully
    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)


def test_closing_the_driver_waits_for_a_gripper_command_already_being_sent(gripper_robot):
    robot, _fingers = gripper_robot()
    driver, command, disconnect = robot.env.low_level, robot.arm.GripperCtrl, robot.arm.DisconnectPort
    entered, release, order = threading.Event(), threading.Event(), []

    def slow_send(*args):  # the SDK call blocks while the frame goes out
        entered.set()
        assert release.wait(5.0)
        command(*args)
        order.append("sent")

    def disconnecting():
        disconnect()
        order.append("disconnected")

    robot.arm.GripperCtrl, robot.arm.DisconnectPort = slow_send, disconnecting
    sender = threading.Thread(target=driver.set_gripper_width, args=(40.0,))
    sender.start()
    assert entered.wait(5.0)
    closer = threading.Thread(target=driver.close)
    closer.start()
    closer.join(0.3)
    still_closing = closer.is_alive()
    release.set()
    sender.join(5.0)
    closer.join(5.0)

    assert still_closing  # the CAN link did not go while a gripper command was still going out
    assert order == ["sent", "disconnected"]


def test_closing_the_driver_waits_for_feedback_and_blocks_further_reads(gripper_robot):
    robot, fingers = gripper_robot()
    driver = robot.env.low_level
    read, disconnect = robot.arm.GetArmGripperMsgs, robot.arm.DisconnectPort
    entered, release, closing = threading.Event(), threading.Event(), threading.Event()
    order = []

    def slow_read():
        entered.set()
        assert release.wait(5.0)
        result = read()
        order.append("feedback")
        return result

    def stop_camera():
        closing.set()

    def disconnecting():
        order.append("disconnect")
        disconnect()

    robot.arm.GetArmGripperMsgs = slow_read
    robot.arm.DisconnectPort = disconnecting
    driver._camera = SimpleNamespace(stop=stop_camera)
    reader = threading.Thread(target=driver.gripper_width_mm)
    closer = threading.Thread(target=driver.close)
    reader.start()
    try:
        assert entered.wait(5.0)
        closer.start()
        assert closing.wait(5.0)
        closer.join(0.1)
        assert closer.is_alive() and not order
    finally:
        release.set()
        reader.join(5.0)
        if closer.ident is not None:
            closer.join(5.0)

    assert not reader.is_alive() and not closer.is_alive()
    assert order == ["feedback", "disconnect"]
    assert driver.gripper_width_mm() is None
    assert driver.set_gripper_width(40.0) is False
    assert not fingers.commands


def test_measured_payload_is_reported_to_recovery_and_the_world_state(gripper_robot):
    robot, fingers = gripper_robot()
    session = RobotSession(env=robot.env, api=robot.api, name="piper")

    fingers.object_mm = 30.0
    assert robot.api.close_gripper()["contact"] is True
    assert read_holding_payload(session) is True
    assert "payload.held" in WorldState.snapshot(session).tokens
    assert robot.env.get_observation().extra["holding_payload"] is True

    fingers.object_mm = None
    assert robot.api.open_gripper()["settled"] is True
    assert read_holding_payload(session) is False
    assert "payload.held" not in WorldState.snapshot(session).tokens
    assert robot.env.get_observation().extra["holding_payload"] is False


# --------------------------------------------------------------------------- a driver that only opens and closes
class _TwoStateDriver:
    """A simulator or stub driver: ``set_gripper`` only, no measured close or width command."""

    def __init__(self):
        self.gripper_state, self.commands = False, []

    def set_gripper(self, closed):
        self.gripper_state = closed
        self.commands.append(closed)


def test_without_a_measured_close_or_open_nothing_is_taken_from_the_command():
    env = PiperEnv(PiperConfig())
    env.low_level = driver = _TwoStateDriver()
    api = PiperApi(env)

    closed = api.close_gripper()
    opened = api.open_gripper()

    assert driver.commands == [True, False]
    assert "contact" not in closed and closed["holding_payload"] is None
    assert opened["settled"] is False and opened["holding_payload"] is None


# --------------------------------------------------------------------------- opening
def _payload_after_open(robot, result):
    """The payload tokens the api's execution memory holds once ``result`` of an open is recorded."""
    record_action(robot.api, robot.api.open_gripper, {}, result)
    return {token for token in robot.api.memory.self_state if token.startswith("payload.")}


@pytest.mark.parametrize(
    "before, honoured",
    [
        ("nothing", False),
        ("empty close", True),
        ("contact close", False),
        ("unknown close", False),
        ("contact, open", True),
    ],
)
def test_an_open_honours_a_width_only_while_the_hand_is_known_empty(gripper_robot, before, honoured):
    robot, fingers = gripper_robot()
    if before != "nothing":
        fingers.object_mm = None if before == "empty close" else 30.0
        fingers.effort_field = before != "unknown close"
        robot.api.close_gripper()
        fingers.object_mm, fingers.effort_field = None, True  # once the fingers part, nothing stops them
    if before == "contact, open":
        assert robot.api.open_gripper()["settled"] is True
        robot.api.close_gripper()  # on nothing now
    if before == "nothing":
        robot.env.set_gripper_width(20.0)  # standing narrower than the width asked for

    result = robot.api.open_gripper(40.0)

    assert fingers.commands[-1] == pytest.approx(40.0 if honoured else _OPEN_MM)
    assert result["settled"] is True and result["width_mm"] == pytest.approx(fingers.commands[-1])


def test_a_reconnect_forgets_that_the_hand_was_empty(gripper_robot):
    robot, fingers = gripper_robot()
    assert robot.api.close_gripper()["contact"] is False  # closed on nothing: the hand is known empty
    robot.env.disconnect()
    fingers.object_mm = 30.0  # something is put between the fingers, opened by hand meanwhile
    fingers.width = fingers.target = _OPEN_MM
    robot.env.connect()  # the enable command sends 0: the fingers close on it
    fingers.clock.sleep(0.3)
    fingers._advance()
    assert fingers.width == pytest.approx(30.0) and fingers.effort() > 0.0

    result = robot.api.open_gripper(20.0)

    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)  # what is held is unknown: it opens fully
    assert result["settled"] is True and result["holding_payload"] is False


@pytest.mark.parametrize("command", ["env width", "driver width", "env close"])
def test_a_gripper_command_that_bypasses_the_api_makes_what_is_held_unknown(gripper_robot, command):
    robot, fingers = gripper_robot()
    assert robot.api.close_gripper()["contact"] is False  # closed on nothing: the hand is known empty
    robot.api.open_gripper()
    fingers.object_mm = 30.0  # then something is put between the fingers and another caller closes on it
    if command == "env width":
        assert robot.env.set_gripper_width(25.0) is None  # held back at 30, short of the width
    elif command == "driver width":
        robot.env.low_level.set_gripper_width(25.0)
    else:
        fingers.effort_field = False  # a close that cannot tell
        robot.env.close_gripper()
        fingers.effort_field = True
    assert fingers.width == pytest.approx(30.0, abs=0.1) and fingers.effort() > 0.0

    result = robot.api.open_gripper(20.0)

    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)  # not the 30 the fingers press at
    assert result["settled"] is True


def test_partial_opens_keep_the_hand_known_empty_when_the_stroke_ends_short_of_the_open_width(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.stroke_mm = _OPEN_MM - 0.6  # the fingers stop 0.6 mm short of gripper_open_mm, as on the bench
    robot.api.close_gripper()
    assert robot.api.open_gripper()["holding_payload"] is False  # settled within 1 mm: the hand is empty

    first = robot.api.open_gripper(40.0)  # never closes the fingers: it keeps the command in force
    second = robot.api.open_gripper(50.0)

    assert fingers.commands[-2:] == [pytest.approx(_OPEN_MM)] * 2  # both honoured, neither narrows
    assert first["holding_payload"] is False and second["holding_payload"] is False
    assert robot.env.holding_payload is False


def test_a_close_verdict_does_not_overwrite_what_a_command_that_took_over_established(gripper_robot, caplog):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0
    driver = robot.env.low_level

    class _OpenAsTheCloseReports(logging.Handler):
        def emit(self, record):
            if record.getMessage().startswith("[Piper] gripper closed from"):
                self.opened = driver.set_gripper_width(_OPEN_MM)  # another caller opens fully just then

    handler = _OpenAsTheCloseReports()
    lowlevel.logger.addHandler(handler)
    try:
        with caplog.at_level(logging.INFO, logger=lowlevel.__name__):
            measured = robot.env.close_gripper()
    finally:
        lowlevel.logger.removeHandler(handler)

    assert measured == (pytest.approx(30.0, abs=0.15), True)  # what the close found
    assert handler.opened is True and fingers.width == pytest.approx(_OPEN_MM)
    assert robot.env.holding_payload is False  # what the open after it established


def test_a_width_command_that_narrows_the_command_in_force_does_not_make_the_hand_known_empty(gripper_robot):
    robot, fingers = gripper_robot()
    assert robot.env.low_level.gripper_holding is False  # the fixture's open settled
    assert robot.env.set_gripper_width(40.0) is True  # narrowed and settled: nothing was in the way

    assert robot.env.low_level.gripper_holding is None
    robot.api.open_gripper(50.0)
    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)


@pytest.mark.parametrize("route", ["env", "driver"])
@pytest.mark.parametrize("stiffness", [math.inf, 100.0])  # rigid, or giving way under the fingers
def test_a_width_command_that_settles_on_a_held_object_does_not_make_the_hand_known_empty(
    gripper_robot, route, stiffness
):
    # Closed on a 30 mm object, then a width just inside it: the object stops the fingers within
    # 1 mm of that width, so the command settles while the fingers still press on the object.
    robot, fingers = gripper_robot()
    fingers.object_mm, fingers.stiffness = 30.0, stiffness
    assert robot.api.close_gripper()["contact"] is True
    set_width = robot.env.set_gripper_width if route == "env" else robot.env.low_level.set_gripper_width

    assert set_width(29.5) is True

    assert 29.5 < fingers.width <= 30.0 and fingers.effort() > 0.0  # still clamped
    assert robot.env.holding_payload is None
    result = robot.api.open_gripper(29.8)  # what is held is unknown: this opens fully
    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)
    assert result["settled"] is True and result["holding_payload"] is False


def test_an_open_close_open_cycle_knows_the_hand_empty_after_each_open(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0
    assert robot.api.close_gripper()["contact"] is True
    assert robot.env.holding_payload is True

    assert robot.api.open_gripper()["holding_payload"] is False  # a full open releases what was held
    assert robot.env.holding_payload is False
    fingers.object_mm = None
    assert robot.api.close_gripper()["contact"] is False  # closed on nothing
    first = robot.api.open_gripper(40.0)  # the hand is known empty: both widths are honoured
    second = robot.api.open_gripper(50.0)

    assert fingers.commands[-2:] == [pytest.approx(40.0), pytest.approx(50.0)]
    assert first["holding_payload"] is False and second["holding_payload"] is False
    assert robot.env.holding_payload is False


def test_a_partial_width_that_settles_while_what_is_held_is_unknown_leaves_it_unknown(gripper_robot):
    robot, fingers = gripper_robot(opened=False)  # just connected: the command in force is the enable's 0
    assert robot.env.holding_payload is None

    assert robot.env.set_gripper_width(40.0) is True  # opens from 0 and settles, short of gripper_open_mm

    assert robot.env.holding_payload is None
    robot.api.open_gripper(45.0)
    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)
    assert robot.env.holding_payload is False  # a full open that settled


def test_reopening_to_the_command_in_force_keeps_the_hand_known_empty(gripper_robot):
    robot, fingers = gripper_robot()
    assert robot.api.close_gripper()["contact"] is False  # on nothing: known empty
    robot.api.open_gripper(50.0)
    robot.api.open_gripper(40.0)  # raised to 50, the command in force: it does not narrow it

    assert fingers.commands[-2:] == [pytest.approx(50.0), pytest.approx(50.0)]
    assert robot.env.holding_payload is False
    robot.api.open_gripper(45.0)
    assert fingers.commands[-1] == pytest.approx(50.0)  # still honoured as a width, not a full open


@pytest.mark.parametrize("route", ["api open", "env release"])
def test_a_full_open_that_cannot_move_fingers_standing_wider_does_not_make_the_hand_known_empty(gripper_robot, route):
    # Fingers sent wider than gripper_open_mm (a driver-level width: code mode, a script) close on an
    # 80 mm soft object. A full open never narrows them: it is sent to where the object holds them,
    # settles there without moving them, and releases nothing.
    robot, fingers = gripper_robot()
    assert robot.env.low_level.set_gripper_width(85.0) is True
    fingers.object_mm, fingers.stiffness = 80.0, 1000.0  # gives way 1 mm under the hold
    assert robot.api.close_gripper()["contact"] is True
    standing, sent = fingers.width, len(fingers.commands)

    if route == "api open":
        result = robot.api.open_gripper()
        assert result["settled"] is True and result["holding_payload"] is None
        assert _payload_after_open(robot, result) == set()  # neither held nor clear: unknown
    else:
        robot.env.set_end_effector(False)  # RecoveryRail's fallback

    assert fingers.commands[sent:] == [pytest.approx(standing, abs=0.01)]
    assert fingers.width < fingers.object_mm and fingers.effort() > 0.0  # still pressing on it
    assert robot.env.holding_payload is None


@pytest.mark.parametrize("route", ["api open", "env release"])
def test_a_full_open_raised_less_than_a_millimetre_on_a_held_object_does_not_make_the_hand_known_empty(
    gripper_robot, route
):
    # A rigid 70.5 mm object clamped from fingers sent to 75 mm: the full open is raised to 70.5,
    # within 1 mm of gripper_open_mm, and settles there without moving the fingers. Only a target of
    # exactly gripper_open_mm makes the hand known empty, not one within the settle tolerance of it.
    robot, fingers = gripper_robot()
    assert robot.env.low_level.set_gripper_width(75.0) is True
    fingers.object_mm = 70.5  # rigid
    assert robot.api.close_gripper()["contact"] is True
    sent = len(fingers.commands)

    if route == "api open":
        assert robot.api.open_gripper()["holding_payload"] is None
    else:
        robot.env.set_end_effector(False)  # RecoveryRail's fallback

    assert fingers.commands[sent:] == [pytest.approx(70.5, abs=0.01)]
    assert robot.env.holding_payload is None


@pytest.mark.parametrize("before, after", [("unknown", None), ("empty", False)])
def test_an_open_raised_to_fingers_standing_wider_keeps_what_was_known(gripper_robot, before, after):
    # Nothing between the fingers, sent wider than gripper_open_mm from a hand whose content was
    # unknown (just connected) or known empty: the open settles where they stand, which tells nothing.
    robot, fingers = gripper_robot(opened=before == "empty")
    assert robot.env.low_level.set_gripper_width(85.0) is True
    sent = len(fingers.commands)

    result = robot.api.open_gripper()

    assert fingers.commands[sent:] == [pytest.approx(85.0)]
    assert result["settled"] is True and result["holding_payload"] is after
    assert robot.env.holding_payload is after


def test_an_open_that_stops_short_of_its_width_has_not_settled_and_leaves_the_hand_unknown(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0
    record_action(robot.api, robot.api.close_gripper, {}, robot.api.close_gripper())
    assert "payload.held" in robot.api.memory.self_state
    fingers.stuck = (fingers.clock.t + 0.05, math.inf)  # the fingers stop on their way out

    result = robot.api.open_gripper()

    assert 30.0 < fingers.width < _OPEN_MM - 10.0
    assert result["ok"] is True and result["settled"] is False and result["holding_payload"] is None
    assert _payload_after_open(robot, result) == set()  # neither held nor clear: unknown
    fingers.stuck = None
    robot.api.open_gripper(40.0)  # what is held is unknown: this opens fully
    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)


def test_an_open_the_fingers_ignore_is_not_taken_for_a_release(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0
    robot.api.close_gripper()
    fingers.responds = False  # firmware standby, a dead driver

    result = robot.api.open_gripper()

    assert result["settled"] is False and result["holding_payload"] is None
    assert _payload_after_open(robot, result) == set()


def test_a_settled_open_tells_the_planner_the_hand_is_empty(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0
    robot.api.close_gripper()
    fingers.object_mm = None

    result = robot.api.open_gripper()

    assert result["settled"] is True and result["holding_payload"] is False
    assert _payload_after_open(robot, result) == {"payload.clear"}


def test_a_superseded_open_tells_the_planner_nothing_about_the_hand(gripper_robot):
    robot, _fingers = gripper_robot()
    robot.api.close_gripper()
    record_action(robot.api, robot.api.open_gripper, {}, robot.api.open_gripper())
    assert "payload.clear" in robot.api.memory.self_state

    assert _payload_after_open(robot, dict(_SUPERSEDED)) == set()


def test_an_open_waits_for_fingers_that_start_late(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0
    robot.api.close_gripper()
    fingers.start_delay = 0.3

    result = robot.api.open_gripper()

    assert result["settled"] is True and result["width_mm"] == pytest.approx(_OPEN_MM)


def test_an_open_returns_once_the_fingers_get_there(gripper_robot):
    robot, fingers = gripper_robot(config={"gripper_settle_s": 3.0})
    robot.api.close_gripper()
    started = fingers.clock.t

    robot.api.open_gripper()

    # The stroke takes 0.12 s; standing still over a stall window would take 0.15 s more.
    assert fingers.clock.t - started < _OPEN_MM / fingers.speed + lowlevel._GRIPPER_STALL_WINDOW_S


def test_an_open_is_judged_on_frames_from_after_its_command(gripper_robot):
    robot, fingers = gripper_robot()
    robot.api.close_gripper()
    robot.api.open_gripper(40.0)
    assert robot.env.gripper_width_mm() == pytest.approx(40.0)  # a frame at 40, then a pause in the feedback
    resumes = fingers.clock.t + 0.3
    fingers.silent = (fingers.clock.t, resumes)
    fingers._command(10_000, _EFFORT)  # meanwhile another tool sends the fingers to 10
    fingers.clock.sleep(0.05)

    result = robot.api.open_gripper(40.0)

    assert result["settled"] is True
    assert fingers.clock.t >= resumes  # not settled on the frame from before its command, still fresh


def test_a_release_through_the_env_never_narrows_fingers_standing_wider(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.width = fingers.target = 85.0  # opened past gripper_open_mm, by another tool say
    fingers.clock.sleep(0.05)

    robot.env.set_end_effector(False)  # RecoveryRail's fallback when the Api's open failed

    assert fingers.commands[-1] == pytest.approx(85.0)


@pytest.mark.parametrize("route", ["api", "recovery fallback"])
def test_an_open_without_feedback_never_narrows_below_the_command_in_force(gripper_robot, route):
    robot, fingers = gripper_robot()
    robot.env.low_level.set_gripper_width(85.0)  # another tool opened past gripper_open_mm
    fingers.silent = (fingers.clock.t - 0.02, math.inf)  # then the gripper feedback stops
    fingers.clock.sleep(0.6)
    sent = len(fingers.commands)

    if route == "api":
        robot.api.open_gripper()
    else:
        robot.env.set_end_effector(False)

    assert fingers.commands[sent:] == [pytest.approx(85.0)]


@pytest.mark.parametrize("width", [80.0, None])
def test_an_open_never_narrows_fingers_standing_wider_than_the_configured_opening(gripper_robot, width):
    robot, fingers = gripper_robot()
    robot.api.close_gripper()  # on nothing: a partial open would be honoured
    fingers.width = fingers.target = 85.0  # opened past gripper_open_mm, by another tool say
    fingers.clock.sleep(0.05)

    robot.api.open_gripper(width)

    assert fingers.commands[-1] == pytest.approx(85.0)


def test_the_env_refuses_a_non_finite_width_before_anything_is_sent(gripper_robot):
    robot, fingers = gripper_robot()

    with pytest.raises(ValueError, match="finite"):
        robot.env.set_gripper_width(float("nan"))

    assert fingers.commands == []


@pytest.mark.parametrize("width", [float("nan"), float("inf"), -5.0, 1.0, "50", True])
def test_an_open_to_an_unusable_width_opens_fully(gripper_robot, width):
    robot, fingers = gripper_robot()
    robot.api.close_gripper()

    assert robot.api.open_gripper(width)["state"] == "open"

    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)


def test_an_open_never_closes_below_the_measured_opening(gripper_robot):
    robot, fingers = gripper_robot()
    robot.api.close_gripper()
    robot.api.open_gripper(40.0)

    robot.api.open_gripper(30.0)

    assert fingers.commands[-1] == pytest.approx(40.0)


def test_an_open_is_kept_within_the_stroke_and_the_driver_refuses_a_non_finite_width(gripper_robot):
    robot, fingers = gripper_robot()
    robot.api.close_gripper()
    robot.api.open_gripper(500.0)
    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)
    with pytest.raises(ValueError, match="finite"):
        robot.env.low_level.set_gripper_width(float("nan"))


def test_an_open_while_the_opening_is_unknown_opens_fully(gripper_robot):
    robot, fingers = gripper_robot()
    robot.api.close_gripper()
    robot.api.open_gripper(60.0)
    fingers.silent = (fingers.clock.t - 0.02, math.inf)  # the gripper feedback stops
    fingers.clock.sleep(0.6)

    robot.api.open_gripper(30.0)

    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)  # 30 would close fingers standing at 60


@pytest.mark.parametrize("fails", ["close_gripper", "open_gripper"])
def test_a_gripper_action_that_fails_midway_leaves_what_is_held_unknown(gripper_robot, fails):
    robot, fingers = gripper_robot()
    robot.api.close_gripper()
    robot.api.open_gripper()  # nothing held: a later partial open would be honoured
    fingers.object_mm = 30.0
    command, sent = fingers._command, []

    def flaky(*args):
        sent.append(args)
        if len(sent) == (20 if fails == "close_gripper" else 1):
            raise OSError("CAN tx buffer full")
        command(*args)

    robot.arm.GripperCtrl = flaky
    with pytest.raises(OSError):
        getattr(robot.api, fails)()
    robot.arm.GripperCtrl = command

    robot.api.open_gripper(10.0)

    assert fingers.commands[-1] == pytest.approx(_OPEN_MM)


def test_a_gripper_command_whose_send_raises_leaves_what_is_held_unknown(gripper_robot):
    robot, fingers = gripper_robot()
    assert robot.env.holding_payload is False  # the fixture's open settled

    def failing(*_args):
        raise OSError("CAN tx buffer full")  # whether the frame went out is unknown

    robot.arm.GripperCtrl = failing
    with pytest.raises(OSError):
        robot.env.set_gripper_width(40.0)

    assert robot.env.holding_payload is None


# --------------------------------------------------------------------------- settings
@pytest.mark.parametrize(
    "setting, value",
    [
        ("gripper_effort", 0),
        ("gripper_effort", 5001),
        ("gripper_effort", True),
        ("gripper_effort", float("nan")),
        ("gripper_effort", 999.5),  # not rounded down to a whole 0.001 N·m behind the user's back
        ("gripper_settle_s", -0.1),
        ("gripper_settle_s", float("nan")),
        ("gripper_settle_s", 0.2),  # shorter than frames standing still over a stall window take
        ("gripper_settle_s", True),
        ("gripper_settle_s", "0.8"),
        ("gripper_open_mm", 0.0),
        ("gripper_open_mm", float("inf")),
        ("gripper_open_mm", None),
        ("gripper_open_mm", True),
        ("gripper_close_speed_mm_s", 1e6),  # no ramp at all
        ("gripper_close_speed_mm_s", 100.5),
        ("gripper_close_speed_mm_s", 9.9),  # a full stroke would take minutes at the slowest
        ("gripper_close_speed_mm_s", float("nan")),
        ("gripper_close_speed_mm_s", "40"),
        ("gripper_close_speed_mm_s", True),
    ],
)
def test_unusable_gripper_settings_are_rejected_before_can(piper_factory, setting, value):
    calls = []
    with pytest.raises(ValueError, match=setting):
        piper_factory(sdk_calls=calls, **{setting: value})
    assert "construct" not in calls


@pytest.mark.parametrize(
    "setting, value",
    [("gripper_effort", 1), ("gripper_effort", 5000), ("gripper_settle_s", 0.3), ("gripper_close_speed_mm_s", 10.0)],
)
def test_gripper_settings_at_their_bounds_are_accepted(piper_factory, setting, value):
    robot = piper_factory(**{setting: value})
    assert robot.arm.gripper_commands  # connected, and the gripper enabled


@pytest.mark.parametrize("effort", [0, 5001, True, float("nan"), "1000"])
def test_a_width_command_with_an_unusable_effort_is_refused_before_it_is_sent(gripper_robot, effort):
    robot, fingers = gripper_robot()
    sent = list(fingers.commands)

    with pytest.raises(ValueError, match="effort"):
        robot.env.low_level.set_gripper_width(40.0, effort=effort)

    assert fingers.commands == sent


# --------------------------------------------------------------------------- the runner's contract
def _close_then_lift(robot):
    steps = [
        ActionStep(op="close_gripper", params={}),
        ActionStep(op="goto_xyzr", params={"x": 200.0, "y": 20.0, "z": 300.0}),
    ]
    session = SimpleNamespace(api=robot.api, env=robot.env)
    robot.arm.commands.clear()
    return run_sequence(session, steps, config=TrackingConfig(settle_grip_s=0.0), recovery_enabled=False)


def test_an_empty_close_stops_the_sequence_and_clears_the_payload(gripper_robot):
    robot, _fingers = gripper_robot()

    result = _close_then_lift(robot)

    assert result["ok"] is False
    assert "grasp_not_confirmed" in result["steps"][-1]["reason"]
    assert result["steps"][-1]["error_code"] == "grasp_not_confirmed"
    assert robot.arm.commands == []  # the lift never ran
    assert "payload.clear" in robot.api.memory.self_state
    assert "payload.held" not in robot.api.memory.self_state


@pytest.mark.parametrize("fault", ["no frame yet", "stale", "ignores commands"])
def test_an_unmeasured_close_fails_closed(gripper_robot, fault):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0
    if fault == "no frame yet":  # the SDK's zero-filled placeholder carries time stamp 0
        fingers.silent = (-1.0, math.inf)
        fingers.clock.sleep(0.6)
    elif fault == "stale":
        robot.env.gripper_width_mm()  # one frame, then none for a second
        fingers.silent = (fingers.clock.t + 0.01, math.inf)
        fingers.clock.sleep(1.0)
    else:
        fingers.responds = False

    result = _close_then_lift(robot)

    assert result["ok"] is False
    assert "grasp_confirmation_unknown" in result["steps"][-1]["reason"]
    # Not the empty close's code: whether the fingers hold the object is unknown, not "nothing held".
    assert result["steps"][-1]["error_code"] == "grasp_unconfirmed"
    assert robot.arm.commands == []
    assert "payload.held" not in robot.api.memory.self_state


def test_a_retry_close_that_cannot_tell_is_not_reported_as_an_empty_close(gripper_robot, monkeypatch):
    # Piper's shipped flow: track_grasp, a close on nothing, then one retry (max_grasp_retries 1)
    # whose close lands on the object, but whose reading carries no effort.
    robot, fingers = gripper_robot()
    tracked = []

    def track_grasp(_session, name, _approach_mm, _cfg, _motion):
        tracked.append(name)
        if len(tracked) == 2:
            fingers.object_mm, fingers.effort_field = 30.0, False
        return {"position": [200.0, 20.0, 50.0], "grasp_z": 50.0}

    monkeypatch.setattr(runner, "_track_grasp", track_grasp)
    steps = [
        ActionStep(op="track_grasp", params={"object_name": "cube", "approach_mm": 50.0}, bind="g"),
        ActionStep(op="close_gripper", params={}),
    ]
    session = SimpleNamespace(api=robot.api, env=robot.env)

    result = run_sequence(session, steps, config=TrackingConfig(settle_grip_s=0.0), recovery_enabled=False)

    assert result["ok"] is False and tracked == ["cube", "cube"]
    assert result["steps"][-1]["error_code"] == "grasp_unconfirmed"
    assert fingers.width == pytest.approx(30.0) and fingers.effort() > 0.0  # it may well hold the object


def test_a_measured_grasp_lets_the_sequence_carry_the_object(gripper_robot):
    robot, fingers = gripper_robot()
    fingers.object_mm = 30.0

    result = _close_then_lift(robot)

    assert result["ok"] is True
    assert "payload.held" in robot.api.memory.self_state
    assert len(robot.arm.commands) == 1
