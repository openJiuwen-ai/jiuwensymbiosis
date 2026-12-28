# coding: utf-8
import threading
from types import SimpleNamespace

import pytest

import jiuwensymbiosis.adapters.cruzr.lowlevel as ll_mod
from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
from jiuwensymbiosis.adapters.cruzr.lowlevel import CruzrLowLevel
from jiuwensymbiosis.errors import PreDispatchRefusal


def _driver(monkeypatch):
    """A CruzrLowLevel with NO __init__ (no rclpy on the test path)."""
    ll = object.__new__(CruzrLowLevel)
    ll.cfg = CruzrConfig(control_rate_hz=10.0, ramp_duration_s=0.2)
    ll._lock = threading.RLock()
    ll._latest_joints = {}
    monkeypatch.setattr(ll_mod.time, "sleep", lambda *a, **k: None)
    return ll


def _receive(ll, names, positions):
    joint_states = SimpleNamespace(name=names, position=positions)
    ll._on_robot_state(SimpleNamespace(joint_states=joint_states))


def test_move_joints_blocking_ramps_then_publishes_targets(monkeypatch):
    ll = _driver(monkeypatch)
    ramped = {}
    ll.get_joint_positions = lambda: dict(ramped)
    ll._ramp_to_targets_native = lambda t, **kw: (ramped.update(t), True)[1]
    ll.publish_joint_positions = lambda t: None

    out = ll.move_joints_blocking({"L_shoulder_pitch_joint": 0.2, "L_elbow_roll_joint": -0.3})
    assert out["ok"] and out["ramp_from_state"] is True
    # targets normalized to str/float and handed to the native ramp
    assert ramped == {"L_shoulder_pitch_joint": 0.2, "L_elbow_roll_joint": -0.3}


@pytest.mark.parametrize("feedback", [{}, {"L_shoulder_pitch_joint": 0.0}])
def test_unknown_joint_refused_before_ramp_with_or_without_state(monkeypatch, feedback):
    ll = _driver(monkeypatch)
    ll.get_joint_positions = lambda: feedback
    ll.publish_joint_positions = lambda *_: pytest.fail("must refuse before the first command")
    with pytest.raises(PreDispatchRefusal, match="unknown joint"):
        ll.move_joints_blocking({"L_shoulder_pitch_joint": 0.2, "unknown": 0.3})


@pytest.mark.parametrize("method", ["move_joints_blocking", "_ramp_to_targets_native"])
@pytest.mark.parametrize("bad", [True, "0.1", None, float("nan"), float("inf"), pytest.param(10**400, id="overflow")])
def test_invalid_joint_target_never_reaches_publisher(monkeypatch, method, bad):
    ll = _driver(monkeypatch)
    ll.get_joint_positions = lambda: {}
    ll.publish_joint_positions = lambda *_: pytest.fail("invalid position reached publisher")
    with pytest.raises(PreDispatchRefusal, match="head_yaw_joint") as refused:
        getattr(ll, method)({"head_yaw_joint": bad})
    assert refused.value.code == "safety_rejected"
    assert refused.value.skip_recovery


@pytest.mark.parametrize(
    "feedback", [{"L_shoulder_pitch_joint": 0.0}, {"head_yaw_joint": float("nan")}, {"head_yaw_joint": True}]
)
def test_unusable_feedback_cannot_fall_back_to_open_loop(monkeypatch, feedback):
    ll = _driver(monkeypatch)
    ll.get_joint_positions = lambda: feedback
    ll.publish_joint_positions = lambda *_: pytest.fail("invalid starting pose")
    with pytest.raises(PreDispatchRefusal, match="feedback") as refused:
        ll.move_joints_blocking({"head_yaw_joint": 0.2})
    assert refused.value.code == "joint_feedback_unavailable"
    assert refused.value.skip_recovery and refused.value.pre_dispatch_only


def test_known_open_loop_move_is_explicit(monkeypatch):
    ll = _driver(monkeypatch)
    sent = []
    ll.publish_joint_positions = sent.append
    out = ll.move_joints_blocking({"head_yaw_joint": 0.2}, timeout_s=0)
    assert sent[-1] == {"head_yaw_joint": 0.2}
    assert out["ok"] and out["open_loop"] and not out["ramp_from_state"]
    assert out["dispatched"] is True and out["goal_reached"] is None and out["evidence"] == "unknown"


def test_failed_initial_read_does_not_start_a_ramp(monkeypatch):
    ll = _driver(monkeypatch)

    def fail_read():
        raise OSError("feedback offline")

    ll.get_joint_positions = fail_read
    ll.publish_joint_positions = lambda *_: pytest.fail("command sent after failed read")
    with pytest.raises(PreDispatchRefusal) as refused:
        ll.move_joints_blocking({"head_yaw_joint": 0.2})
    assert refused.value.code == "joint_feedback_unavailable"
    assert isinstance(refused.value.__cause__, OSError)


@pytest.mark.parametrize(
    ("names", "positions"),
    [([], []), (["head_yaw_joint", "other"], [0.0]), (["head_yaw_joint"] * 2, [0.0, 1.0])],
)
def test_bad_frame_cannot_reenable_open_loop(monkeypatch, names, positions):
    ll = _driver(monkeypatch)
    _receive(ll, ["head_yaw_joint"], [0.1])
    _receive(ll, names, positions)
    ll.publish_joint_positions = lambda *_: pytest.fail("invalid feedback must prevent dispatch")
    with pytest.raises(PreDispatchRefusal, match="feedback") as refused:
        ll.move_joints_blocking({"head_yaw_joint": 0.2})
    assert refused.value.code == "joint_feedback_unavailable"


def test_cached_pose_within_tolerance_cannot_confirm_a_move(monkeypatch):
    ll = _driver(monkeypatch)
    _receive(ll, ["head_yaw_joint"], [0.19])
    sent = []
    ll.publish_joint_positions = sent.append
    with pytest.raises(RuntimeError, match="missing final joint feedback"):
        ll.move_joints_blocking({"head_yaw_joint": 0.2}, timeout_s=0)
    assert sent[-1] == {"head_yaw_joint": 0.2}


def test_measured_move_verifies_all_targets_after_settling(monkeypatch):
    ll = _driver(monkeypatch)
    targets = {"head_yaw_joint": 0.2, "head_pitch_joint": -0.1}
    _receive(ll, list(targets), [0.0, 0.0])
    sent = []

    def publish(command):
        sent.append(command)
        _receive(ll, list(command), list(command.values()))

    ll.publish_joint_positions = publish
    out = ll.move_joints_blocking(targets)
    assert sent[-1] == out["readback"] == targets
    assert out["ok"] and out["ramp_from_state"] and not out["open_loop"]
    assert out["dispatched"] is True and out["goal_reached"] is True and out["evidence"] == "measured"


@pytest.mark.parametrize("final", [0.0, True, None])
def test_timeout_is_not_success(monkeypatch, final):
    ll = _driver(monkeypatch)
    states = iter([{"head_yaw_joint": 0.0}, {"head_yaw_joint": final}])
    ll.get_joint_positions = lambda: next(states)
    sent = []
    ll.publish_joint_positions = sent.append
    with pytest.raises(TimeoutError, match="not reached"):
        ll.move_joints_blocking({"head_yaw_joint": 1.0}, timeout_s=0)
    assert sent[-1] == {"head_yaw_joint": 1.0}


def test_lost_feedback_is_not_open_loop_success(monkeypatch):
    ll = _driver(monkeypatch)
    states = iter([{"head_yaw_joint": 0.0}, {}])
    ll.get_joint_positions = lambda: next(states)
    ll.publish_joint_positions = lambda *_: None
    with pytest.raises(RuntimeError, match="missing final joint feedback"):
        ll.move_joints_blocking({"head_yaw_joint": 0.2}, timeout_s=0)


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
    ll = _driver(monkeypatch)
    seen = {}
    ll.move_joints_blocking = lambda targets, **kw: (seen.update(kw), {"ok": True})[1]
    ll.cfg.lifter_ramp_duration_s = 1.2
    ll.set_lifter({"lifter_pitch_1_joint": 0.0})
    assert seen["ramp_duration_s"] == 1.2


def test_set_lifter_explicit_ramp_overrides_cfg(monkeypatch):
    ll = _driver(monkeypatch)
    seen = {}
    ll.move_joints_blocking = lambda targets, **kw: (seen.update(kw), {"ok": True})[1]
    ll.cfg.lifter_ramp_duration_s = 1.2
    ll.set_lifter({"lifter_pitch_1_joint": 0.0}, ramp_duration_s=0.5)
    assert seen["ramp_duration_s"] == 0.5
