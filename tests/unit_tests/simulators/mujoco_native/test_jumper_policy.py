"""Jumper native motion and policy inputs using deterministic model substitutes."""

import hashlib

import pytest

from jiuwensymbiosis.simulators.mujoco.jumper_policy import JumperPolicy


def test_bundle_file_digest_and_path_boundary(tmp_path):
    policy = object.__new__(JumperPolicy)
    policy.root = tmp_path
    data = b"original-model"
    (tmp_path / "model.onnx").write_bytes(data)
    policy.manifest = {"files": {"model.onnx": {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}}
    assert policy.file("model.onnx") == tmp_path / "model.onnx"
    (tmp_path / "model.onnx").write_bytes(b"tampered-model")
    with pytest.raises(ValueError, match="digest"):
        policy.file("model.onnx")
    with pytest.raises(ValueError, match="outside"):
        policy.file("../outside")


@pytest.fixture
def policy_motion(monkeypatch):
    import sys
    from collections import deque
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    import numpy as np

    from jiuwensymbiosis.simulators.common import base_motion
    from jiuwensymbiosis.simulators.mujoco.jumper_motion import JumperMotion

    monkeypatch.setitem(sys.modules, "base_motion", base_motion)

    fsm = NS(mode="locomotion", running_policy=True)
    events = deque()
    policy = NS(
        fsm=fsm,
        wire=["LF_J4_joint", "RF_J4_joint"],
        dt=0.001,
        posture={},
        trigger_axes={},
        key_events=events,
        cancel_keys=events.clear,
        arm_pose=Mock(),
        operators=False,
        use_operators=Mock(),
        tap_mode=Mock(side_effect=lambda mode: events.extend([(mode, True), (mode, False)])),
    )
    policy.use_operators.side_effect = lambda enabled: setattr(policy, "operators", enabled)
    contact = NS(geom1=0, geom2=1)
    robot = NS(
        actions={"jump", "set_gripper"},
        policy=policy,
        stop=Mock(),
        model=NS(geom_bodyid=np.asarray([0, 1])),
        data=NS(qpos=np.asarray([0.0, 0.0, 0.105, 0.0, 0.0]), qvel=np.zeros(2), contact=[contact] * 3),
        qids=np.asarray([3, 4]),
        vids=np.asarray([0, 1]),
        targets=np.zeros(2),
    )
    robot.observe_base = lambda: {
        "position_m": robot.data.qpos[:3].tolist(),
        "linear_velocity_m_s": [0.0, 0.0, 0.0],
        "angular_velocity_rad_s": [0.0, 0.0, 0.0],
    }
    return JumperMotion(robot, NS(active=False)), robot


def jump_request(**changes):
    return {
        "id": "one",
        "scene_instance_id": "scene",
        "config_revision": 0,
        "lease_until": 10.0,
        "cancelled": False,
        "kind": "jump",
        **changes,
    }


def accept(motion, request):
    motion.accept_request(request, scene_id="scene", revision=0, now=1.0, step=0)


@pytest.mark.parametrize("changes", [{"cancelled": True}, {"lease_until": 0.0}, {"config_revision": 1}])
def test_expired_or_foreign_policy_request_never_triggers_controller(policy_motion, changes):
    motion, robot = policy_motion
    accept(motion, jump_request(**changes))
    motion.tick(0.01, 1)
    robot.policy.tap_mode.assert_not_called()
    assert not motion.active


def test_cancellation_before_native_tick_clears_queued_jump(policy_motion):
    motion, robot = policy_motion
    accept(motion, jump_request())
    motion.tick(0.01, 1)
    assert robot.policy.key_events
    accept(motion, jump_request(cancelled=True))
    assert not robot.policy.key_events
    for step in range(120):
        motion.tick(0.01, step)
    assert motion.result["settled"] and not motion.result["ok"]


def test_optional_mode_requires_its_installed_export(policy_motion):
    motion, robot = policy_motion
    accept(motion, jump_request(kind="dance_crab"))
    for step in range(120):
        motion.tick(0.01, step)
    robot.policy.tap_mode.assert_not_called()
    assert motion.result["reason"] == "policy_unavailable"


def test_cancelled_arm_pose_releases_held_modifier_in_five_foot_mode(policy_motion):
    from unittest.mock import Mock

    motion, robot = policy_motion
    robot.actions.add("claw_pose")
    motion.claw_side = "left"
    robot.policy.fsm.mode = "claw_left"
    robot.policy.arm_pose = Mock(side_effect=lambda *_: robot.policy.key_events.append(("key_left_alt", True)))
    request = jump_request(kind="claw_pose", params={"side": "left", "pose": "web_up"})
    accept(motion, request)
    motion.tick(0.01, 1)
    assert robot.policy.key_events
    accept(motion, {**request, "cancelled": True})
    assert not robot.policy.key_events
    for step in range(120):
        motion.tick(0.01, step)
    assert not motion.result["ok"] and motion.result["settled"]


def test_cancelled_unstarted_closure_does_not_leave_false_closed_state(policy_motion):
    from unittest.mock import Mock

    motion, robot = policy_motion
    robot.policy.claw = Mock(side_effect=lambda side, closed: robot.policy.key_events.append(("space", closed)))
    request = jump_request(kind="set_gripper", side="left", closed=True)
    accept(motion, request)
    motion.tick(0.01, 1)
    assert motion.claw_closed and robot.policy.key_events
    accept(motion, {**request, "cancelled": True})
    assert not robot.policy.key_events
    assert motion.claw_side is None and not motion.claw_closed
    for step in range(300):
        motion.tick(0.01, step)
    assert motion.result["settled"] and not robot.policy.operators


@pytest.mark.parametrize("flight", [False, True])
def test_jump_requires_measured_flight_and_landing_and_deduplicates(policy_motion, flight):
    motion, robot = policy_motion
    request = jump_request()
    accept(motion, request)
    motion.tick(0.01, 1)
    robot.policy.key_events.clear()
    robot.policy.fsm.mode = "jump"
    if flight:
        robot.data.qpos[2] = 0.22
        robot.data.contact = []
    for _ in range(100):
        motion.sample_physics()
    assert motion.active
    robot.data.qpos[2] = 0.105
    from types import SimpleNamespace

    robot.data.contact = [SimpleNamespace(geom1=0, geom2=1)] * 3
    robot.policy.fsm.mode = "locomotion"
    for step in range(120):
        motion.tick(0.01, step)
    assert motion.result["ok"] is flight
    assert motion.result["settled"]
    accept(motion, request)
    assert not motion.active
    robot.policy.tap_mode.assert_called_once_with("jump")


def test_closed_claw_blocks_jump_without_releasing_it(policy_motion):
    motion, robot = policy_motion
    motion.claw_side, motion.claw_closed = "left", True
    accept(motion, jump_request())
    for step in range(120):
        motion.tick(0.01, step)
    assert motion.result["reason"] == "gripper_requires_open" and not motion.result["ok"]
    assert motion.claw_closed
    robot.policy.tap_mode.assert_not_called()


def test_missing_native_key_mapping_is_an_explicit_error():
    from collections import deque

    policy = JumperPolicy.__new__(JumperPolicy)
    policy.mode_keys = {"jump": "key_x"}
    policy.claw_keys = {"left": "space"}
    policy.key_events = deque()
    with pytest.raises(ValueError, match="mode key: claw_left"):
        policy.tap_mode("claw_left")
    with pytest.raises(ValueError, match="claw key: None"):
        policy.claw(None, False)
    assert not policy.key_events


@pytest.mark.parametrize("mode", ["safe", "jump", "gesture_hello"])
def test_claw_rejects_unsupported_native_start_without_handoff(policy_motion, mode):
    from unittest.mock import Mock

    motion, robot = policy_motion
    robot.policy.fsm.mode = mode
    robot.policy.claw = Mock()
    accept(motion, jump_request(kind="set_gripper", side="left", closed=True))
    for step in range(120):
        motion.tick(0.01, step)
    assert not motion.result["ok"]
    assert motion.result["reason"] in {"policy_state_invalid", "policy_safe"}
    robot.policy.use_operators.assert_not_called()
    robot.policy.claw.assert_not_called()


def test_unknown_claw_side_never_queues_a_release(policy_motion):
    from unittest.mock import Mock

    motion, robot = policy_motion
    robot.policy.fsm.mode = "claw_left"
    robot.policy.claw = Mock()
    accept(motion, jump_request())
    for step in range(120):
        motion.tick(0.01, step)
    assert motion.result["reason"] == "gripper_state_unknown"
    assert not motion.active
    robot.policy.claw.assert_not_called()
    robot.policy.tap_mode.assert_not_called()


@pytest.mark.parametrize("kind", ["jump", "set_gripper", "navigate"])
@pytest.mark.parametrize("error", [RuntimeError, KeyError])
def test_native_handoff_error_finishes_task_without_escaping_tick(policy_motion, kind, error):
    motion, robot = policy_motion
    robot.policy.use_operators.side_effect = error("controller mismatch")
    accept(motion, jump_request(kind=kind, side="left", closed=True, dx=0.1, dy=0.0, dyaw=0.0))
    for step in range(120):
        motion.tick(0.01, step)
    assert not motion.active
    assert motion.result["settled"] and not motion.result["ok"]
    assert motion.result["reason"] == "policy_transition_failed"
    assert not robot.policy.key_events


@pytest.mark.parametrize("closed", [False, True])
def test_claw_completion_survives_mode_exit_without_resetting_closed_fingers(policy_motion, closed):
    from unittest.mock import Mock

    motion, robot = policy_motion
    robot.policy.claw = Mock()
    accept(motion, jump_request(kind="set_gripper", side="left", closed=closed))
    motion.tick(0.01, 1)
    robot.policy.fsm.mode = "claw_left"
    robot.targets[0] = robot.data.qpos[3] = 0.1 if closed else -0.8
    # Observe completion in the official claw mode before the FSM hands back control.
    motion.tick(0.01, 2)
    robot.policy.fsm.mode = "locomotion"
    for step in range(3, 250):
        motion.tick(0.01, step)
    assert not motion.active
    assert motion.result["ok"] and motion.result["settled"]
    assert robot.policy.operators is closed


@pytest.mark.parametrize("side", ["left", "right"])
def test_other_claw_cannot_clear_global_payload_while_one_claw_is_closed(policy_motion, side):
    motion, robot = policy_motion
    motion.claw_side, motion.claw_closed = side, True
    other = "right" if side == "left" else "left"
    accept(motion, jump_request(kind="set_gripper", side=other, closed=False))
    for step in range(120):
        motion.tick(0.01, step)
    assert not motion.result["ok"] and motion.result["reason"] == "gripper_requires_open"
    assert motion.claw_closed and motion.claw_side == side
