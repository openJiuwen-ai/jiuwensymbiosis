"""False positives and lost-payload state must not become planning facts."""

from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from jiuwensymbiosis.simulators.common.worker import _effector_status
from jiuwensymbiosis.simulators.genesis import end_effectors
from jiuwensymbiosis.simulators.genesis.arm_motion import ArmMotion
from jiuwensymbiosis.simulators.genesis.end_effectors import EndEffectors
from jiuwensymbiosis.simulators.genesis.grasp_evidence import GraspEvidence


def observe(evidence, seconds=0.3, **changes):
    sample = {
        "object_id": 7,
        "relative": np.eye(4),
        "height": 0.5,
        "contact": True,
        "supported": True,
        "speed": 0.0,
        "angular_speed": 0.0,
        "opened": False,
    }
    sample.update(changes)
    for _ in range(round(seconds / 0.01)):
        evidence.observe(dt=0.01, **sample)


@pytest.mark.parametrize(
    "sequence,holding,placement",
    [
        ("contact", None, False),
        ("empty", False, False),
        ("contact lift", True, False),
        ("contact lift drop", None, False),
        ("contact lift release", False, True),
        ("contact release fall", False, False),
        ("midair lift", None, False),
    ],
)
def test_contact_lift_release_and_fall_evidence(sequence, holding, placement):
    samples = {
        "contact": {},
        "empty": {"contact": False},
        "midair": {"supported": False},
        "lift": {"height": 0.52, "supported": False},
        "release": {"opened": True, "contact": False},
        "drop": {"opened": True, "contact": False, "supported": False},
        "fall": {"opened": True, "contact": False, "supported": False, "speed": 0.1},
    }
    evidence = GraspEvidence()
    for stage in sequence.split():
        observe(evidence, **samples[stage])
    assert evidence.holding is holding
    assert evidence.report()["placement_confirmed"] is placement
    assert evidence.report()["grasp_confirmed"] is (holding is True)
    if sequence == "contact":
        assert evidence.state == "contact" and evidence.report()["contact_confirmed"]


@pytest.mark.parametrize("changes", [{"contact": False}, {"object_id": 8}, {"relative": np.diag([1.0, 1.0, 1.0, 2.0])}])
def test_loss_or_identity_change_never_reconfirms_without_release(changes):
    evidence = GraspEvidence()
    observe(evidence)
    observe(evidence, height=0.52, supported=False)
    if "relative" in changes:
        changes = {"relative": np.eye(4)}
        changes["relative"][0, 3] = 0.01
    observe(evidence, **changes)
    assert evidence.holding is None
    observe(evidence, height=0.52, supported=False)
    assert evidence.holding is None


@pytest.mark.parametrize("changes", [{"speed": 0.1}, {"angular_speed": 0.2}, {"supported": False}])
def test_opening_on_unstable_support_is_not_place(changes):
    evidence = GraspEvidence()
    observe(evidence)
    observe(evidence, opened=True, contact=False, **changes)
    assert evidence.holding is None
    assert not evidence.report()["placement_confirmed"]


def test_nonfinite_measurement_invalidates_previous_confirmation():
    evidence = GraspEvidence()
    observe(evidence)
    observe(evidence, height=0.52, supported=False)
    with pytest.raises(ValueError, match="invalid grasp observation"):
        observe(evidence, height=float("nan"))
    assert evidence.holding is None


def _single_body(monkeypatch):
    """Real effector measurements with a single rigid body and controlled contact."""
    tool = SimpleNamespace(name="tip", idx=1, pose=np.eye(4))
    obj = SimpleNamespace(idx=2, is_fixed=False, pose=np.eye(4))
    body = SimpleNamespace(
        links=[obj],
        get_ang=lambda: [0, 0, 0],
        get_vel=lambda: [0, 0, 0],
        get_contacts=lambda: {"geom_a": [], "geom_b": []},
    )
    q = [0.0]
    entity = SimpleNamespace(links=[tool], get_dofs_position=lambda ids: q, get_link=lambda name: tool)
    controller = EndEffectors(entity, SimpleNamespace(findall=lambda _: []), {})
    controller.configurations["hand"] = {"tool": "tip", "joints": {"motor": {"open": 0.04, "tolerance": 0.001}}}
    controller.groups["hand"] = [{1}]
    controller.support_geoms["hand"] = set()
    controller.ids["hand"] = [0]
    evidence = GraspEvidence()
    controller.evidence["hand"] = evidence
    runtime = SimpleNamespace(arm_motion=SimpleNamespace(effectors=controller))
    bodies = {}
    force = np.array([1.0])
    monkeypatch.setattr(controller, "bodies", lambda: bodies)
    monkeypatch.setattr(controller, "contact_forces", lambda _: (np.array([1]), np.array([2]), force))
    monkeypatch.setattr(controller, "supported", lambda _: q[0] == 0.04)
    monkeypatch.setattr(end_effectors, "pose", lambda link: link.pose)
    return controller, runtime, body, bodies, force, q, tool, obj


def test_only_observed_contact_and_supported_release_publish_fresh_samples(monkeypatch):
    controller, runtime, body, bodies, force, q, tool, obj = _single_body(monkeypatch)
    evidence = controller.evidence["hand"]
    now = 10.0
    monkeypatch.setattr(end_effectors, "time", SimpleNamespace(monotonic=lambda: now))

    assert controller.report()["hand"]["holding_payload"] is False
    controller.measure(0.3)  # No candidate, no measurement of an empty hand.
    assert not controller.final_samples()
    bodies[7] = body
    observe(evidence)
    obj.pose[2, 3] = tool.pose[2, 3] = 0.52
    controller.measure(0.3)
    held = {"hand": {"holding_payload": True, "sampled_at": 10, "sequence": 1}}
    now += 1
    assert _effector_status(runtime) == {"effectors": controller.report(), "final_effector_samples": held}
    assert controller.final_samples() == held
    force[0] = 0
    controller.measure(0.01)
    assert evidence.holding is True and not controller.final_samples()  # Grace period.
    force[0] = 1
    obj.pose[0, 3] = 0.01
    controller.measure(0.3)
    assert evidence.holding is None and not controller.final_samples()  # Slip.
    q[0] = 0.04
    force[0] = 0
    controller.measure(0.3)
    assert controller.final_samples() == {"hand": {"holding_payload": False, "sampled_at": 11, "sequence": 2}}
    now += 1
    q[0] = 0
    controller.measure(0.3)
    assert evidence.holding is False and not controller.final_samples()  # Old release.
    q[0] = 0.04
    controller.measure(0.3)
    assert controller.final_samples()
    controller.invalidate()
    assert not controller.final_samples()


@pytest.mark.parametrize(("action", "token"), [("close_gripper", "payload.held"), ("open_gripper", "payload.clear")])
def test_task_reads_new_contact_frame_after_gripper_action(tmp_path, monkeypatch, action, token):
    from jiuwensymbiosis.agent import run_robot_task
    from jiuwensymbiosis.simulators.common.agent import make_session
    from tests.mocks.scripted_agent import Script

    controller, runtime, body, bodies, force, q, tool, obj = _single_body(monkeypatch)
    bodies[7] = body
    observe(controller.evidence["hand"])
    obj.pose[2, 3] = tool.pose[2, 3] = 0.52
    controller.measure(0.3)
    preview = Mock()
    frame_ids = []

    def move(owner, *, cancelled, effector, opened):
        assert effector == "hand" and opened == (action == "open_gripper")
        if opened:
            q[0], force[0] = 0.04, 0
        controller.measure(0.3)
        return {"ok": True, "settled": True, "stop_confirmation": "measured"}

    def status():
        # The first read republishes the last in-motion tick with a new publication time.
        # Only the next physical tick can supply a measurement after action completion.
        if preview.move_arm.called:
            if frame_ids:
                controller.measure(0.3)
            frame_ids.append(controller.final_samples()["hand"]["sequence"])
        return {
            "state": "ready",
            "scene": {"instance_id": "scene", "arm_planning_ready": True, "effectors_ready": True},
            "cycle": 0,
            "measured_at": monotonic(),
            **_effector_status(runtime),
        }

    preview.status.side_effect = status
    preview.move_arm.side_effect = move
    script = Script(tmp_path, (action, {"effector": "hand"}))
    script.config.modules.tracing.enabled = False
    with make_session(preview, observation_mode="ground_truth") as session:
        result = run_robot_task(session, "grip", script.config, outcome={"requires": [token], "effector": "hand"})
    preview.move_arm.assert_called_once()
    assert result["outcome"]["status"] == "passed"
    assert frame_ids == [2, 3]


def test_legacy_effector_report_does_not_gain_measurement_metadata():
    report = {"hand": {"holding_payload": True}}
    legacy = SimpleNamespace(arm_motion=SimpleNamespace(effectors=SimpleNamespace(report=lambda: report)))
    assert _effector_status(legacy) == {"effectors": report}
    assert _effector_status(SimpleNamespace()) == {"effectors": {}}


def test_retry_and_cancel_preserve_latched_grip_target():
    writes = []
    controller = EndEffectors.__new__(EndEffectors)
    controller.entity = SimpleNamespace(
        get_dofs_position=lambda ids: np.array([[0.02]]),
        get_dofs_velocity=lambda ids: np.array([[0.0]]),
        control_dofs_position=lambda q, ids: writes.append(q.copy()),
    )
    motor = {"open": 0.04, "close": 0.0, "velocity": 0.03, "tolerance": 0.002, "preload": 0.002}
    controller.configurations = {"arbitrary": {"joints": {"slider": motor}}}
    controller.evidence = {"arbitrary": GraspEvidence(state="held", object_id=4, contact_time=0.3)}
    controller.ids = {"arbitrary": [0]}
    controller.targets = {"arbitrary": np.array([0.018])}
    controller.latched = {"arbitrary": True}
    controller.opening = {}
    controller.measure = lambda dt: None
    for _ in range(3):
        controller.start("arbitrary", opened=False)
        controller.tick(0.01)
        controller.cancel()
    assert np.allclose(writes, [[0.018]] * 3)
    with pytest.raises(ValueError, match="stable support"):
        controller.start("arbitrary", opened=True)


@pytest.mark.parametrize(
    "opened,state,object_id,ok",
    [(False, "unknown", 1, False), (True, "clear", 1, False), (True, "clear", None, True), (False, "contact", 1, True)],
)
@pytest.mark.parametrize("unwritable", [False, True])
def test_selected_gripper_confirmation_while_other_hand_holds(tmp_path, opened, state, object_id, ok, unwritable):
    motion = ArmMotion.__new__(ArmMotion)
    evidence = GraspEvidence(state=state, object_id=object_id, contact_time=0.3)
    motion.effectors = SimpleNamespace(
        tick=lambda dt: None, evidence={"hand": evidence, "other": GraspEvidence(state="held")}
    )
    motion.runtime = SimpleNamespace(robot=SimpleNamespace(stop=lambda: None))
    motion.follower = SimpleNamespace(tick=lambda dt: None, terminal=False)
    motion.stopped = lambda: True
    motion.check_tool_goal = lambda: None
    motion.phase = "confirming"
    motion.captured = None
    motion.elapsed = 0.0
    motion.stable = 0.25
    motion.reason = None
    motion.gripper_request = ("hand", opened)
    motion.result = {}
    motion.execution_path = tmp_path if unwritable else tmp_path / "result.json"
    motion.tick(0.01)
    assert motion.result["settled"]
    assert motion.result["ok"] is (ok and not unwritable)
    assert motion.result["holding_payload"] is evidence.holding
    reason = None if ok else "grasp_or_release_confirmation_lost"
    assert motion.result["reason"] == ("evidence_unwritable" if unwritable else reason)
    assert not motion.follower.terminal
