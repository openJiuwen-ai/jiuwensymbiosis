# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Piper's planning-time reach judge: derived from its URDF, read by the planner's world state."""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import numpy as np
import pytest

from jiuwensymbiosis.adapters.piper import arm_model
from jiuwensymbiosis.adapters.piper import env as piper_env
from jiuwensymbiosis.adapters.piper.api import _TOOL_DOWN_RX, _TOOL_DOWN_RY, PiperApi
from jiuwensymbiosis.adapters.piper.config import PiperConfig
from jiuwensymbiosis.adapters.piper.env import PiperEnv
from jiuwensymbiosis.api.world_state import WorldState
from jiuwensymbiosis.kinematics import ik_pinocchio
from jiuwensymbiosis.kinematics.fk import fk_chain
from jiuwensymbiosis.kinematics.urdf_chain import parse_chain
from jiuwensymbiosis.utils.geometry import tip_offset_in_base
from tests.mocks.arm_urdf import write_arm_urdf

try:
    import pinocchio as pin
except ImportError:
    pin = None

needs_pinocchio = pytest.mark.skipif(pin is None, reason="pinocchio is not installed")
_TOOL_MM = 100.0
# goto_xyzr's tool-down orientation at yaw 180 is the test arm's at J1 = 0 with a pitch sum
# J2 + J3 + J5 of -30 deg; the TIP then lies ~160 mm above the base, 600 mm out.
_GRASP = [0.0, 0.2, -0.8, 0.0, math.radians(-30.0) + 0.6, 0.0]


def _tip_at(urdf: str, q) -> list[float]:
    """The TIP (mm) of the test arm at joints ``q`` with a ``_TOOL_MM`` tool on its flange."""
    model = pin.buildModelFromUrdf(urdf)
    data = model.createData()
    pin.framesForwardKinematics(model, data, np.asarray(q, dtype=np.float64))
    flange = data.oMf[model.getFrameId("link6")].homogeneous
    return list(flange[:3, 3] * 1000.0 + flange[:3, :3] @ np.array([0.0, 0.0, _TOOL_MM]))


def _robot(piper_factory, tmp_path, *, joints_rad, yaw_deg, **config):
    """A connected Piper on the test arm: joints read ``joints_rad``, the EndPose yaw ``yaw_deg``.

    ``check_reachable`` judges the live yaw, so a test sets the yaw its target was made with.
    """
    urdf = write_arm_urdf(tmp_path)
    pose = (200, 20, 400, 180, 30, yaw_deg)
    robot = piper_factory(urdf_path=urdf, tool_offset_mm=_TOOL_MM, initial_pose=pose, **config)
    millideg = {f"joint_{i}": round(math.degrees(q) * 1000) for i, q in enumerate(joints_rad, 1)}
    robot.arm.GetArmJointMsgs = lambda: SimpleNamespace(joint_state=SimpleNamespace(**millideg))
    return robot, urdf


def _reach_of(robot, position) -> bool | None:
    robot.api.memory.record_location("target", "get_grasp_info_simple", {"position": position})
    session = SimpleNamespace(api=robot.api, env=robot.env)
    return WorldState.snapshot(session).locations[0].get("reachable")


def test_the_body_derives_planning_reachability_only_from_a_urdf_it_can_judge(tmp_path, monkeypatch, caplog):
    assert "planning.reachability" not in PiperEnv(PiperConfig()).effective_capabilities
    urdf = write_arm_urdf(tmp_path)
    monkeypatch.setattr(piper_env, "_pinocchio_installed", lambda: True)
    assert "planning.reachability" in PiperEnv(PiperConfig(urdf_path=urdf)).effective_capabilities
    monkeypatch.setattr(piper_env, "_pinocchio_installed", lambda: False)
    with caplog.at_level(logging.WARNING, logger=piper_env.__name__):
        assert "planning.reachability" not in PiperEnv(PiperConfig(urdf_path=urdf)).effective_capabilities
    assert "pinocchio" in caplog.text
    with pytest.raises(ValueError, match="urdf_path"):
        PiperEnv(PiperConfig(urdf_path=str(tmp_path / "missing.urdf")))


def test_without_a_urdf_or_a_point_reach_is_unknown(piper_factory, tmp_path):
    robot = piper_factory()
    assert robot.api.check_reachable({"center_mm": [250.0, 0.0, 100.0]}) is None
    assert robot.api.describe_reach() is None
    robot, _urdf = _robot(piper_factory, tmp_path, joints_rad=_GRASP, yaw_deg=180.0)
    assert robot.api.check_reachable({"object": "cup", "pixel_uv": [320, 240]}) is None


def test_without_pinocchio_reach_is_unknown(piper_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(piper_env, "_pinocchio_installed", lambda: True)
    robot, _urdf = _robot(piper_factory, tmp_path, joints_rad=_GRASP, yaw_deg=180.0)
    monkeypatch.setattr(ik_pinocchio, "pin_available", lambda: False)
    assert _reach_of(robot, [250.0, 0.0, 100.0]) is None


def test_without_a_joint_reading_reach_is_unknown(piper_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(piper_env, "_pinocchio_installed", lambda: True)
    robot, _urdf = _robot(piper_factory, tmp_path, joints_rad=_GRASP, yaw_deg=180.0)
    del robot.arm.GetArmJointMsgs
    assert robot.api.check_reachable([250.0, 0.0, 100.0]) is None


def test_before_connect_reach_is_unknown_without_a_warning_per_target(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(piper_env, "_pinocchio_installed", lambda: True)
    api = PiperApi(PiperEnv(PiperConfig(urdf_path=write_arm_urdf(tmp_path))))
    with caplog.at_level(logging.WARNING):
        assert [api.check_reachable([250.0, 0.0, 100.0]) for _ in range(3)] == [None, None, None]
    assert caplog.records == []


def test_a_urdf_that_does_not_load_is_reported_once_and_then_unknown(piper_factory, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(piper_env, "_pinocchio_installed", lambda: True)
    robot, urdf = _robot(piper_factory, tmp_path, joints_rad=_GRASP, yaw_deg=180.0)
    with open(urdf, "w", encoding="utf-8") as broken:
        broken.write("<robot")
    with caplog.at_level(logging.WARNING):
        verdicts = [robot.api.check_reachable([250.0, 0.0, 100.0]) for _ in range(3)]
    assert verdicts == [None, None, None]
    assert caplog.text.count("no reachability judge") == 1


class _StubArm:
    """The judge's arm model without pinocchio: a reach ball (centre, radius in mm) and a canned IK answer."""

    def __init__(self, reach_ball_mm, reaches):
        self.reach_ball_mm, self._reaches, self.asked = reach_ball_mm, reaches, 0

    def reaches(self, _tf_base_flange, _seed):
        self.asked += 1
        return self._reaches


def _stubbed(piper_factory, monkeypatch, model):
    """A connected Piper, tool down at yaw 180 with a ``_TOOL_MM`` tool, whose reach judge reads ``model``."""
    robot = piper_factory(tool_offset_mm=_TOOL_MM, initial_pose=(200, 20, 400, 180, 30, 180))
    zeros = SimpleNamespace(**{f"joint_{i}": 0 for i in range(1, 7)})
    robot.arm.GetArmJointMsgs = lambda: SimpleNamespace(joint_state=zeros)
    monkeypatch.setattr(robot.api, "_reach_model", lambda: model)
    return robot


_BALL = ((0.0, 0.0, 120.0), 450.0)  # a shoulder 120 mm up that reaches 450 mm


@pytest.mark.parametrize(
    "target, why",
    [
        ([-100.0, 0.0, 160.0], "box"),  # behind the base: the workspace box refuses the TIP at every yaw
        ([650.0, 0.0, 160.0], "ball"),  # inside the box, but 600 mm out: beyond the ball at every yaw
    ],
)
def test_out_of_reach_at_every_yaw_is_false_without_asking_ik(piper_factory, monkeypatch, target, why):
    # Neither needs pinocchio: the box and the reach ball decide before any IK is tried.
    model = _StubArm(_BALL, reaches=None)  # IK alone would only say "unknown"
    robot = _stubbed(piper_factory, monkeypatch, model)
    box = robot.env.workspace_refusal_any_yaw(*target, 180.0, 30.0)
    assert (box is not None) is (why == "box")

    assert robot.api.check_reachable(target) is False
    assert model.asked == 0


def test_the_reach_ball_is_checked_at_the_flange_height_not_the_tip_height(piper_factory, monkeypatch):
    # A ball whose surface lies between the TIP and the flange, the TIP plus the tool (~87 mm higher
    # at this tilt): level with its centre the TIP would be inside it, but the flange is outside at
    # every yaw.
    probe = _stubbed(piper_factory, monkeypatch, _StubArm(None, None))
    x, y = 300.0, 0.0
    tip_z = max(probe.env.tip_z_floor(x, y, _TOOL_DOWN_RX, _TOOL_DOWN_RY, 180.0), 160.0)
    offset = tip_offset_in_base(_TOOL_DOWN_RX, _TOOL_DOWN_RY, 0.0, _TOOL_MM)
    across = math.hypot(x, y) - math.hypot(offset[0], offset[1])
    radius = (across + math.hypot(across, offset[2])) / 2.0
    model = _StubArm(((0.0, 0.0, tip_z), radius), reaches=None)
    robot = _stubbed(piper_factory, monkeypatch, model)

    assert robot.api.check_reachable([x, y, tip_z]) is False
    assert model.asked == 0


def test_the_reach_ball_allows_for_the_flange_swinging_in_as_the_yaw_turns(piper_factory, monkeypatch):
    # A ball centred level with the flange whose surface lies between the TIP's distance from its axis
    # and that distance less the tool's horizontal reach (50 mm at this tilt): the TIP is outside it,
    # but a yaw that swings the flange towards the centre brings the flange inside, so IK decides.
    probe = _stubbed(piper_factory, monkeypatch, _StubArm(None, None))
    x, y = 300.0, 0.0
    tip_z = max(probe.env.tip_z_floor(x, y, _TOOL_DOWN_RX, _TOOL_DOWN_RY, 180.0), 160.0)
    offset = tip_offset_in_base(_TOOL_DOWN_RX, _TOOL_DOWN_RY, 0.0, _TOOL_MM)
    radius = math.hypot(x, y) - math.hypot(offset[0], offset[1]) / 2.0
    model = _StubArm(((0.0, 0.0, tip_z - offset[2]), radius), reaches=True)
    robot = _stubbed(piper_factory, monkeypatch, model)

    assert robot.api.check_reachable([x, y, tip_z]) is True
    assert model.asked == 1


@pytest.mark.parametrize("ball, ik, verdict", [(_BALL, True, True), (_BALL, None, None), (None, None, None)])
def test_within_reach_the_ik_at_the_live_yaw_decides(piper_factory, monkeypatch, ball, ik, verdict):
    # Inside the box and the ball (or no ball at all): IK says reachable, or it stays unknown, never false.
    model = _StubArm(ball, reaches=ik)
    robot = _stubbed(piper_factory, monkeypatch, model)

    assert robot.api.check_reachable([300.0, 0.0, 160.0]) is verdict
    assert model.asked == 1


@needs_pinocchio
def test_a_sensed_location_is_annotated_with_whether_the_arm_reaches_it(piper_factory, tmp_path):
    robot, urdf = _robot(piper_factory, tmp_path, joints_rad=[0.3, 1.0, -1.2, 0.2, 0.5, 0.1], yaw_deg=180.0)
    assert _reach_of(robot, _tip_at(urdf, _GRASP)) is True
    assert _reach_of(robot, [-100.0, 0.0, 160.0]) is False  # outside the configured workspace
    assert _reach_of(robot, [690.0, 0.0, 700.0]) is False  # inside it, but beyond the arm's reach


@needs_pinocchio
def test_a_target_ik_cannot_solve_within_the_margin_of_a_limit_is_unknown_not_out_of_reach(piper_factory, tmp_path):
    # J5 at 69 deg: inside the URDF's 70, but the firmware refuses a target whose IK sits on a limit,
    # and failing to solve proves nothing more than that.
    q5 = math.radians(69.0)
    near_limit = [0.0, 0.2, math.radians(-30.0) - 0.2 - q5, 0.0, q5, 0.0]
    robot, urdf = _robot(piper_factory, tmp_path, joints_rad=near_limit, yaw_deg=180.0)
    assert robot.api.check_reachable(_tip_at(urdf, near_limit)) is None


@needs_pinocchio
def test_a_target_far_round_the_base_from_the_live_joints_is_still_found(piper_factory, tmp_path):
    turned = [-2.4, *_GRASP[1:]]
    robot, urdf = _robot(
        piper_factory, tmp_path, joints_rad=[2.4, *_GRASP[1:]], yaw_deg=math.degrees(-2.4) + 180.0, x_min_mm=-700.0
    )
    assert robot.api.check_reachable({"center_mm": _tip_at(urdf, turned)}) is True


@needs_pinocchio
@pytest.mark.parametrize("restarts, verdict", [(None, True), (0, None)])
def test_random_restarts_find_a_target_the_live_seeds_strand_on(
    piper_factory, tmp_path, monkeypatch, restarts, verdict
):
    # Iterated from these live joints, or from them turned to the target's bearing, the solver
    # strands; only the seeded random configurations reach the target, which is in reach.
    target = [-0.221, 0.189, -1.436, 0.0, 0.723, 0.0]
    live = [2.076, 2.307, -1.462, 1.133, -1.159, 0.68]
    if restarts is not None:
        monkeypatch.setattr(arm_model, "_RESTARTS", restarts)
    robot, urdf = _robot(piper_factory, tmp_path, joints_rad=live, yaw_deg=math.degrees(target[0]) + 180.0)
    assert robot.api.check_reachable(_tip_at(urdf, target)) is verdict


@needs_pinocchio
def test_a_point_below_the_tip_floor_is_judged_at_the_floor_the_grasp_is_clamped_to(piper_factory, tmp_path):
    urdf = write_arm_urdf(tmp_path)
    grasp = _tip_at(urdf, _GRASP)
    robot, _urdf = _robot(piper_factory, tmp_path, joints_rad=_GRASP, yaw_deg=180.0, z_min_safe_mm=grasp[2])
    assert robot.api.check_reachable([grasp[0], grasp[1], grasp[2] - 300.0]) is True


@needs_pinocchio
def test_a_target_the_workspace_refuses_only_at_the_live_yaw_is_unknown(piper_factory, tmp_path):
    urdf = write_arm_urdf(tmp_path)
    grasp = _tip_at(urdf, _GRASP)
    # At yaw 180 the flange stands 50 mm nearer the base than the TIP: inside x_min, it is refused.
    robot, _urdf = _robot(piper_factory, tmp_path, joints_rad=_GRASP, yaw_deg=180.0, x_min_mm=grasp[0] - 20.0)
    assert robot.api.check_reachable(grasp) is None


@needs_pinocchio
@pytest.mark.parametrize("side", ["x_max_mm", "z_max_mm"])
def test_a_target_the_workspace_refuses_at_every_yaw_is_out_of_reach(piper_factory, tmp_path, side):
    urdf = write_arm_urdf(tmp_path)
    grasp = _tip_at(urdf, _GRASP)
    # The TIP's x and the flange's z (86.6 mm above a 100 mm tool's TIP) do not turn with the yaw.
    bound = {"x_max_mm": grasp[0] - 1.0, "z_max_mm": grasp[2] + 80.0}[side]
    robot, _urdf = _robot(piper_factory, tmp_path, joints_rad=_GRASP, yaw_deg=180.0, **{side: bound})
    assert robot.api.check_reachable(grasp) is False


@needs_pinocchio
@pytest.mark.parametrize("out_mm, verdict", [(650.0, None), (700.0, False)])
def test_out_of_reach_means_out_of_reach_at_every_yaw(piper_factory, tmp_path, out_mm, verdict):
    # The test arm reaches 620 mm from its shoulder; turning the yaw swings the flange 50 mm either way
    # of a point under its TIP. At 650 mm out some yaw brings the flange in, even if the live one does not.
    robot, _urdf = _robot(piper_factory, tmp_path, joints_rad=_GRASP, yaw_deg=0.0, x_max_mm=None, z_min_safe_mm=10.0)
    assert robot.api.check_reachable([out_mm, 0.0, 120.0 - 86.6]) is verdict


@needs_pinocchio
def test_a_target_behind_the_live_arm_is_found_from_its_bearing(piper_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(arm_model, "_RESTARTS", 0)  # only the live joints and their turn to the bearing
    turned = [-2.4, *_GRASP[1:]]
    robot, urdf = _robot(
        piper_factory, tmp_path, joints_rad=[2.4, *_GRASP[1:]], yaw_deg=math.degrees(-2.4) + 180.0, x_min_mm=-700.0
    )
    assert robot.api.check_reachable({"center_mm": _tip_at(urdf, turned)}) is True


@needs_pinocchio
def test_a_urdf_whose_joints_are_not_single_angles_is_reported_once(piper_factory, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(piper_env, "_pinocchio_installed", lambda: True)
    urdf = write_arm_urdf(tmp_path, first_joint="continuous")
    robot = piper_factory(urdf_path=urdf, tool_offset_mm=_TOOL_MM)
    with caplog.at_level(logging.WARNING):
        assert [robot.api.check_reachable([250.0, 0.0, 100.0]) for _ in range(2)] == [None, None]
    assert caplog.text.count("no reachability judge") == 1 and "one angle" in caplog.text


@pytest.mark.parametrize("first_joint, has_ball", [("revolute", True), ("prismatic", False)])
def test_the_reach_ball_holds_every_pose_of_a_revolute_chain_and_none_with_a_prismatic(tmp_path, first_joint, has_ball):
    chain = parse_chain(write_arm_urdf(tmp_path, first_joint=first_joint), "base_link", "link6")
    ball = arm_model.reach_ball(chain)
    assert (ball is not None) is has_ball
    if ball is None:
        return
    centre, radius = ball
    for q in np.random.default_rng(0).uniform(-2.0, 2.0, size=(200, 6)):
        leaf = fk_chain(chain, dict(zip(chain.movable_names(), q, strict=True)))[:3, 3]
        assert np.linalg.norm(leaf - centre) <= radius + 1e-9
    stretched = fk_chain(chain, {})[:3, 3]  # every link of the test arm along x
    assert np.linalg.norm(stretched - centre) == pytest.approx(radius)
