# coding: utf-8
"""Hardware-free Cruzr driver and kinematics collaborators for dual-arm tests."""

from dataclasses import dataclass

import numpy as np

from jiuwensymbiosis.adapters.cruzr.api import CruzrApi
from jiuwensymbiosis.adapters.cruzr.geometry import (
    ARM_JOINTS,
    LIFTER_JOINTS,
    ArmTarget,
    GraspPlan,
    LifterPlan,
)
from jiuwensymbiosis.kinematics import self_collision, urdf_chain
from jiuwensymbiosis.kinematics.ik import IKResult


@dataclass(frozen=True)
class LimitedArmChain:
    leaf: str

    def limits(self):
        return {joint: (-3.14, 3.14) for joints in ARM_JOINTS.values() for joint in joints}


def no_move_lifter(box, lc, rc, current_lifter, waist_yaw, **k):
    """Stub search: current pose already grasps -> don't move the lifter."""
    return LifterPlan(found=True, q_lifter=dict(current_lifter), score=-0.01, improves=False, reason="")


def no_move_place(clamp, lc, rc, current_lifter, waist_yaw, **k):
    """Stub place search: current pose already reaches -> don't lean the lifter."""
    return LifterPlan(found=True, q_lifter=dict(current_lifter), score=-0.01, improves=False, reason="")


class _GraspDriver:
    def __init__(self):
        self.moves = []

    def grab_frames(self, camera="waist"):
        h, w = 360, 640
        depth = np.zeros((h, w), dtype=np.float32)
        depth[150:210, 290:350] = 0.5
        K = np.array([[345.0, 0, 320.0], [0, 345.0, 180.0], [0, 0, 1]])
        return np.zeros((h, w, 3), np.uint8), depth, K, np.eye(4)

    def get_joint_positions(self):
        return {
            "lifter_pitch_1_joint": 0.0,
            "lifter_pitch_2_joint": 0.0,
            "lifter_pitch_3_joint": 0.0,
            "waist_yaw_joint": 0.0,
        }

    def move_joints_blocking(self, targets, **kw):
        self.moves.append(dict(targets))
        if not hasattr(self, "move_ramps"):
            self.move_ramps = []
        self.move_ramps.append(kw.get("ramp_duration_s"))
        return {"ok": True, "targets": targets}

    def stream_joint_trajectory(self, waypoints, **kw):
        self.moves.append(dict(waypoints[-1]))  # gap-locked lower: record final knot
        return {"ok": True, "waypoints": len(waypoints)}

    def set_lifter(self, q_lifter):
        if not hasattr(self, "lifter_calls"):
            self.lifter_calls = []
        self.lifter_calls.append(dict(q_lifter))
        return {"ok": True}

    def read_hand_ft(self, arm):
        return {"ok": True, "fmag": 0.0}  # no contact

    def turn_waist_blocking(self, target_rad, *, hold, waist_joint="waist_yaw_joint", step_rad=None):
        if not hasattr(self, "turn_calls"):
            self.turn_calls = []
        self.turn_calls.append({"target": target_rad, "hold": dict(hold)})
        return {"ok": True, "readback": {waist_joint: target_rad}}


class DualArmEnv:
    # What the shared two-arm sequence reads off the Env: the chains to solve, which joints
    # each arm actuates, and which joints the arm solve holds fixed. On the real CruzrEnv the
    # last one is derived from motion.lift / motion.waist; spelled out here because this
    # double does not inherit BaseRobotEnv.
    capabilities = frozenset({"motion.dual_arm", "grasp.paddle", "motion.lift", "motion.waist"})
    arm_chains = {"left": ("base_link", "L_sixforce_link"), "right": ("base_link", "R_sixforce_link")}
    waist_joint = "waist_yaw_joint"

    def __init__(self, low_level, cfg):
        self.low_level = low_level
        self.cfg = cfg

    @property
    def urdf_path(self):
        return self.cfg.urdf_path

    @property
    def arm_joints(self):
        return {a: list(j) for a, j in ARM_JOINTS.items()}

    @property
    def torso_joints(self):
        return [*LIFTER_JOINTS, "waist_yaw_joint"]

    def move_named_joints(self, targets, **kwargs):
        """Mirror BaseRobotEnv: the Api reaches named joints through the Env seam."""
        return self.low_level.move_joints_blocking(targets, **kwargs)


class _GraspEnv(DualArmEnv):
    def __init__(self):
        super().__init__(_GraspDriver(), self.cfg)

    def set_lifter(self, q_lifter):
        return self.low_level.set_lifter(q_lifter)

    class cfg:
        default_arm = "left"
        urdf_path = "test-cruzr.urdf"
        left_arm_leaf = "L_sixforce_link"
        right_arm_leaf = "R_sixforce_link"
        palm_normal_local = (0.0, 0.0, 1.0)
        contact_force_threshold_n = 5.0
        grasp_inset_mm = 3.0
        place_edge_margin_mm = 20.0
        place_max_lift_lean_rad = 0.35
        waist_yaw_joint = "waist_yaw_joint"
        urdf_package_dir = "test-cruzr-model"
        arm_transit_ramp_duration_s = 0.6  # non-contact grasp moves (ready/descend) use this fast ramp
        arm_contact_ramp_duration_s = 0.7  # box-contact moves (clamp/place-lower) use this dedicated ramp


# A valid cached locate_for_grasp result. dual_arm_grasp() no longer detects — it
# consumes the most recent detection (or an explicit box arg), so the tests seed
# this on the api the way a prior locate_for_grasp call would.
GRASP_DETECTION = {
    "ok": True,
    "reason": "",
    "object": "box",
    "center_mm": [350.0, 0.0, 700.0],
    "width_mm": 270.0,
    "height_mm": 200.0,
    "front_x_mm": 290.0,
    "back_x_mm": 410.0,
    "top_z_mm": 800.0,
    "n_points": 5000,
}


def make_grasp_api(monkeypatch):
    # Exercise coordination with a chain double. FK can consume the empty
    # chain for place bookkeeping, while each IK or collision case owns its result.
    def parse_chain(path, _root, leaf):
        return urdf_chain.Chain(joints=[], urdf_path=path, leaf_link=leaf)

    monkeypatch.setattr(urdf_chain, "parse_chain", parse_chain)
    monkeypatch.setattr(self_collision, "available", lambda *_: False)
    env = _GraspEnv()
    api = CruzrApi(env)
    mask = np.zeros((360, 640), dtype=bool)
    mask[150:210, 290:350] = True
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    api._seg_fn = lambda rgb, text_prompt="box": [
        {"score": 0.9, "label": "box", "box": [290, 150, 350, 210], "mask": mask}
    ]
    api._last_detection = dict(GRASP_DETECTION)  # as if locate_for_grasp ran first
    return api, env


def _make_converged_ik(arm):
    """Return a converged IKResult with zeros for all joints of the given arm."""
    return IKResult(
        q=dict.fromkeys(ARM_JOINTS[arm], 0.0),
        converged=True,
        pos_err_m=0.001,
        normal_err=0.001,
        iters=5,
    )


def _at(arm, y, z=0.6):
    return ArmTarget(arm, (0.40, y, z), (1, 0, 0), (0, 1, 0), (-0.09 if arm == "left" else 0.09, 0, 0))


def fake_solve_grasp(*args, **kwargs):
    """Mock solve_grasp that always returns a converged GraspPlan."""
    approach = {"left": _at("left", 0.20, 0.7), "right": _at("right", -0.20, 0.7)}
    descend = {"left": _at("left", 0.20), "right": _at("right", -0.20)}
    clamp = {"left": _at("left", 0.135), "right": _at("right", -0.135)}
    ik = {"left": _make_converged_ik("left"), "right": _make_converged_ik("right")}
    return GraspPlan(
        ok=True, reason="", lifter_center_z_mm=600.0, approach=approach, descend=descend, clamp=clamp, ik=ik
    )


def arm_for_joints(arm_or_joints):
    """The fakes are patched over BOTH solve_arm_ik seams and the two differ in one slot:
    cruzr's wrapper takes the arm name, the shared one takes that arm's joint names (which is
    the point — the generic solver cannot read them off the chain)."""
    if isinstance(arm_or_joints, str):
        return arm_or_joints
    return "left" if any(str(j).startswith("L_") for j in arm_or_joints) else "right"


def fake_solve_arm_ik(chain, q_fixed, arm_or_joints, tgt, **kwargs):
    """Mock solve_arm_ik (pre-grasp) that always returns a converged IKResult."""
    return _make_converged_ik(arm_for_joints(arm_or_joints))


def fake_solve_arm_ik_nonzero(chain, q_fixed, arm_or_joints, tgt, **kwargs):
    """Converged IK with NON-zero joints, so a place move is observably not homed-to-zero."""
    return IKResult(
        q=dict.fromkeys(ARM_JOINTS[arm_for_joints(arm_or_joints)], 0.1),
        converged=True,
        pos_err_m=0.001,
        normal_err=0.001,
        iters=5,
    )
