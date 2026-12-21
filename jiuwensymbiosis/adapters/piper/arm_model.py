# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Piper's arm on its URDF, as the planning-time reachability judge sees it.

The URDF (AgileX ``piper_description``'s ``piper_no_gripper_description.urdf``) ends at the
flange, and its forward kinematics of the joint angles the SDK reports equals the firmware's
EndPose on current firmware, whose kinematics carry the 2 deg J2/J3 offset the SDK's default
``dh_is_offset=1`` describes; older firmware that needs ``dh_is_offset=0`` differs by that offset,
and this judge does not hold for it. A target is judged in those same angles, ``LIMIT_MARGIN_DEG``
inside the URDF limits: the firmware refuses a target whose IK sits on a limit and leaves the arm
where it is. The IK is the shared pinocchio solver
(:func:`jiuwensymbiosis.kinematics.ik_pinocchio.solve_pose_ik_pin`), asked for the whole flange
pose.
"""

from __future__ import annotations

import math
import threading

import numpy as np

from jiuwensymbiosis.kinematics import ik_pinocchio
from jiuwensymbiosis.kinematics.fk import rpy_to_matrix
from jiuwensymbiosis.kinematics.urdf_chain import Chain, parse_chain

__all__ = ["LIMIT_MARGIN_DEG", "PiperArmModel", "reach_ball"]

# How far inside its URDF limits a judged joint must stay (deg); the firmware refuses a
# target whose IK sits on a limit (J5 at 70 deg).
LIMIT_MARGIN_DEG = 3.0
# Random joint configurations IK restarts from after the live ones (seeded: a verdict repeats).
_RESTARTS = 8
# Converged: within these of the target (m, rad), far below what a command resolves.
_POS_TOL_M = 1e-4
_ROT_TOL = 1e-3
# The shared solver keeps one pinocchio scratch space per URDF, so judgements take turns.
_SOLVE_LOCK = threading.Lock()


class PiperArmModel:
    """Whether Piper's flange can take a pose within its joint limits (URDF + pinocchio IK).

    Built from the URDF at once, so a bad file, a joint pinocchio does not store as one angle
    (a ``continuous`` one), or no pinocchio, raises here rather than at every judgement.
    """

    def __init__(
        self, urdf_path: str, base_link: str, flange_link: str, *, limit_margin_deg: float = LIMIT_MARGIN_DEG
    ) -> None:
        if not ik_pinocchio.pin_available():
            raise RuntimeError("pinocchio is not installed")
        chain = parse_chain(urdf_path, base_link, flange_link)
        joints = chain.movable_names()
        limits = chain.limits()
        kind = ik_pinocchio.scalar_angle_capability(urdf_path, joints)
        if kind != "ok":
            raise ik_pinocchio.PinocchioScalarQUnsupported(
                f"{urdf_path}: pinocchio does not load {base_link}->{flange_link} with each joint one angle ({kind})"
            )
        margin = math.radians(limit_margin_deg)
        self._urdf = urdf_path
        self._flange = flange_link
        self._joints = joints
        self._limits = {name: (limits[name][0] + margin, limits[name][1] - margin) for name in joints}
        ball = reach_ball(chain)
        # The ball the flange origin stays in at any joint angles (mm), None when the chain has none.
        self.reach_ball_mm = None if ball is None else (ball[0] * 1000.0, ball[1] * 1000.0)

    def joint_limits(self) -> dict[str, tuple[float, float]]:
        """The range each judged joint may take (rad): the URDF's limits, the margin inside."""
        return dict(self._limits)

    def reaches(self, flange_mm: np.ndarray, seed: np.ndarray) -> bool | None:
        """``True`` when IK puts the flange at the 4x4 base-frame pose ``flange_mm`` (mm) within the limits.

        Tried from ``seed`` (rad, the live joints in chain order), from the seed with J1 turned to
        the target's bearing (iterated from a seed facing far away the solver can strand on a
        reachable target), then from ``_RESTARTS`` seeded random configurations. ``None``
        otherwise, including for a pose beyond the reach ball: IK that finds nothing proves
        nothing about another pose, and a judge that proves a target out of reach does so itself.
        """
        target = np.asarray(flange_mm, dtype=np.float64)
        position = target[:3, 3] / 1000.0
        if self.reach_ball_mm is not None:
            centre, radius = self.reach_ball_mm
            if np.linalg.norm(target[:3, 3] - centre) > radius:
                return None
        live = [float(q) for q in seed]
        turned = [math.atan2(position[1], position[0]), *live[1:]]
        with _SOLVE_LOCK:
            for start in (live, turned):
                # The solver keeps a seed that already fits as it is, so seeds start inside the limits.
                inside = {
                    name: min(max(q, self._limits[name][0]), self._limits[name][1])
                    for name, q in zip(self._joints, start, strict=True)
                }
                if self._solve(target, position, inside, restarts=0):
                    return True
            return True if self._solve(target, position, None, restarts=_RESTARTS - 1) else None

    def _solve(self, target: np.ndarray, position: np.ndarray, q_init: dict | None, *, restarts: int) -> bool:
        # The rotation as two of its axes: the tool x axis onto target x, the tool z axis onto target z.
        result = ik_pinocchio.solve_pose_ik_pin(
            self._urdf,
            self._joints,
            self._flange,
            self._limits,
            position,
            approach_target=target[:3, 2],
            paddle_target=target[:3, 0],
            tool_approach_local=(0.0, 0.0, 1.0),
            tool_paddle_local=(1.0, 0.0, 0.0),
            tcp_offset_local=(0.0, 0.0, 0.0),
            q_fixed={},
            q_init=q_init,
            pos_tol_m=_POS_TOL_M,
            rot_tol=_ROT_TOL,
            n_restarts=restarts,
            seed=0,
        )
        return bool(result.converged)


def reach_ball(chain: Chain) -> tuple[np.ndarray, float] | None:
    """A ball (centre and radius, metres, root frame) the chain's leaf origin stays in at any joint values.

    Centred on the origin of the first moving joint, which no joint moves. A rotating joint keeps
    the distance between its own origin and the next one, so the radius is the sum of the origin
    offsets after it down to the leaf: a point outside is out of reach whatever the limits. ``None``
    for a chain with a prismatic joint, which changes such a distance, or with no moving joint.
    """
    tf = np.eye(4)
    centre: np.ndarray | None = None
    radius = 0.0
    for joint in chain.joints:
        if joint.jtype == "prismatic":
            return None
        if centre is not None:
            radius += float(np.linalg.norm(joint.xyz))
            continue
        placement = np.eye(4)
        placement[:3, :3] = rpy_to_matrix(*joint.rpy)
        placement[:3, 3] = joint.xyz
        tf = tf @ placement
        if joint.jtype != "fixed":
            centre = tf[:3, 3].copy()
    return None if centre is None else (centre, radius)
