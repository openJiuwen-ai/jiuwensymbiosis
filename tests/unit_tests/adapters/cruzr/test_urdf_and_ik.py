# coding: utf-8

"""Cruzr urdf and ik tests."""

from pathlib import Path

import numpy as np
import pytest

from jiuwensymbiosis.kinematics.fk import fk_chain
from jiuwensymbiosis.kinematics.ik import (
    ik_solve_5dof,
    ik_solve_pose,
    tool_normal_base,
)
from jiuwensymbiosis.kinematics.urdf_chain import parse_chain
from tests.unit_tests.adapters.cruzr import description


@pytest.fixture
def chain():
    if not Path(description.URDF).exists():
        pytest.skip("urdf not present")
    return parse_chain(description.URDF, "base_link", "L_sixforce_link")


def test_left_arm_chain_movable_joints(chain):
    movable = chain.movable_names()
    # lifter(3) + waist_yaw(1) + arm(7) = 11 revolute joints
    assert movable == [
        "lifter_pitch_1_joint",
        "lifter_pitch_2_joint",
        "lifter_pitch_3_joint",
        "waist_yaw_joint",
        "L_shoulder_pitch_joint",
        "L_shoulder_roll_joint",
        "L_shoulder_yaw_joint",
        "L_elbow_roll_joint",
        "L_elbow_yaw_joint",
        "L_wrist_pitch_joint",
        "L_wrist_roll_joint",
    ]


def test_limits_are_parsed(chain):
    lo, hi = chain.limits()["L_shoulder_pitch_joint"]
    assert lo == pytest.approx(-2.8623, abs=1e-3)
    assert hi == pytest.approx(2.8623, abs=1e-3)


def test_fixed_joint_origin_preserved(chain):
    base_lifter = next(j for j in chain.joints if j.name == "base_lifter_joint")
    assert base_lifter.jtype == "fixed"
    assert base_lifter.xyz == pytest.approx((0.0, 0.0, 0.281), abs=1e-6)


@pytest.fixture
def q_fixed():
    return dict.fromkeys(
        ("lifter_pitch_1_joint", "lifter_pitch_2_joint", "lifter_pitch_3_joint", "waist_yaw_joint"), 0.0
    )


ARM = [
    "L_shoulder_pitch_joint",
    "L_shoulder_roll_joint",
    "L_shoulder_yaw_joint",
    "L_elbow_roll_joint",
    "L_elbow_yaw_joint",
    "L_wrist_pitch_joint",
    "L_wrist_roll_joint",
]


def test_ik_recovers_a_reachable_target(chain, q_fixed):
    # pick a known arm config, forward it, then ask IK to recover that pose
    q_known = {**q_fixed, **dict(zip(ARM, [0.3, -0.4, 0.2, -0.6, 0.1, 0.3, 0.0], strict=True))}
    T = fk_chain(chain, q_known)
    target_pos = T[:3, 3]
    target_normal = tool_normal_base(chain, q_known, (0.0, 0.0, 1.0))

    res = ik_solve_5dof(chain, q_fixed, ARM, target_pos, target_normal, tool_normal_local=(0.0, 0.0, 1.0))
    assert res.converged
    assert res.pos_err_m < 0.005
    assert res.normal_err < 0.02
    limits = chain.limits()
    for name in ARM:
        lo, hi = limits[name]
        assert lo - 1e-6 <= res.q[name] <= hi + 1e-6


def test_ik_unreachable_returns_not_converged(chain, q_fixed):
    res = ik_solve_5dof(chain, q_fixed, ARM, np.array([5.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), max_iters=100)
    assert not res.converged


def test_ik_pose_two_axis_with_tcp_roundtrip(chain, q_fixed):
    """ik_solve_pose recovers a known pose: TCP position + 2 oriented axes."""
    q_known = {**q_fixed, **dict(zip(ARM, [0.4, -0.3, 0.2, -0.5, 0.1, 0.4, 0.3], strict=True))}
    tcp_local = (0.0, 0.0, 0.09)  # paddle TCP 9 cm along tool-z for this synthetic test
    paddle_local = (1.0, 0.0, 0.0)
    approach_local = (0.0, 0.0, 1.0)

    T = fk_chain(chain, q_known)
    R = T[:3, :3]
    tcp_pos = T[:3, 3] + R @ np.asarray(tcp_local)
    approach_target = R @ np.asarray(approach_local)
    paddle_target = R @ np.asarray(paddle_local)

    res = ik_solve_pose(
        chain,
        q_fixed,
        ARM,
        tcp_pos,
        approach_target=approach_target,
        paddle_target=paddle_target,
        tool_approach_local=approach_local,
        tool_paddle_local=paddle_local,
        tcp_offset_local=tcp_local,
    )
    assert res.converged
    assert res.pos_err_m < 0.012
    # achieved orientation axes match the targets
    T2 = fk_chain(chain, {**q_fixed, **res.q})
    assert np.allclose(T2[:3, :3] @ np.asarray(approach_local), approach_target, atol=0.06)
    assert np.allclose(T2[:3, :3] @ np.asarray(paddle_local), paddle_target, atol=0.06)
    assert np.linalg.norm(T2[:3, 3] - tcp_pos) > 0.05  # wrist stays offset from the requested TCP
