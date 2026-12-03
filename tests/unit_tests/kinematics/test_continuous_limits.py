# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""A continuous joint with no URDF limit must not be clipped to zero."""

from __future__ import annotations

import math

import numpy as np

from jiuwensymbiosis.kinematics.ik import ik_solve_5dof
from jiuwensymbiosis.kinematics.urdf_chain import Chain, Joint, parse_chain


def _continuous_arm() -> Chain:
    # 0.1 m link. q = 0 points along +x; q = pi/2 points along +y.
    return Chain(
        joints=[
            Joint("spin", "continuous", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, 0.0),
            Joint("tip", "fixed", (0.1, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, 0.0),
        ]
    )


def test_missing_continuous_limit_is_one_full_turn():
    limits = _continuous_arm().limits()
    assert limits["spin"] == (-math.pi, math.pi)
    assert "tip" not in limits


def test_explicit_continuous_limits_are_kept():
    chain = Chain(joints=[Joint("wheel", "continuous", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -1.0, 2.0)])
    assert chain.limits()["wheel"] == (-1.0, 2.0)


def test_revolute_without_limits_stays_frozen():
    """A revolute joint is required to declare limits. (0, 0) stays fail-closed."""
    chain = Chain(joints=[Joint("j", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, 0.0)])
    assert chain.limits()["j"] == (0.0, 0.0)


def test_ik_can_leave_zero_on_a_limitless_continuous_joint():
    chain = _continuous_arm()
    result = ik_solve_5dof(
        chain,
        {},
        ["spin"],
        np.array([0.0, 0.1, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        max_iters=80,
    )
    assert result.converged
    assert abs(result.q["spin"]) > 0.5


def test_parsed_continuous_joint_without_limit_element(tmp_path):
    urdf = tmp_path / "cont.urdf"
    urdf.write_text(
        """<?xml version="1.0"?>
        <robot name="cont">
          <link name="base"/>
          <link name="tip"/>
          <joint name="spin" type="continuous">
            <parent link="base"/>
            <child link="tip"/>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <axis xyz="0 0 1"/>
          </joint>
        </robot>
        """,
        encoding="utf-8",
    )
    limits = parse_chain(str(urdf), "base", "tip").limits()
    assert limits["spin"][0] < 0 < limits["spin"][1]
