# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""A continuous joint with no URDF limit must not be clipped to zero."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jiuwensymbiosis.kinematics.ik import ik_solve_5dof, ik_solve_pose
from jiuwensymbiosis.kinematics.urdf_chain import Chain, Joint, MalformedJointLimit, parse_chain


def _continuous_arm() -> Chain:
    # 0.1 m link. q = 0 points along +x; q = pi/2 points along +y.
    # lower/upper are unset: the joint has no declared position range.
    return Chain(
        joints=[
            Joint("spin", "continuous", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None, None),
            Joint("tip", "fixed", (0.1, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None, None),
        ]
    )


def _parse_spin(tmp_path, inner: str = "") -> Chain:
    urdf = tmp_path / "cont.urdf"
    urdf.write_text(
        f"""<?xml version="1.0"?>
        <robot name="cont">
          <link name="base"/>
          <link name="tip"/>
          <joint name="spin" type="continuous">
            <parent link="base"/>
            <child link="tip"/>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <axis xyz="0 0 1"/>
            {inner}
          </joint>
        </robot>
        """,
        encoding="utf-8",
    )
    return parse_chain(str(urdf), "base", "tip")


def test_missing_continuous_limit_is_omitted_from_limits():
    """Safety envelope: undeclared continuous range is a missing key, not ±π."""
    limits = _continuous_arm().limits()
    assert "spin" not in limits
    assert "tip" not in limits
    assert _continuous_arm().ik_search_bounds()["spin"] == (-math.pi, math.pi)


def test_explicit_continuous_limits_are_kept():
    chain = Chain(joints=[Joint("wheel", "continuous", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -1.0, 2.0)])
    assert chain.limits()["wheel"] == (-1.0, 2.0)
    assert chain.ik_search_bounds()["wheel"] == (-1.0, 2.0)


def test_revolute_without_limits_stays_frozen_in_ik():
    """A revolute joint is required to declare limits. IK stays fail-closed at (0, 0)."""
    chain = Chain(joints=[Joint("j", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None, None)])
    assert "j" not in chain.limits()
    assert chain.ik_search_bounds()["j"] == (0.0, 0.0)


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
    assert result.q["spin"] == pytest.approx(math.pi / 2, abs=0.05)


def test_omit_limit_element_is_undeclared(tmp_path):
    chain = _parse_spin(tmp_path, "")
    assert chain.joints[0].lower is None and chain.joints[0].upper is None
    assert "spin" not in chain.limits()
    assert chain.ik_search_bounds()["spin"] == (-math.pi, math.pi)


def test_limit_with_only_effort_and_velocity_is_undeclared(tmp_path):
    chain = _parse_spin(tmp_path, '<limit effort="10" velocity="1"/>')
    assert chain.joints[0].lower is None and chain.joints[0].upper is None
    assert "spin" not in chain.limits()
    assert chain.ik_search_bounds()["spin"] == (-math.pi, math.pi)


def test_explicit_zero_range_is_kept(tmp_path):
    chain = _parse_spin(tmp_path, '<limit lower="0" upper="0" effort="10" velocity="1"/>')
    assert chain.joints[0].lower == 0.0 and chain.joints[0].upper == 0.0
    assert chain.limits()["spin"] == (0.0, 0.0)
    assert chain.ik_search_bounds()["spin"] == (0.0, 0.0)


def test_ik_search_bounds_cover_every_movable_joint():
    chain = _continuous_arm()
    assert set(chain.ik_search_bounds()) == set(chain.movable_names())
    assert "spin" in chain.ik_search_bounds()
    assert "spin" not in chain.limits()


def test_ik_solve_pose_can_leave_zero_on_a_limitless_continuous_joint():
    chain = _continuous_arm()
    # q=0 points along +x, q=pi/2 along +y; approach stays +z, paddle follows the link.
    result = ik_solve_pose(
        chain,
        {},
        ["spin"],
        np.array([0.0, 0.1, 0.0]),
        approach_target=np.array([0.0, 0.0, 1.0]),
        paddle_target=np.array([0.0, 1.0, 0.0]),
        max_iters=80,
    )
    assert result.converged
    assert result.q["spin"] == pytest.approx(math.pi / 2, abs=0.05)


def test_one_sided_limit_is_rejected(tmp_path):
    with pytest.raises(MalformedJointLimit, match="one-sided") as caught:
        _parse_spin(tmp_path, '<limit lower="-1"/>')
    message = str(caught.value)
    assert "spin" in message
    assert "cont.urdf" in message
    with pytest.raises(MalformedJointLimit, match="one-sided"):
        _parse_spin(tmp_path, '<limit upper="1"/>')


def test_inverted_limit_is_rejected_at_parse(tmp_path):
    with pytest.raises(MalformedJointLimit, match="inverted") as caught:
        _parse_spin(tmp_path, '<limit lower="1" upper="0"/>')
    assert "spin" in str(caught.value)
    assert "cont.urdf" in str(caught.value)


def test_inverted_declared_range_is_rejected():
    joint = Joint("bad", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.5, 0.0)
    with pytest.raises(MalformedJointLimit, match="inverted"):
        joint.declared_range()


def test_ik_solve_pose_reuses_a_supplied_window():
    """A caller that already parsed the window must not parse it again."""
    window = _continuous_arm().ik_search_bounds()

    class _Exploding(Chain):
        def ik_search_bounds(self):
            raise AssertionError("ik_search_bounds parsed again")

    chain = _Exploding(joints=_continuous_arm().joints, urdf_path="", leaf_link="tip")
    result = ik_solve_pose(
        chain,
        {},
        ["spin"],
        np.array([0.0, 0.1, 0.0]),
        approach_target=np.array([0.0, 0.0, 1.0]),
        paddle_target=np.array([0.0, 1.0, 0.0]),
        max_iters=80,
        limits=window,
    )
    assert result.converged
    assert result.q["spin"] == pytest.approx(math.pi / 2, abs=0.05)


def test_dls_collision_gate_rejects_a_converged_pose(monkeypatch):
    import jiuwensymbiosis.kinematics.self_collision as sc

    monkeypatch.setattr(sc, "full_q_result", lambda *a, **k: (np.zeros(3), []))
    monkeypatch.setattr(sc, "in_self_collision", lambda *a, **k: True)
    chain = Chain(joints=_continuous_arm().joints, urdf_path="/not-a-real.urdf", leaf_link="tip")
    result = ik_solve_pose(
        chain,
        {},
        ["spin"],
        np.array([0.0, 0.1, 0.0]),
        approach_target=np.array([0.0, 0.0, 1.0]),
        paddle_target=np.array([0.0, 1.0, 0.0]),
        max_iters=80,
        check_collision=True,
        package_dir="/pkg",
    )
    assert result.q["spin"] == pytest.approx(math.pi / 2, abs=0.05)
    assert result.converged is False


def test_dls_collision_gate_runs_for_non_scalar_joints(monkeypatch):
    """nq != 1 still goes through the gate; (cos, sin) write lives in full_q_result."""
    import jiuwensymbiosis.kinematics.self_collision as sc

    calls = {"full_q_result": 0}

    def _full_q_result(*_a, **_k):
        calls["full_q_result"] += 1
        return np.zeros(2), []

    monkeypatch.setattr(sc, "full_q_result", _full_q_result)
    monkeypatch.setattr(sc, "in_self_collision", lambda *_a, **_k: True)
    chain = Chain(joints=_continuous_arm().joints, urdf_path="/not-a-real.urdf", leaf_link="tip")
    result = ik_solve_pose(
        chain,
        {},
        ["spin"],
        np.array([0.0, 0.1, 0.0]),
        approach_target=np.array([0.0, 0.0, 1.0]),
        paddle_target=np.array([0.0, 1.0, 0.0]),
        max_iters=80,
        check_collision=True,
    )
    assert calls["full_q_result"] == 1
    assert result.converged is False


def test_dls_collision_gate_fails_closed_when_a_joint_cannot_be_written(monkeypatch):
    import jiuwensymbiosis.kinematics.self_collision as sc

    monkeypatch.setattr(sc, "full_q_result", lambda *_a, **_k: (np.zeros(3), ["spin (nq=3)"]))
    monkeypatch.setattr(sc, "in_self_collision", lambda *_a, **_k: False)
    chain = Chain(joints=_continuous_arm().joints, urdf_path="/not-a-real.urdf", leaf_link="tip")
    result = ik_solve_pose(
        chain,
        {},
        ["spin"],
        np.array([0.0, 0.1, 0.0]),
        approach_target=np.array([0.0, 0.0, 1.0]),
        paddle_target=np.array([0.0, 1.0, 0.0]),
        max_iters=80,
        check_collision=True,
    )
    assert result.converged is False


def test_write_joint_angles_stores_cos_sin_for_nq_two():
    from jiuwensymbiosis.kinematics.self_collision import write_joint_angles

    class _Joint:
        def __init__(self, idx_q, nq):
            self.idx_q = idx_q
            self.nq = nq

    class _Model:
        def __init__(self):
            self.joints = {"spin": _Joint(0, 2), "elbow": _Joint(2, 1)}

        def existJointName(self, name):
            return name in self.joints

        def getJointId(self, name):
            return name

    q = np.zeros(3)
    unwritten = write_joint_angles(_Model(), q, {"spin": math.pi / 2, "elbow": 0.5, "missing": 1.0})
    assert unwritten == []
    assert q[0] == pytest.approx(0.0)
    assert q[1] == pytest.approx(1.0)
    assert q[2] == pytest.approx(0.5)


def test_non_finite_limit_is_rejected(tmp_path):
    with pytest.raises(MalformedJointLimit, match="non-finite") as caught:
        _parse_spin(tmp_path, '<limit lower="nan" upper="nan"/>')
    assert "spin" in str(caught.value)
    assert "cont.urdf" in str(caught.value)
    with pytest.raises(MalformedJointLimit, match="non-finite"):
        _parse_spin(tmp_path, '<limit lower="-inf" upper="inf"/>')
