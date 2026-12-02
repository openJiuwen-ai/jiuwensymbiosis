# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Reach envelopes, URDF limits, and collision-gated inverse kinematics."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import jiuwensymbiosis.kinematics.reach as reach
from jiuwensymbiosis.kinematics.ik import IKResult
from jiuwensymbiosis.kinematics.urdf_chain import parse_chain


def _ik(converged):
    return lambda *a, **k: IKResult(q={}, converged=converged, pos_err_m=0.0, normal_err=0.0, iters=1)


def _chain():
    return SimpleNamespace(movable_names=lambda: ["j1", "j2"])


def test_reachable_point_true(monkeypatch):
    monkeypatch.setattr(reach, "ik_solve_5dof", _ik(True))
    assert reach.reachable_point(_chain(), (500, 0, 600), {"j1": 0.0, "j2": 0.0}) is True


def test_reachable_point_false(monkeypatch):
    monkeypatch.setattr(reach, "ik_solve_5dof", _ik(False))
    assert reach.reachable_point(_chain(), (2500, 0, 600), {"j1": 0.0}) is False


def test_reach_envelope_reports_reachable_extent(monkeypatch):
    # Reachable only within ~0.6 m forward → envelope's forward max stays below the far probes.
    monkeypatch.setattr(reach, "reachable_point", lambda chain, xyz, q, **k: (xyz[0] / 1000.0) <= 0.6)
    env = reach.reach_envelope(_chain(), {})
    assert env["reachable"] is True
    assert env["forward_m"][1] <= 0.6 + 1e-9
    assert set(env) == {"reachable", "forward_m", "lateral_m", "height_m"}


def test_reach_envelope_nothing_reachable(monkeypatch):
    monkeypatch.setattr(reach, "reachable_point", lambda *a, **k: False)
    assert reach.reach_envelope(_chain(), {}) == {"reachable": False}


URDF = str(
    Path(__file__).resolve().parents[3]
    / "jiuwensymbiosis"
    / "adapters"
    / "so101"
    / "description"
    / "so101_new_calib.urdf"
)
REVOLUTE = {"shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"}


@pytest.fixture
def arm_chain():
    return parse_chain(URDF, "base_link", "gripper_frame_link")


def test_chain_records_its_source_and_movable_joint_limits(arm_chain):
    assert arm_chain.urdf_path == URDF
    assert arm_chain.leaf_link == "gripper_frame_link"
    limits = arm_chain.limits()
    assert isinstance(limits, dict)
    assert set(limits) == REVOLUTE
    for joint, (lo, hi) in limits.items():
        assert lo < hi, joint


def test_collision_gate_rejects_an_otherwise_reachable_solution(arm_chain, monkeypatch):
    pytest.importorskip("pinocchio")
    from jiuwensymbiosis.kinematics import ik_pinocchio, self_collision
    from jiuwensymbiosis.kinematics.fk import fk_chain

    joints = arm_chain.movable_names()
    initial = dict.fromkeys(joints, 0.1)
    pose = fk_chain(arm_chain, initial)
    collision_check = Mock(return_value=False)
    monkeypatch.setattr(self_collision, "available", lambda *_: True)
    monkeypatch.setattr(self_collision, "in_self_collision", collision_check)

    def solve():
        return ik_pinocchio.solve_pose_ik_pin(
            arm_chain.urdf_path,
            joints,
            arm_chain.leaf_link,
            arm_chain.limits(),
            pose[:3, 3],
            approach_target=pose[:3, 2],
            paddle_target=pose[:3, 0],
            tool_approach_local=(0, 0, 1),
            tool_paddle_local=(1, 0, 0),
            tcp_offset_local=(0, 0, 0),
            q_fixed={},
            q_init=initial,
            n_restarts=0,
            check_collision=True,
        )

    assert solve().converged is True
    collision_check.assert_called_once()
    collision_check.reset_mock()
    collision_check.return_value = True
    assert solve().converged is False
    collision_check.assert_called_once()
