# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""CruzrEnv.joint_limits: a malformed <limit> must not become a fail-open None."""

from __future__ import annotations

import pytest

from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
from jiuwensymbiosis.adapters.cruzr.env import CruzrEnv
from jiuwensymbiosis.kinematics.urdf_chain import MalformedJointLimit, parse_chain

_LEFT = "L_sixforce_link"
_RIGHT = "R_sixforce_link"


def _write(path, body: str) -> None:
    path.write_text(
        f"""<?xml version="1.0"?>
        <robot name="mini">
          <link name="base_link"/>
          <link name="mid"/>
          <link name="{_LEFT}"/>
          <link name="{_RIGHT}"/>
          {body}
        </robot>
        """,
        encoding="utf-8",
    )


def _joint(name: str, parent: str, child: str, jtype: str, limit: str) -> str:
    return f"""
          <joint name="{name}" type="{jtype}">
            <parent link="{parent}"/>
            <child link="{child}"/>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <axis xyz="0 0 1"/>
            {limit}
          </joint>
    """


def test_malformed_limit_is_not_cached_as_no_check(tmp_path):
    urdf = tmp_path / "bad.urdf"
    _write(
        urdf,
        _joint("L_shoulder", "base_link", _LEFT, "revolute", '<limit lower="-1"/>')
        + _joint("R_shoulder", "base_link", _RIGHT, "revolute", '<limit lower="-1" upper="1"/>'),
    )
    env = CruzrEnv(CruzrConfig(urdf_path=str(urdf)))
    with pytest.raises(MalformedJointLimit, match="L_shoulder") as caught:
        _ = env.joint_limits
    assert "bad.urdf" in str(caught.value)
    assert env._joint_limits is None
    with pytest.raises(MalformedJointLimit):
        _ = env.joint_limits


def test_undeclared_continuous_stays_a_partial_map(tmp_path):
    urdf = tmp_path / "partial.urdf"
    _write(
        urdf,
        _joint("spin", "base_link", "mid", "continuous", "")
        + _joint("L_shoulder", "mid", _LEFT, "revolute", '<limit lower="-1.5" upper="1.5"/>')
        + _joint("R_shoulder", "base_link", _RIGHT, "revolute", '<limit lower="-0.5" upper="0.5"/>'),
    )
    env = CruzrEnv(CruzrConfig(urdf_path=str(urdf)))
    limits = env.joint_limits
    assert limits is not None
    assert limits["L_shoulder"] == (-1.5, 1.5)
    assert limits["R_shoulder"] == (-0.5, 0.5)
    assert "spin" not in limits


def test_one_broken_chain_keeps_the_other_arms_limits(tmp_path, monkeypatch):
    urdf = tmp_path / "one-arm.urdf"
    _write(
        urdf,
        _joint("L_shoulder", "base_link", _LEFT, "revolute", '<limit lower="-1" upper="1"/>')
        + _joint("R_shoulder", "base_link", _RIGHT, "revolute", '<limit lower="-1" upper="1"/>'),
    )
    real = parse_chain

    def _parse(path, root, leaf):
        if leaf == _RIGHT:
            raise RuntimeError("right chain broken")
        return real(path, root, leaf)

    monkeypatch.setattr("jiuwensymbiosis.kinematics.urdf_chain.parse_chain", _parse)
    env = CruzrEnv(CruzrConfig(urdf_path=str(urdf)))
    limits = env.joint_limits
    assert limits == {"L_shoulder": (-1.0, 1.0)}
