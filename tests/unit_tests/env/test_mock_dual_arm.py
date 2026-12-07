# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The offline dual-arm body is a package entry, not only a test double."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from jiuwensymbiosis.cli import actions_main
from jiuwensymbiosis.env import (
    MockDualArmApi,
    MockDualArmEnv,
    MockDualArmSession,
    WorldBox,
    build_mock_dual_arm_session,
)
from jiuwensymbiosis.env import mock_dual_arm as impl

_COVERED = frozenset(
    {
        "motion.base",
        "motion.lift",
        "motion.waist",
        "motion.goal",
        "motion.dual_arm",
        "grasp.paddle",
        "vision.depth",
        "vision.detection",
        "vision.search",
    }
)


def test_package_exports_the_offline_body():
    assert MockDualArmEnv is impl.MockDualArmEnv
    assert MockDualArmApi is impl.MockDualArmApi
    assert MockDualArmSession is impl.MockDualArmSession
    assert WorldBox is impl.WorldBox
    assert build_mock_dual_arm_session is impl.build_mock_dual_arm_session


def test_capabilities_cover_mobile_dual_arm_without_claiming_a_real_arm():
    env = MockDualArmEnv([])
    assert _COVERED <= env.capabilities
    assert "motion.cartesian" not in env.capabilities
    assert "grasp.suction" not in env.capabilities
    assert "planning.reachability" not in env.capabilities


def test_session_can_drive_and_grasp():
    session = build_mock_dual_arm_session([WorldBox("crate", (1400.0, 0.0, 300.0), (400.0, 500.0, 600.0))])
    moved = session.api.navigate_relative(0.3, 0.0, 0.0)
    assert moved["ok"] is True
    assert session.env.base_xy_mm[0] == pytest.approx(300.0)
    grasped = session.api.dual_arm_grasp({"ok": True, "front_x_mm": 400.0})
    assert grasped["ok"] is True
    assert grasped["front_x_mm"] == pytest.approx(400.0)
    assert session.env.holding_payload is True


def test_implementation_does_not_import_an_adapter_package():
    text = Path(impl.__file__).read_text(encoding="utf-8")
    assert "jiuwensymbiosis.adapters" not in text
    assert "adapters" not in text


def test_actions_cli_lists_the_offline_dual_arm(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["jiuwensymbiosis-actions", "--mock-dual-arm"])
    assert actions_main() == 0
    out = capsys.readouterr().out
    assert "dual_arm_grasp" in out
    assert "navigate_relative" in out
    assert "lift_to_clearance" in out
    assert "activate_suction" not in out


def test_actions_cli_refuses_to_mix_the_offline_body_with_a_config(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["jiuwensymbiosis-actions", "--mock-dual-arm", "--config", "configs/cruzr/cruzr.yaml"],
    )
    assert actions_main() == 1
