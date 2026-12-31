# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Payload tracking + payload-aware recovery retreat.

Without these, a motion failure while a box is clamped sends RecoveryRail into
``home()`` -> ``home_safely()`` -> arms to zero, which opens the paddles and drops
the box. ``env.holding_payload`` is what tells the rail to preserve the grip, and
``recovery_home`` is the retreat that keeps it.
"""

import pytest

import jiuwensymbiosis.adapters.cruzr.geometry as lifter_mod
from jiuwensymbiosis.adapters.cruzr.geometry import LIFTER_JOINTS
from jiuwensymbiosis.motion import dual_arm as _da_mod
from tests.unit_tests.adapters.cruzr.test_grasp_box_api import (
    _DET,
    _api,
    _fake_solve_arm_ik,
    _fake_solve_arm_ik_nonzero,
    _fake_solve_grasp,
    _no_move_lifter,
    _no_move_place,
)


class TestHoldingPayloadFlag:
    def test_real_env_starts_empty_handed(self):
        from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
        from jiuwensymbiosis.adapters.cruzr.env import CruzrEnv

        assert CruzrEnv(CruzrConfig()).holding_payload is False

    def test_clamped_grasp_marks_payload_held(self, monkeypatch):
        import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

        monkeypatch.setattr(_gp_mod, "solve_grasp", _fake_solve_grasp)
        monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik)
        monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik)
        monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _no_move_lifter)

        api, env = _api(monkeypatch)
        env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}
        assert api.dual_arm_grasp()["ok"] is True
        assert env.holding_payload is True

    def test_grasp_without_ft_contact_leaves_payload_clear(self, monkeypatch):
        import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

        monkeypatch.setattr(_gp_mod, "solve_grasp", _fake_solve_grasp)
        monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik)
        monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik)
        monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _no_move_lifter)

        api, env = _api(monkeypatch)
        env.holding_payload = True  # a stale flag must not survive a failed grasp
        assert api.dual_arm_grasp()["reason"] == "no_contact"
        assert env.holding_payload is False

    def test_place_clears_payload(self, monkeypatch):
        import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

        monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik_nonzero)
        monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik_nonzero)
        monkeypatch.setattr(lifter_mod, "search_lifter_for_place", _no_move_place)

        api, env = _api(monkeypatch)
        api._last_grasped_box = dict(_DET)
        env.holding_payload = True
        assert api.dual_arm_place()["ok"] is True
        assert env.holding_payload is False
        env.low_level.joints["L_shoulder_pitch_joint"] = 0.5
        env.low_level.moves.clear()
        assert api.home()["ok"] is True
        assert len(env.low_level.moves) == 1
        assert all(v == 0.0 for v in env.low_level.moves[0].values())

    @pytest.mark.parametrize("held", [True, None, 0, "false"])
    @pytest.mark.parametrize("shoulder", [0.0, 0.5])
    def test_home_requires_confirmed_empty_hands(self, monkeypatch, held, shoulder):
        api, env = _api(monkeypatch)
        env.holding_payload = held
        env.low_level.joints["L_shoulder_pitch_joint"] = shoulder
        env.low_level.joints[LIFTER_JOINTS[0]] = shoulder
        assert api.home()["ok"] is False
        assert not getattr(env.low_level, "lifter_calls", [])
        assert env.low_level.moves == []

    def test_home_refuses_missing_or_unreadable_payload(self, monkeypatch):
        api, env = _api(monkeypatch)
        del env.holding_payload
        assert api.home()["ok"] is False

        def unreadable(self):
            raise RuntimeError("payload state unavailable")

        monkeypatch.setattr(type(env), "holding_payload", property(unreadable), raising=False)
        assert api.home()["ok"] is False
        assert env.low_level.moves == []


class TestRecoveryHome:
    def test_keeps_arms_clamped_while_holding(self, monkeypatch):
        api, env = _api(monkeypatch)
        env.holding_payload = True

        out = api.recovery_home()

        assert out == {"ok": True, "payload_preserved": True}
        assert env.low_level.moves == []  # arms never commanded -> paddles stay closed
        assert env.low_level.lifter_calls == [dict.fromkeys(LIFTER_JOINTS, 0.0)]

    def test_neutralizes_rotated_waist_while_holding(self, monkeypatch):
        api, env = _api(monkeypatch)
        env.holding_payload = True
        env.low_level.joints.update(waist_yaw_joint=0.9, L_shoulder_pitch_joint=0.4, R_shoulder_pitch_joint=0.5)
        held = {j: env.low_level.joints[j] for arm in env.arm_joints.values() for j in arm}

        api.recovery_home()

        assert env.low_level.turn_calls == [{"target": 0.0, "hold": held}]
        assert env.low_level.moves == []

    def test_delegates_to_home_safely_when_empty(self, monkeypatch):
        api, env = _api(monkeypatch)  # _LL reports lifter 0, arms 0, waist 0

        assert api.recovery_home() == {"ok": True, "skipped": "already_home"}
        assert env.low_level.moves == []
        assert not getattr(env.low_level, "lifter_calls", [])
