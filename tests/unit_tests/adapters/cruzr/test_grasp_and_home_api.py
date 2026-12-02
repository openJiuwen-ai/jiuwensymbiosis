# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Cruzr grasp and home api tests."""

from types import SimpleNamespace

import pytest

import jiuwensymbiosis.adapters.cruzr.geometry as gp
import jiuwensymbiosis.adapters.cruzr.geometry as lifter_mod
import jiuwensymbiosis.kinematics.urdf_chain as urdf_chain_mod
from jiuwensymbiosis.adapters.cruzr.api import CruzrApi
from jiuwensymbiosis.adapters.cruzr.geometry import (
    ARM_JOINTS,
    LIFTER_JOINTS,
    TOOL_APPROACH_LOCAL,
    TOOL_PADDLE_LOCAL,
    LifterPlan,
)
from jiuwensymbiosis.kinematics.ik import IKResult
from jiuwensymbiosis.motion import dual_arm as _da_mod
from tests.unit_tests.adapters.cruzr import description

from .dual_arm_helpers import (
    GRASP_DETECTION,
    DualArmEnv,
    LimitedArmChain,
    fake_solve_arm_ik,
    fake_solve_arm_ik_nonzero,
    fake_solve_grasp,
    make_grasp_api,
    no_move_lifter,
    no_move_place,
)


def _set_measured_joints(env, **positions):
    upright = dict.fromkeys([*LIFTER_JOINTS, "waist_yaw_joint"], 0.0)
    env.low_level.get_joint_positions = lambda: {**upright, **positions}


def test_dual_arm_grasp_no_joint_state(monkeypatch):
    """Guard: if get_joint_positions() returns {}, dual_arm_grasp must return no_joint_state."""

    api, env = make_grasp_api(monkeypatch)
    # Override get_joint_positions to return empty dict (subprocess backend behaviour)
    env.low_level.get_joint_positions = lambda: {}

    out = api.dual_arm_grasp()

    assert out["ok"] is False
    assert out["reason"] == "no_joint_state"


def test_dual_arm_grasp_aborts_lift_without_contact(monkeypatch):

    # Monkeypatch solve_planned_grasp and solve_arm_ik so IK always converges,
    # allowing the test to reach the FT-verify / no-contact abort path
    # WITH the plan.ok safety gate intact.
    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    monkeypatch.setattr(_da_mod, "solve_planned_grasp", fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", no_move_lifter)

    api, env = make_grasp_api(monkeypatch)
    out = api.dual_arm_grasp()

    # FT returns fmag=0.0 (no contact) => must abort before lift
    # reason=="no_contact" proves abort-before-lift held even with converged plan
    assert out["ok"] is False
    assert out["reason"] == "no_contact"


def test_grasp_transit_fast_clamp_uses_contact_ramp(monkeypatch):
    """ready + descend (non-contact positioning) run on the fast arm_transit ramp; the clamp runs on
    the dedicated arm_contact ramp — a separate knob so the squeeze speed can be tuned against
    deform / contact-force accuracy without touching the transit or global ramps."""

    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    monkeypatch.setattr(_da_mod, "solve_planned_grasp", fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", no_move_lifter)

    api, env = make_grasp_api(monkeypatch)
    api.dual_arm_grasp()  # runs ready, descend, clamp (then aborts at the no-contact FT read)

    ramps = env.low_level.move_ramps
    assert len(ramps) == 3  # ready, descend, clamp — three arm moves, no lifter lean
    assert ramps[0] == 0.6  # ready   → fast transit ramp
    assert ramps[1] == 0.6  # descend → fast transit ramp
    assert ramps[2] == 0.7  # clamp   → dedicated contact ramp (not transit, not global)


def test_home_arms_moves_both_to_zero(monkeypatch):
    """_safe_home_arms (clear path) issues ONE combined command with all 14 arm joints at 0."""
    api, env = make_grasp_api(monkeypatch)
    out = api._safe_home_arms()
    assert out["ok"]
    assert env.low_level.moves, "expected a move command"
    last = env.low_level.moves[-1]
    assert len(last) == 14  # 7 joints per arm, both arms in one command
    assert all(v == 0.0 for v in last.values())


def test_home_arms_via_clearance_pose_when_configured(monkeypatch):
    """With cfg.home_clearance_arm_q set, _safe_home_arms abducts the arms OUT to the sides FIRST,
    then descends to 0 (two moves) — never a direct sweep across the torso."""
    import pytest

    api, env = make_grasp_api(monkeypatch)
    monkeypatch.setattr(
        env.cfg, "home_clearance_arm_q", {"L_shoulder_roll_joint": -0.7, "R_shoulder_roll_joint": -0.7}, raising=False
    )
    monkeypatch.setattr(api, "_arm_home_path_collides", lambda *a, **k: False)  # every leg clear
    out = api._safe_home_arms()
    assert out["ok"]
    assert len(env.low_level.moves) == 2  # clearance waypoint, then 0
    clearance, final = env.low_level.moves[0], env.low_level.moves[1]
    assert clearance["L_shoulder_roll_joint"] == pytest.approx(-0.7)  # arms abducted out
    assert clearance["R_shoulder_roll_joint"] == pytest.approx(-0.7)
    assert clearance["L_shoulder_pitch_joint"] == pytest.approx(0.0)  # other joints at 0
    assert len(final) == 14 and all(v == 0.0 for v in final.values())  # then fully home


def test_home_arms_refuses_when_no_safe_path(monkeypatch):
    """_safe_home_arms is self-collision-checked (not just home_safely): with no collision-free
    path it refuses rather than sweeping both arms straight through the torso."""
    monkeypatch.setattr(lifter_mod, "solve_arm_ik", fake_solve_arm_ik_nonzero)
    api, env = make_grasp_api(monkeypatch)
    _set_measured_joints(env, L_shoulder_pitch_joint=0.5)
    monkeypatch.setattr(api, "_arm_home_path_collides", lambda *a, **k: True)  # every path collides
    out = api._safe_home_arms()
    assert out == {"ok": False, "reason": "home_path_self_collision"}
    assert env.low_level.moves == []  # never swept the arms


def test_dual_arm_grasp_takes_its_contact_depth_from_the_end_effector_hook(monkeypatch):
    """The clamp depth comes from cfg.grasp_inset_mm, and it reaches the waypoints through the
    END-EFFECTOR hook (``grasp_plan``) — not through the shared two-arm solve. That split is what
    lets a dual-arm body carrying grippers keep the coordination and replace only the contact
    planning."""
    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    captured = {}

    def _capture(box, **kwargs):
        captured["inset_mm"] = kwargs.get("inset_mm")
        fake = fake_solve_grasp()
        return fake.approach, fake.descend, fake.clamp

    monkeypatch.setattr(_gp_mod, "plan_clamp_targets", _capture)
    monkeypatch.setattr(_da_mod, "solve_planned_grasp", fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", no_move_lifter)
    api, env = make_grasp_api(monkeypatch)
    env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}  # contact
    api.dual_arm_grasp()
    assert captured["inset_mm"] == env.cfg.grasp_inset_mm == 3.0


def test_dual_arm_grasp_clamps_and_verifies_contact_no_lift(monkeypatch):
    """On FT contact grasp clamps to the plan pose and returns the FT reading.
    It does NOT lift — the pick-up/clearance lift is delegated to lift_to_clearance."""
    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    monkeypatch.setattr(_da_mod, "solve_planned_grasp", fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", no_move_lifter)

    api, env = make_grasp_api(monkeypatch)
    env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}  # contact
    out = api.dual_arm_grasp()

    assert out["ok"] is True
    assert all(out["ft"][a]["fmag"] >= env.cfg.contact_force_threshold_n for a in ("left", "right"))
    # last move is the clamp pose (plan.ik, zeros here), NOT a shoulder-pitch lift
    last = env.low_level.moves[-1]
    assert last["L_shoulder_pitch_joint"] == 0.0
    assert last["R_shoulder_pitch_joint"] == 0.0


def test_dual_arm_grasp_unreachable_any_lifter(monkeypatch):

    def _unreachable(box, lc, rc, current_lifter, waist_yaw, **k):
        return LifterPlan(
            found=False, q_lifter=None, score=float("-inf"), improves=False, reason="unreachable_any_lifter"
        )

    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _unreachable)
    api, env = make_grasp_api(monkeypatch)
    out = api.dual_arm_grasp()
    assert out["ok"] is False
    assert out["reason"] == "unreachable_any_lifter"
    assert not getattr(env.low_level, "lifter_calls", [])  # lifter NOT moved


def test_dual_arm_grasp_adjusts_lifter_when_it_helps(monkeypatch):

    target = {LIFTER_JOINTS[0]: -0.3, LIFTER_JOINTS[1]: -0.3, LIFTER_JOINTS[2]: 0.6}

    def _improves(box, lc, rc, current_lifter, waist_yaw, **k):
        return LifterPlan(found=True, q_lifter=dict(target), score=-0.005, improves=True, reason="")

    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    monkeypatch.setattr(_da_mod, "solve_planned_grasp", fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _improves)

    api, env = make_grasp_api(monkeypatch)
    env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}  # contact
    out = api.dual_arm_grasp()
    assert out["ok"] is True
    assert getattr(env.low_level, "lifter_calls", []) == [target]  # lifter moved to best


def test_home_safely_skips_when_already_home(monkeypatch):
    """Already upright (lifter 0) with arms at 0 -> do nothing (no weird raise/lower)."""
    api, env = make_grasp_api(monkeypatch)  # the driver reports lifter 0; arm joints default to 0
    out = api._home_safely()
    assert out == {"ok": True, "skipped": "already_home"}
    assert env.low_level.moves == []  # no arm motion
    assert not getattr(env.low_level, "lifter_calls", [])  # lifter not touched
    assert not getattr(env.low_level, "turn_calls", [])  # waist not touched


def test_home_safely_only_homes_arms_when_upright_but_arms_out(monkeypatch):
    """Body upright but an arm is off-zero -> just home the arms; no ready-raise,
    no lifter command (there is no leaned body to straighten)."""
    api, env = make_grasp_api(monkeypatch)
    _set_measured_joints(env, L_shoulder_pitch_joint=0.5)
    out = api._home_safely()
    assert out == {"ok": True}
    assert len(env.low_level.moves) == 1  # exactly one move: home_arms
    assert all(v == 0.0 for v in env.low_level.moves[-1].values())
    assert not getattr(env.low_level, "lifter_calls", [])  # lifter NOT straightened


def test_home_safely_full_sequence_when_leaned(monkeypatch):
    """Body leaned forward (lifter != 0) -> straighten the lifter then home."""
    api, env = make_grasp_api(monkeypatch)
    _set_measured_joints(env, lifter_pitch_1_joint=0.5, lifter_pitch_2_joint=-0.5)
    out = api._home_safely()
    assert out == {"ok": True}
    assert getattr(env.low_level, "lifter_calls", [])  # lifter straightened
    assert all(v == 0.0 for v in env.low_level.lifter_calls[-1].values())
    assert env.low_level.moves and all(v == 0.0 for v in env.low_level.moves[-1].values())  # ended homed


def test_dual_arm_place_does_not_return_to_zero(monkeypatch):
    """dual_arm_place places + raises clear but delegates the return-to-zero to
    home_safely: it must NOT straighten the lifter or home the arms."""
    # Force the place lower/open/raise IK to converge to a NON-zero pose so the
    # move is deterministically observable (dual_arm_place no longer ends on a
    # box-independent ready pose, so we can't rely on real IK converging here).
    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    monkeypatch.setattr(_gp_mod, "solve_arm_ik", fake_solve_arm_ik_nonzero)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", fake_solve_arm_ik_nonzero)
    # place now searches a place lifter (its own solve_arm_ik bound in lifter_mod);
    # stub it to "already reaches" so no lean move runs and the test stays hardware-free.
    monkeypatch.setattr(lifter_mod, "search_lifter_for_place", no_move_place)
    api, env = make_grasp_api(monkeypatch)  # fixture seeds a cached grasp box
    api._last_grasped_box = dict(GRASP_DETECTION)
    out = api.dual_arm_place()
    assert out["ok"] is True  # return now carries lean/surface telemetry
    # dual_arm_place may lower the torso (a NON-zero set_lifter descent) but must NOT
    # straighten the lifter to zero or home the arms — that is home_safely's job.
    lifter_calls = getattr(env.low_level, "lifter_calls", [])
    assert not any(all(v == 0.0 for v in c.values()) for c in lifter_calls)  # no return-to-zero
    assert env.low_level.moves  # it did move (place/raise)
    assert not all(v == 0.0 for v in env.low_level.moves[-1].values())  # arms NOT homed to 0


def test_dual_arm_grasp_caches_box_for_place(monkeypatch):
    """On a successful grasp, the detected box is cached on the api so dual_arm_place()
    can later be called WITHOUT the LLM echoing the geometry back."""
    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    monkeypatch.setattr(_da_mod, "solve_planned_grasp", fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", no_move_lifter)

    api, env = make_grasp_api(monkeypatch)
    assert api._last_grasped_box is None
    env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}  # contact
    out = api.dual_arm_grasp()

    assert out["ok"] is True
    assert api._last_grasped_box is out["box"]  # cached the same geometry
    assert "center_mm" in api._last_grasped_box


def test_dual_arm_place_without_box_and_no_cache_errors(monkeypatch):
    """dual_arm_place() with neither an explicit box nor a cached grasp returns a
    clean error BEFORE any motion (no urdf / hardware needed)."""
    api, env = make_grasp_api(monkeypatch)
    assert api._last_grasped_box is None
    out = api.dual_arm_place()  # no arg, nothing grasped yet
    assert out == {"ok": False, "reason": "no_box_to_place"}
    out2 = api.dual_arm_place(target="")  # empty string from a flailing LLM
    assert out2 == {"ok": False, "reason": "no_box_to_place"}
    assert env.low_level.moves == []  # never moved the arms


def test_home_safely_neutralizes_rotated_waist(monkeypatch):
    """Upright + arms home but waist rotated -> turn waist to 0, then home arms."""
    api, env = make_grasp_api(monkeypatch)
    _set_measured_joints(env, waist_yaw_joint=0.5)
    out = api._home_safely()
    assert out == {"ok": True}
    turn_calls = getattr(env.low_level, "turn_calls", [])
    assert turn_calls and turn_calls[-1]["target"] == 0.0  # waist neutralized
    assert env.low_level.moves and all(v == 0.0 for v in env.low_level.moves[-1].values())  # arms homed


def test_dual_arm_grasp_final_solve_checks_collision(monkeypatch):
    """The shared two-arm solve runs with self-collision checking on."""
    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    seen = {}

    def _capture(contact_z_mm, chains, arm_joints, q_fixed, approach, descend, clamp, **kwargs):
        seen["check_collision"] = kwargs.get("check_collision")
        seen["package_dir"] = kwargs.get("package_dir")
        return fake_solve_grasp()

    # The shared sequence resolves it in its OWN module — patch there, not on the
    # body's re-export.
    monkeypatch.setattr(_da_mod, "solve_planned_grasp", _capture)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", no_move_lifter)
    api, env = make_grasp_api(monkeypatch)
    env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}
    api.dual_arm_grasp()
    assert seen["check_collision"] is True
    assert seen["package_dir"] == env.cfg.urdf_package_dir


def test_home_safely_recovers_by_homing_one_arm_at_a_time(monkeypatch):
    """When homing both arms together self-collides (forearms cross in front), home_safely
    recovers by homing one arm at a time rather than refusing."""
    api, env = make_grasp_api(monkeypatch)
    _set_measured_joints(env, L_shoulder_pitch_joint=0.5, R_shoulder_pitch_joint=0.5)

    def _both_move(qf, start, goal, n=8):
        # only a simultaneous both-arm sweep self-collides; moving one arm at a time is clear
        moved = {
            a: any(abs(start.get(j, 0.0) - goal.get(j, 0.0)) > 1e-9 for j in ARM_JOINTS[a]) for a in ("left", "right")
        }
        return moved["left"] and moved["right"]

    monkeypatch.setattr(api, "_arm_home_path_collides", _both_move)
    out = api._home_safely()
    assert out == {"ok": True}
    assert len(env.low_level.moves) >= 2  # one arm, then the other
    assert all(v == 0.0 for v in env.low_level.moves[-1].values())  # ended at zero
    assert any(not all(v == 0.0 for v in m.values()) for m in env.low_level.moves[:-1])  # staged


def test_home_safely_reroutes_via_ready_on_collision(monkeypatch):
    """If direct AND one-arm-at-a-time both self-collide, home_safely goes via the ready pose."""
    monkeypatch.setattr(lifter_mod, "solve_arm_ik", fake_solve_arm_ik_nonzero)
    api, env = make_grasp_api(monkeypatch)
    _set_measured_joints(env, L_shoulder_pitch_joint=0.5)
    # escalation order: direct(collide), right-first(collide), left-first(collide),
    # then ready leg1(clear), ready leg2(clear) -> ready reroute wins
    calls = iter([True, True, True, False, False])
    monkeypatch.setattr(api, "_arm_home_path_collides", lambda *a, **k: next(calls, False))
    out = api._home_safely()
    assert out["ok"] is True
    # a ready-pose move happened before the final home-to-zero
    assert any(not all(v == 0.0 for v in m.values()) for m in env.low_level.moves[:-1])


def test_home_safely_refuses_when_no_safe_path(monkeypatch):
    """If even the ready route self-collides, home_safely refuses rather than sweeping into itself."""
    monkeypatch.setattr(lifter_mod, "solve_arm_ik", fake_solve_arm_ik_nonzero)
    api, env = make_grasp_api(monkeypatch)
    _set_measured_joints(env, L_shoulder_pitch_joint=0.5)
    monkeypatch.setattr(api, "_arm_home_path_collides", lambda *a, **k: True)  # every path collides
    out = api._home_safely()
    assert out == {"ok": False, "reason": "home_path_self_collision"}


def test_home_safely_refuses_on_partial_ready_ik(monkeypatch):
    """Direct path collides and the ready-pose IK converges for only ONE arm ->
    the reroute would command a single arm (other arm's segment unverified), so refuse."""
    api, env = make_grasp_api(monkeypatch)
    _set_measured_joints(env, L_shoulder_pitch_joint=0.5)
    monkeypatch.setattr(api, "_arm_home_path_collides", lambda *a, **k: True)  # direct path collides
    # only the left arm's ready IK converged -> partial reroute target
    monkeypatch.setattr(api, "_ready_arm_q", lambda chains, qf: {"left": dict.fromkeys(ARM_JOINTS["left"], 0.1)})
    out = api._home_safely()
    assert out == {"ok": False, "reason": "home_path_self_collision"}
    assert env.low_level.moves == []  # never commanded the partial reroute


class TestHoldingPayloadFlag:
    def test_real_env_starts_empty_handed(self):
        from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
        from jiuwensymbiosis.adapters.cruzr.env import CruzrEnv

        assert CruzrEnv(CruzrConfig()).holding_payload is False

    def test_clamped_grasp_marks_payload_held(self, monkeypatch):
        import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

        monkeypatch.setattr(_da_mod, "solve_planned_grasp", fake_solve_grasp)
        monkeypatch.setattr(_gp_mod, "solve_arm_ik", fake_solve_arm_ik)
        monkeypatch.setattr(_da_mod, "solve_arm_ik", fake_solve_arm_ik)
        monkeypatch.setattr(lifter_mod, "search_lifter_for_box", no_move_lifter)

        api, env = make_grasp_api(monkeypatch)
        env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}
        assert api.dual_arm_grasp()["ok"] is True
        assert env.holding_payload is True

    def test_grasp_without_ft_contact_leaves_payload_clear(self, monkeypatch):
        import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

        monkeypatch.setattr(_da_mod, "solve_planned_grasp", fake_solve_grasp)
        monkeypatch.setattr(_gp_mod, "solve_arm_ik", fake_solve_arm_ik)
        monkeypatch.setattr(_da_mod, "solve_arm_ik", fake_solve_arm_ik)
        monkeypatch.setattr(lifter_mod, "search_lifter_for_box", no_move_lifter)

        api, env = make_grasp_api(monkeypatch)
        env.holding_payload = True  # a stale flag must not survive a failed grasp
        assert api.dual_arm_grasp()["reason"] == "no_contact"
        assert env.holding_payload is False

    def test_place_clears_payload(self, monkeypatch):
        import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

        monkeypatch.setattr(_gp_mod, "solve_arm_ik", fake_solve_arm_ik_nonzero)
        monkeypatch.setattr(_da_mod, "solve_arm_ik", fake_solve_arm_ik_nonzero)
        monkeypatch.setattr(lifter_mod, "search_lifter_for_place", no_move_place)

        api, env = make_grasp_api(monkeypatch)
        api._last_grasped_box = dict(GRASP_DETECTION)
        env.holding_payload = True
        assert api.dual_arm_place()["ok"] is True
        assert env.holding_payload is False


class TestRecoveryHome:
    def test_keeps_arms_clamped_while_holding(self, monkeypatch):
        api, env = make_grasp_api(monkeypatch)
        env.holding_payload = True

        out = api.recovery_home()

        assert out == {"ok": True, "payload_preserved": True}
        assert env.low_level.moves == []  # arms never commanded -> paddles stay closed
        assert env.low_level.lifter_calls == [dict.fromkeys(LIFTER_JOINTS, 0.0)]

    def test_neutralizes_rotated_waist_while_holding(self, monkeypatch):
        api, env = make_grasp_api(monkeypatch)
        env.holding_payload = True
        _set_measured_joints(env, waist_yaw_joint=0.9)

        api.recovery_home()

        assert [c["target"] for c in env.low_level.turn_calls] == [0.0]
        assert env.low_level.moves == []

    def test_delegates_to_home_safely_when_empty(self, monkeypatch):
        api, env = make_grasp_api(monkeypatch)  # _LL reports lifter 0, arms 0, waist 0

        assert api.recovery_home() == {"ok": True, "skipped": "already_home"}
        assert env.low_level.moves == []
        assert not getattr(env.low_level, "lifter_calls", [])


_ARMS = [j for a in ("left", "right") for j in ARM_JOINTS[a]]


class _FakeChain:
    def limits(self):
        return {"waist_yaw_joint": (-1.57, 1.57)}


class _WaistDriver:
    def __init__(self, q):
        self._q = q
        self.turn_calls = []

    def get_joint_positions(self):
        return dict(self._q)

    def turn_waist_blocking(self, target_rad, *, hold, waist_joint="waist_yaw_joint", step_rad=None):
        self.turn_calls.append({"target": target_rad, "hold": dict(hold)})
        return {"ok": True, "readback": {waist_joint: target_rad}}


class _WaistEnv:
    def __init__(self, q):
        self.low_level = _WaistDriver(q)
        self.cfg = SimpleNamespace(
            waist_yaw_joint="waist_yaw_joint",
            urdf_path="/nonexistent.urdf",
            left_arm_leaf="L_sixforce_link",
            right_arm_leaf="R_sixforce_link",
        )


def _q(waist=0.0):
    q = {"waist_yaw_joint": waist}
    for j in _ARMS:
        q[j] = 0.1
    return q


def _waist_api(monkeypatch, q):
    monkeypatch.setattr(urdf_chain_mod, "parse_chain", lambda *a, **k: _FakeChain())
    env = _WaistEnv(q)
    return CruzrApi(env), env


def test_turn_waist_relative_target_and_holds_arms(monkeypatch):
    api, env = _waist_api(monkeypatch, _q(waist=0.2))
    out = api.turn_waist(0.3)
    assert out["ok"] is True
    assert abs(out["from_rad"] - 0.2) < 1e-9
    assert abs(out["to_rad"] - 0.5) < 1e-9
    assert out["clamped"] is False
    call = env.low_level.turn_calls[-1]
    assert abs(call["target"] - 0.5) < 1e-9
    assert all(j in call["hold"] for j in _ARMS)  # both arms held
    assert all(v == 0.1 for v in call["hold"].values())


def test_turn_waist_clamps_to_limit(monkeypatch):
    api, env = _waist_api(monkeypatch, _q(waist=1.5))
    out = api.turn_waist(0.3)  # 1.5 + 0.3 = 1.8 > 1.57
    assert out["clamped"] is True
    assert abs(out["to_rad"] - 1.57) < 1e-9
    assert abs(env.low_level.turn_calls[-1]["target"] - 1.57) < 1e-9


def test_turn_waist_zero_delta_is_noop_target(monkeypatch):
    api, env = _waist_api(monkeypatch, _q(waist=0.4))
    out = api.turn_waist(0.0)
    assert out["ok"] is True
    assert out["clamped"] is False
    assert abs(out["to_rad"] - out["from_rad"]) < 1e-9


def test_turn_waist_no_joint_state(monkeypatch):
    api, env = _waist_api(monkeypatch, {})  # no waist reading
    out = api.turn_waist(0.3)
    assert out == {"ok": False, "reason": "no_joint_state"}
    assert env.low_level.turn_calls == []  # never commanded motion


def test_waist_yaw_on_real_arm_chain():
    """Hardware seam: waist_yaw_joint must be on the real base_link->arm chain.

    Every other test monkeypatches parse_chain, so a missing joint would only
    surface on hardware as a KeyError in turn_waist's limits()[waist] lookup.
    This guards that seam against the real URDF (skipped when it is absent).
    """
    from pathlib import Path

    import pytest

    from jiuwensymbiosis.kinematics.urdf_chain import parse_chain

    cfg = description.config()
    if not Path(cfg.urdf_path).exists():
        pytest.skip("urdf not present")
    limits = parse_chain(cfg.urdf_path, "base_link", cfg.left_arm_leaf).limits()
    assert cfg.waist_yaw_joint in limits


_DET = {
    "center_mm": [350.0, 0.0, 700.0],
    "width_mm": 270.0,
    "height_mm": 200.0,
    "front_x_mm": 290.0,
    "back_x_mm": 410.0,
    "top_z_mm": 800.0,
    "n_points": 5000,
}


class _LiftDriver:
    def __init__(self, lifter=None):
        self.moves = []
        self._lifter = lifter or dict.fromkeys(LIFTER_JOINTS, 0.0)

    def get_joint_positions(self):
        q = dict.fromkeys(_ARMS, 0.0)
        q.update({j: float(self._lifter.get(j, 0.0)) for j in LIFTER_JOINTS})
        q["waist_yaw_joint"] = 0.0
        return q

    def move_joints_blocking(self, targets, **kw):
        self.moves.append(dict(targets))
        return {"ok": True}


class _LiftEnv(DualArmEnv):
    @property
    def lift_limits(self):
        from jiuwensymbiosis.adapters.cruzr.geometry import LIFTER_LIMITS

        return dict(LIFTER_LIMITS)

    def __init__(self, lifter=None):
        cfg = SimpleNamespace(
            transit_lift_z_m=0.95,
            urdf_path="/nonexistent.urdf",
            left_arm_leaf="L_sixforce_link",
            right_arm_leaf="R_sixforce_link",
            urdf_package_dir=description.PACKAGE_DIR,
        )
        super().__init__(_LiftDriver(lifter), cfg)


def _lift_api(monkeypatch, *, converged=True, lifter=None):
    def _fake_parse(urdf, base, leaf):
        return LimitedArmChain(leaf)

    def _fake_fk(chain, q):
        import numpy as np

        # measured paddle-flange base pose per arm (identity rotation for a simple check)
        tf = np.eye(4)
        tf[:3, 3] = (0.30, 0.13, 0.70) if "L_" in chain.leaf else (0.30, -0.13, 0.70)
        return tf

    monkeypatch.setattr("jiuwensymbiosis.kinematics.urdf_chain.parse_chain", _fake_parse)
    monkeypatch.setattr("jiuwensymbiosis.kinematics.fk.fk_chain", _fake_fk)
    captured = []

    def _fake_ik(chain, q_fixed, arm_or_joints, tgt, **k):
        # Patched over BOTH solve_arm_ik seams: cruzr's wrapper takes the arm name, the
        # shared one takes that arm's joint names.
        joints = ARM_JOINTS[arm_or_joints] if isinstance(arm_or_joints, str) else arm_or_joints
        arm = (
            arm_or_joints
            if isinstance(arm_or_joints, str)
            else ("left" if any(str(j).startswith("L_") for j in joints) else "right")
        )
        captured.append((arm, tgt))
        return IKResult(
            q=dict.fromkeys(joints, 0.1),
            converged=converged,
            pos_err_m=0.001 if converged else 0.5,
            normal_err=0.001,
            iters=3,
        )

    monkeypatch.setattr(gp, "solve_arm_ik", _fake_ik)
    # The shared sequence resolves it in its OWN module — patch there too.
    monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_ik)
    env = _LiftEnv(lifter)
    api = CruzrApi(env)
    api._last_grasped_box = dict(_DET)
    return api, env, captured


def test_lift_raises_to_preset_absolute_height(monkeypatch):
    # The lift raises each paddle to the PRESET absolute z (transit_lift_z_m), keeping
    # the FK x/y and orientation -> gap preserved, NOT a relative +dz and NOT re-derived
    # from box geometry.
    api, env, captured = _lift_api(monkeypatch, converged=True)
    out = api.lift_to_clearance()
    assert out["ok"] is True and out["target_z_m"] == pytest.approx(0.95)
    by_arm = dict(captured)
    # left flange (0.30, 0.13, ...) + tcp_offset (-0.09, 0, 0) -> tcp x/y (0.21, 0.13); z -> preset 0.95
    assert by_arm["left"].pos_m == pytest.approx((0.21, 0.13, 0.95))
    # right flange (0.30, -0.13, ...) + tcp_offset (+0.09, 0, 0) -> tcp x/y (0.39, -0.13); z -> preset 0.95
    assert by_arm["right"].pos_m == pytest.approx((0.39, -0.13, 0.95))
    # both paddles commanded to the SAME absolute z, and x/y preserved -> gap unchanged
    assert by_arm["left"].pos_m[1] - by_arm["right"].pos_m[1] == pytest.approx(0.26)
    # orientation is carried from the live pose (identity R here -> the tool-local axes),
    # so a box pitched by the grasp / turned by turn_waist is raised without being twisted.
    for a in ("left", "right"):
        assert by_arm[a].approach == pytest.approx(TOOL_APPROACH_LOCAL)
        assert by_arm[a].paddle == pytest.approx(TOOL_PADDLE_LOCAL)
    # already upright (lifter all 0) -> no stand-up; only the raise was commanded.
    assert out["stood_up"] is False
    assert len(env.low_level.moves) == 1


def test_lift_merges_standup_and_raise_when_leaned(monkeypatch):
    # Torso leaned at grasp: the lifter -> 0 and the arm raise are commanded as ONE
    # coordinated move (arms to the raised IK pose + lifter to 0 together).
    leaned = {"lifter_pitch_1_joint": 0.5, "lifter_pitch_2_joint": -0.5, "lifter_pitch_3_joint": 0.0}
    api, env, _ = _lift_api(monkeypatch, converged=True, lifter=leaned)
    out = api.lift_to_clearance()
    assert out["ok"] is True and out["stood_up"] is True
    assert out["lifter_from"]["lifter_pitch_1_joint"] == pytest.approx(0.5)
    assert len(env.low_level.moves) == 1  # single coordinated motion
    cmd = env.low_level.moves[0]
    for j in LIFTER_JOINTS:  # lifter driven to 0 in the SAME move
        assert cmd[j] == pytest.approx(0.0)
    for a in ("left", "right"):  # arms to the raised IK pose (0.1) together
        for j in ARM_JOINTS[a]:
            assert cmd[j] == pytest.approx(0.1)


def test_lift_skips_standup_within_tol(monkeypatch):
    # Lifter within upright_tol_rad of 0 -> treated as upright, no stand-up move (raise only).
    near0 = dict.fromkeys(LIFTER_JOINTS, 0.03)
    api, env, _ = _lift_api(monkeypatch, converged=True, lifter=near0)
    out = api.lift_to_clearance()  # default upright_tol_rad=0.05
    assert out["ok"] is True and out["stood_up"] is False
    assert len(env.low_level.moves) == 1


def test_lift_unreachable_makes_no_move(monkeypatch):
    api, env, _ = _lift_api(monkeypatch, converged=False)
    out = api.lift_to_clearance()
    assert out["ok"] is False and out["reason"] == "lift_unreachable"
    assert env.low_level.moves == []


def test_lift_no_box(monkeypatch):
    monkeypatch.setattr(
        "jiuwensymbiosis.kinematics.urdf_chain.parse_chain", lambda _path, _root, leaf: LimitedArmChain(leaf)
    )
    env = _LiftEnv()
    api = CruzrApi(env)
    assert api.lift_to_clearance()["reason"] == "no_box_to_lift"
