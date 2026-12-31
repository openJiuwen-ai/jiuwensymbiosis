# coding: utf-8
from types import SimpleNamespace

import numpy as np
import pytest

import jiuwensymbiosis.adapters.cruzr.geometry as lifter_mod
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
from jiuwensymbiosis.motion import dual_arm as _da_mod


def _no_move_lifter(box, lc, rc, current_lifter, waist_yaw, **k):
    """Stub search: current pose already grasps -> don't move the lifter."""
    return LifterPlan(found=True, q_lifter=dict(current_lifter), score=-0.01, improves=False, reason="")


def _no_move_place(clamp, lc, rc, current_lifter, waist_yaw, **k):
    """Stub place search: current pose already reaches -> don't lean the lifter."""
    return LifterPlan(found=True, q_lifter=dict(current_lifter), score=-0.01, improves=False, reason="")


class _LL:
    def __init__(self):
        self.moves = []
        self.joints = dict.fromkeys((*LIFTER_JOINTS, "waist_yaw_joint", *ARM_JOINTS["left"], *ARM_JOINTS["right"]), 0.0)

    def grab_frames(self, camera="waist"):
        h, w = 360, 640
        depth = np.zeros((h, w), dtype=np.float32)
        depth[150:210, 290:350] = 0.5
        K = np.array([[345.0, 0, 320.0], [0, 345.0, 180.0], [0, 0, 1]])
        return np.zeros((h, w, 3), np.uint8), depth, K, np.eye(4)

    def get_joint_positions(self):
        return dict(self.joints)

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


class _Env:
    # What the shared two-arm sequence reads off the Env: the chains to solve, which joints
    # each arm actuates, and which joints the arm solve holds fixed. On the real CruzrEnv the
    # last one is derived from motion.lift / motion.waist; spelled out here because this
    # double does not inherit BaseRobotEnv.
    capabilities = frozenset({"motion.dual_arm", "grasp.paddle", "motion.lift", "motion.waist"})
    arm_chains = {"left": ("base_link", "L_sixforce_link"), "right": ("base_link", "R_sixforce_link")}
    waist_joint = "waist_yaw_joint"

    @property
    def urdf_path(self):
        return self.cfg.urdf_path

    @property
    def arm_joints(self):
        from jiuwensymbiosis.adapters.cruzr.geometry import ARM_JOINTS

        return {a: list(j) for a, j in ARM_JOINTS.items()}

    @property
    def torso_joints(self):
        from jiuwensymbiosis.adapters.cruzr.geometry import LIFTER_JOINTS

        return [*LIFTER_JOINTS, "waist_yaw_joint"]

    def set_lifter(self, q_lifter):
        return self.low_level.set_lifter(q_lifter)

    def move_named_joints(self, targets, **kwargs):
        """Mirror BaseRobotEnv: the Api reaches named joints through the Env seam."""
        return self.low_level.move_joints_blocking(targets, **kwargs)

    def __init__(self):
        self.low_level = _LL()
        self.holding_payload = False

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
_DET = {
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


def _api(monkeypatch):
    # Place reads wrist positions through FK. Model a pitched lifter, a turning waist and two separated shoulders.
    def parse_chain(path, root, leaf):
        assert root == "base_link" and leaf in {_Env.cfg.left_arm_leaf, _Env.cfg.right_arm_leaf}
        left = leaf == _Env.cfg.left_arm_leaf
        shoulder = ARM_JOINTS["left" if left else "right"][0]
        zero = (0, 0, 0)
        joints = [
            urdf_chain.Joint(LIFTER_JOINTS[0], "revolute", (0, 0, 0.3), zero, (0, 1, 0), -1.0, 1.0),
            urdf_chain.Joint(_Env.cfg.waist_yaw_joint, "revolute", (0, 0, 0.3), zero, (0, 0, 1), -2.0, 2.0),
            urdf_chain.Joint(shoulder, "revolute", (0.38, 0.15 if left else -0.15, 0), zero, (0, 1, 0), -1.0, 1.0),
        ]
        return urdf_chain.Chain(joints=joints, urdf_path=path, leaf_link=leaf)

    monkeypatch.setattr(urdf_chain, "parse_chain", parse_chain)
    monkeypatch.setattr(self_collision, "available", lambda *_: True)
    monkeypatch.setattr(self_collision, "full_q_result", lambda path, pkg, joints, **kw: (joints, []))
    monkeypatch.setattr(self_collision, "in_self_collision", lambda *_: False)
    env = _Env()
    api = CruzrApi(env)
    mask = np.zeros((360, 640), dtype=bool)
    mask[150:210, 290:350] = True
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    api._seg_fn = lambda rgb, text_prompt="box": [
        {"score": 0.9, "label": "box", "box": [290, 150, 350, 210], "mask": mask}
    ]
    api._last_detection = dict(_DET)  # as if locate_for_grasp ran first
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


def _fake_solve_grasp(*args, **kwargs):
    """Mock solve_grasp that always returns a converged GraspPlan."""
    approach = {"left": _at("left", 0.20, 0.7), "right": _at("right", -0.20, 0.7)}
    descend = {"left": _at("left", 0.20), "right": _at("right", -0.20)}
    clamp = {"left": _at("left", 0.135), "right": _at("right", -0.135)}
    ik = {"left": _make_converged_ik("left"), "right": _make_converged_ik("right")}
    return GraspPlan(
        ok=True, reason="", lifter_center_z_mm=600.0, approach=approach, descend=descend, clamp=clamp, ik=ik
    )


def _arm_of(arm_or_joints):
    """The fakes are patched over BOTH solve_arm_ik seams and the two differ in one slot:
    cruzr's wrapper takes the arm name, the shared one takes that arm's joint names (which is
    the point — the generic solver cannot read them off the chain)."""
    if isinstance(arm_or_joints, str):
        return arm_or_joints
    return "left" if any(str(j).startswith("L_") for j in arm_or_joints) else "right"


def _fake_solve_arm_ik(chain, q_fixed, arm_or_joints, tgt, **kwargs):
    """Mock solve_arm_ik (pre-grasp) that always returns a converged IKResult."""
    return _make_converged_ik(_arm_of(arm_or_joints))


def _fake_solve_arm_ik_nonzero(chain, q_fixed, arm_or_joints, tgt, **kwargs):
    """Converged IK with NON-zero joints, so a place move is observably not homed-to-zero."""
    return IKResult(
        q=dict.fromkeys(ARM_JOINTS[_arm_of(arm_or_joints)], 0.1),
        converged=True,
        pos_err_m=0.001,
        normal_err=0.001,
        iters=5,
    )


def test_dual_arm_grasp_no_joint_state(monkeypatch):
    """Guard: if get_joint_positions() returns {}, dual_arm_grasp must return no_joint_state."""
    api, env = _api(monkeypatch)
    # Override get_joint_positions to return empty dict (subprocess backend behaviour)
    env.low_level.get_joint_positions = lambda: {}

    out = api.dual_arm_grasp()

    assert out["ok"] is False
    assert out["reason"] == "no_joint_state"
    assert not out.get("dispatched")


def test_dual_arm_grasp_aborts_lift_without_contact(monkeypatch):
    # Monkeypatch solve_grasp and solve_arm_ik so IK always converges,
    # allowing the test to reach the FT-verify / no-contact abort path
    # WITH the plan.ok safety gate intact.
    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    monkeypatch.setattr(_gp_mod, "solve_grasp", _fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _no_move_lifter)

    api, env = _api(monkeypatch)
    out = api.dual_arm_grasp()

    # FT returns fmag=0.0 (no contact) => must abort before lift
    # reason=="no_contact" proves abort-before-lift held even with converged plan
    assert out["ok"] is False
    assert out["reason"] == "no_contact"
    assert env.low_level.moves and out["dispatched"] is True


def test_grasp_transit_fast_clamp_uses_contact_ramp(monkeypatch):
    """ready + descend (non-contact positioning) run on the fast arm_transit ramp; the clamp runs on
    the dedicated arm_contact ramp — a separate knob so the squeeze speed can be tuned against
    deform / contact-force accuracy without touching the transit or global ramps."""
    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    monkeypatch.setattr(_gp_mod, "solve_grasp", _fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _no_move_lifter)

    api, env = _api(monkeypatch)
    api.dual_arm_grasp()  # runs ready, descend, clamp (then aborts at the no-contact FT read)

    ramps = env.low_level.move_ramps
    assert len(ramps) == 3  # ready, descend, clamp — three arm moves, no lifter lean
    assert ramps[0] == 0.6  # ready   → fast transit ramp
    assert ramps[1] == 0.6  # descend → fast transit ramp
    assert ramps[2] == 0.7  # clamp   → dedicated contact ramp (not transit, not global)


def test_home_arms_moves_both_to_zero(monkeypatch):
    """_safe_home_arms (clear path) issues ONE combined command with all 14 arm joints at 0."""
    api, env = _api(monkeypatch)
    env.low_level.joints["L_shoulder_pitch_joint"] = 0.5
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

    api, env = _api(monkeypatch)
    env.low_level.joints["L_shoulder_pitch_joint"] = 0.5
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
    monkeypatch.setattr(lifter_mod, "solve_arm_ik", _fake_solve_arm_ik_nonzero)
    api, env = _api(monkeypatch)
    env.low_level.joints["L_shoulder_pitch_joint"] = 0.5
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
        fake = _fake_solve_grasp()
        return fake.approach, fake.descend, fake.clamp

    monkeypatch.setattr(_gp_mod, "plan_clamp_targets", _capture)
    monkeypatch.setattr(_gp_mod, "solve_planned_grasp", lambda *a, **k: _fake_solve_grasp())
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _no_move_lifter)
    api, env = _api(monkeypatch)
    env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}  # contact
    api.dual_arm_grasp()
    assert captured["inset_mm"] == env.cfg.grasp_inset_mm == 3.0


def test_dual_arm_grasp_clamps_and_verifies_contact_no_lift(monkeypatch):
    """On FT contact grasp clamps to the plan pose and returns the FT reading.
    It does NOT lift — the pick-up/clearance lift is delegated to lift_to_clearance."""
    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    monkeypatch.setattr(_gp_mod, "solve_grasp", _fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _no_move_lifter)

    api, env = _api(monkeypatch)
    env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}  # contact
    out = api.dual_arm_grasp()

    assert out["ok"] is True
    assert all(out["ft"][a]["fmag"] >= _Env.cfg.contact_force_threshold_n for a in ("left", "right"))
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
    api, env = _api(monkeypatch)
    out = api.dual_arm_grasp()
    assert out["ok"] is False
    assert out["reason"] == "unreachable_any_lifter"
    assert not getattr(env.low_level, "lifter_calls", [])  # lifter NOT moved


def test_dual_arm_grasp_adjusts_lifter_when_it_helps(monkeypatch):
    target = {LIFTER_JOINTS[0]: -0.3, LIFTER_JOINTS[1]: -0.3, LIFTER_JOINTS[2]: 0.6}

    def _improves(box, lc, rc, current_lifter, waist_yaw, **k):
        return LifterPlan(found=True, q_lifter=dict(target), score=-0.005, improves=True, reason="")

    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    monkeypatch.setattr(_gp_mod, "solve_grasp", _fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _improves)

    api, env = _api(monkeypatch)
    env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}  # contact
    out = api.dual_arm_grasp()
    assert out["ok"] is True
    assert getattr(env.low_level, "lifter_calls", []) == [target]  # lifter moved to best


def test_home_refuses_torso_only_feedback(monkeypatch):
    api, env = _api(monkeypatch)
    env.low_level.joints = dict.fromkeys(env.torso_joints, 0.0)
    assert api.home()["ok"] is False
    assert env.low_level.moves == []
    assert not getattr(env.low_level, "lifter_calls", [])


@pytest.mark.parametrize("invalid", [None, False, "0", np.nan, np.inf, -np.inf])
def test_home_refuses_invalid_joint_feedback(monkeypatch, invalid):
    api, env = _api(monkeypatch)
    env.low_level.joints[ARM_JOINTS["right"][-1]] = invalid
    assert api.home()["ok"] is False
    assert env.low_level.moves == []


@pytest.mark.parametrize(
    "read, lift, turn",
    [(1, False, False), (2, False, False), (2, True, False), (3, True, False), (2, False, True)],
)
def test_home_refuses_incomplete_refresh(monkeypatch, read, lift, turn):
    api, env = _api(monkeypatch)
    q = env.low_level.joints
    q["lifter_pitch_1_joint"] = 0.5 if lift else 0.0
    q["waist_yaw_joint"] = 0.5 if turn else 0.0
    q["L_shoulder_pitch_joint"] = 0.5
    samples = iter([q] * (read - 1) + [dict.fromkeys(env.torso_joints, 0.0)])
    env.low_level.get_joint_positions = lambda: next(samples, q)
    out = api.home()
    dispatched = lift or turn
    code = "joint_feedback_lost_after_dispatch" if dispatched else "joint_feedback_unavailable"
    assert out["ok"] is False and out["dispatched"] is dispatched
    assert out["reason"] == out["error_code"] == code
    assert len(getattr(env.low_level, "lifter_calls", [])) == int(lift)
    assert len(getattr(env.low_level, "turn_calls", [])) == int(turn)
    assert env.low_level.moves == []


@pytest.mark.parametrize("missing_path", [False, True])
def test_home_refuses_unavailable_collision_model(monkeypatch, missing_path):
    api, env = _api(monkeypatch)
    env.low_level.joints["L_shoulder_pitch_joint"] = 0.5
    if missing_path:
        monkeypatch.setattr(env.cfg, "urdf_path", None)
    else:
        monkeypatch.setattr(self_collision, "available", lambda *_: False)
    assert api.home() == {"ok": False, "reason": "home_collision_check_unavailable"}
    assert env.low_level.moves == []


def test_home_refuses_joint_missing_from_collision_model(monkeypatch):
    full_q_result = self_collision.full_q_result
    api, env = _api(monkeypatch)
    env.low_level.joints["L_shoulder_pitch_joint"] = 0.5
    model = SimpleNamespace(existJointName=lambda name: False)
    monkeypatch.setattr(self_collision, "_geom", lambda *_: (model,))
    monkeypatch.setattr(self_collision, "pin", SimpleNamespace(neutral=lambda model: []))
    monkeypatch.setattr(self_collision, "full_q_result", full_q_result)
    assert api.home() == {"ok": False, "reason": "home_collision_check_unavailable"}
    assert env.low_level.moves == []


@pytest.mark.parametrize("failure", [(None, []), ({}, ["L_shoulder_pitch_joint (nq=3)"])])
def test_home_refuses_single_unsolved_path_sample(monkeypatch, failure):
    api, env = _api(monkeypatch)
    env.low_level.joints["L_shoulder_pitch_joint"] = 0.5
    samples = iter([True, True, False])
    monkeypatch.setattr(
        self_collision, "full_q_result", lambda path, pkg, q, **kw: (q, []) if next(samples, True) else failure
    )
    assert api.home() == {"ok": False, "reason": "home_collision_check_unavailable"}
    assert env.low_level.moves == []


def test_home_safely_skips_when_already_home(monkeypatch):
    """Already upright (lifter 0) with arms at 0 -> do nothing (no weird raise/lower)."""
    api, env = _api(monkeypatch)
    out = api.home()
    assert out == {"ok": True, "skipped": "already_home"}
    assert env.low_level.moves == []  # no arm motion
    assert not getattr(env.low_level, "lifter_calls", [])  # lifter not touched
    assert not getattr(env.low_level, "turn_calls", [])  # no waist turn


def test_home_safely_only_homes_arms_when_upright_but_arms_out(monkeypatch):
    """Body upright but an arm is off-zero -> just home the arms; no ready-raise,
    no lifter command (there is no leaned body to straighten)."""
    api, env = _api(monkeypatch)
    env.low_level.joints["L_shoulder_pitch_joint"] = 0.5
    out = api._home_safely()
    assert out == {"ok": True}
    assert len(env.low_level.moves) == 1  # exactly one move: home_arms
    assert all(v == 0.0 for v in env.low_level.moves[-1].values())
    assert not getattr(env.low_level, "lifter_calls", [])  # lifter NOT straightened


def test_home_safely_full_sequence_when_leaned(monkeypatch):
    """Body leaned forward (lifter != 0) -> straighten the lifter then home."""
    api, env = _api(monkeypatch)
    env.low_level.joints.update(lifter_pitch_1_joint=0.5, lifter_pitch_2_joint=-0.5, L_shoulder_pitch_joint=0.5)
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

    monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik_nonzero)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik_nonzero)
    # place now searches a place lifter (its own solve_arm_ik bound in lifter_mod);
    # stub it to "already reaches" so no lean move runs and the test stays hardware-free.
    monkeypatch.setattr(lifter_mod, "search_lifter_for_place", _no_move_place)
    api, env = _api(monkeypatch)  # fixture seeds a cached grasp box
    api._last_grasped_box = dict(_DET)
    measured = {**env.low_level.get_joint_positions(), "waist_yaw_joint": np.pi / 2}
    env.low_level.get_joint_positions = lambda: measured
    out = api.dual_arm_place()
    assert out["ok"] is True  # return now carries lean/surface telemetry
    # The quarter-turn puts the carried box's midpoint 380 mm along base Y.
    np.testing.assert_allclose(out["carried_mm"], [0, 380], atol=1e-6)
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

    monkeypatch.setattr(_gp_mod, "solve_grasp", _fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _no_move_lifter)

    api, env = _api(monkeypatch)
    assert api._last_grasped_box is None
    env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}  # contact
    out = api.dual_arm_grasp()

    assert out["ok"] is True
    assert api._last_grasped_box is out["box"]  # cached the same geometry
    assert "center_mm" in api._last_grasped_box


def test_dual_arm_place_without_box_and_no_cache_errors(monkeypatch):
    """dual_arm_place() with neither an explicit box nor a cached grasp returns a
    clean error BEFORE any motion (no urdf / hardware needed)."""
    api, env = _api(monkeypatch)
    assert api._last_grasped_box is None
    out = api.dual_arm_place()  # no arg, nothing grasped yet
    assert out == {"ok": False, "reason": "no_box_to_place"}
    out2 = api.dual_arm_place(target="")  # empty string from a flailing LLM
    assert out2 == {"ok": False, "reason": "no_box_to_place"}
    assert env.low_level.moves == []  # never moved the arms


@pytest.mark.parametrize("shoulder", [0.0, 0.05])
def test_home_safely_neutralizes_rotated_waist(monkeypatch, shoulder):
    """Only the waist needs to move, even without a collision model."""
    api, env = _api(monkeypatch)
    env.low_level.joints.update(waist_yaw_joint=0.5, L_shoulder_pitch_joint=shoulder)
    monkeypatch.setattr(self_collision, "available", lambda *_: False)
    out = api.home()
    assert out == {"ok": True}
    (turn,) = env.low_level.turn_calls
    assert turn["target"] == 0.0
    assert turn["hold"]["L_shoulder_pitch_joint"] == shoulder
    assert env.low_level.moves == []


def test_dual_arm_grasp_final_solve_checks_collision(monkeypatch):
    """The shared two-arm solve runs with self-collision checking on."""
    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    seen = {}

    def _capture(contact_z_mm, chains, arm_joints, q_fixed, approach, descend, clamp, **kwargs):
        seen["check_collision"] = kwargs.get("check_collision")
        seen["package_dir"] = kwargs.get("package_dir")
        return _fake_solve_grasp()

    # The shared sequence resolves it in its OWN module — patch there, not on the
    # body's re-export.
    monkeypatch.setattr(_da_mod, "solve_planned_grasp", _capture)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _no_move_lifter)
    api, env = _api(monkeypatch)
    env.low_level.read_hand_ft = lambda arm: {"ok": True, "fmag": 10.0}
    api.dual_arm_grasp()
    assert seen["check_collision"] is True
    assert seen["package_dir"] == env.cfg.urdf_package_dir


def test_home_safely_recovers_by_homing_one_arm_at_a_time(monkeypatch):
    """When homing both arms together self-collides (forearms cross in front), home_safely
    recovers by homing one arm at a time rather than refusing."""
    api, env = _api(monkeypatch)
    env.low_level.joints.update(L_shoulder_pitch_joint=0.5, R_shoulder_pitch_joint=0.5)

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
    monkeypatch.setattr(lifter_mod, "solve_arm_ik", _fake_solve_arm_ik_nonzero)
    api, env = _api(monkeypatch)
    env.low_level.joints["L_shoulder_pitch_joint"] = 0.5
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
    monkeypatch.setattr(lifter_mod, "solve_arm_ik", _fake_solve_arm_ik_nonzero)
    api, env = _api(monkeypatch)
    env.low_level.joints["L_shoulder_pitch_joint"] = 0.5
    monkeypatch.setattr(api, "_arm_home_path_collides", lambda *a, **k: True)  # every path collides
    out = api._home_safely()
    assert out == {"ok": False, "reason": "home_path_self_collision"}


def test_home_safely_refuses_on_partial_ready_ik(monkeypatch):
    """Direct path collides and the ready-pose IK converges for only ONE arm ->
    the reroute would command a single arm (other arm's segment unverified), so refuse."""
    api, env = _api(monkeypatch)
    env.low_level.joints["L_shoulder_pitch_joint"] = 0.5
    monkeypatch.setattr(api, "_arm_home_path_collides", lambda *a, **k: True)  # direct path collides
    # only the left arm's ready IK converged -> partial reroute target
    monkeypatch.setattr(api, "_ready_arm_q", lambda chains, qf: {"left": dict.fromkeys(ARM_JOINTS["left"], 0.1)})
    out = api._home_safely()
    assert out == {"ok": False, "reason": "home_path_self_collision"}
    assert env.low_level.moves == []  # never commanded the partial reroute


def test_dual_arm_grasp_refuses_a_clamp_offset_off_the_box_before_moving(monkeypatch):
    # grasp_z_offset_mm is one body-wide value. Tuned lower for a tall crate, it would put the clamp
    # point below this 200 mm box's bottom: refuse before any motion.
    api, env = _api(monkeypatch)
    monkeypatch.setattr(env.cfg, "grasp_z_offset_mm", -120.0, raising=False)
    out = api.dual_arm_grasp()
    assert out["ok"] is False
    assert out["reason"] == "grasp_z_offset_outside_box"
    assert env.low_level.moves == []
    assert not getattr(env.low_level, "lifter_calls", [])
    assert api.last_grasped is None


def test_dual_arm_grasp_runs_with_a_clamp_offset_on_the_box_side(monkeypatch):
    import jiuwensymbiosis.adapters.cruzr.geometry as _gp_mod

    monkeypatch.setattr(_gp_mod, "solve_grasp", _fake_solve_grasp)
    monkeypatch.setattr(_gp_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(_da_mod, "solve_arm_ik", _fake_solve_arm_ik)
    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _no_move_lifter)
    api, env = _api(monkeypatch)
    monkeypatch.setattr(env.cfg, "grasp_z_offset_mm", -40.0, raising=False)
    out = api.dual_arm_grasp()
    assert out["reason"] == "no_contact"  # past the height check: it moved and then read the hand FT
    assert env.low_level.moves


def test_grasp_geometry_and_lifter_search_use_the_configured_clamp_offset(monkeypatch):
    from jiuwensymbiosis.perception.object_geometry import ObjectGeometry3D

    seen = {}

    def _spy_lifter(box, lc, rc, current_lifter, waist_yaw, **k):
        seen.update(k)
        return _no_move_lifter(box, lc, rc, current_lifter, waist_yaw, **k)

    monkeypatch.setattr(lifter_mod, "search_lifter_for_box", _spy_lifter)
    api, env = _api(monkeypatch)
    monkeypatch.setattr(env.cfg, "grasp_z_offset_mm", -40.0, raising=False)
    box = ObjectGeometry3D(
        ok=True,
        reason="",
        center_mm=(350.0, 0.0, 700.0),
        width_mm=270.0,
        height_mm=200.0,
        front_x_mm=290.0,
        top_z_mm=800.0,
        n_points=5000,
        back_x_mm=410.0,
    )
    _approach, descend, clamp = api.grasp_plan(box)
    # Box middle 700 mm, shifted 40 mm down: descend and clamp both at 0.660 m.
    assert all(abs(t.pos_m[2] - 0.660) < 1e-9 for t in (*descend.values(), *clamp.values()))
    api.lifter_for_object(box, env.low_level.get_joint_positions(), 0.0)
    assert seen["z_offset_mm"] == -40.0
