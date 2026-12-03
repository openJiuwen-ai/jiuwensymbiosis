# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Cruzr approach grasp tests."""

import math

import pytest

from jiuwensymbiosis.adapters.cruzr.api import CruzrApi, _forward_step
from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
from jiuwensymbiosis.motion import approach
from jiuwensymbiosis.motion.approach import Footprint
from jiuwensymbiosis.motion.base_goal import plan_base_goal_for_grasp

from .approach_helpers import ServoDriveRecorder, box_detection, grasp_approach_config
from .approach_helpers import script_grasp_detections as _script


class _LL:
    def __init__(self):
        self.calls = []
        self.kw = []  # per-call {k_rot, k_rot_slow_rad, k_fwd} overrides (gentle approach gains)
        self.nav_result = {"ok": True}

    def navigate_relative(self, dx_m, dy_m=0.0, dyaw_rad=0.0, *, k_rot=None, k_rot_slow_rad=None, k_fwd=None):
        self.calls.append(("nav", round(float(dx_m), 4), round(float(dy_m), 4), round(float(dyaw_rad), 4)))
        self.kw.append({"k_rot": k_rot, "k_rot_slow_rad": k_rot_slow_rad, "k_fwd": k_fwd})
        return self.nav_result

    def navigate_arc(self, radius, dyaw, *, k_fwd=None):  # arc fast-path primitive (opt-in)
        self.calls.append(("arc", round(float(radius), 4), round(float(dyaw), 4)))
        return self.nav_result


def _discrete_config(**overrides):
    arc_settings = {
        "grasp_arc_min_radius_m": 0.35,
        "grasp_arc_max_dyaw_rad": 1.2,
        "arc_k_fwd": 0.6,
    }
    return grasp_approach_config(**(arc_settings | overrides))


class _DiscreteApproachEnv:
    def __init__(self, cfg=None):
        self.low_level = _LL()
        self.cfg = cfg if cfg is not None else _discrete_config()


# --------------------------------------------------------------------------------------------------
# Radial converge loop (plain _det → no footprint → square-up is a no-op; behaviour unchanged)
# --------------------------------------------------------------------------------------------------


def _discrete_grasp_api(**config):
    return CruzrApi(_DiscreteApproachEnv(_discrete_config(**config)))


def test_no_detection_searches_instead_of_failing_immediately(monkeypatch):
    """With nothing cached, approach_for_grasp SEARCHES — it no longer errors out on the spot.

    That is the point of folding the face pass in: "I don't know where it is" is a
    reason to look, not a reason to give up. Only a search that comes up empty fails,
    and it fails with ``object_not_found`` rather than ``no_detection``.
    """
    api = _discrete_grasp_api()
    api._last_detection = None
    monkeypatch.setattr(
        approach,
        "_face_object",
        lambda _api, name="box", reference=None, relation="on": {"ok": False, "reason": "object_not_found"},
    )
    out = api.approach_for_grasp()
    assert out == {"ok": False, "reason": "object_not_found"}
    assert api.env.low_level.calls == []


def test_cached_detection_skips_the_search_pass(monkeypatch):
    """A detection already in hand means no sweep: the drive loop runs straight away."""
    api = _discrete_grasp_api()
    api._last_detection = box_detection(400.0)
    searched = []
    monkeypatch.setattr(
        approach,
        "_face_object",
        lambda _api, name="box", reference=None, relation="on": searched.append(name) or {"ok": True},
    )
    out = api.approach_for_grasp()
    assert out["ok"] and searched == []


def test_in_band_first_iter_does_not_move():
    api = _discrete_grasp_api()
    api._last_detection = box_detection(400.0)  # rng .4, centered → in_band
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band" and out["iters"] == 1
    assert api.env.low_level.calls == []  # no move
    assert api._last_detection is not None  # converged detection cached


def test_offcenter_converges_over_iterations():
    api = _discrete_grasp_api()
    api._last_detection = box_detection(700.0, 200.0)  # far + off to the left
    # each drive brings it closer + more centered until in_band
    _script(api, [box_detection(500.0, 80.0), box_detection(420.0, 20.0), box_detection(400.0, 0.0)])
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    assert out["iters"] >= 2  # took several correction steps
    assert len(api.env.low_level.calls) >= 2  # drove more than once
    assert api._last_detection is not None


def test_too_close_does_not_move():
    api = _discrete_grasp_api()
    api._last_detection = box_detection(200.0)  # rng .2 < min .3 → too_close
    out = api.approach_for_grasp()
    assert out["ok"] is False and out["reason"] == "too_close"
    assert api.env.low_level.calls == []


def test_nav_failure_propagates_and_keeps_cache():
    api = _discrete_grasp_api()
    api.env.low_level.nav_result = {"ok": False, "reason": "lidar_blocked"}
    api._last_detection = box_detection(700.0)
    out = api.approach_for_grasp()
    assert out["ok"] is False and out["reason"] == "lidar_blocked"
    assert api._last_detection is not None  # move failed → keep detection


def test_lost_after_move_reports():
    api = _discrete_grasp_api()
    api._last_detection = box_detection(700.0)
    _script(api, [{"ok": False, "reason": "no_detection"}])  # re-detect fails after the drive
    out = api.approach_for_grasp()
    assert out["ok"] is False and out["reason"] == "no_detection"
    assert len(api.env.low_level.calls) == 1  # drove once, then lost it


def test_grounding_sticky_across_redetects():
    """A grounded box (locate_for_grasp with a reference) must stay grounded on every post-move
    re-detect, else the approach could lock onto a different same-class object mid-drive. The
    reference rides in the cached detection; _redetect threads it through each re-detect."""
    api = _discrete_grasp_api()
    api._last_detection = box_detection(700.0, 200.0, label="white box", reference="brown table")  # far + off-centre
    ons = []
    it = iter([box_detection(500.0, 80.0), box_detection(420.0, 20.0), box_detection(400.0, 0.0)])

    def _detect(object_name="box", reference=None, relation="on"):
        ons.append(reference)
        return next(it)

    api.locate_for_grasp = _detect  # type: ignore[method-assign]
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    assert ons and all(o == "brown table" for o in ons)  # every re-detect stayed grounded


def test_approach_drives_use_gentle_base_gains():
    """Every fine-positioning drive must carry the gentle approach_k_* overrides (so it can't
    overshoot and fling the box out of the waist camera's edge). Search big-turns keep the fast
    global base_k_* — those go through rotate_base, not _drive_base, so they carry no overrides."""
    api = _discrete_grasp_api()
    api._last_detection = box_detection(700.0, 200.0)  # far + off-centre → at least one drive
    _script(api, [box_detection(500.0, 80.0), box_detection(420.0, 20.0), box_detection(400.0, 0.0)])
    out = api.approach_for_grasp()
    assert out["ok"]
    assert api.env.low_level.kw  # drove at least once
    assert all(
        k == {"k_rot": 1.5, "k_rot_slow_rad": 0.5, "k_fwd": 0.8} for k in api.env.low_level.kw
    )  # gentle gains on every approach drive


def test_forward_advance_reserves_final_decel_segment():
    """A far box is closed in AT MOST TWO forward moves — not a single full-distance lunge (which
    would drive INTO the box after the early ~1.2-1.5m handoff) and not many tiny per-0.25m capped
    steps (each an extra wheel_worker subprocess → the reported choppiness). The far move reserves
    the final approach_forward_step_m (drives forward-reserve, stopping that reserve short of the
    grasp band), then the last move drives the whole ≤reserve remainder as a gentle landing."""
    api = _discrete_grasp_api()
    reserve = api.env.cfg.approach_forward_step_m  # 0.25
    api._last_detection = box_detection(900.0)  # rng .9, centred → raw forward .5 (far)
    _script(api, [box_detection(650.0), box_detection(400.0)])  # .25 forward (near) → in band
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    dxs = [c[1] for c in api.env.low_level.calls if c[0] == "nav"]
    assert len(dxs) == 2  # ≤2 forward moves (was up to 3-6 under the cap)
    assert math.isclose(dxs[0], 0.5 - reserve, abs_tol=1e-9)  # far: reserved the final segment, not the full .5
    assert math.isclose(dxs[-1], 0.25, abs_tol=1e-9)  # near: whole remainder as the gentle landing


def test_grounded_redetect_degrades_to_plain_while_far_then_regrounds(monkeypatch):
    """After an EARLY plain coarse handoff the grounded 'on surface' re-detect still misses while
    far — approach_for_grasp must NOT abort. It degrades to a plain re-detect (carrying the reference)
    and keeps converging; once near the band the grounded relation resolves again. This restores the
    multi-step waist fine-tuning that a grounded-only handoff (resolving only at grasp distance)
    swallowed."""
    api = _discrete_grasp_api()
    api._last_detection = box_detection(900.0, label="white box", reference="brown table")  # far, centred
    centers = {1: (600.0, 0.0), 2: (430.0, 0.0)}  # box centre after k base-moves (else final 400)
    st = {"k": 0}
    calls = []

    def _detect(object_name="box", reference=None, relation="on"):
        x, y = centers.get(st["k"], (400.0, 0.0))
        calls.append((reference, round(x)))
        if reference is not None and x > 450.0:  # grounded can't resolve the relation while far
            return {"ok": False, "reason": "no_target_on_reference"}
        d = box_detection(x, y, label=object_name)
        if reference is not None:  # grounded success carries the reference (real _detect_on_surface)
            d["reference"] = reference
        return d

    def _drive(forward, turn, **kw):  # each correction step closes the distance
        st["k"] += 1
        return {"ok": True}

    api.locate_for_grasp = _detect  # type: ignore[method-assign]
    monkeypatch.setattr(approach, "drive_base", lambda api, *a, **k: _drive(*a, **k))
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    assert (None, 600) in calls  # degraded to plain while far (grounded missed)
    assert any(o == "brown table" and x <= 450 for (o, x) in calls)  # re-grounded near the band
    assert api._last_detection is not None and api._last_detection.get("reference") == "brown table"


def test_grounded_redetect_still_aborts_when_plain_also_lost():
    """The degrade is only a range tolerance, not a blanket 'never fail': if BOTH the grounded and
    the plain re-detect miss (target genuinely gone), the approach still reports lost_after_move."""
    api = _discrete_grasp_api()
    api._last_detection = box_detection(700.0, label="white box", reference="brown table")

    def _detect(object_name="box", reference=None, relation="on"):
        return {"ok": False, "reason": "no_detection"}  # both grounded and plain miss

    api.locate_for_grasp = _detect  # type: ignore[method-assign]
    out = api.approach_for_grasp()
    assert out["ok"] is False and out["reason"] == "no_detection"
    assert len(api.env.low_level.calls) == 1  # drove once, then lost it entirely


def test_ungrounded_redetect_passes_no_reference():
    """A plain (non-grounded) detection has no reference → re-detect must pass on=None so the
    ungrounded path is unchanged (no regression)."""
    api = _discrete_grasp_api()
    api._last_detection = box_detection(700.0, 200.0)  # no 'reference' key
    ons = []
    it = iter([box_detection(500.0, 80.0), box_detection(400.0, 0.0)])

    def _detect(object_name="box", reference=None, relation="on"):
        ons.append(reference)
        return next(it)

    api.locate_for_grasp = _detect  # type: ignore[method-assign]
    out = api.approach_for_grasp()
    assert out["ok"]
    assert ons and all(o is None for o in ons)


# --------------------------------------------------------------------------------------------------
# Square-first branch (footprint near-face → rotate in place to face the front, then straight in)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("yaw", "long_mm"),
    [
        pytest.param(0.5, 300.0, id="rectangle"),
        pytest.param(0.5, 210.0, id="near-square"),
        pytest.param(math.pi / 4, 300.0, id="corner-on"),
    ],
)
def test_centered_footprint_squares_in_place(yaw, long_mm):
    api = _discrete_grasp_api()
    api._last_detection = box_detection(400.0, yaw_rad=yaw, long_mm=long_mm, short_mm=200.0)
    _script(api, [box_detection(400.0, yaw_rad=0.0, long_mm=long_mm, short_mm=200.0)])
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    assert api.env.low_level.calls
    _, dx, dy, turn = api.env.low_level.calls[0]
    assert dx == dy == 0.0
    assert abs(turn) > 0.15


def test_square_first_then_straight_in_preserves_squareness():
    """The ordering guarantee: a FAR + yawed box squares to the front IN PLACE first (dx==0, turn≠0),
    THEN advances STRAIGHT in (dx>0, turn==0) — never a turn+forward lunge (the collision mode), and the
    straight-in step never re-introduces yaw so the square is preserved down to the grasp distance."""
    api = _discrete_grasp_api()
    api._last_detection = box_detection(800.0, yaw_rad=0.5, long_mm=300.0, short_mm=200.0)  # far (rng .8) + yawed
    # re-detect 1: square (yaw 0) but still far → straight-in; re-detect 2: at the band → grasp
    _script(
        api,
        [
            box_detection(800.0, yaw_rad=0.0, long_mm=300.0, short_mm=200.0),
            box_detection(400.0, yaw_rad=0.0, long_mm=300.0, short_mm=200.0),
        ],
    )
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    assert len(api.env.low_level.calls) == 2
    assert api.env.low_level.calls[0][1] == 0.0 and abs(api.env.low_level.calls[0][3]) > 0.15  # square in place
    assert api.env.low_level.calls[1][1] > 0.0 and api.env.low_level.calls[1][3] == 0.0  # straight in (turn=0)


def test_squared_straight_in_reserves_final_segment_no_per_step_chop():
    """After squaring, a LONG straight-in leg closes in AT MOST TWO forward moves (reserve strategy),
    not the old per-``approach_forward_step_m`` chopping (each cap step ends in a full base STOP + a waist
    re-detect → the reported straight-line stutter). Here the squared box starts rng 1.3 → raw forward .9;
    the reserve drives forward−reserve in one continuous move then a ≤reserve landing. Under the old 0.25
    hard cap this same .9 would take ~4 stop-and-redetect steps."""
    api = _discrete_grasp_api()
    reserve = api.env.cfg.grasp_approach_forward_reserve_m  # 0.15
    api._last_detection = box_detection(
        1300.0, yaw_rad=0.0, long_mm=300.0, short_mm=200.0
    )  # far (rng 1.3) + already square
    _script(
        api,
        [
            box_detection(550.0, yaw_rad=0.0, long_mm=300.0, short_mm=200.0),  # after the reserved move
            box_detection(400.0, yaw_rad=0.0, long_mm=300.0, short_mm=200.0),
        ],
    )  # in band
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    dxs = [c[1] for c in api.env.low_level.calls if c[1] > 0.0]  # forward moves (square turns are dx==0)
    assert len(dxs) == 2  # ≤2 moves (was ~4 under the 0.25 cap = stutter)
    assert math.isclose(dxs[0], 0.9 - reserve, abs_tol=1e-9)  # far: one continuous move, reserved the final bit
    assert math.isclose(dxs[-1], 0.15, abs_tol=1e-9)  # near: whole ≤reserve remainder, gentle landing


def test_near_square_jittery_yaw_advances_without_deadlock():
    """A FAR near-square box with a jittery footprint yaw must still make forward progress. Because the
    accept tolerance ``grasp_square_tol_rad`` (0.26) exceeds the ~0.26 yaw jitter, a roughly-squared frame
    ADVANCES instead of re-rotating forever — the deadlock the old tight place-tol (0.15) would cause once
    near-square boxes are squared (|square_turn| ≈ jitter > tol every frame ⇒ only ever rotate)."""
    api = _discrete_grasp_api()
    api._last_detection = box_detection(800.0, yaw_rad=0.3, long_mm=210.0, short_mm=200.0)  # far + near-square
    _script(
        api,
        [
            box_detection(800.0, yaw_rad=-0.25, long_mm=210.0, short_mm=200.0),  # jitter, still far
            box_detection(500.0, yaw_rad=0.2, long_mm=210.0, short_mm=200.0),  # advanced
            box_detection(400.0, yaw_rad=0.0, long_mm=210.0, short_mm=200.0),
        ],
    )  # in band
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    forward_moves = [c for c in api.env.low_level.calls if c[1] > 0.0]
    assert forward_moves, "far near-square box must advance, not rotate-in-place forever (deadlock)"


def test_grasp_near_face_normal_hysteresis_prevents_face_flip():
    """Unit test of the hysteresis directly. At a ~corner-on view (box→robot ~45° to the footprint axes)
    the two nearest faces nearly tie, so a tiny yaw sign flip makes the unlocked (most-aligned) pick jump
    to the PERPENDICULAR face. Passing ``prev_normal`` locks the pick to the face nearest the previous
    normal, so the same jittered frame stays on the original face — no 90° flip."""
    from jiuwensymbiosis.adapters.cruzr.api import _grasp_near_face_normal

    class _cfg:  # _grasp_near_face_normal no longer reads any cfg attribute
        pass

    cfg = _cfg()
    center = [400.0, 400.0, 780.0]  # box→robot ~45° to the footprint axes
    n0 = _grasp_near_face_normal(Footprint(center, 0.05, 300.0, 200.0), cfg, prev_normal=None)
    n_flip = _grasp_near_face_normal(Footprint(center, -0.05, 300.0, 200.0), cfg, prev_normal=None)
    assert n0 is not None and n_flip is not None
    assert n0[0] * n_flip[0] + n0[1] * n_flip[1] < 0.2  # unlocked → ~90° flip between the two faces
    n_lock = _grasp_near_face_normal(Footprint(center, -0.05, 300.0, 200.0), cfg, prev_normal=n0)
    assert n0[0] * n_lock[0] + n0[1] * n_lock[1] > 0.9  # locked → same face, no flip


# --------------------------------------------------------------------------------------------------
# Single-shot right-angle approach (opt-in via grasp_arc_enabled): L-route onto the face-normal line,
# then ONE final re-detect + a single alignment — NO per-step re-detect polling.
# --------------------------------------------------------------------------------------------------


def test_single_shot_on_line_straight_in():
    """Box already ON the normal line (its face normal points straight back at the robot) → no lateral
    leg; the single-shot drives the approach leg straight in, then ONE re-detect → in_band (no polling)."""
    api = _discrete_grasp_api(grasp_arc_enabled=True)
    api._last_detection = box_detection(1000.0, face_normal=[-1.0, 0.0], face_flatness=0.05)
    _script(api, [box_detection(400.0, yaw_rad=0.0, long_mm=300.0, short_mm=200.0)])
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    calls = api.env.low_level.calls
    assert not any(c[0] == "arc" for c in calls)  # no arc — right-angle route
    navs = [c for c in calls if c[0] == "nav"]
    assert len(navs) == 1 and navs[0][1] > 0.0 and abs(navs[0][3]) < 1e-6  # one straight approach, no turn


def test_single_shot_right_angle_off_line():
    """Off the line (corner-on): the single-shot drives a RIGHT-ANGLE route — a LATERAL leg (⊥ to the
    normal, onto the line) then an APPROACH leg (turn to face the box, straight in) — no arc. Then ONE
    final re-detect lands it in the band → cache, done."""
    api = _discrete_grasp_api(grasp_arc_enabled=True)
    api._last_detection = box_detection(1000.0, face_normal=[-0.866, 0.5], face_flatness=0.05)  # 30° corner-on
    _script(api, [box_detection(400.0, yaw_rad=0.0, long_mm=300.0, short_mm=200.0)])
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    calls = api.env.low_level.calls
    assert not any(c[0] == "arc" for c in calls)
    navs = [c for c in calls if c[0] == "nav"]
    assert len(navs) == 2  # right-angle: lateral leg + approach leg
    assert navs[0][1] > 0.0 and abs(navs[0][3]) > 0.15  # lateral: turn ⊥ to normal (~60°) + straight
    assert navs[1][1] > 0.0 and abs(navs[1][3]) > 0.15  # approach: turn to face the box + straight in


def test_single_shot_one_final_alignment():
    """When the open-loop route lands a bit off, the single-shot does exactly ONE alignment move (square +
    straight-in) from the final re-detect, then caches — never a polling loop of drive→re-detect."""
    api = _discrete_grasp_api(grasp_arc_enabled=True)
    api._last_detection = box_detection(
        1000.0, face_normal=[-0.866, 0.5], face_flatness=0.05
    )  # corner-on → 2-leg route
    _script(
        api,
        [
            box_detection(600.0, face_normal=[-0.95, 0.31], face_flatness=0.05),
            box_detection(400.0, face_normal=[-1.0, 0.0], face_flatness=0.05),
        ],
    )
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    navs = [c for c in api.env.low_level.calls if c[0] == "nav"]
    assert len(navs) == 3  # 2 route legs + exactly ONE alignment (no polling)
    assert navs[2][1] > 0.0 and abs(navs[2][3]) > 0.0  # the align: square (turn) + straight-in (forward)


def test_single_shot_too_close_after_route_aborts():
    """If the open-loop route overshoots INSIDE the grasp band (what grasp_arc_standoff_m reserves against),
    the ONE final re-detect reports too_close → single-shot aborts instead of grasping blind."""
    api = _discrete_grasp_api(grasp_arc_enabled=True)
    api._last_detection = box_detection(1000.0, face_normal=[-0.866, 0.5], face_flatness=0.05)
    _script(api, [box_detection(200.0, face_normal=[-1.0, 0.0], face_flatness=0.05)])
    out = api.approach_for_grasp()
    assert out["ok"] is False and out["reason"] == "too_close"
    navs = [c for c in api.env.low_level.calls if c[0] == "nav"]
    assert len(navs) == 2  # route legs ran, then aborted — no align move


def test_single_shot_declines_on_untrusted_normal():
    """No trustworthy normal (plain detection: no point-cloud face_normal, no footprint yaw) → single-shot
    DECLINES before any motion → falls back to the discrete polling loop, which closes it step by step."""
    api = _discrete_grasp_api(grasp_arc_enabled=True)
    api._last_detection = box_detection(700.0)  # plain → _select_grasp_normal returns None
    _script(api, [box_detection(400.0)])
    out = api.approach_for_grasp()
    assert out["ok"]
    assert not any(c[0] == "arc" for c in api.env.low_level.calls)


def test_single_shot_grounded_requires_confirmation_before_moving():
    """Grounded 'X on Y': the open-loop single-shot must CONFIRM the target is on its reference (a strict
    grounded re-detect: target + reference detected + the on-surface relation) BEFORE any move. If that
    fails, it aborts — never drives toward an unconfirmed target (e.g. the bare reference picked as it)."""
    api = _discrete_grasp_api(grasp_arc_enabled=True)
    api._last_detection = box_detection(
        1000.0, label="white bin", reference="brown box", face_normal=[-0.866, 0.5], face_flatness=0.05
    )
    _script(api, [{"ok": False, "reason": "no_target_on_reference"}])  # grounded confirm fails
    out = api.approach_for_grasp()
    assert out["ok"] is False and out["reason"] == "no_target_on_reference"
    assert api.env.low_level.calls == []  # NO move — target not confirmed on reference


def test_single_shot_grounded_confirmed_then_moves():
    """When the grounded confirm succeeds, the single-shot proceeds to plan + drive the right-angle route
    from the CONFIRMED detection."""
    api = _discrete_grasp_api(grasp_arc_enabled=True)
    api._last_detection = box_detection(
        1000.0, label="white bin", reference="brown box", face_normal=[-0.866, 0.5], face_flatness=0.05
    )
    _script(
        api,
        [
            box_detection(
                1000.0, label="white bin", reference="brown box", face_normal=[-0.866, 0.5], face_flatness=0.05
            ),  # grounded confirm OK (corner-on)
            box_detection(
                400.0, label="white bin", reference="brown box", yaw_rad=0.0, long_mm=300.0, short_mm=200.0
            ),  # post-route re-detect → in_band
        ],
    )
    out = api.approach_for_grasp()
    assert out["ok"] and out["status"] == "in_band"
    assert any(c[0] == "nav" for c in api.env.low_level.calls)  # moved (right-angle) only after confirmation


def test_far_advance_capped_to_one_step():
    cfg = CruzrConfig()  # approach_forward_step_m = 0.25
    # a 2.1 m overshoot (the hardware false positive) is capped to a single 0.25 m step, not a lunge
    assert _forward_step(2.1, cfg) == 0.25


def test_small_remainder_passes_through():
    cfg = CruzrConfig()
    assert _forward_step(0.2, cfg) == 0.2  # already within one step → gentle landing


def test_nonpositive_forward_passes_through():
    cfg = CruzrConfig()
    assert _forward_step(0.0, cfg) == 0.0
    assert _forward_step(-0.1, cfg) == -0.1  # bearing-only / already in-band


def test_cap_follows_config():
    cfg = CruzrConfig()
    cfg.approach_forward_step_m = 0.4
    assert _forward_step(2.1, cfg) == 0.4


class _ServoLL(ServoDriveRecorder):
    """Records fine-positioning navs (``.calls``) AND the ordered servo drive ops (``.ops``) so a test can
    assert the steer bearings, that stop fires exactly once, and that a hold sits between two steers."""

    def __init__(self):
        super().__init__(stop_result={"ok": True, "dist_traveled": 0.0})
        self.calls = []  # ("nav", dx, dy, dyaw) — terminal align move (L-route is 0 in these tests)
        self.kw = []
        self.nav_result = {"ok": True}

    def navigate_relative(self, dx_m, dy_m=0.0, dyaw_rad=0.0, *, k_rot=None, k_rot_slow_rad=None, k_fwd=None):
        self.calls.append(("nav", round(float(dx_m), 4), round(float(dy_m), 4), round(float(dyaw_rad), 4)))
        self.kw.append({"k_rot": k_rot, "k_rot_slow_rad": k_rot_slow_rad, "k_fwd": k_fwd})
        return self.nav_result

    @property
    def navs(self):
        return [c for c in self.calls if c[0] == "nav"]


def _servo_config(**overrides):
    servo_settings = {
        "grasp_servo_enabled": False,
        "grasp_servo_creep_k_fwd": 0.6,
        "grasp_servo_fwd_max_m": 1.2,
        "grasp_servo_commit_dist_m": 0.30,
        "grasp_servo_max_polls": 40,
        "grasp_servo_lost_hold": True,
    }
    return grasp_approach_config(**(servo_settings | overrides))


class _ServoApproachEnv:
    def __init__(self, cfg):
        self.low_level = _ServoLL()
        self.cfg = cfg


def _seed():
    """Seed ON the face-normal line at the standoff entry (rng .5, d_e = grasp_d .4 + standoff .1 = .5) so
    the L-route plans ZERO legs, AND with a trustworthy flat normal so ``_approach_single_shot`` does not
    DECLINE — the hand-off reaches the servo with ``.calls`` empty of route legs."""
    return box_detection(500.0, face_normal=[-1.0, 0.0], face_flatness=0.05)


def _servo_api(dets, **cfg_over):
    api = CruzrApi(_ServoApproachEnv(_servo_config(grasp_arc_enabled=True, grasp_servo_enabled=True, **cfg_over)))
    api._last_detection = _seed()
    _script(api, dets)
    return api


def _bearing(det, cfg):
    return round(plan_base_goal_for_grasp(det["center_mm"], cfg)[0], 4)


def test_servo_steers_toward_moving_target():
    """A stream of in-motion detections with a shrinking bearing → the servo feeds each LATEST centroid
    direction to the drive worker (so a box moved during the final stretch is tracked) and stops ONCE."""
    a = box_detection(450.0, 90.0)  # in-range distance, off-centre → steer
    b = box_detection(430.0, 40.0)  # closer, still off-centre → steer to the new bearing
    c = box_detection(420.0, 0.0)  # in band + centred → the one clean stop
    rest = box_detection(415.0, 0.0)  # AT-REST refresh after the stop (base static → current coords)
    api = _servo_api([a, b, c, rest])
    out = api.approach_for_grasp()
    ll = api.env.low_level
    assert out["ok"] and out["status"] == "in_band"
    assert ll.steers == [_bearing(a, api.env.cfg), _bearing(b, api.env.cfg)]
    assert ll.n_stops == 1  # not per-frame stop-to-look (the stutter)
    assert ll.navs == []  # in_band + square → no terminal move (the refresh is a detect)
    assert api._last_detection is rest  # cache is the AT-REST frame, not the mid-creep c


def test_servo_owns_full_forward_no_discrete_leg():
    """The servo now owns the ENTIRE forward approach: ``_approach_single_shot`` drives the approach leg
    turn-only (``app_dist=0``) so there is no discrete forward-then-stop seam before the creep. The worker's
    forward budget is the adaptive cap ``min(fwd0+reserve, ceiling)`` — for a far seed that is ``fwd0+reserve``,
    exceeding the old fixed 0.40 backstop, proving the cap scales with the seed's distance-to-grasp."""
    api = CruzrApi(_ServoApproachEnv(_servo_config(grasp_arc_enabled=True, grasp_servo_enabled=True)))
    # Seed far on the face-normal line: servo OFF would drive a ~0.5 m approach leg (a dx>0 nav); servo ON
    # must defer it entirely, so NO nav carries forward distance.
    seed = box_detection(900.0, face_normal=[-1.0, 0.0], face_flatness=0.05)
    api._last_detection = seed
    # first in-motion frame in band + centred → one clean stop; second is the at-rest refresh after the stop
    _script(api, [box_detection(400.0, 0.0), box_detection(398.0, 0.0)])
    out = api.approach_for_grasp()
    ll = api.env.low_level
    assert out["ok"] and out["status"] == "in_band"
    assert all(n[1] == 0.0 for n in ll.navs)  # no discrete forward leg — servo owns the forward
    assert ll.n_stops == 1
    fwd0 = plan_base_goal_for_grasp(seed["center_mm"], api.env.cfg)[1]
    assert math.isclose(ll.start_calls[0]["fwd_max_m"], fwd0 + 0.15, abs_tol=1e-4)  # adaptive cap = fwd0+reserve
    assert ll.start_calls[0]["fwd_max_m"] > 0.40  # exceeds the old fixed backstop → cap scales with distance


def test_servo_stops_once_on_band_exit():
    """First in-motion frame already in band + centred → break immediately: one stop, no steer, no terminal
    nav, and the at-rest refresh (not the mid-creep frame) is the cached detection."""
    d = box_detection(400.0, 0.0)
    rest = box_detection(398.0, 0.0)  # at-rest refresh after the stop
    api = _servo_api([d, rest])
    out = api.approach_for_grasp()
    ll = api.env.low_level
    assert out["ok"] and out["status"] == "in_band" and out["iters"] == 1
    assert ll.steers == []
    assert ll.n_stops == 1
    assert ll.navs == []
    assert api._last_detection is rest  # the AT-REST frame, not the mid-creep d


def test_servo_aborts_when_rest_refresh_lost():
    """In-band creep stops, but the at-rest refresh misses → abort not-ok rather than clamp the stale
    mid-creep frame (never grasp on a base_link snapshot that lags the final pose)."""
    d = box_detection(400.0, 0.0)  # in band + centred → stop
    lost = {"ok": False, "reason": "no_detection"}  # refresh at rest finds nothing
    api = _servo_api([d, lost])
    out = api.approach_for_grasp()
    ll = api.env.low_level
    assert out["ok"] is False and out["reason"] == "no_detection"
    assert ll.n_stops == 1  # base still stopped exactly once
    assert ll.navs == []  # aborted before any grasp move


def test_servo_holds_on_lost_then_resumes():
    """A box lost mid-approach while still FAR (remaining forward > commit) HOLDs the wheels (no blind
    creep on a stale bearing) and resumes steering once re-acquired — exactly one hold, between two steers."""
    far = box_detection(800.0, 100.0)  # locked but far: fwd_rem .41 > commit .30
    lost = {"ok": False, "reason": "no_detection"}
    resume = box_detection(500.0, 60.0)  # re-acquired, still off-centre → steer again
    done = box_detection(420.0, 0.0)  # in band + centred → stop
    api = _servo_api([far, lost, resume, done, box_detection(415.0, 0.0)])  # last is the at-rest refresh after the stop
    out = api.approach_for_grasp()
    ll = api.env.low_level
    assert out["ok"] and out["status"] == "in_band"
    assert ll.n_holds == 1
    assert ll.steers == [_bearing(far, api.env.cfg), _bearing(resume, api.env.cfg)]
    kinds = [o[0] for o in ll.ops if o[0] in ("steer", "hold")]
    assert kinds == ["steer", "hold", "steer"]  # pause sits BETWEEN the two steers
    assert ll.n_stops == 1


def test_servo_commit_open_loop_when_box_leaves_view_near():
    """A box lost within the commit distance (waist camera loses it up close) commits the final short
    segment OPEN-LOOP: no hold, one stop, then exactly one terminal move walking the remaining forward,
    followed by a refresh re-detect that becomes the cached grasp frame."""
    near = box_detection(650.0, 90.0)  # locked near: fwd_rem .26 ≤ commit .30, off-centre
    lost = {"ok": False, "reason": "no_detection"}
    after = box_detection(400.0, 0.0)  # back in view after the open-loop segment → in band
    api = _servo_api([near, lost, after])
    out = api.approach_for_grasp()
    ll = api.env.low_level
    assert out["ok"] and out["status"] == "in_band"
    assert ll.n_holds == 0  # near loss commits, never holds
    assert ll.n_stops == 1
    assert len(ll.navs) == 1  # one open-loop terminal move
    forward = plan_base_goal_for_grasp(near["center_mm"], api.env.cfg)[1]
    assert math.isclose(ll.navs[0][1], round(forward, 4), abs_tol=1e-4)  # ≤2×reserve → walks it in full
    assert api._last_detection is after


def test_servo_too_close_aborts():
    """An in-motion frame nearer than the grasp band → stop and abort not-ok: never grasp blind, and the
    too-close frame does NOT overwrite the cached detection."""
    api = _servo_api([box_detection(250.0, 0.0)])  # crept inside the band from too close
    out = api.approach_for_grasp()
    ll = api.env.low_level
    assert out["ok"] is False and out["reason"] == "too_close"
    assert ll.n_stops == 1
    assert ll.steers == [] and ll.n_holds == 0
    assert ll.navs == []  # aborted — no blind grasp move
    assert api._last_detection["center_mm"][0] == 500.0  # seed kept, too-close frame rejected


def test_servo_disabled_uses_single_shot_terminal():
    """``grasp_servo_enabled=False`` → the single-shot's own static re-detect tail runs (unchanged
    baseline); the servo drive worker is NEVER started."""
    api = CruzrApi(_ServoApproachEnv(_servo_config(grasp_arc_enabled=True, grasp_servo_enabled=False)))
    api._last_detection = _seed()
    _script(api, [box_detection(400.0, 0.0)])  # one post-route re-detect lands in band → cache
    out = api.approach_for_grasp()
    ll = api.env.low_level
    assert out["ok"] and out["status"] == "in_band"
    assert ll.start_calls == []  # servo worker never started
    assert ll.ops == []  # no drive/steer/hold/stop at all


def test_servo_decline_falls_back_to_discrete():
    """An untrustworthy normal makes ``_approach_single_shot`` DECLINE before any motion (even with the
    servo enabled) → the discrete polling loop closes it; the servo worker is never started."""
    api = CruzrApi(_ServoApproachEnv(_servo_config(grasp_arc_enabled=True, grasp_servo_enabled=True)))
    api._last_detection = box_detection(700.0, 0.0)  # plain: no face_normal / no footprint → decline
    _script(api, [box_detection(400.0, 0.0)])
    out = api.approach_for_grasp()
    ll = api.env.low_level
    assert out["ok"] and out["status"] == "in_band"
    assert ll.start_calls == []  # decline routed to the discrete loop, not the servo
    assert any(c[0] == "nav" for c in ll.calls)  # discrete loop still drove via navigate_relative
