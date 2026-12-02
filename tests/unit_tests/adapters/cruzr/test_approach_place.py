# coding: utf-8

"""Cruzr approach place tests."""

import math

import pytest

from jiuwensymbiosis.adapters.cruzr.api import CruzrApi
from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig

from .approach_helpers import ServoDriveRecorder, script_surface_detections, surface_edge_detection
from .approach_helpers import surface_detection as _surf
from .approach_helpers import surface_edge_detection as _surf_edge


class _LL:
    def __init__(self):
        self.nav_calls = []

    def navigate_relative(self, dx, dy, dyaw, *, k_rot=None, k_rot_slow_rad=None, k_fwd=None):
        self.nav_calls.append((dx, dy, dyaw))
        return {"ok": True, "yaw_reached": dyaw}


class _DiscretePlaceEnv:
    def __init__(self):
        self.low_level = _LL()
        self.cfg = CruzrConfig()  # place_approach_edge_m=0.35


def _discrete_place_api(senses):
    env = _DiscretePlaceEnv()
    api = CruzrApi(env)
    script_surface_detections(api, senses)
    return api, env


def test_drives_when_surface_too_far():
    api, env = _discrete_place_api([_surf(1000.0), _surf(350.0)])  # far → drive up → next sense is in range
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"  # iterates until converged
    assert len(env.low_level.nav_calls) == 1
    dx, dy, dyaw = env.low_level.nav_calls[0]
    assert (dy,) == (0.0,)
    # forward = front_x - place_approach_edge_m = 0.65; capped to ONE approach_forward_step_m step
    # (0.25), not the full 0.65 lunge — a distant/false frame can only advance one small step.
    assert math.isclose(dx, CruzrConfig().approach_forward_step_m, rel_tol=1e-6)


def test_forward_advance_capped_per_step():
    """A far surface is closed in SMALL capped steps (approach_forward_step_m each), never a single
    full-distance lunge: one detection frame — including a distant false positive — advances only one
    step before the next re-sense corrects it. With resident_workers the extra steps aren't choppy."""
    api, env = _discrete_place_api([_surf(1000.0), _surf(600.0), _surf(350.0)])  # 0.65 → 0.25 → in range
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    step = CruzrConfig().approach_forward_step_m
    dxs = [dx for (dx, _dy, _dyaw) in env.low_level.nav_calls]
    assert dxs and all(math.isclose(d, step, rel_tol=1e-6) for d in dxs)  # every advance capped to one step


def test_noop_when_in_range():
    api, env = _discrete_place_api([_surf(350.0)])  # front edge already at the place gap → don't move
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    assert env.low_level.nav_calls == []


def test_drives_and_centers_when_offset():
    api, env = _discrete_place_api([_surf(1000.0, 300.0), _surf(350.0)])  # offset → turn by bearing → then in range
    out = api.approach_for_place("table")
    assert out["ok"]
    _, _, dyaw = env.low_level.nav_calls[0]
    assert math.isclose(dyaw, math.atan2(0.3, 1.1), rel_tol=1e-6)


def test_squares_to_near_edge_when_oblique_but_positioned():
    # Positioned (at edge distance, centred) but the footprint says the base is 0.3 rad off
    # square to the near edge → rotate in place by 0.3, then the next sense reads squared.
    api, env = _discrete_place_api(
        [
            _surf(350.0, 0.0, yaw_rad=0.3, long_mm=800.0, short_mm=500.0),
            _surf(350.0, 0.0, yaw_rad=0.0, long_mm=800.0, short_mm=500.0),
        ]
    )
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    assert len(env.low_level.nav_calls) == 1
    dx, dy, dyaw = env.low_level.nav_calls[0]
    assert (dx, dy) == (0.0, 0.0)  # rotate in place (position already good)
    assert math.isclose(dyaw, 0.3, abs_tol=1e-6)


def test_near_square_footprint_now_squares():
    # long≈short (near-square table) used to SKIP squaring (aspect gate) → base left oblique. Now the
    # hysteresis-locked footprint normal has no aspect gate, so it squares to a near edge like the
    # rectangular case: rotate in place by 0.3, next sense reads squared → in_range.
    api, env = _discrete_place_api(
        [
            _surf(350.0, 0.0, yaw_rad=0.3, long_mm=600.0, short_mm=580.0),
            _surf(350.0, 0.0, yaw_rad=0.0, long_mm=600.0, short_mm=580.0),
        ]
    )
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    assert len(env.low_level.nav_calls) == 1
    dx, dy, dyaw = env.low_level.nav_calls[0]
    assert (dx, dy) == (0.0, 0.0)  # rotate in place (position already good)
    assert math.isclose(dyaw, 0.3, abs_tol=1e-6)


def test_square_lock_survives_yaw_jitter(monkeypatch):
    # The near-edge normal is hysteresis-locked and frame-compensated across turns: iteration 2 must
    # receive iteration 1's normal rotated by −cmd_turn (into the new base frame) as prev_normal, so a
    # jittery footprint can't 90°-flip the edge. Spy on near_face_normal to assert the wiring.
    import jiuwensymbiosis.motion.approach as api_mod

    seen = []
    # iter1 → a normal needing a 0.4 turn to face; iter2 → already facing (square_turn 0) → in_range.
    rets = iter([(-math.cos(0.4), -math.sin(0.4)), (-1.0, 0.0)])

    def _fake(fp, cfg, prev_normal=None):
        seen.append(prev_normal)
        return next(rets)

    monkeypatch.setattr(api_mod, "near_face_normal", _fake)
    api, env = _discrete_place_api(
        [
            _surf(350.0, 0.0, yaw_rad=0.9, long_mm=600.0, short_mm=560.0),
            _surf(350.0, 0.0, yaw_rad=0.9, long_mm=600.0, short_mm=560.0),
        ]
    )
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    assert seen[0] is None  # first pick has no lock
    # iter1 normal (−cos0.4,−sin0.4) rotated by −0.4 ≈ (−1, 0): the compensated lock fed to iter2.
    assert seen[1] is not None
    assert math.isclose(seen[1][0], -1.0, abs_tol=1e-6) and math.isclose(seen[1][1], 0.0, abs_tol=1e-6)


def test_in_range_when_positioned_and_squared():
    # Trusted edge fit, base at the edge distance (front_x == gap) and already squared (normal = −x) → no-op.
    api, env = _discrete_place_api([_surf_edge(350.0, 0.0, edge_normal=(-1.0, 0.0))])
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    assert env.low_level.nav_calls == []


def test_squares_to_edge_normal_when_positioned():
    # Positioned (front_x == gap) but the near-edge normal is tilted 0.3 rad → rotate IN PLACE by 0.3.
    theta = 0.3
    api, env = _discrete_place_api(
        [
            _surf_edge(350.0, 0.0, edge_normal=(-math.cos(theta), -math.sin(theta))),
            _surf_edge(350.0, 0.0, edge_normal=(-1.0, 0.0)),
        ]
    )  # squared next
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    assert len(env.low_level.nav_calls) == 1
    dx, dy, dyaw = env.low_level.nav_calls[0]
    assert (dx, dy) == (0.0, 0.0)  # rotate in place (no lateral centring)
    assert math.isclose(dyaw, theta, abs_tol=1e-6)


def test_squares_first_then_straight_in_when_far_and_oblique():
    # Far AND off-square → SQUARE FIRST (rotate in place), then straight-in (turn=0) — never a radial turn
    # toward the centroid, and never a lateral swing to the edge midpoint (that flung the box).
    theta = 0.3
    api, env = _discrete_place_api(
        [
            _surf_edge(800.0, 0.0, edge_normal=(-math.cos(theta), -math.sin(theta))),
            _surf_edge(800.0, 0.0, edge_normal=(-1.0, 0.0)),  # squared, still far
            _surf_edge(350.0, 0.0, edge_normal=(-1.0, 0.0)),
        ]
    )  # in range
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    dx0, dy0, dyaw0 = env.low_level.nav_calls[0]
    assert (dx0, dy0) == (0.0, 0.0) and math.isclose(dyaw0, theta, abs_tol=1e-6)  # square first
    for _dx, _dy, dyaw in env.low_level.nav_calls[1:]:
        assert dyaw == 0.0  # straight-in, no turn


def test_straight_in_uses_reserve():
    # Squared + far → straight-in advance uses the reserve strategy (forward − reserve), bigger than the
    # old 0.25 cap, no turn (no lateral chase to the edge midpoint).
    api, env = _discrete_place_api(
        [_surf_edge(800.0, 0.0, edge_normal=(-1.0, 0.0)), _surf_edge(350.0, 0.0, edge_normal=(-1.0, 0.0))]
    )
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    dx, dy, dyaw = env.low_level.nav_calls[0]
    assert (dy, dyaw) == (0.0, 0.0)  # straight-in, no turn
    reserve = CruzrConfig().place_approach_forward_reserve_m
    assert math.isclose(dx, (0.8 - 0.35) - reserve, rel_tol=1e-6)
    assert dx > CruzrConfig().approach_forward_step_m


def test_offset_edge_midpoint_does_not_swing_base_sideways():
    # Edge midpoint 0.3 m to the side but the base is squared: it must NOT turn toward the sideways
    # midpoint (the aim-at-P degeneracy that flung the box). Drive straight in / stay, dyaw stays small.
    api, env = _discrete_place_api(
        [_surf_edge(800.0, 300.0, edge_normal=(-1.0, 0.0)), _surf_edge(350.0, 300.0, edge_normal=(-1.0, 0.0))]
    )
    out = api.approach_for_place("table")
    assert out["ok"]
    for _dx, _dy, dyaw in env.low_level.nav_calls:
        assert abs(dyaw) < 0.2  # never a ~90° sideways swing


def test_large_square_turn_is_capped():
    # A flipped/wrong near-edge normal would demand a ~86° turn; the per-step cap bounds it so the base
    # never swings wildly with the box held (the fail-safe against the box-fling).
    big = 1.5
    api, env = _discrete_place_api(
        [
            _surf_edge(350.0, 0.0, edge_normal=(-math.cos(big), -math.sin(big))),
            _surf_edge(350.0, 0.0, edge_normal=(-1.0, 0.0)),
        ]
    )  # squared next → terminate
    out = api.approach_for_place("table")
    assert out["ok"]
    _dx, _dy, dyaw = env.low_level.nav_calls[0]
    assert math.isclose(abs(dyaw), CruzrConfig().place_max_turn_step_rad, rel_tol=1e-6)  # capped, not 1.5


def test_untrusted_edge_falls_back_to_footprint():
    # Edge fit present but quality too high (> place_edge_quality_max) → ignore it, square by the
    # footprint yaw (0.3) instead. Proves the trust gate + fallback.
    api, env = _discrete_place_api(
        [
            _surf_edge(350.0, 0.0, edge_normal=(-1.0, 0.0), edge_quality=0.9, yaw_rad=0.3),
            _surf_edge(350.0, 0.0, edge_normal=(-1.0, 0.0), edge_quality=0.9, yaw_rad=0.0),
        ]
    )
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    assert len(env.low_level.nav_calls) == 1
    _, _, dyaw = env.low_level.nav_calls[0]
    assert math.isclose(dyaw, 0.3, abs_tol=1e-6)  # footprint drove the turn (edge ignored)


def test_footprint_fallback_squares_first_then_straight_in():
    # No trusted edge fit (footprint only, no edge midpoint to centre on) → SQUARE FIRST (rotate in place)
    # then straight-in (turn=0), never a radial turn after squaring.
    api, env = _discrete_place_api(
        [
            _surf(800.0, 0.0, yaw_rad=0.3, long_mm=800.0, short_mm=500.0),  # far + off-square
            _surf(800.0, 0.0, yaw_rad=0.0, long_mm=800.0, short_mm=500.0),  # squared, still far
            _surf(350.0, 0.0, yaw_rad=0.0, long_mm=800.0, short_mm=500.0),
        ]
    )  # in range
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    dx0, dy0, dyaw0 = env.low_level.nav_calls[0]
    assert (dx0, dy0) == (0.0, 0.0) and math.isclose(dyaw0, 0.3, abs_tol=1e-6)  # square first
    for _dx, _dy, dyaw in env.low_level.nav_calls[1:]:
        assert dyaw == 0.0  # straight-in, no radial


def test_degenerate_footprint_no_square():
    # Degenerate/absent footprint (long==short==0 → normal is None): nothing to square to → in_range
    # with no rotation (never chase a bogus normal).
    api, env = _discrete_place_api([_surf(350.0, 0.0, yaw_rad=0.3, long_mm=0.0, short_mm=0.0)])
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    assert env.low_level.nav_calls == []


def test_no_surface_propagates():
    api, env = _discrete_place_api([{"ok": False, "reason": "color_mismatch"}])
    out = api.approach_for_place("white table")
    assert out["ok"] is False and out["reason"] == "color_mismatch"
    assert env.low_level.nav_calls == []


@pytest.mark.parametrize("cached_reference", ["water cup", None], ids=["grounded", "ungrounded"])
def test_resenses_keep_cached_reference(cached_reference):
    api = CruzrApi(_DiscretePlaceEnv())
    api._last_surface = {"reference": cached_reference, **_surf(1000.0)} if cached_reference is not None else None
    references = []
    surfaces = iter([_surf(1000.0), _surf(350.0)])

    def sense(object_name="table", reference=None, relation="on"):
        references.append(reference)
        return next(surfaces)

    api.locate_for_place = sense
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    assert references and all(ref == cached_reference for ref in references)


def test_grounded_resense_degrades_to_plain_while_far_then_regrounds():
    """Symmetric to approach_for_grasp's degrade: the grounded 'surface has reference' sense resolves
    only up close, so while far the re-sense degrades to a PLAIN surface sense (carrying the
    reference) and keeps converging; near the place edge it re-grounds. Without the degrade an early
    plain handoff would abort on iter 1's far grounded miss instead of finishing the positioning."""
    env = _DiscretePlaceEnv()
    api = CruzrApi(env)
    api._last_surface = {"reference": "water cup", "relation": "under", **_surf(1000.0)}  # grounded at entry
    fronts = {0: 1000.0}  # front_x while far; after 1 move (k>=1) → in-range 350
    st = {"k": 0}
    calls = []

    def _sense(object_name="table", reference=None, relation="on"):
        fx = fronts.get(st["k"], 350.0)
        calls.append((reference, round(fx)))
        if reference is not None and fx > 450.0:  # grounded can't resolve the relation while far
            return {"ok": False, "reason": "no_surface_matching_reference"}
        s = _surf(fx)
        if reference is not None:  # grounded success carries the reference
            s["reference"] = reference
        return s

    def _nav(dx, dy, dyaw, **kw):  # each drive closes the distance
        st["k"] += 1
        return {"ok": True, "yaw_reached": dyaw}

    api.locate_for_place = _sense  # type: ignore[method-assign]
    api.env.low_level.navigate_relative = _nav  # type: ignore[method-assign]
    out = api.approach_for_place("table")
    assert out["ok"] and out["status"] == "in_range"
    assert (None, 1000) in calls  # degraded to plain while far (grounded missed)
    assert any(h == "water cup" and fx <= 450 for (h, fx) in calls)  # re-grounded near the edge


def test_grounded_resense_still_aborts_when_plain_also_lost():
    """Both grounded and plain sense miss → approach_for_place aborts (never drives blind)."""
    env = _DiscretePlaceEnv()
    api = CruzrApi(env)
    api._last_surface = {"reference": "water cup", **_surf(700.0)}

    def _sense(object_name="table", reference=None, relation="on"):
        return {"ok": False, "reason": "no_surface"}

    api.locate_for_place = _sense  # type: ignore[method-assign]
    out = api.approach_for_place("table")
    assert out["ok"] is False and out["reason"] == "no_surface"
    assert env.low_level.nav_calls == []  # never drove


class _ServoLL(ServoDriveRecorder):
    """Records the servo drive ops (``.ops``) and any terminal ``navigate_relative`` finish (``.nav_calls``)
    so a test can assert stop fires once, no non-zero turn is ever commanded, and a hold sits before its
    straight resume."""

    def __init__(self):
        super().__init__(stop_result={"ok": True, "reason": "stopped", "dist_traveled": 0.0})
        self.nav_calls = []  # (dx, dy, dyaw) — terminal open-loop finish (empty on the pure-creep path)

    def navigate_relative(self, dx, dy=0.0, dyaw=0.0, *, k_rot=None, k_rot_slow_rad=None, k_fwd=None):
        self.nav_calls.append((round(float(dx), 4), round(float(dy), 4), round(float(dyaw), 4)))
        return {"ok": True, "yaw_reached": dyaw}


class _ServoPlaceEnv:
    def __init__(self, cfg):
        self.low_level = _ServoLL()
        self.cfg = cfg


def _cfg(*, enabled=True, **over):
    cfg = CruzrConfig()
    cfg.place_servo_enabled = enabled
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def _servo_place_api(senses, *, enabled=True, **cfg_over):
    env = _ServoPlaceEnv(_cfg(enabled=enabled, **cfg_over))
    api = CruzrApi(env)
    script_surface_detections(api, senses)
    return api, env


def _edge(front_x_mm):
    """Squared near-edge surface at ``front_x_mm`` (normal = −x → square_turn 0, trusted fit)."""
    return surface_edge_detection(front_x_mm, edge_normal=(-1.0, 0.0))


def _lost():
    return {"ok": False, "reason": "no_surface"}


# place_approach_edge_m=0.35, base_pos_tol_m=0.05 → reached when front_x ≤ 400mm; far entry at 800mm.
def test_place_servo_continuous_no_per_frame_stop():
    """A shrinking front_x stream creeps straight to the edge with ONE clean stop and NO discrete per-leg
    navigate_relative freeze (the reported place-side stutter); the cached surface is invalidated."""
    api, env = _servo_place_api(
        [
            _edge(800.0),  # approach_for_place hands off (squared + far)
            _edge(700.0),  # servo s0 → start worker
            _edge(600.0),
            _edge(500.0),  # creep, still far
            _edge(380.0),
        ]
    )  # near edge (forward 0.03 ≤ tol) → one stop
    out = api.approach_for_place("table")
    ll = env.low_level
    assert out["ok"] and out["status"] == "in_range"
    assert ll.n_stops == 1  # not per-frame stop-to-look
    assert len(ll.start_calls) == 1
    assert ll.nav_calls == []  # continuous creep owns the advance; reached → no finish
    assert ll.steers == [] and ll.n_holds == 0
    assert api._last_surface is None  # moved → dual_arm_place re-senses
    # fwd_cap = min(forward0 + reserve, grasp_servo_fwd_max_m) = min((0.70-0.35)+0.15, 1.2) = 0.50
    assert math.isclose(ll.start_calls[0]["fwd_max_m"], (0.70 - 0.35) + 0.15, abs_tol=1e-6)
    assert math.isclose(ll.start_calls[0]["k_fwd"], CruzrConfig().grasp_servo_creep_k_fwd, abs_tol=1e-9)


def test_place_servo_no_steer_holds_square():
    """Core carried-box invariant: the base is NEVER commanded a non-zero turn — no steer bearing and no
    terminal nav dyaw is anything but 0.0 — so the squared heading (box on the edge normal) is preserved."""
    api, env = _servo_place_api([_edge(800.0), _edge(700.0), _edge(600.0), _edge(500.0), _edge(380.0)])
    out = api.approach_for_place("table")
    ll = env.low_level
    assert out["ok"] and out["status"] == "in_range"
    assert all(b == 0.0 for b in ll.steers)  # never a steering turn off the edge normal
    assert all(dyaw == 0.0 for (_dx, _dy, dyaw) in ll.nav_calls)  # any open-loop finish is straight


def test_place_servo_already_at_edge_no_creep():
    """The servo's own first re-sense already at the place gap → return in_range WITHOUT starting the
    worker (no creep, no stop)."""
    api, env = _servo_place_api(
        [
            _edge(800.0),  # approach_for_place hands off (far)
            _edge(350.0),
        ]
    )  # servo s0 already at the edge → no creep
    out = api.approach_for_place("table")
    ll = env.low_level
    assert out["ok"] and out["status"] == "in_range" and out["iters"] == 0
    assert ll.start_calls == []  # worker never started
    assert ll.n_stops == 0 and ll.nav_calls == []


def test_place_servo_commit_open_loop_when_surface_lost_near():
    """A surface lost within the commit distance (waist loses the edge up close) commits the final short
    segment OPEN-LOOP: no hold, one stop, then exactly one STRAIGHT terminal move for the remaining gap."""
    api, env = _servo_place_api(
        [
            _edge(800.0),  # hand off
            _edge(600.0),  # s0 → start worker; forward_rem 0.25 ≤ commit 0.30
            _lost(),
        ]
    )  # lost near → commit, break
    out = api.approach_for_place("table")
    ll = env.low_level
    assert out["ok"] and out["status"] == "in_range"
    assert ll.n_holds == 0  # near loss commits, never holds
    assert ll.n_stops == 1
    assert len(ll.nav_calls) == 1  # one open-loop finish
    dx, _dy, dyaw = ll.nav_calls[0]
    assert dyaw == 0.0  # straight-in, no turn
    assert math.isclose(dx, 0.60 - 0.35, abs_tol=1e-6)  # remaining forward from the last good surface
    assert ll.steers == []


def test_place_servo_holds_when_lost_far():
    """A surface lost while still FAR (remaining forward > commit) HOLDs the wheels (no blind creep) and,
    once re-acquired, resumes STRAIGHT with a bearing-0 steer (the worker's resume, not a turn)."""
    api, env = _servo_place_api(
        [
            _edge(800.0),  # hand off
            _edge(800.0),  # s0 → start worker; forward_rem 0.45 > commit 0.30
            _lost(),  # lost far → hold, keep polling
            _edge(700.0),  # re-acquired → resume straight
            _edge(380.0),
        ]
    )  # near edge → one stop
    out = api.approach_for_place("table")
    ll = env.low_level
    assert out["ok"] and out["status"] == "in_range"
    assert ll.n_holds == 1  # exactly one pause
    assert ll.steers == [0.0]  # resume is a straight bearing-0, never a turn
    kinds = [o[0] for o in ll.ops if o[0] in ("hold", "steer")]
    assert kinds == ["hold", "steer"]  # resume follows the pause
    assert ll.n_stops == 1
    assert ll.nav_calls == []  # reached under closed loop → no open-loop finish


def test_place_servo_disabled_uses_discrete_straight_in():
    """``place_servo_enabled=False`` → the discrete straight-in tail runs (unchanged baseline); the servo
    drive worker is NEVER started and the base is driven only via navigate_relative."""
    api, env = _servo_place_api(
        [
            _edge(800.0),  # far + squared → discrete straight-in step
            _edge(350.0),
        ],  # in range
        enabled=False,
    )
    out = api.approach_for_place("table")
    ll = env.low_level
    assert out["ok"] and out["status"] == "in_range"
    assert ll.start_calls == [] and ll.ops == []  # servo worker never started
    assert len(ll.nav_calls) >= 1  # discrete loop drove via navigate_relative
    assert all(dyaw == 0.0 for (_dx, _dy, dyaw) in ll.nav_calls)  # straight-in, no radial turn
