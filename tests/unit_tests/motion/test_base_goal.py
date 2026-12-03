# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Base goals for gripper approach paths and alignment with the placement surface."""

from __future__ import annotations

import math
from types import SimpleNamespace

from jiuwensymbiosis.motion.base_goal import (
    footprint_face_normal,
    plan_grasp_arc_to_entry,
    plan_grasp_pose_goal,
    plan_grasp_right_angle,
    plan_surface_square_turn,
)


def _arc_config(**over):
    base = {
        "grasp_target_forward_m": 0.60,  # grasp_d
        "grasp_arc_standoff_m": 0.10,  # d_e = 0.70
        "grasp_arc_min_radius_m": 0.35,
        "grasp_arc_max_dyaw_rad": 1.2,
    }
    base.update(over)
    return SimpleNamespace(**base)


def test_straight_when_entry_is_dead_ahead():
    # Box straight ahead, normal pointing straight back at the robot → E dead-ahead (Ey≈0) → no arc.
    plan = plan_grasp_arc_to_entry([1200.0, 0.0, 780.0], (-1.0, 0.0), _arc_config())
    assert plan["mode"] == "straight"


def test_valid_arc_geometry():
    # Box ahead+left, face roughly toward the robot → a moderate, valid arc onto the line.
    n = (-0.9285, -0.3714)  # ≈ unit box→robot for C=(1.0,0.4)
    plan = plan_grasp_arc_to_entry([1000.0, 400.0, 780.0], n, _arc_config())
    assert plan["mode"] == "arc"
    # E = C + d_e·n on the normal line, one standoff (0.70) from the centre.
    ex, ey = plan["E"]
    assert abs(ex - 0.35005) < 1e-3 and abs(ey - 0.14002) < 1e-3
    assert abs(math.hypot(ex - 1.0, ey - 0.4) - 0.70) < 1e-3  # |E-C| == d_e
    # R = |c|, dyaw = 2·bearing(E); left box → CCW → s=+1.
    assert abs(plan["R"] - 0.50758) < 1e-3
    assert abs(plan["dyaw_arc"] - 0.76102) < 1e-3
    assert plan["s"] == 1.0
    # Safety: the whole arc path stays at least grasp_d from the box centre.
    assert plan["closest"] >= 0.60 - 1e-9


def test_arc_normal_sign_is_invariant():
    # The stored face_normal sign is arbitrary; n and -n must plan identically (flip toward robot).
    C = [1000.0, 400.0, 780.0]
    a = plan_grasp_arc_to_entry(C, (-0.9285, -0.3714), _arc_config())
    b = plan_grasp_arc_to_entry(C, (0.9285, 0.3714), _arc_config())
    assert a["mode"] == b["mode"] == "arc"
    assert abs(a["R"] - b["R"]) < 1e-9
    assert abs(a["dyaw_arc"] - b["dyaw_arc"]) < 1e-9


def test_reject_dyaw_too_large():
    # Face tilted so the entry point sits at a large bearing → swing exceeds the FOV cap → reject.
    plan = plan_grasp_arc_to_entry([1000.0, 0.0, 780.0], (-0.8, 0.6), _arc_config())
    assert plan["mode"] == "reject"
    assert plan["reason"] == "dyaw_too_large"


def test_reject_radius_too_tight():
    # Box close and well off to the side → tight arc (small R) → reject (could pivot into the box).
    plan = plan_grasp_arc_to_entry([300.0, 800.0, 780.0], (-0.351, -0.937), _arc_config())
    assert plan["mode"] == "reject"


def test_reject_when_already_inside_grasp_distance():
    # Robot already closer than grasp_d to the box centre → the arc origin is inside the grasp disk /
    # the entry point falls behind → reject, so the discrete in-band loop handles it.
    plan = plan_grasp_arc_to_entry([450.0, 100.0, 780.0], (-0.976, -0.217), _arc_config())
    assert plan["mode"] == "reject"


def test_no_normal_line_when_centre_at_origin():
    plan = plan_grasp_arc_to_entry([0.0, 0.0, 780.0], (-1.0, 0.0), _arc_config())
    assert plan["mode"] == "reject"
    assert plan["reason"] == "no_normal_line"


def _right_angle_config(**over):
    base = {"grasp_target_forward_m": 0.60, "grasp_arc_standoff_m": 0.25, "base_pos_tol_m": 0.05}
    base.update(over)
    return SimpleNamespace(**base)


def test_on_line_is_straight_in_only():
    # box straight ahead, normal points straight back at the robot → robot already ON the line → no lateral leg
    plan = plan_grasp_right_angle([1200.0, 0.0, 780.0], (-1.0, 0.0), _right_angle_config())
    assert plan["mode"] == "straight"
    assert plan["lat_dist"] == 0.0
    assert abs(plan["app_turn"] - 0.0) < 1e-9
    assert abs(plan["app_dist"] - (1.2 - 0.85)) < 1e-3  # drive rng−d_e to reach E


def test_corner_on_is_lateral_then_approach():
    # box ahead, face normal 30° off the robot→box line (corner-on) → robot OFF the line → full L
    plan = plan_grasp_right_angle([1500.0, 0.0, 780.0], (-0.866, 0.5), _right_angle_config())
    assert plan["mode"] == "l"
    assert abs(plan["lat_turn"] - 1.047) < 1e-3  # turn ⊥ to the normal, toward the line (+60°)
    assert abs(plan["lat_dist"] - 0.75) < 1e-3  # perpendicular offset |cx·ny − cy·nx|
    assert abs(plan["app_turn"] - (-0.524)) < 1e-3  # then face the box along −n (−30°)
    assert abs(plan["app_dist"] - 0.449) < 1e-3  # straight-in from the line foot to E
    # verify the two legs (executed from the robot origin) actually land on E = C + d_e·n
    fx = plan["lat_dist"] * math.cos(plan["lat_turn"])  # robot starts at (0,0)
    fy = plan["lat_dist"] * math.sin(plan["lat_turn"])
    ex = fx + plan["app_dist"] * math.cos(plan["app_turn"])
    ey = fy + plan["app_dist"] * math.sin(plan["app_turn"])
    assert abs(ex - plan["E"][0]) < 1e-3 and abs(ey - plan["E"][1]) < 1e-3


def test_right_angle_normal_sign_is_invariant():
    # the stored face_normal sign is arbitrary; n and −n must plan identically (flip toward robot)
    a = plan_grasp_right_angle([1500.0, 0.0, 780.0], (-0.866, 0.5), _right_angle_config())
    b = plan_grasp_right_angle([1500.0, 0.0, 780.0], (0.866, -0.5), _right_angle_config())
    assert a["mode"] == b["mode"] == "l"
    assert abs(a["lat_turn"] - b["lat_turn"]) < 1e-9 and abs(a["lat_dist"] - b["lat_dist"]) < 1e-9
    assert abs(a["app_turn"] - b["app_turn"]) < 1e-9 and abs(a["app_dist"] - b["app_dist"]) < 1e-9


def test_lateral_leg_sign_flips_with_box_side():
    # box off to the OTHER side → lateral turn has the opposite sign
    left = plan_grasp_right_angle([1500.0, 0.0, 780.0], (-0.866, 0.5), _right_angle_config())
    right = plan_grasp_right_angle([1500.0, 0.0, 780.0], (-0.866, -0.5), _right_angle_config())
    assert left["lat_turn"] * right["lat_turn"] < 0.0  # opposite lateral directions


def test_degenerate_centre_rejects():
    plan = plan_grasp_right_angle([0.0, 0.0, 780.0], (-1.0, 0.0), _right_angle_config())
    assert plan["mode"] == "reject"


_GRASP_POSE_CONFIG = SimpleNamespace(
    grasp_target_forward_m=0.40,
    grasp_forward_min_m=0.30,
    grasp_forward_max_m=0.50,
    base_yaw_tol_rad=0.08,
    grasp_yaw_align_tol=0.20,
    grasp_face_flatness_max=0.15,
    grasp_face_step_m=0.12,
    grasp_square_min_aspect=1.2,
)
_FLAT, _BLOB = 0.05, 0.50


def test_in_band_square_is_ready_to_grasp():
    turn, forward, status = plan_grasp_pose_goal([400.0, 0.0, 500.0], (-1.0, 0.0), _FLAT, _GRASP_POSE_CONFIG)
    assert status == "in_band"
    assert abs(turn) < 1e-6 and abs(forward) < 1e-6


def test_in_band_rotated_face_takes_a_capped_arc_step():
    nrm = (-math.cos(math.radians(30)), math.sin(math.radians(30)))  # face turned 30°
    turn, forward, status = plan_grasp_pose_goal([400.0, 0.0, 500.0], nrm, _FLAT, _GRASP_POSE_CONFIG)
    assert status == "ok"
    assert abs(turn) > 0.5  # steps off to the side, onto the normal line
    assert 0.0 < forward <= _GRASP_POSE_CONFIG.grasp_face_step_m + 1e-9  # capped — never a big lunge inward


def test_far_box_approaches_radially_without_circling():
    # even with a trustworthy, rotated normal, a FAR box is approached to the band radially first
    nrm = (-math.cos(math.radians(40)), math.sin(math.radians(40)))
    turn, forward, status = plan_grasp_pose_goal([1000.0, 300.0, 500.0], nrm, _FLAT, _GRASP_POSE_CONFIG)
    assert status == "ok"
    assert abs(turn - math.atan2(0.3, 1.0)) < 1e-6  # faces the centre, not a side waypoint
    assert abs(forward - (math.hypot(1.0, 0.3) - 0.4)) < 1e-6  # advance to the band


def test_in_band_untrusted_normal_does_not_circle():
    # a bad/ambiguous normal in the band → plain radial (no sideways circling), grasp when centred
    turn, forward, status = plan_grasp_pose_goal([400.0, 0.0, 500.0], (-0.7, 0.7), _BLOB, _GRASP_POSE_CONFIG)
    assert status == "in_band"
    assert abs(turn) < 1e-6


def test_too_close_flags_no_forward_drive():
    _t, _f, status = plan_grasp_pose_goal([200.0, 0.0, 500.0], (-1.0, 0.0), _FLAT, _GRASP_POSE_CONFIG)
    assert status == "too_close"


# --- footprint_face_normal: robust square-up signal from the ground footprint PCA ---------------


def test_footprint_normal_straight_box_faces_robot_and_is_grasp_ready():
    # Box dead ahead, long axis along base Y → the robot-facing face normal points straight back
    # (-X); a unit, trusted normal. Fed into the same waypoint machinery → already square → grasp.
    nx, ny, flat = footprint_face_normal([400.0, 0.0, 780.0], math.pi / 2, 800.0, 400.0, _GRASP_POSE_CONFIG)
    assert abs(nx - (-1.0)) < 1e-6 and abs(ny) < 1e-6 and flat == 0.0
    _t, _f, status = plan_grasp_pose_goal([400.0, 0.0, 780.0], (nx, ny), flat, _GRASP_POSE_CONFIG)
    assert status == "in_band"


def test_footprint_normal_twisted_box_yields_a_capped_arc_step():
    # Footprint twisted 30° → the near-face normal tilts 30° off -X → drop it into the waypoint
    # machinery and it squares up with a small, distance-preserving arc step (never a big lunge).
    nx, ny, flat = footprint_face_normal([400.0, 0.0, 780.0], math.radians(30), 800.0, 400.0, _GRASP_POSE_CONFIG)
    assert flat == 0.0 and abs(math.hypot(nx, ny) - 1.0) < 1e-6
    _t, forward, status = plan_grasp_pose_goal([400.0, 0.0, 780.0], (nx, ny), flat, _GRASP_POSE_CONFIG)
    assert status == "ok"
    assert 0.0 < forward <= _GRASP_POSE_CONFIG.grasp_face_step_m + 1e-9


def test_footprint_normal_near_square_footprint_is_untrusted():
    # long≈short → the near-edge axis flips 90° under noise; report untrusted so the caller keeps a
    # plain radial approach (the residual twist barely changes the base-frame clamp width anyway).
    assert footprint_face_normal([400.0, 0.0, 780.0], math.radians(30), 600.0, 580.0, _GRASP_POSE_CONFIG) == (
        0.0,
        0.0,
        1.0,
    )


def test_footprint_normal_degenerate_is_untrusted():
    # No footprint spans (or centre at the origin) → nothing to square to → untrusted.
    assert footprint_face_normal([0.0, 0.0, 780.0], math.radians(30), 800.0, 400.0, _GRASP_POSE_CONFIG) == (
        0.0,
        0.0,
        1.0,
    )
    assert footprint_face_normal([400.0, 0.0, 780.0], math.radians(30), 0.0, 0.0, _GRASP_POSE_CONFIG) == (0.0, 0.0, 1.0)


_SURFACE_CONFIG = SimpleNamespace(place_square_min_aspect=1.2)


def test_already_square_needs_no_turn():
    # Table straight ahead, near edge along base-Y (long axis = Y, yaw=π/2) → already squared.
    turn, ok = plan_surface_square_turn([450.0, 0.0, 0.0], math.pi / 2, 800.0, 500.0, _SURFACE_CONFIG)
    assert ok and abs(turn) < 1e-6


def test_oblique_footprint_yields_square_turn():
    # Centred table whose footprint is rotated 0.3 rad → face into the near edge = rotate 0.3.
    turn, ok = plan_surface_square_turn([450.0, 0.0, 0.0], 0.3, 800.0, 500.0, _SURFACE_CONFIG)
    assert ok and math.isclose(turn, 0.3, abs_tol=1e-6)


def test_near_square_footprint_not_applicable():
    # long≈short → near-edge axis ambiguous → not applicable (caller keeps centre-facing).
    _turn, ok = plan_surface_square_turn([450.0, 0.0, 0.0], 0.3, 600.0, 580.0, _SURFACE_CONFIG)
    assert ok is False


def test_degenerate_footprint_not_applicable():
    _turn, ok = plan_surface_square_turn([450.0, 0.0, 0.0], 0.3, 0.0, 0.0, _SURFACE_CONFIG)
    assert ok is False


def test_zero_range_not_applicable():
    _turn, ok = plan_surface_square_turn([0.0, 0.0, 0.0], 0.3, 800.0, 500.0, _SURFACE_CONFIG)
    assert ok is False
