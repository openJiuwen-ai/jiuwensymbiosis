# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""near_edge_line: fit the footprint's NEAR edge (the boundary nearest the robot — a table's front lip)
and recover its midpoint + outward normal (toward the robot), so the place-side base can square to the
table edge. Needs no vertical face (unlike face_normal_ground), so it works on a horizontal table top."""

from __future__ import annotations

import math

import numpy as np

from jiuwensymbiosis.perception.object_geometry import near_edge_line


def _filled_table(near_x, depth, half_w, cy=0.0, z=600.0, nd=15, nw=40, seed=0):
    """A filled tabletop footprint: x in [near_x, near_x+depth] (depth), y in [cy±half_w] (width),
    flat at height z. The near edge (nearest the robot at the origin) is the x=near_x lip."""
    xs = np.linspace(near_x, near_x + depth, nd)
    ys = np.linspace(cy - half_w, cy + half_w, nw)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)
    return pts + np.random.default_rng(seed).normal(0.0, 1.5, pts.shape)


def test_axis_aligned_near_edge():
    mx, my, nx, ny, q, elen, ok = near_edge_line(_filled_table(near_x=400.0, depth=500.0, half_w=350.0))
    assert ok
    assert abs(nx - (-1.0)) < 0.08 and abs(ny) < 0.08      # unit normal along −x, toward the robot
    assert abs(mx - 400.0) < 40.0 and abs(my) < 40.0       # midpoint at the near edge's centre
    assert q < 0.1 and elen > 500.0                        # clean, long straight edge → trustworthy


def test_oblique_near_edge_normal_and_midpoint():
    phi = math.radians(20.0)                               # table centre 20° off the robot's +x
    inward = np.array([math.cos(phi), math.sin(phi)])      # robot → into the table
    t = np.array([-math.sin(phi), math.cos(phi)])          # along the near edge
    m = 450.0 * inward                                     # near edge midpoint, 450 mm out
    a = np.linspace(-300.0, 300.0, 40)                     # along the edge
    b = np.linspace(0.0, 400.0, 15)                        # inward depth (b=0 is the near lip)
    A, B = np.meshgrid(a, b)
    xy = m[None, :] + A.ravel()[:, None] * t[None, :] + B.ravel()[:, None] * inward[None, :]
    pts = np.concatenate([xy, np.full((xy.shape[0], 1), 600.0)], axis=1)
    pts = pts + np.random.default_rng(1).normal(0.0, 1.5, pts.shape)

    mx, my, nx, ny, q, elen, ok = near_edge_line(pts)
    assert ok
    assert float(np.array([nx, ny]) @ (-inward)) > 0.98    # normal ≈ −inward (perpendicular to the edge)
    assert abs(mx - m[0]) < 40.0 and abs(my - m[1]) < 40.0  # midpoint on the near edge
    assert q < 0.1 and elen > 500.0


def test_stray_points_in_front_do_not_tilt_the_edge():
    # Live Cruzr capture: a squared table 1.2 m out plus a few mask pixels on the carried payload,
    # ~0.6 m in front of the edge and above the top. Each one used to be its slice's "nearest point".
    table = _filled_table(near_x=1200.0, depth=500.0, half_w=350.0, nd=40, nw=120)
    strays = np.array([[600.0, y, 780.0] for y in (-120.0, -100.0, 40.0, 60.0)])
    mx, my, nx, ny, q, elen, ok = near_edge_line(np.concatenate([table, strays]))
    assert ok
    assert abs(nx - (-1.0)) < 0.02 and abs(ny) < 0.05  # still square to the real edge
    assert abs(mx - 1200.0) < 20.0 and q < 0.05


def test_stray_clusters_that_win_their_slices_are_left_out_of_the_fit():
    # Payload pixels dense enough to be their slice's front point in three slices: they lie in front
    # of the line the rest of the contour agrees on, so the edge is fitted without them.
    table = _filled_table(near_x=1200.0, depth=500.0, half_w=350.0, nd=40, nw=120)
    clusters = np.array(
        [[700.0 + dx, y + dy, 780.0] for y in (-250.0, 0.0, 250.0) for dx in range(0, 18, 3) for dy in (-3.0, 0.0, 3.0)]
    )
    mx, _my, nx, ny, q, _elen, ok = near_edge_line(np.concatenate([table, clusters]))
    assert ok
    assert abs(nx - (-1.0)) < 0.02 and abs(ny) < 0.05
    assert abs(mx - 1200.0) < 20.0 and q < 0.05


def _no_straight_lip(depths=(1000.0, 1300.0, 1150.0, 1450.0), segments=8, half_w=350.0):
    """A footprint whose near boundary is short steps at four depths: no straight line holds most of it."""
    edges = np.linspace(-half_w, half_w, segments + 1)
    parts = []
    for i in range(segments):
        gx, gy = np.meshgrid(np.linspace(depths[i % len(depths)], 1700.0, 30), np.linspace(edges[i], edges[i + 1], 40))
        parts.append(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 600.0)], axis=1))
    pts = np.concatenate(parts)
    return pts + np.random.default_rng(0).normal(0.0, 1.5, pts.shape)


def test_a_boundary_without_a_dominant_line_is_not_reported_as_clean():
    # At most a third of the slices share any straight line; a fit on that third alone would claim a
    # near-perfect edge. Only a minority may be left out, so the quality still shows the disagreement.
    _mx, _my, _nx, _ny, q, _elen, _ok = near_edge_line(_no_straight_lip())
    assert q > 0.1


def _corner_toward_robot(apex_y=100.0, slope=0.8, half_w=350.0):
    """A table whose corner points at the robot: a V-shaped near boundary with unequal sides."""
    gx, gy = np.meshgrid(np.linspace(1000.0, 1700.0, 60), np.linspace(-half_w, half_w, 120))
    lip = 1000.0 + slope * np.abs(gy - apex_y)
    keep = gx >= lip
    pts = np.stack([gx[keep], gy[keep], np.full(int(keep.sum()), 600.0)], axis=1)
    return pts + np.random.default_rng(1).normal(0.0, 1.5, pts.shape)


def test_a_corner_facing_the_robot_is_fitted_as_a_whole():
    # Both faces lie behind any line through one of them, so neither is dropped as a stray: the
    # corner is not reported as a clean straight edge along its longer face.
    _mx, _my, _nx, _ny, q, _elen, ok = near_edge_line(_corner_toward_robot())
    assert ok
    assert q > 0.05


def test_untrusted_fits_return_ok_false():
    assert near_edge_line(np.zeros((10, 3)))[-1] is False                       # too few points
    assert near_edge_line(np.full((60, 3), [500.0, 0.0, 600.0]))[-1] is False   # zero tangential span
    # a clean but tiny edge (80 mm wide < min_span) is not trustworthy → fall back to footprint
    assert near_edge_line(_filled_table(near_x=400.0, depth=300.0, half_w=40.0))[-1] is False
