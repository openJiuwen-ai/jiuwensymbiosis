# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Offline mock dual-arm goal navigation. Genesis is not imported."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from jiuwensymbiosis.motion import mock_goal_nav
from jiuwensymbiosis.motion.mock_goal_nav import disk_blocked, segment_clear
from tests.mocks.mock_dual_arm import MockDualArmEnv, MockDualArmSession, WorldBox, _rot_z


def _pose(env: MockDualArmEnv) -> tuple[float, float, float]:
    return (float(env.base_xy_mm[0]), float(env.base_xy_mm[1]), float(env.base_yaw_rad))


def _gap_m(x_m: float, y_m: float, box: WorldBox) -> float:
    lo, hi = box.bounds_mm()
    nearest_x = min(max(x_m, float(lo[0]) / 1000.0), float(hi[0]) / 1000.0)
    nearest_y = min(max(y_m, float(lo[1]) / 1000.0), float(hi[1]) / 1000.0)
    return math.hypot(x_m - nearest_x, y_m - nearest_y)


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.append(node.module or "")
    return found


class TestNavigateToPose:
    def test_open_floor_reaches_the_pose(self):
        session = MockDualArmSession([])
        result = session.api.navigate_to_pose(1.2, -0.4, 1.0)

        assert result["ok"] is True
        assert result["goal_reached"] is True
        assert result["settled"] is True
        assert result["stop_confirmation"] == "measured"
        assert result["source"] == "mock_scene"
        assert result["source"] != "simulation_ground_truth"
        assert result["reason"] == "reached"
        assert _pose(session.env) == pytest.approx((1200.0, -400.0, 1.0), abs=1e-6)
        assert result["position_error_m"] == pytest.approx(0.0, abs=1e-6)
        assert result["yaw_error_rad"] == pytest.approx(0.0, abs=1e-6)
        assert session.env.moves

    def test_routes_around_a_box(self):
        box = WorldBox("wall", (1000.0, 0.0, 250.0), (400.0, 800.0, 500.0))
        session = MockDualArmSession([box])
        obstacles = mock_goal_nav.obstacles_from_boxes(session.env.boxes)
        radius = mock_goal_nav.DEFAULT_FOOTPRINT_RADIUS_M
        assert segment_clear((0.0, 0.0), (2.0, 0.0), obstacles, radius) is False

        result = session.api.navigate_to_pose(2.0, 0.0, 0.4)

        assert result["ok"] is True
        assert result["settled"] is True
        assert result["stop_confirmation"] == "measured"
        assert result["source"] == "mock_scene"
        assert _pose(session.env) == pytest.approx((2000.0, 0.0, 0.4), abs=1e-6)
        waypoints = [(0.0, 0.0), *[(point[0], point[1]) for point in result["plan"]["waypoints"]]]
        assert len(waypoints) >= 3
        for start, goal in zip(waypoints, waypoints[1:], strict=False):
            assert segment_clear(start, goal, obstacles, radius)
            assert disk_blocked(goal[0], goal[1], obstacles, radius) is False

    def test_goal_inside_an_obstacle_does_not_move(self):
        box = WorldBox("block", (1000.0, 0.0, 200.0), (1000.0, 1000.0, 400.0))
        session = MockDualArmSession([box])
        before = _pose(session.env)

        result = session.api.navigate_to_pose(1.0, 0.0, 0.5)

        assert result["ok"] is False
        assert result["goal_reached"] is False
        assert result["settled"] is False
        assert result["stop_confirmation"] == "unknown"
        assert result["reason"] == "goal_blocked"
        assert result["source"] == "mock_scene"
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_smaller_footprint_fits_where_the_default_does_not(self):
        box = WorldBox("wall", (1200.0, 0.0, 200.0), (400.0, 1000.0, 400.0))
        blocked = MockDualArmSession([box])
        blocked.env.footprint_radius_m = 0.35
        denied = blocked.api.navigate_to_pose(0.68, 0.0, 0.0)
        assert denied["reason"] == "goal_blocked"
        assert _pose(blocked.env) == (0.0, 0.0, 0.0)

        clear = MockDualArmSession([box])
        clear.env.footprint_radius_m = 0.2
        allowed = clear.api.navigate_to_pose(0.68, 0.0, 0.0)
        assert allowed["ok"] is True
        assert _pose(clear.env) == pytest.approx((680.0, 0.0, 0.0), abs=1e-6)


class TestNavigateToEntity:
    def test_unknown_entity_fails_without_moving(self):
        session = MockDualArmSession([WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0))])
        before = _pose(session.env)

        result = session.api.navigate_to_entity("missing")

        assert result["ok"] is False
        assert result["reason"] == "unknown_entity"
        assert result["settled"] is False
        assert result["source"] == "mock_scene"
        assert _pose(session.env) == before
        assert session.env.moves == []
        assert session.env.holding_payload is False

    def test_stands_outside_the_box_facing_its_centre(self):
        box = WorldBox("Crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0))
        session = MockDualArmSession([box])

        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["ok"] is True
        assert result["goal_reached"] is True
        assert result["settled"] is True
        assert result["stop_confirmation"] == "measured"
        assert result["source"] == "mock_scene"
        assert result["plan"]["entity_id"] == "Crate"
        x_m, y_m, yaw = (item / 1000.0 if index < 2 else item for index, item in enumerate(_pose(session.env)))
        assert _gap_m(x_m, y_m, box) == pytest.approx(0.35 + 0.4, abs=1e-6)
        centre_x = 1.0
        centre_y = 0.0
        assert yaw == pytest.approx(math.atan2(centre_y - y_m, centre_x - x_m), abs=1e-6)
        assert session.env.holding_payload is False
        assert "dual_arm_grasp" not in session.api.calls


class TestNavigateRelativeUnchanged:
    def test_relative_move_ignores_boxes(self):
        box = WorldBox("wall", (200.0, 0.0, 200.0), (200.0, 200.0, 200.0))
        with_box = MockDualArmEnv([box])
        empty = MockDualArmEnv([])

        boxed = with_box.navigate_relative(0.5, 0.1, 0.3)
        plain = empty.navigate_relative(0.5, 0.1, 0.3)

        yaw = 0.3
        world = (_rot_z(yaw) @ [500.0, 100.0, 0.0])[:2]
        assert boxed == {"ok": True, "dx_m": 0.5, "dy_m": 0.1, "dyaw_rad": 0.3}
        assert plain == boxed
        assert _pose(with_box) == pytest.approx((float(world[0]), float(world[1]), yaw))
        assert _pose(empty) == _pose(with_box)
        assert float(with_box.base_xy_mm[0]) > 300.0

    def test_api_relative_move_still_forwards(self):
        session = MockDualArmSession([])
        result = session.api.navigate_relative(0.2, -0.1, 0.0)
        assert result["ok"] is True
        assert _pose(session.env) == pytest.approx((200.0, -100.0, 0.0))


class TestNoSimulatorImport:
    def test_planner_and_mock_do_not_import_genesis(self):
        planner = Path(mock_goal_nav.__file__)
        mock = Path(__file__).resolve().parents[2] / "mocks" / "mock_dual_arm.py"
        for path in (planner, mock):
            names = _imports(path)
            assert all("genesis" not in name and "simulators" not in name for name in names)
