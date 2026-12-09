# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Offline mock dual-arm goal navigation. Genesis is not imported."""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path

import pytest

from jiuwensymbiosis.motion.target_approach import TargetApproachTuning
from tests.mocks import mock_goal_nav
from tests.mocks.mock_dual_arm import MockDualArmEnv, MockDualArmSession, WorldBox, _rot_z
from tests.mocks.mock_goal_nav import (
    DEFAULT_FOOTPRINT_RADIUS_M,
    EXECUTION_STEP_M,
    disk_blocked,
    plan_xy_route,
    segment_clear,
)


def _pose(env: MockDualArmEnv) -> tuple[float, float, float]:
    return (float(env.base_xy_mm[0]), float(env.base_xy_mm[1]), float(env.base_yaw_rad))


def _gap_m(x_m: float, y_m: float, box: WorldBox) -> float:
    lo, hi = box.bounds_mm()
    nearest_x = min(max(x_m, float(lo[0]) / 1000.0), float(hi[0]) / 1000.0)
    nearest_y = min(max(y_m, float(lo[1]) / 1000.0), float(hi[1]) / 1000.0)
    return math.hypot(x_m - nearest_x, y_m - nearest_y)


def _timeout(seconds: int):
    """Use pytest-timeout when the plugin is installed; otherwise leave the test alone."""
    if importlib.util.find_spec("pytest_timeout") is None:
        return lambda func: func
    return pytest.mark.timeout(seconds)


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.append(node.module or "")
    return found


def _translation_moves(env: MockDualArmEnv) -> list[dict]:
    return [move for move in env.moves if math.hypot(float(move["dx_m"]), float(move["dy_m"])) > 1e-9]


def _free_component(
    free: dict[tuple[int, int], tuple[float, float]],
    seeds: list[tuple[int, int]],
    obstacles: list[tuple[float, float, float, float]],
    radius: float,
) -> set[tuple[int, int]]:
    """Grid component under the same eight-neighbour step the planner uses."""
    component: set[tuple[int, int]] = set()
    stack = [seed for seed in seeds if seed in free]
    while stack:
        key = stack.pop()
        if key in component:
            continue
        component.add(key)
        column, row = key
        for d_column, d_row in mock_goal_nav._NEIGHBOURS:
            neighbour = (column + d_column, row + d_row)
            if neighbour in free and neighbour not in component:
                if segment_clear(free[key], free[neighbour], obstacles, radius):
                    stack.append(neighbour)
    return component


def _free_grid_component(
    free: dict[tuple[int, int], tuple[float, float]],
    seeds: list[tuple[int, int]],
) -> set[tuple[int, int]]:
    """Eight-neighbour component of free cells, with no segment test."""
    component: set[tuple[int, int]] = set()
    stack = [seed for seed in seeds if seed in free]
    while stack:
        key = stack.pop()
        if key in component:
            continue
        component.add(key)
        column, row = key
        for d_column, d_row in mock_goal_nav._NEIGHBOURS:
            neighbour = (column + d_column, row + d_row)
            if neighbour in free and neighbour not in component:
                stack.append(neighbour)
    return component


def _link_keys(links: list[tuple[tuple, float]]) -> set[tuple[int, int]]:
    return {(item[0][1], item[0][2]) for item in links}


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
        for move in _translation_moves(session.env):
            assert math.hypot(float(move["dx_m"]), float(move["dy_m"])) <= EXECUTION_STEP_M + 1e-9

    def test_routes_around_a_box(self):
        box = WorldBox("wall", (1000.0, 0.0, 250.0), (400.0, 800.0, 500.0))
        session = MockDualArmSession([box])
        obstacles = mock_goal_nav.obstacles_from_boxes(session.env.boxes)
        radius = session.env.footprint_radius_m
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
        box = WorldBox("block", (1500.0, 0.0, 200.0), (1000.0, 1000.0, 400.0))
        session = MockDualArmSession([box])
        before = _pose(session.env)

        result = session.api.navigate_to_pose(1.5, 0.0, 0.5)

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
        blocked = MockDualArmSession([box], footprint_radius_m=0.35)
        denied = blocked.api.navigate_to_pose(0.68, 0.0, 0.0)
        assert denied["reason"] == "goal_blocked"
        assert _pose(blocked.env) == (0.0, 0.0, 0.0)

        clear = MockDualArmSession([box], footprint_radius_m=0.2)
        allowed = clear.api.navigate_to_pose(0.68, 0.0, 0.0)
        assert allowed["ok"] is True
        assert _pose(clear.env) == pytest.approx((680.0, 0.0, 0.0), abs=1e-6)

    def test_huge_goal_is_rejected_without_hanging(self):
        session = MockDualArmSession([])
        before = _pose(session.env)

        result = session.api.navigate_to_pose(1e9, 0.0, 0.0)

        assert result["ok"] is False
        assert result["reason"] == "goal_too_far"
        assert result["settled"] is False
        assert _pose(session.env) == before
        assert session.env.moves == []


class TestSettledIsIndependentOfArrival:
    def test_command_ok_but_waypoint_miss_is_settled(self):
        session = MockDualArmSession([])
        original = session.env.navigate_relative

        def drift(dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0) -> dict:
            result = original(dx_m, dy_m, dyaw_rad)
            session.env.base_xy_mm[0] += 80.0
            return result

        session.env.navigate_relative = drift  # type: ignore[method-assign]
        result = session.api.navigate_to_pose(0.4, 0.0, 0.0)

        assert result["ok"] is False
        assert result["goal_reached"] is False
        assert result["settled"] is True
        assert result["stop_confirmation"] == "measured"
        assert result["reason"] == "waypoint_error"

    def test_command_ok_but_final_pose_miss_is_settled(self):
        session = MockDualArmSession([])
        original = session.env.navigate_relative

        def drift_on_yaw(dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0) -> dict:
            result = original(dx_m, dy_m, dyaw_rad)
            if abs(dx_m) < 1e-12 and abs(dy_m) < 1e-12:
                session.env.base_xy_mm[0] += 80.0
            return result

        session.env.navigate_relative = drift_on_yaw  # type: ignore[method-assign]
        result = session.api.navigate_to_pose(0.3, 0.0, 0.4)

        assert result["ok"] is False
        assert result["goal_reached"] is False
        assert result["settled"] is True
        assert result["stop_confirmation"] == "measured"
        assert result["reason"] == "goal_not_reached"

    def test_failed_relative_command_is_unsettled(self):
        session = MockDualArmSession([])

        def boom(dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0) -> dict:
            del dx_m, dy_m, dyaw_rad
            return {"ok": False, "reason": "hardware"}

        session.env.navigate_relative = boom  # type: ignore[method-assign]
        result = session.api.navigate_to_pose(0.4, 0.0, 0.0)

        assert result["ok"] is False
        assert result["settled"] is False
        assert result["stop_confirmation"] == "unknown"
        assert result["reason"] == "navigate_relative_failed"


class TestFootprint:
    def test_default_matches_same_body_approach_radius(self):
        env = MockDualArmEnv([])
        assert DEFAULT_FOOTPRINT_RADIUS_M == TargetApproachTuning.body_radius_m
        assert env.footprint_radius_m == TargetApproachTuning.body_radius_m

    def test_constructor_rejects_non_positive_radius(self):
        with pytest.raises(ValueError, match="footprint_radius_m"):
            MockDualArmEnv([], footprint_radius_m=math.nan)
        with pytest.raises(ValueError, match="footprint_radius_m"):
            MockDualArmEnv([], footprint_radius_m=-0.1)
        with pytest.raises(ValueError, match="footprint_radius_m"):
            MockDualArmEnv([], footprint_radius_m=0.0)

    def test_navigate_rejects_nan_and_negative_radius(self):
        session = MockDualArmSession([])
        session.env.footprint_radius_m = math.nan
        nan_result = session.api.navigate_to_pose(0.2, 0.0, 0.0)
        assert nan_result["reason"] == "invalid_goal"
        assert nan_result["ok"] is False
        assert session.env.moves == []

        session.env.footprint_radius_m = -0.2
        negative = session.api.navigate_to_pose(0.2, 0.0, 0.0)
        assert negative["reason"] == "invalid_goal"

        entity = MockDualArmSession([WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0))])
        entity.env.footprint_radius_m = math.nan
        assert entity.api.navigate_to_entity("crate")["reason"] == "invalid_goal"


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

    def test_entity_id_is_stable_id_not_casefold_name(self):
        box = WorldBox("Crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate-17")
        session = MockDualArmSession([box])
        before = _pose(session.env)

        assert session.api.navigate_to_entity("crate")["reason"] == "unknown_entity"
        assert session.api.navigate_to_entity("Crate")["reason"] == "unknown_entity"
        assert _pose(session.env) == before

        result = session.api.navigate_to_entity("crate-17", stand_off_m=0.4)
        assert result["ok"] is True
        assert result["plan"]["entity_id"] == "crate-17"

    def test_stands_outside_the_box_facing_its_centre(self):
        box = WorldBox("Crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        session = MockDualArmSession([box])

        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["ok"] is True
        assert result["goal_reached"] is True
        assert result["settled"] is True
        assert result["stop_confirmation"] == "measured"
        assert result["source"] == "mock_scene"
        assert result["plan"]["entity_id"] == "crate"
        x_m, y_m, yaw = (item / 1000.0 if index < 2 else item for index, item in enumerate(_pose(session.env)))
        assert _gap_m(x_m, y_m, box) == pytest.approx(session.env.footprint_radius_m + 0.4, abs=1e-6)
        centre_x = 1.0
        centre_y = 0.0
        assert yaw == pytest.approx(math.atan2(centre_y - y_m, centre_x - x_m), abs=1e-6)
        assert session.env.holding_payload is False
        assert "dual_arm_grasp" not in session.api.calls

    @pytest.mark.parametrize("stand_off_m", [0.0, 2.1, math.nan, -0.1])
    def test_stand_off_out_of_range_is_rejected(self, stand_off_m):
        session = MockDualArmSession([WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0))])
        before = _pose(session.env)
        result = session.api.navigate_to_entity("crate", stand_off_m=stand_off_m)
        assert result["ok"] is False
        assert result["reason"] == "invalid_stand_off"
        assert _pose(session.env) == before
        assert session.env.moves == []

    @pytest.mark.parametrize("stand_off_m", [0.1, 2.0])
    def test_stand_off_bounds_are_accepted(self, stand_off_m):
        session = MockDualArmSession([WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0))])
        result = session.api.navigate_to_entity("crate", stand_off_m=stand_off_m)
        assert result["ok"] is True
        assert result["plan"]["stand_off_m"] == stand_off_m

    def test_nearest_clear_candidate_is_planned_once(self, monkeypatch):
        box = WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        session = MockDualArmSession([box])
        calls: list[tuple[float, float]] = []
        real = mock_goal_nav.plan_xy_route

        def wrapped(start, goal, obstacles, radius):
            calls.append((float(goal[0]), float(goal[1])))
            return real(start, goal, obstacles, radius)

        monkeypatch.setattr(mock_goal_nav, "plan_xy_route", wrapped)
        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["ok"] is True
        assert len(calls) == 1
        arrived = (_pose(session.env)[0] / 1000.0, _pose(session.env)[1] / 1000.0)
        assert arrived == pytest.approx(calls[0], abs=1e-6)

    def test_far_side_when_near_stand_off_is_blocked(self):
        """A long wall covers the near (west) stand-off; another face is still chosen."""
        target = WorldBox("crate", (3000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        # Long wall between start and the crate, covering the west stand-off strip.
        wall = WorldBox("wall", (1500.0, 0.0, 200.0), (200.0, 6000.0, 400.0))
        session = MockDualArmSession([target, wall])
        obstacles = mock_goal_nav.obstacles_from_boxes(session.env.boxes)
        radius = session.env.footprint_radius_m
        assert disk_blocked(0.0, 0.0, obstacles, radius) is False
        assert disk_blocked(1.85, 0.0, obstacles, radius) is True

        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["ok"] is True, result
        assert result["goal_reached"] is True
        assert result["plan"]["entity_id"] == "crate"
        x_m = _pose(session.env)[0] / 1000.0
        y_m = _pose(session.env)[1] / 1000.0
        # Must pass the wall; must not stop on the blocked west stand-off (~1.85 m).
        assert x_m > 2.0
        assert abs(x_m - 1.85) > 0.2
        assert _gap_m(x_m, y_m, target) == pytest.approx(radius + 0.4, abs=1e-6)
        yaw = _pose(session.env)[2]
        assert yaw == pytest.approx(math.atan2(0.0 - y_m, 3.0 - x_m), abs=1e-6)

    def test_over_split_candidate_is_skipped(self, monkeypatch):
        monkeypatch.setattr(mock_goal_nav, "MAX_WAYPOINTS", 4)
        box = WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        session = MockDualArmSession([box])
        calls: list[tuple[float, float]] = []
        real = mock_goal_nav.plan_xy_route

        def wrapped(start, goal, obstacles, radius):
            calls.append((float(goal[0]), float(goal[1])))
            route = real(start, goal, obstacles, radius)
            if len(calls) == 1 and route is not None:
                pieces = 8
                dense = []
                for index in range(1, pieces + 1):
                    scale = index / pieces
                    dense.append(
                        (
                            start[0] + (goal[0] - start[0]) * scale,
                            start[1] + (goal[1] - start[1]) * scale,
                        )
                    )
                return dense
            return route

        monkeypatch.setattr(mock_goal_nav, "plan_xy_route", wrapped)
        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["ok"] is True
        assert result["reason"] == "reached"
        assert len(calls) == 2
        arrived = (_pose(session.env)[0] / 1000.0, _pose(session.env)[1] / 1000.0)
        assert arrived == pytest.approx(calls[1], abs=1e-6)


class TestAStarStartCompleteness:
    def test_dead_end_neighbours_with_distant_exit(self):
        """Nearby free cells sit in a pocket; the real exit is >3 grid cells away but visible."""
        room = [
            WorldBox("west", (-320.0, 0.0, 200.0), (80.0, 720.0, 400.0)),
            WorldBox("north", (-60.0, 320.0, 200.0), (600.0, 80.0, 400.0)),
            WorldBox("south", (-60.0, -320.0, 200.0), (600.0, 80.0, 400.0)),
            WorldBox("east_n", (200.0, 220.0, 200.0), (80.0, 280.0, 400.0)),
            WorldBox("east_s", (200.0, -220.0, 200.0), (80.0, 280.0, 400.0)),
        ]
        radius = 0.06
        obstacles = mock_goal_nav.obstacles_from_boxes(room)
        start, goal = (0.0, 0.0), (0.0, 1.2)
        assert segment_clear(start, goal, obstacles, radius) is False
        assert segment_clear(start, (0.35, 0.0), obstacles, radius) is True
        assert math.hypot(0.35, 0.0) > mock_goal_nav.GRID_RESOLUTION_M * 3.0

        route = plan_xy_route(start, goal, obstacles, radius)
        assert route is not None
        assert route[-1] == pytest.approx(goal, abs=1e-6)

        session = MockDualArmSession(room, footprint_radius_m=radius)
        result = session.api.navigate_to_pose(0.0, 1.2, 0.0)
        assert result["ok"] is True
        assert result["goal_reached"] is True
        assert _pose(session.env)[1] == pytest.approx(1200.0, abs=1e-6)

    def test_inner_tier_keeps_the_bridge_past_the_nearest_budget(self, monkeypatch):
        """Nearest free cells are a sealed pocket. The only line of sight out is past the budget.

        The bridge is inside the first search radius and outside the nearest 64 free cells.
        Those 64 cells cannot walk to the goal, so trimming the inner tier reports no path.
        """
        radius = 0.001
        start = (0.0, 0.008)
        goal = (0.399, 0.35)
        bridge = (0.399, 0.049)
        obstacles = [
            (-1.20, -0.90, -1.02, 0.90),
            (1.40, -0.90, 1.58, 0.90),
            (-1.20, -0.90, 1.58, -0.72),
            (-1.20, 0.72, 1.58, 0.90),
            (0.329, -0.90, 0.369, 0.000),
            (0.329, 0.048, 0.369, 0.90),
            (0.430, -0.70, 0.470, 0.90),
            (0.47, 0.10, 1.30, 0.16),
            (-0.2, 0.10, 0.37, 0.16),
        ]
        assert segment_clear(start, bridge, obstacles, radius) is True
        assert segment_clear(start, goal, obstacles, radius) is False
        assert math.hypot(bridge[0] - start[0], bridge[1] - start[1]) <= mock_goal_nav._START_LINK_RADII_M[0]

        grid = mock_goal_nav._build_grid(start, goal, obstacles, radius)
        assert grid is not None
        _origin_x, _origin_y, _resolution, free = grid
        ranked = sorted(
            ((math.hypot(point[0] - start[0], point[1] - start[1]), key, point) for key, point in free.items()),
            key=lambda item: item[0],
        )
        budget = mock_goal_nav._START_LINK_BUDGET
        bridge_dist = math.hypot(bridge[0] - start[0], bridge[1] - start[1])
        nearer = [key for dist, key, _point in ranked if dist + 1e-9 < bridge_dist]
        assert len(nearer) > budget
        bridge_key = next(
            key
            for _dist, key, point in ranked
            if abs(point[0] - bridge[0]) < 1e-6 and abs(point[1] - bridge[1]) < 1e-6
        )
        assert bridge_key not in {ranked[index][1] for index in range(budget)}
        component = _free_component(free, [key for _dist, key, _point in ranked[:budget]], obstacles, radius)
        assert bridge_key not in component
        assert all(not segment_clear(free[key], goal, obstacles, radius) for key in component)
        visible = [
            key
            for dist, key, point in ranked
            if dist <= mock_goal_nav._START_LINK_RADII_M[0]
            and key not in component
            and segment_clear(start, point, obstacles, radius)
        ]
        assert visible == [bridge_key]

        tier_sizes: list[tuple[float, int]] = []
        real_links = mock_goal_nav._budgeted_start_links

        def _record_links(*args, **kwargs):
            links = real_links(*args, **kwargs)
            tier_sizes.append((float(kwargs["inner_m"]), len(links)))
            return links

        monkeypatch.setattr(mock_goal_nav, "_budgeted_start_links", _record_links)
        route = plan_xy_route(start, goal, obstacles, radius)

        assert route is not None
        assert route[-1] == pytest.approx(goal, abs=1e-6)
        assert mock_goal_nav._route_length(start, route) <= mock_goal_nav.MAX_PATH_LENGTH_M
        assert tier_sizes
        assert tier_sizes[0][0] == 0.0
        assert tier_sizes[0][1] > budget

    def test_outer_tier_keeps_the_bridge_past_the_nearest_budget(self, monkeypatch):
        """The only line of sight out of the ring sits past that ring's nearest 64 cells.

        The slit is in the 1.5–3 m band. Closer free cells fill the sealed room, so a
        nearest-64 sample never rays the bridge. The bridge is not on the free-grid
        component of those 64 cells. Sector samples or the same-ring full ray-cast
        still link it, and the route uses that outer-tier link.
        """
        radius = 0.001
        start = (0.0, 0.0)
        goal = (2.22, 0.35)
        bridge = (2.199, 0.049)
        x1 = 1.97
        obstacles = [
            (-2.50, -2.30, -2.35, 2.30),
            (-2.50, 2.15, x1 + 0.70, 2.30),
            (-2.50, -2.30, x1 + 0.70, -2.15),
            (1.85, -2.30, x1, 0.0),
            (1.85, 0.045, x1, 2.30),
            (x1, 0.50, x1 + 0.62, 2.30),
            (x1, -2.30, x1 + 0.62, -0.06),
            (x1 + 0.48, -0.06, x1 + 0.62, 0.50),
            (x1, -0.06, 2.16, 0.040),
            (x1, 0.048, 2.06, 0.50),
            (2.06, 0.070, 2.16, 0.50),
        ]
        inner_r = mock_goal_nav._START_LINK_RADII_M[0]
        outer_r = mock_goal_nav._START_LINK_RADII_M[1]
        bridge_dist = math.hypot(bridge[0] - start[0], bridge[1] - start[1])
        assert inner_r < bridge_dist <= outer_r
        assert segment_clear(start, bridge, obstacles, radius) is True
        assert segment_clear(start, goal, obstacles, radius) is False

        grid = mock_goal_nav._build_grid(start, goal, obstacles, radius)
        assert grid is not None
        _origin_x, _origin_y, _resolution, free = grid
        ring = sorted(
            (
                (math.hypot(point[0] - start[0], point[1] - start[1]), key, point)
                for key, point in free.items()
                if inner_r < math.hypot(point[0] - start[0], point[1] - start[1]) <= outer_r
            ),
            key=lambda item: item[0],
        )
        budget = mock_goal_nav._START_LINK_BUDGET
        nearer = [key for dist, key, _point in ring if dist + 1e-9 < bridge_dist]
        assert len(nearer) > budget
        bridge_key = next(
            key
            for _dist, key, point in ring
            if abs(point[0] - bridge[0]) < 1e-4 and abs(point[1] - bridge[1]) < 1e-4
        )
        nearest_keys = {item[1] for item in ring[:budget]}
        assert bridge_key not in nearest_keys
        pocket = _free_grid_component(free, [key for _dist, key, _point in ring[:budget]])
        assert bridge_key not in pocket

        tier_links: list[tuple[float, set[tuple[int, int]], str]] = []
        real_links = mock_goal_nav._budgeted_start_links
        real_fallback = mock_goal_nav._fallback_ring_links

        def _record_links(*args, **kwargs):
            links = real_links(*args, **kwargs)
            tier_links.append((float(kwargs["inner_m"]), _link_keys(links), "sample"))
            return links

        def _record_fallback(*args, **kwargs):
            links = real_fallback(*args, **kwargs)
            tier_links.append((float(kwargs["inner_m"]), _link_keys(links), "fallback"))
            return links

        monkeypatch.setattr(mock_goal_nav, "_budgeted_start_links", _record_links)
        monkeypatch.setattr(mock_goal_nav, "_fallback_ring_links", _record_fallback)
        route = plan_xy_route(start, goal, obstacles, radius)

        assert route is not None
        assert route[-1] == pytest.approx(goal, abs=1e-6)
        assert mock_goal_nav._route_length(start, route) <= mock_goal_nav.MAX_PATH_LENGTH_M
        assert tier_links[0][0] == 0.0
        assert tier_links[0][2] == "sample"
        assert bridge_key not in tier_links[0][1]
        outer_samples = [keys for inner_m, keys, kind in tier_links if inner_m == inner_r and kind == "sample"]
        outer_fallbacks = [keys for inner_m, keys, kind in tier_links if inner_m == inner_r and kind == "fallback"]
        assert outer_samples
        assert all(len(keys) <= mock_goal_nav._OUTER_LINK_CAP for keys in outer_samples)
        assert bridge_key in set().union(*outer_samples, *outer_fallbacks)

    def test_outer_tier_keeps_a_connected_bridge_past_the_nearest_budget(self, monkeypatch):
        """The ring's only line of sight shares a free-grid component with its nearest 64 cells.

        The slit is in the 1.5–3 m band and ranks past those 64. They sit in a hidden
        chamber of the same eight-neighbour component, so dropping every connected
        cell leaves the slit unlinked. The nearer-and-farther sector sample also
        misses it. The same-ring full ray-cast is what links the slit.
        """
        radius = 0.001
        start = (0.0, 0.0)
        goal = (2.70, 0.40)
        bridge = (2.399, 0.049)
        # Solid box. Openings: start room, hidden chamber, channel to one slit
        # cell, goal pocket. Specks cover the slit's horizontal neighbours.
        obstacles = [
            (-3.400, -3.400, -0.950, 3.400),
            (2.900, -3.400, 3.400, 3.400),
            (2.500, -3.400, 2.900, 0.280),
            (2.500, 0.550, 2.900, 3.400),
            (0.950, -3.400, 2.150, 0.012),
            (0.950, 0.049, 2.150, 1.950),
            (2.460, -3.400, 2.500, 0.080),
            (2.300, -3.400, 2.460, 0.040),
            (2.150, -3.400, 2.300, 0.012),
            (2.150, 0.049, 2.280, 0.080),
            (0.950, 2.200, 2.500, 3.400),
            (-0.950, -3.400, 0.950, -0.950),
            (-0.950, 0.950, -0.200, 3.400),
            (0.800, 0.950, 0.950, 1.950),
            (0.800, 2.200, 0.950, 3.400),
            (-0.200, 0.950, 0.800, 1.620),
            (-0.200, 2.200, 0.800, 3.400),
            (2.349, 0.049, 2.3494, 0.0494),
            (2.449, 0.049, 2.4494, 0.0494),
        ]
        inner_r = mock_goal_nav._START_LINK_RADII_M[0]
        outer_r = mock_goal_nav._START_LINK_RADII_M[1]
        bridge_dist = math.hypot(bridge[0] - start[0], bridge[1] - start[1])
        assert inner_r < bridge_dist <= outer_r
        assert segment_clear(start, bridge, obstacles, radius) is True
        assert segment_clear(start, goal, obstacles, radius) is False

        grid = mock_goal_nav._build_grid(start, goal, obstacles, radius)
        assert grid is not None
        _origin_x, _origin_y, _resolution, free = grid
        ring = sorted(
            (
                (math.hypot(point[0] - start[0], point[1] - start[1]), key, point)
                for key, point in free.items()
                if inner_r < math.hypot(point[0] - start[0], point[1] - start[1]) <= outer_r
            ),
            key=lambda item: item[0],
        )
        budget = mock_goal_nav._START_LINK_BUDGET
        assert len(ring) > budget
        bridge_key = next(
            key
            for _dist, key, point in ring
            if abs(point[0] - bridge[0]) < 1e-3 and abs(point[1] - bridge[1]) < 1e-3
        )
        nearest_keys = {item[1] for item in ring[:budget]}
        assert bridge_key not in nearest_keys
        assert ring[budget - 1][0] + 1e-6 < bridge_dist
        assert bridge_key in _free_grid_component(free, [key for _dist, key, _point in ring[:budget]])
        visible = [key for _dist, key, point in ring if segment_clear(start, point, obstacles, radius)]
        assert visible == [bridge_key]
        assert all(not segment_clear(start, free[key], obstacles, radius) for key in nearest_keys)

        sector = mock_goal_nav._sector_index(bridge[0] - start[0], bridge[1] - start[1])
        rest = [
            (dist, key[0], key[1])
            for dist, key, point in ring
            if key not in nearest_keys
            and mock_goal_nav._sector_index(point[0] - start[0], point[1] - start[1]) == sector
        ]
        assert len(rest) > mock_goal_nav._OUTER_PER_SECTOR
        picked = mock_goal_nav._sector_near_and_far(rest, mock_goal_nav._OUTER_PER_SECTOR)
        assert bridge_key not in {(column, row) for _dist, column, row in picked}

        tier_links: list[tuple[float, set[tuple[int, int]], str]] = []
        real_links = mock_goal_nav._budgeted_start_links
        real_fallback = mock_goal_nav._fallback_ring_links

        def _record_links(*args, **kwargs):
            links = real_links(*args, **kwargs)
            tier_links.append((float(kwargs["inner_m"]), _link_keys(links), "sample"))
            return links

        def _record_fallback(*args, **kwargs):
            links = real_fallback(*args, **kwargs)
            tier_links.append((float(kwargs["inner_m"]), _link_keys(links), "fallback"))
            return links

        monkeypatch.setattr(mock_goal_nav, "_budgeted_start_links", _record_links)
        monkeypatch.setattr(mock_goal_nav, "_fallback_ring_links", _record_fallback)
        route = plan_xy_route(start, goal, obstacles, radius)

        assert route is not None
        assert route[-1] == pytest.approx(goal, abs=1e-6)
        assert mock_goal_nav._route_length(start, route) <= mock_goal_nav.MAX_PATH_LENGTH_M
        outer_samples = [keys for inner_m, keys, kind in tier_links if inner_m == inner_r and kind == "sample"]
        outer_fallbacks = [keys for inner_m, keys, kind in tier_links if inner_m == inner_r and kind == "fallback"]
        assert outer_samples
        assert all(bridge_key not in keys for keys in outer_samples)
        assert all(len(keys) <= mock_goal_nav._OUTER_LINK_CAP for keys in outer_samples)
        assert outer_fallbacks
        assert bridge_key in outer_fallbacks[0]

    @_timeout(5)
    def test_long_wall_detour_stays_under_five_seconds(self, monkeypatch):
        """A 16 m wall blocks the straight line; the near end still leaves a short detour.

        The wall is centred at (2 m, 4 m), so it runs from about y=-4 m to y=12 m at x=2 m.
        Start (0, 0), goal (4, 0). Going around the south end is well under 20 m.
        Cost is capped by call counts, not by wall-clock time.
        """
        wall = WorldBox("wall", (2000.0, 4000.0, 200.0), (80.0, 16000.0, 400.0))
        session = MockDualArmSession([wall])
        obstacles = mock_goal_nav.obstacles_from_boxes(session.env.boxes)
        radius = session.env.footprint_radius_m
        assert segment_clear((0.0, 0.0), (4.0, 0.0), obstacles, radius) is False

        counts = {"segment_clear": 0, "start_links": 0, "link_clear": 0}
        depth = {"links": 0}
        real_clear = mock_goal_nav.segment_clear
        real_links = mock_goal_nav._budgeted_start_links

        def _clear(*args, **kwargs):
            counts["segment_clear"] += 1
            if depth["links"]:
                counts["link_clear"] += 1
            return real_clear(*args, **kwargs)

        def _links(*args, **kwargs):
            counts["start_links"] += 1
            depth["links"] += 1
            try:
                return real_links(*args, **kwargs)
            finally:
                depth["links"] -= 1

        monkeypatch.setattr(mock_goal_nav, "segment_clear", _clear)
        monkeypatch.setattr(mock_goal_nav, "_budgeted_start_links", _links)
        result = session.api.navigate_to_pose(4.0, 0.0, 0.0)

        assert result["ok"] is True
        assert result["goal_reached"] is True
        assert result["reason"] == "reached"
        assert _pose(session.env) == pytest.approx((4000.0, 0.0, 0.0), abs=1e-6)
        assert 4.0 < result["plan"]["path_length_m"] <= mock_goal_nav.MAX_PATH_LENGTH_M
        # One pass per radius, and only while the detour is still missing.
        assert 1 <= counts["start_links"] <= len(mock_goal_nav._START_LINK_RADII_M)
        # The inner disk may be fully ray-cast. Later rings stay inside the fixed
        # per-tier cap: nearest budget plus one small sample from each angle sector.
        span = int(math.ceil(mock_goal_nav._START_LINK_RADII_M[0] / mock_goal_nav.GRID_RESOLUTION_M))
        disk_cap = (2 * span + 3) ** 2
        outer_cap = mock_goal_nav._OUTER_LINK_CAP * (len(mock_goal_nav._START_LINK_RADII_M) - 1)
        assert 1 <= counts["link_clear"] <= disk_cap + outer_cap
        assert counts["segment_clear"] <= 250_000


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
        production = Path(__file__).resolve().parents[3] / "jiuwensymbiosis" / "motion" / "mock_goal_nav.py"
        assert not production.exists()
        for path in (planner, mock):
            names = _imports(path)
            assert all("genesis" not in name and "simulators" not in name for name in names)
            assert all(not name.startswith("jiuwensymbiosis.motion.mock_goal_nav") for name in names)
