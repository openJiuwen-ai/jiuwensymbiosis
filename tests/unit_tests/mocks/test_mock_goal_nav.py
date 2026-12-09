# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Offline mock dual-arm goal navigation. Genesis is not imported."""

from __future__ import annotations

import ast
import math
import time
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

    def test_long_wall_detour_stays_under_five_seconds(self):
        """A 16 m wall blocks the straight line; the near end still leaves a short detour.

        The wall is centred at (2 m, 4 m), so it runs from about y=-4 m to y=12 m at x=2 m.
        Start (0, 0), goal (4, 0). Going around the south end is well under 20 m.
        """
        wall = WorldBox("wall", (2000.0, 4000.0, 200.0), (80.0, 16000.0, 400.0))
        session = MockDualArmSession([wall])
        obstacles = mock_goal_nav.obstacles_from_boxes(session.env.boxes)
        radius = session.env.footprint_radius_m
        assert segment_clear((0.0, 0.0), (4.0, 0.0), obstacles, radius) is False

        started = time.perf_counter()
        result = session.api.navigate_to_pose(4.0, 0.0, 0.0)
        elapsed = time.perf_counter() - started

        assert result["ok"] is True
        assert result["goal_reached"] is True
        assert result["reason"] == "reached"
        assert _pose(session.env) == pytest.approx((4000.0, 0.0, 0.0), abs=1e-6)
        assert 4.0 < result["plan"]["path_length_m"] <= mock_goal_nav.MAX_PATH_LENGTH_M
        assert elapsed < 5.0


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
