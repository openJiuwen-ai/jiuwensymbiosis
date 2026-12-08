# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Goal navigation for the in-memory dual-arm mock.

World boxes are axis-aligned obstacles in the mock scene, expressed in
millimetres on the body and metres at this boundary. The robot is a disk of
``footprint_radius_m`` (default 0.35 m). A start or goal the disk cannot occupy
fails before any motion. A free route is then executed by the body's existing
``navigate_relative``, which itself does not look at obstacles.

Arrival is the pose read back from the mock. ``settled=True`` with
``stop_confirmation="measured"`` means that readback landed on the goal and no
step failed. It is not a real-robot stop measurement, and ``source`` is
``mock_scene`` rather than ``simulation_ground_truth``.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_FOOTPRINT_RADIUS_M = 0.35
POSITION_TOLERANCE_M = 0.05
YAW_TOLERANCE_RAD = 0.05
GRID_RESOLUTION_M = 0.05
_SEGMENT_STEP_M = 0.02
_SOURCE = "mock_scene"
_NEIGHBOURS = []
for _di in (-1, 0, 1):
    for _dj in (-1, 0, 1):
        if _di == 0 and _dj == 0:
            continue
        _NEIGHBOURS.append((_di, _dj))
_NEIGHBOURS = tuple(_NEIGHBOURS)


def disk_blocked(x_m: float, y_m: float, obstacles: list[tuple[float, float, float, float]], radius_m: float) -> bool:
    """True when a disk of ``radius_m`` at (x, y) intersects an axis-aligned obstacle.

    Touching the inflated boundary counts as blocked. ``obstacles`` are
    ``(xmin, ymin, xmax, ymax)`` in metres.
    """
    limit = radius_m * radius_m
    for xmin, ymin, xmax, ymax in obstacles:
        nearest_x = min(max(x_m, xmin), xmax)
        nearest_y = min(max(y_m, ymin), ymax)
        dx = x_m - nearest_x
        dy = y_m - nearest_y
        if dx * dx + dy * dy <= limit:
            return True
    return False


def segment_clear(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> bool:
    """True when every sample of the disk along the segment stays out of obstacles."""
    length = math.hypot(goal[0] - start[0], goal[1] - start[1])
    steps = max(1, int(math.ceil(length / _SEGMENT_STEP_M)))
    for index in range(steps + 1):
        scale = index / steps
        x_m = start[0] + (goal[0] - start[0]) * scale
        y_m = start[1] + (goal[1] - start[1]) * scale
        if disk_blocked(x_m, y_m, obstacles, radius_m):
            return False
    return True


def obstacles_from_boxes(boxes: list[Any]) -> list[tuple[float, float, float, float]]:
    """XY bounds of mock world boxes, converted from millimetres to metres."""
    obstacles: list[tuple[float, float, float, float]] = []
    for box in boxes:
        lo, hi = box.bounds_mm()
        obstacles.append((float(lo[0]) / 1000.0, float(lo[1]) / 1000.0, float(hi[0]) / 1000.0, float(hi[1]) / 1000.0))
    return obstacles


def navigate_to_pose(
    env: Any,
    x_m: float,
    y_m: float,
    yaw_rad: float,
) -> dict[str, Any]:
    """Plan around mock boxes and follow the route with ``navigate_relative``."""
    radius_m = _radius(env)
    try:
        goal_x = _finite_number(x_m, "x_m")
        goal_y = _finite_number(y_m, "y_m")
        goal_yaw = _finite_number(yaw_rad, "yaw_rad")
        _finite_number(radius_m, "footprint_radius_m")
    except ValueError as exc:
        logger.debug("mock goal nav rejected the request: %s", exc)
        return _finish(env, ok=False, reached=False, settled=False, reason="invalid_goal", plan=_empty_plan(radius_m))
    if radius_m < 0.0:
        return _finish(env, ok=False, reached=False, settled=False, reason="invalid_goal", plan=_empty_plan(radius_m))

    obstacles = obstacles_from_boxes(list(getattr(env, "boxes", [])))
    start_x, start_y, _start_yaw = _read_pose(env)
    start = (start_x, start_y)
    goal = (goal_x, goal_y)
    if disk_blocked(start_x, start_y, obstacles, radius_m):
        return _blocked(env, "start_blocked", radius_m, goal_x, goal_y, goal_yaw)
    if disk_blocked(goal_x, goal_y, obstacles, radius_m):
        return _blocked(env, "goal_blocked", radius_m, goal_x, goal_y, goal_yaw)

    waypoints = plan_xy_route(start, goal, obstacles, radius_m)
    if waypoints is None:
        return _blocked(env, "no_path", radius_m, goal_x, goal_y, goal_yaw)

    plan = _empty_plan(radius_m, waypoints=waypoints, goal=(goal_x, goal_y, goal_yaw))
    for waypoint in waypoints:
        if not _drive_toward(env, waypoint):
            return _interrupted(env, "navigate_relative_failed", plan, goal_x, goal_y, goal_yaw)
        pose_x, pose_y, _pose_yaw = _read_pose(env)
        if math.hypot(pose_x - waypoint[0], pose_y - waypoint[1]) > POSITION_TOLERANCE_M:
            return _interrupted(env, "waypoint_error", plan, goal_x, goal_y, goal_yaw)

    _pose_x, _pose_y, pose_yaw = _read_pose(env)
    if not _drive_toward(env, None, dyaw_rad=_wrap(goal_yaw - pose_yaw)):
        return _interrupted(env, "navigate_relative_failed", plan, goal_x, goal_y, goal_yaw)
    return _scored(env, plan, goal_x, goal_y, goal_yaw)


def navigate_to_entity(env: Any, entity_id: str, stand_off_m: float = 0.4) -> dict[str, Any]:
    """Stop outside one named box, facing its centre. Does not grasp or retry."""
    radius_m = _radius(env)
    if not isinstance(entity_id, str) or not entity_id.strip():
        return _finish(env, ok=False, reached=False, settled=False, reason="unknown_entity", plan=_empty_plan(radius_m))
    try:
        stand_off = _finite_number(stand_off_m, "stand_off_m")
    except ValueError:
        return _finish(
            env, ok=False, reached=False, settled=False, reason="invalid_stand_off", plan=_empty_plan(radius_m)
        )
    if stand_off < 0.0:
        return _finish(
            env, ok=False, reached=False, settled=False, reason="invalid_stand_off", plan=_empty_plan(radius_m)
        )

    boxes = list(getattr(env, "boxes", []))
    chosen = _box_named(boxes, entity_id)
    if chosen is None:
        return _finish(env, ok=False, reached=False, settled=False, reason="unknown_entity", plan=_empty_plan(radius_m))

    obstacles = obstacles_from_boxes(boxes)
    start_x, start_y, _start_yaw = _read_pose(env)
    if disk_blocked(start_x, start_y, obstacles, radius_m):
        return _blocked(env, "start_blocked", radius_m, start_x, start_y, 0.0)

    best: tuple[float, tuple[float, float, float]] | None = None
    for candidate in _stand_off_candidates(chosen, radius_m, stand_off):
        cand_x, cand_y, cand_yaw = candidate
        if disk_blocked(cand_x, cand_y, obstacles, radius_m):
            continue
        route = plan_xy_route((start_x, start_y), (cand_x, cand_y), obstacles, radius_m)
        if route is None:
            continue
        length = _route_length((start_x, start_y), route)
        if best is None or length < best[0]:
            best = (length, candidate)
    if best is None:
        return _finish(env, ok=False, reached=False, settled=False, reason="no_stand_off", plan=_empty_plan(radius_m))

    goal_x, goal_y, goal_yaw = best[1]
    result = navigate_to_pose(env, goal_x, goal_y, goal_yaw)
    plan = result.get("plan")
    if isinstance(plan, dict):
        result["plan"] = {**plan, "entity_id": chosen.name, "stand_off_m": stand_off}
    return result


def plan_xy_route(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> list[tuple[float, float]] | None:
    """Waypoints from just after ``start`` through ``goal``, or None when no route exists.

    The caller has already rejected a blocked start or goal. A clear straight
    segment is returned as a single waypoint so an empty scene does not grid-search.
    """
    if segment_clear(start, goal, obstacles, radius_m):
        if math.hypot(goal[0] - start[0], goal[1] - start[1]) <= 1e-9:
            return []
        return [goal]

    grid = _build_grid(start, goal, obstacles, radius_m)
    if grid is None:
        return None
    xmin, ymin, resolution, free = grid
    came = _astar(start, goal, obstacles, radius_m, free, xmin, ymin, resolution)
    if came is None:
        return None
    points = _reconstruct(came, start, goal, free, xmin, ymin, resolution)
    return _shortcut(points, obstacles, radius_m)


def _radius(env: Any) -> float:
    value = getattr(env, "footprint_radius_m", DEFAULT_FOOTPRINT_RADIUS_M)
    try:
        return float(value)
    except (TypeError, ValueError):
        return DEFAULT_FOOTPRINT_RADIUS_M


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _read_pose(env: Any) -> tuple[float, float, float]:
    """Mock observation pose: x and y are millimetres, yaw is radians."""
    observed = env.get_observation()
    pose = observed.pose if hasattr(observed, "pose") else observed["pose"]
    return float(pose["x"]) / 1000.0, float(pose["y"]) / 1000.0, float(pose["yaw"])


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _box_named(boxes: list[Any], entity_id: str) -> Any | None:
    key = entity_id.strip().casefold()
    for box in boxes:
        if str(getattr(box, "name", "")).casefold() == key:
            return box
    return None


def _stand_off_candidates(box: Any, radius_m: float, stand_off_m: float) -> list[tuple[float, float, float]]:
    """Points one footprint plus ``stand_off_m`` outside the box, facing its centre."""
    lo, hi = box.bounds_mm()
    xmin, ymin = float(lo[0]) / 1000.0, float(lo[1]) / 1000.0
    xmax, ymax = float(hi[0]) / 1000.0, float(hi[1]) / 1000.0
    centre_x = (xmin + xmax) / 2.0
    centre_y = (ymin + ymax) / 2.0
    clear = radius_m + stand_off_m
    candidates: list[tuple[float, float, float]] = []
    for x_m in _samples(xmin, xmax):
        candidates.append((x_m, ymin - clear, 0.0))
        candidates.append((x_m, ymax + clear, 0.0))
    for y_m in _samples(ymin, ymax):
        candidates.append((xmin - clear, y_m, 0.0))
        candidates.append((xmax + clear, y_m, 0.0))
    facing: list[tuple[float, float, float]] = []
    for x_m, y_m, _yaw in candidates:
        facing.append((x_m, y_m, math.atan2(centre_y - y_m, centre_x - x_m)))
    return facing


def _samples(low: float, high: float, step_m: float = 0.25) -> list[float]:
    if high < low:
        low, high = high, low
    count = max(1, int(math.ceil((high - low) / step_m)))
    return [low + (high - low) * index / count for index in range(count + 1)]


def _route_length(start: tuple[float, float], waypoints: list[tuple[float, float]]) -> float:
    length = 0.0
    previous = start
    for waypoint in waypoints:
        length += math.hypot(waypoint[0] - previous[0], waypoint[1] - previous[1])
        previous = waypoint
    return length


def _build_grid(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> tuple[float, float, float, dict[tuple[int, int], tuple[float, float]]] | None:
    xs = [start[0], goal[0]]
    ys = [start[1], goal[1]]
    for xmin, ymin, xmax, ymax in obstacles:
        xs.extend((xmin, xmax))
        ys.extend((ymin, ymax))
    pad = radius_m + 0.75
    origin_x = min(xs) - pad
    origin_y = min(ys) - pad
    width = max(xs) + pad - origin_x
    height = max(ys) + pad - origin_y
    resolution = GRID_RESOLUTION_M
    columns = int(math.ceil(width / resolution)) + 1
    rows = int(math.ceil(height / resolution)) + 1
    if columns * rows > 250_000:
        logger.debug("mock goal nav grid is too large (%s x %s)", columns, rows)
        return None
    free: dict[tuple[int, int], tuple[float, float]] = {}
    for column in range(columns):
        for row in range(rows):
            point = (origin_x + column * resolution, origin_y + row * resolution)
            if not disk_blocked(point[0], point[1], obstacles, radius_m):
                free[(column, row)] = point
    return origin_x, origin_y, resolution, free


def _astar(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
    free: dict[tuple[int, int], tuple[float, float]],
    origin_x: float,
    origin_y: float,
    resolution: float,
) -> dict[tuple[Any, ...], tuple[Any, ...] | None] | None:
    del origin_x, origin_y, resolution  # cell keys already map to world points
    start_node: tuple[Any, ...] = ("s",)
    goal_node: tuple[Any, ...] = ("t",)
    came: dict[tuple[Any, ...], tuple[Any, ...] | None] = {start_node: None}
    cost = {start_node: 0.0}
    counter = 0
    queue: list[tuple[float, float, int, tuple[Any, ...]]] = [
        (math.hypot(goal[0] - start[0], goal[1] - start[1]), 0.0, counter, start_node)
    ]
    while queue:
        _priority, spent, _order, node = heapq.heappop(queue)
        if spent > cost.get(node, math.inf) + 1e-9:
            continue
        if node == goal_node:
            return came
        for neighbour, step_cost in _expand(node, start, goal, obstacles, radius_m, free):
            updated = spent + step_cost
            if updated + 1e-9 < cost.get(neighbour, math.inf):
                cost[neighbour] = updated
                came[neighbour] = node
                counter += 1
                point = _node_point(neighbour, start, goal, free)
                heuristic = math.hypot(goal[0] - point[0], goal[1] - point[1])
                heapq.heappush(queue, (updated + heuristic, updated, counter, neighbour))
    return None


def _expand(
    node: tuple[Any, ...],
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
    free: dict[tuple[int, int], tuple[float, float]],
):
    point = _node_point(node, start, goal, free)
    if node[0] == "s":
        yield from _links_from_point(point, goal, obstacles, radius_m, free, max_distance=GRID_RESOLUTION_M * 3.0)
        return
    column, row = int(node[1]), int(node[2])
    for d_column, d_row in _NEIGHBOURS:
        key = (column + d_column, row + d_row)
        neighbour_point = free.get(key)
        if neighbour_point is None:
            continue
        if segment_clear(point, neighbour_point, obstacles, radius_m):
            yield ("c", key[0], key[1]), math.hypot(neighbour_point[0] - point[0], neighbour_point[1] - point[1])
    if segment_clear(point, goal, obstacles, radius_m):
        yield ("t",), math.hypot(goal[0] - point[0], goal[1] - point[1])


def _links_from_point(
    point: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
    free: dict[tuple[int, int], tuple[float, float]],
    *,
    max_distance: float,
):
    linked = False
    for key, cell in free.items():
        distance = math.hypot(cell[0] - point[0], cell[1] - point[1])
        if distance > max_distance:
            continue
        if segment_clear(point, cell, obstacles, radius_m):
            linked = True
            yield ("c", key[0], key[1]), distance
    if linked:
        return
    for key, cell in free.items():
        if segment_clear(point, cell, obstacles, radius_m):
            yield ("c", key[0], key[1]), math.hypot(cell[0] - point[0], cell[1] - point[1])


def _node_point(
    node: tuple[Any, ...],
    start: tuple[float, float],
    goal: tuple[float, float],
    free: dict[tuple[int, int], tuple[float, float]],
) -> tuple[float, float]:
    if node[0] == "s":
        return start
    if node[0] == "t":
        return goal
    return free[(int(node[1]), int(node[2]))]


def _reconstruct(
    came: dict[tuple[Any, ...], tuple[Any, ...] | None],
    start: tuple[float, float],
    goal: tuple[float, float],
    free: dict[tuple[int, int], tuple[float, float]],
    origin_x: float,
    origin_y: float,
    resolution: float,
) -> list[tuple[float, float]]:
    del origin_x, origin_y, resolution
    node: tuple[Any, ...] | None = ("t",)
    chain: list[tuple[Any, ...]] = []
    while node is not None:
        chain.append(node)
        node = came[node]
    chain.reverse()
    return [_node_point(item, start, goal, free) for item in chain]


def _shortcut(
    points: list[tuple[float, float]],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> list[tuple[float, float]]:
    if len(points) < 2:
        return []
    kept: list[tuple[float, float]] = []
    index = 0
    last = len(points) - 1
    while index < last:
        jump = last
        while jump > index + 1 and not segment_clear(points[index], points[jump], obstacles, radius_m):
            jump -= 1
        kept.append(points[jump])
        index = jump
    return kept


def _drive_toward(env: Any, waypoint: tuple[float, float] | None, dyaw_rad: float = 0.0) -> bool:
    if waypoint is None:
        forward, left = 0.0, 0.0
    else:
        pose_x, pose_y, pose_yaw = _read_pose(env)
        dx_m = waypoint[0] - pose_x
        dy_m = waypoint[1] - pose_y
        cosine, sine = math.cos(pose_yaw), math.sin(pose_yaw)
        forward = cosine * dx_m + sine * dy_m
        left = -sine * dx_m + cosine * dy_m
    try:
        result = env.navigate_relative(forward, left, dyaw_rad)
    except Exception as exc:
        logger.debug("mock navigate_relative failed: %s", exc)
        return False
    return isinstance(result, dict) and result.get("ok") is True


def _empty_plan(
    radius_m: float,
    waypoints: list[tuple[float, float]] | None = None,
    goal: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    return {
        "waypoints": [[point[0], point[1]] for point in (waypoints or [])],
        "goal": [goal[0], goal[1], goal[2]] if goal is not None else None,
        "footprint_radius_m": radius_m,
        "position_tolerance_m": POSITION_TOLERANCE_M,
        "yaw_tolerance_rad": YAW_TOLERANCE_RAD,
    }


def _snapshot(env: Any) -> dict[str, float]:
    pose_x, pose_y, pose_yaw = _read_pose(env)
    return {"x_m": pose_x, "y_m": pose_y, "yaw_rad": pose_yaw}


def _finish(
    env: Any,
    *,
    ok: bool,
    reached: bool,
    settled: bool,
    reason: str,
    plan: dict[str, Any],
    position_error_m: float | None = None,
    yaw_error_rad: float | None = None,
) -> dict[str, Any]:
    outcome: dict[str, Any] = {
        "ok": ok,
        "goal_reached": reached,
        "settled": settled,
        "stop_confirmation": "measured" if settled else "unknown",
        "reason": reason,
        "plan": plan,
        "source": _SOURCE,
        "final_state": _snapshot(env),
    }
    if position_error_m is not None:
        outcome["position_error_m"] = position_error_m
    if yaw_error_rad is not None:
        outcome["yaw_error_rad"] = yaw_error_rad
    return outcome


def _blocked(
    env: Any,
    reason: str,
    radius_m: float,
    goal_x: float,
    goal_y: float,
    goal_yaw: float,
) -> dict[str, Any]:
    logger.debug("mock goal nav stopped before moving: %s", reason)
    return _finish(
        env,
        ok=False,
        reached=False,
        settled=False,
        reason=reason,
        plan=_empty_plan(radius_m, goal=(goal_x, goal_y, goal_yaw)),
    )


def _interrupted(
    env: Any,
    reason: str,
    plan: dict[str, Any],
    goal_x: float,
    goal_y: float,
    goal_yaw: float,
) -> dict[str, Any]:
    pose_x, pose_y, pose_yaw = _read_pose(env)
    return _finish(
        env,
        ok=False,
        reached=False,
        settled=False,
        reason=reason,
        plan=plan,
        position_error_m=math.hypot(pose_x - goal_x, pose_y - goal_y),
        yaw_error_rad=_wrap(goal_yaw - pose_yaw),
    )


def _scored(
    env: Any,
    plan: dict[str, Any],
    goal_x: float,
    goal_y: float,
    goal_yaw: float,
) -> dict[str, Any]:
    pose_x, pose_y, pose_yaw = _read_pose(env)
    position_error = math.hypot(pose_x - goal_x, pose_y - goal_y)
    yaw_error = _wrap(goal_yaw - pose_yaw)
    reached = position_error <= POSITION_TOLERANCE_M and abs(yaw_error) <= YAW_TOLERANCE_RAD
    # The mock applies the command in memory and the pose above is that readback.
    # settled stays false when the readback missed the goal.
    settled = reached
    return _finish(
        env,
        ok=reached and settled,
        reached=reached,
        settled=settled,
        reason="reached" if reached and settled else "goal_not_reached",
        plan=plan,
        position_error_m=position_error,
        yaw_error_rad=yaw_error,
    )
