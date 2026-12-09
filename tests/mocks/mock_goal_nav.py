# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Offline dual-arm mock goal navigation. Not a production ``motion/`` algorithm.

The planner takes an explicit obstacle list, footprint radius and step length. The
wrappers below read those from ``MockDualArmEnv`` (``boxes``, ``footprint_radius_m``);
they are not ``BaseRobotEnv`` members. Obstacles are axis-aligned XY boxes: height is
ignored. Arrival is the in-memory pose. ``source`` is ``mock_scene``. A successful
``navigate_relative`` has already stopped the mock body, so ``settled`` is independent
of ``goal_reached``. ``stop_confirmation="measured"`` here means that stationary
readback, not a real-robot or Genesis wheel-odometry stop measurement.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

# Same default as ``TargetApproachTuning.body_radius_m`` on this mock body.
DEFAULT_FOOTPRINT_RADIUS_M = 0.55
POSITION_TOLERANCE_M = 0.05
YAW_TOLERANCE_RAD = 0.05
GRID_RESOLUTION_M = 0.05
_SEGMENT_STEP_M = 0.02
_SOURCE = "mock_scene"
MAX_GOAL_DISTANCE_M = 20.0
MAX_PATH_LENGTH_M = 20.0
MAX_WAYPOINTS = 64
EXECUTION_STEP_M = 0.6
MIN_STAND_OFF_M = 0.1
MAX_STAND_OFF_M = 2.0
MAX_GRID_CELLS = 250_000
MAX_SEGMENT_SAMPLES = 2048
# Start visibility grows by radius. The inner tier keeps every visible cell.
# Each later ring ray-casts the nearest `_START_LINK_BUDGET` free cells, then
# up to `_OUTER_PER_SECTOR` cells in each of `_OUTER_SECTORS` equal angle bins
# from the rest of that ring: the nearer half of the per-sector budget and the
# farther half. There is no connectivity filter. That sample is at most
# `_OUTER_LINK_CAP` segment checks. If it does not produce a route that passes
# the execution gate, the same ring ray-casts every remaining free cell before
# the radius grows. Cells are not retried on a larger ring. The goal link is
# not part of the budget.
_START_LINK_RADII_M = (1.5, 3.0, 6.0, 12.0, 20.0)
_START_LINK_BUDGET = 64
_OUTER_SECTORS = 16
_OUTER_PER_SECTOR = 4
_OUTER_LINK_CAP = _START_LINK_BUDGET + _OUTER_SECTORS * _OUTER_PER_SECTOR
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
    if length > MAX_PATH_LENGTH_M + 1e-9:
        return False
    steps = max(1, int(math.ceil(length / _SEGMENT_STEP_M)))
    if steps > MAX_SEGMENT_SAMPLES:
        return False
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
    *,
    footprint_radius_m: float | None = None,
    route: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Plan around mock boxes and follow the route with ``navigate_relative``.

    ``route`` is an already planned polyline from the current pose through the
    goal. Passing it skips a second search. The length and waypoint gates still run.
    """
    try:
        radius_m = _footprint(env, footprint_radius_m)
        goal_x = _finite_number(x_m, "x_m")
        goal_y = _finite_number(y_m, "y_m")
        goal_yaw = _finite_number(yaw_rad, "yaw_rad")
    except ValueError as exc:
        logger.debug("mock goal nav rejected the request: %s", exc)
        return _finish(
            env,
            ok=False,
            reached=False,
            settled=False,
            reason="invalid_goal",
            plan=_empty_plan(DEFAULT_FOOTPRINT_RADIUS_M),
        )

    obstacles = obstacles_from_boxes(list(getattr(env, "boxes", [])))
    start_x, start_y, _start_yaw = _read_pose(env)
    start = (start_x, start_y)
    goal = (goal_x, goal_y)
    if math.hypot(goal_x - start_x, goal_y - start_y) > MAX_GOAL_DISTANCE_M:
        return _blocked(env, "goal_too_far", radius_m, goal_x, goal_y, goal_yaw)
    if disk_blocked(start_x, start_y, obstacles, radius_m):
        return _blocked(env, "start_blocked", radius_m, goal_x, goal_y, goal_yaw)
    if disk_blocked(goal_x, goal_y, obstacles, radius_m):
        return _blocked(env, "goal_blocked", radius_m, goal_x, goal_y, goal_yaw)

    if route is None:
        planned = plan_xy_route(start, goal, obstacles, radius_m)
        if planned is None:
            return _blocked(env, "no_path", radius_m, goal_x, goal_y, goal_yaw)
    else:
        planned = list(route)
    reason, length, waypoints = _execution_gate(start, planned)
    if reason is not None:
        return _blocked(env, reason, radius_m, goal_x, goal_y, goal_yaw)

    plan = _empty_plan(radius_m, waypoints=waypoints, goal=(goal_x, goal_y, goal_yaw), path_length_m=length)
    for waypoint in waypoints:
        if not _drive_toward(env, waypoint):
            return _interrupted(env, "navigate_relative_failed", plan, goal_x, goal_y, goal_yaw, settled=False)
        pose_x, pose_y, _pose_yaw = _read_pose(env)
        if math.hypot(pose_x - waypoint[0], pose_y - waypoint[1]) > POSITION_TOLERANCE_M:
            return _interrupted(env, "waypoint_error", plan, goal_x, goal_y, goal_yaw, settled=True)

    _pose_x, _pose_y, pose_yaw = _read_pose(env)
    if not _drive_toward(env, None, dyaw_rad=_wrap(goal_yaw - pose_yaw)):
        return _interrupted(env, "navigate_relative_failed", plan, goal_x, goal_y, goal_yaw, settled=False)
    return _scored(env, plan, goal_x, goal_y, goal_yaw)


def navigate_to_entity(
    env: Any, entity_id: str, stand_off_m: float = 0.4, *, footprint_radius_m: float | None = None
) -> dict[str, Any]:
    """Stop outside one registered box, facing its centre. Does not grasp or retry.

    ``entity_id`` is ``WorldBox.entity_id`` (defaults to ``name``). It is not a
    case-folded display name and not a Genesis ``sim_list_entities`` id.
    ``stand_off_m`` is clearance from the box XY bounds to the footprint, in
    ``[0.1, 2]`` metres; ``0`` is invalid, not "touch the object".
    """
    try:
        radius_m = _footprint(env, footprint_radius_m)
    except ValueError as exc:
        logger.debug("mock goal nav rejected the request: %s", exc)
        return _finish(
            env,
            ok=False,
            reached=False,
            settled=False,
            reason="invalid_goal",
            plan=_empty_plan(DEFAULT_FOOTPRINT_RADIUS_M),
        )
    if not isinstance(entity_id, str) or not entity_id.strip():
        return _finish(env, ok=False, reached=False, settled=False, reason="unknown_entity", plan=_empty_plan(radius_m))
    try:
        stand_off = _finite_number(stand_off_m, "stand_off_m")
    except ValueError:
        return _finish(
            env, ok=False, reached=False, settled=False, reason="invalid_stand_off", plan=_empty_plan(radius_m)
        )
    if not MIN_STAND_OFF_M <= stand_off <= MAX_STAND_OFF_M:
        return _finish(
            env, ok=False, reached=False, settled=False, reason="invalid_stand_off", plan=_empty_plan(radius_m)
        )

    boxes = list(getattr(env, "boxes", []))
    chosen = _box_for_entity(boxes, entity_id)
    if chosen is None:
        return _finish(env, ok=False, reached=False, settled=False, reason="unknown_entity", plan=_empty_plan(radius_m))

    obstacles = obstacles_from_boxes(boxes)
    start_x, start_y, _start_yaw = _read_pose(env)
    if disk_blocked(start_x, start_y, obstacles, radius_m):
        return _blocked(env, "start_blocked", radius_m, start_x, start_y, 0.0)

    start = (start_x, start_y)
    ranked = [
        (math.hypot(cand_x - start_x, cand_y - start_y), (cand_x, cand_y, cand_yaw))
        for cand_x, cand_y, cand_yaw in _stand_off_candidates(chosen, radius_m, stand_off)
    ]
    ranked.sort(key=lambda item: item[0])

    best_length: float | None = None
    best_route: list[tuple[float, float]] | None = None
    best_candidate: tuple[float, float, float] | None = None
    for straight, candidate in ranked:
        # Straight distance is a lower bound on path length.
        if best_length is not None and straight + 1e-9 >= best_length:
            break
        cand_x, cand_y, _cand_yaw = candidate
        if disk_blocked(cand_x, cand_y, obstacles, radius_m):
            continue
        if straight > MAX_GOAL_DISTANCE_M:
            break
        route = plan_xy_route(start, (cand_x, cand_y), obstacles, radius_m)
        if route is None:
            continue
        reason, length, _split = _execution_gate(start, route)
        if reason is not None:
            continue
        if best_length is None or length < best_length:
            best_length = length
            best_route = route
            best_candidate = candidate
    if best_candidate is None or best_route is None:
        return _finish(env, ok=False, reached=False, settled=False, reason="no_stand_off", plan=_empty_plan(radius_m))

    goal_x, goal_y, goal_yaw = best_candidate
    result = navigate_to_pose(env, goal_x, goal_y, goal_yaw, footprint_radius_m=radius_m, route=best_route)
    plan = result.get("plan")
    if isinstance(plan, dict):
        ident = str(getattr(chosen, "entity_id", "") or chosen.name)
        result["plan"] = {**plan, "entity_id": ident, "stand_off_m": stand_off}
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
    The first radius keeps every visible free cell. Each later ring keeps the
    nearest budget plus a nearer-and-farther sample in every angle bin. If that
    sample does not produce a route that passes the length and waypoint gates,
    the same ring is ray-cast in full before the next radius. A route that still
    fails those gates does not stop the search: a larger radius can replace it,
    and the last rejected route is returned when every tier fails. Grid cells
    still expand to their eight neighbours.
    """
    if segment_clear(start, goal, obstacles, radius_m):
        if math.hypot(goal[0] - start[0], goal[1] - start[1]) <= 1e-9:
            return []
        return [goal]

    grid = _build_grid(start, goal, obstacles, radius_m)
    if grid is None:
        return None
    xmin, ymin, resolution, free = grid
    checked: set[tuple[int, int]] = set()
    start_links: list[tuple[tuple[Any, ...], float]] = []
    inner_m = 0.0
    rejected: list[tuple[float, float]] | None = None
    for reach_m in _START_LINK_RADII_M:
        start_links.extend(
            _budgeted_start_links(
                start,
                obstacles,
                radius_m,
                free,
                xmin,
                ymin,
                resolution,
                inner_m=inner_m,
                reach_m=reach_m,
                checked=checked,
            )
        )
        route, reason = _linked_route(start, goal, obstacles, radius_m, free, xmin, ymin, resolution, start_links)
        if route is not None and reason is None:
            return route
        if route is not None:
            rejected = route
        # A cell left out of this ring is not inside a larger ring, so the full
        # ray-cast has to happen here. The inner disk is already complete.
        if inner_m > 0.0:
            extra = _fallback_ring_links(
                start,
                obstacles,
                radius_m,
                free,
                xmin,
                ymin,
                resolution,
                inner_m=inner_m,
                reach_m=reach_m,
                checked=checked,
            )
            if extra:
                start_links.extend(extra)
                route, reason = _linked_route(
                    start, goal, obstacles, radius_m, free, xmin, ymin, resolution, start_links
                )
                if route is not None and reason is None:
                    return route
                if route is not None:
                    rejected = route
        inner_m = reach_m
    return rejected


def _linked_route(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
    free: dict[tuple[int, int], tuple[float, float]],
    origin_x: float,
    origin_y: float,
    resolution: float,
    start_links: list[tuple[tuple[Any, ...], float]],
) -> tuple[list[tuple[float, float]] | None, str | None]:
    """Search ``start_links`` and run the execution gate.

    ``(None, None)`` means the search found nothing. A route with a reason failed
    the length or waypoint gate and must not be driven as-is.
    """
    came = _astar(start, goal, obstacles, radius_m, free, origin_x, origin_y, resolution, start_links)
    if came is None:
        return None, None
    points = _reconstruct(came, start, goal, free, origin_x, origin_y, resolution)
    route = _shortcut(points, obstacles, radius_m)
    reason, _length, _split = _execution_gate(start, route)
    return route, reason


def _footprint(env: Any, footprint_radius_m: float | None = None) -> float:
    if footprint_radius_m is not None:
        raw = footprint_radius_m
    elif hasattr(env, "footprint_radius_m"):
        raw = env.footprint_radius_m
    else:
        raw = DEFAULT_FOOTPRINT_RADIUS_M
    value = _finite_number(raw, "footprint_radius_m")
    if value <= 0.0:
        raise ValueError("footprint_radius_m must be > 0")
    return value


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


def _box_for_entity(boxes: list[Any], entity_id: str) -> Any | None:
    key = entity_id.strip()
    for box in boxes:
        ident = str(getattr(box, "entity_id", "") or "").strip()
        if ident == key:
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


def _execution_gate(
    start: tuple[float, float],
    route: list[tuple[float, float]],
) -> tuple[str | None, float, list[tuple[float, float]]]:
    """Shared length and waypoint gate used while choosing a candidate and while driving it."""
    length = _route_length(start, route)
    if length > MAX_PATH_LENGTH_M:
        return "path_too_long", length, []
    split = _split_steps(start, route, EXECUTION_STEP_M)
    if len(split) > MAX_WAYPOINTS:
        return "path_too_complex", length, split
    return None, length, split


def _route_length(start: tuple[float, float], waypoints: list[tuple[float, float]]) -> float:
    length = 0.0
    previous = start
    for waypoint in waypoints:
        length += math.hypot(waypoint[0] - previous[0], waypoint[1] - previous[1])
        previous = waypoint
    return length


def _split_steps(
    start: tuple[float, float],
    waypoints: list[tuple[float, float]],
    max_step_m: float,
) -> list[tuple[float, float]]:
    """Split a geometric path into legs that fit experimental base step limits."""
    split: list[tuple[float, float]] = []
    previous = start
    for waypoint in waypoints:
        distance = math.hypot(waypoint[0] - previous[0], waypoint[1] - previous[1])
        if distance <= 1e-9:
            previous = waypoint
            continue
        count = max(1, int(math.ceil(distance / max_step_m)))
        for index in range(1, count + 1):
            scale = index / count
            split.append(
                (
                    previous[0] + (waypoint[0] - previous[0]) * scale,
                    previous[1] + (waypoint[1] - previous[1]) * scale,
                )
            )
        previous = waypoint
    return split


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
    if columns * rows > MAX_GRID_CELLS:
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
    start_links: list[tuple[tuple[Any, ...], float]],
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
        for neighbour, step_cost in _expand(node, start, goal, obstacles, radius_m, free, start_links):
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
    start_links: list[tuple[tuple[Any, ...], float]],
):
    point = _node_point(node, start, goal, free)
    if node[0] == "s":
        if segment_clear(point, goal, obstacles, radius_m):
            yield ("t",), math.hypot(goal[0] - point[0], goal[1] - point[1])
        yield from start_links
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


def _sector_index(dx: float, dy: float) -> int:
    """Equal-angle bin in ``[0, _OUTER_SECTORS)``. ``atan2(0, 0)`` stays in bin 0."""
    if dx == 0.0 and dy == 0.0:
        return 0
    index = int(math.floor((math.atan2(dy, dx) + math.pi) / (2.0 * math.pi) * _OUTER_SECTORS))
    if index >= _OUTER_SECTORS:
        return _OUTER_SECTORS - 1
    if index < 0:
        return 0
    return index


def _emit_start_links(
    point: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
    free: dict[tuple[int, int], tuple[float, float]],
    chosen: list[tuple[float, int, int]],
    checked: set[tuple[int, int]],
) -> list[tuple[tuple[Any, ...], float]]:
    """Ray-cast ``chosen`` nearest-first. Every cast cell is marked checked."""
    links: list[tuple[tuple[Any, ...], float]] = []
    for dist, column, row in sorted(chosen, key=lambda item: item[0]):
        checked.add((column, row))
        cell = free[(column, row)]
        if segment_clear(point, cell, obstacles, radius_m):
            links.append((("c", column, row), dist))
    return links


def _keep_nearest(dist: float, column: int, row: int, heap: list[tuple[float, int, int]], limit: int) -> None:
    """Max-heap of the ``limit`` nearest ``(dist, column, row)`` items, stored as ``-dist``."""
    if len(heap) < limit:
        heapq.heappush(heap, (-dist, column, row))
    elif dist < -heap[0][0]:
        heapq.heapreplace(heap, (-dist, column, row))


def _sector_near_and_far(sector: list[tuple[float, int, int]], limit: int) -> list[tuple[float, int, int]]:
    """Up to ``limit`` cells: the nearer half and the farther half, each cell once.

    A short sector is returned whole. ``limit`` of 4 keeps the nearest 2 and the
    farthest 2 when the sector is longer than that.
    """
    if limit <= 0 or not sector:
        return []
    ordered = sorted(sector, key=lambda item: item[0])
    if len(ordered) <= limit:
        return ordered
    near_count = limit // 2
    far_count = limit - near_count
    chosen = list(ordered[:near_count])
    chosen_keys = {(column, row) for _dist, column, row in chosen}
    for item in ordered[-far_count:]:
        key = (item[1], item[2])
        if key not in chosen_keys:
            chosen.append(item)
            chosen_keys.add(key)
    return chosen


def _budgeted_start_links(
    point: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
    free: dict[tuple[int, int], tuple[float, float]],
    origin_x: float,
    origin_y: float,
    resolution: float,
    *,
    inner_m: float,
    reach_m: float,
    checked: set[tuple[int, int]],
) -> list[tuple[tuple[Any, ...], float]]:
    """Visible free cells in ``(inner_m, reach_m]``, nearest first.

    The inner tier (``inner_m == 0``) keeps every visible cell. An outer ring
    ray-casts at most ``_OUTER_LINK_CAP`` cells: the nearest ``_START_LINK_BUDGET``,
    then up to ``_OUTER_PER_SECTOR`` cells in each of ``_OUTER_SECTORS`` angle bins
    drawn from every other cell in the ring. Each bin keeps its nearer half and
    its farther half (2 and 2 when the budget is 4). Nothing is dropped for being
    connected to the nearest cells. Cells left out of this sample stay unchecked
    so the same ring can ray-cast them before the radius grows.
    """
    if resolution <= 0.0 or reach_m <= inner_m:
        return []
    cells = _cells_in_ring(point, free, origin_x, origin_y, resolution, inner_m, reach_m, checked)
    if inner_m <= 0.0:
        pool = [(math.hypot(cell[0] - point[0], cell[1] - point[1]), column, row) for column, row, cell in cells]
        return _emit_start_links(point, obstacles, radius_m, free, pool, checked)

    nearest_heap: list[tuple[float, int, int]] = []
    indexed: list[tuple[float, int, int, tuple[float, float]]] = []
    for column, row, cell in cells:
        dist = math.hypot(cell[0] - point[0], cell[1] - point[1])
        indexed.append((dist, column, row, cell))
        _keep_nearest(dist, column, row, nearest_heap, _START_LINK_BUDGET)
    nearest = [(-neg_dist, column, row) for neg_dist, column, row in nearest_heap]
    links = _emit_start_links(point, obstacles, radius_m, free, nearest, checked)
    nearest_keys = {(column, row) for _dist, column, row in nearest}
    sectors: list[list[tuple[float, int, int]]] = [[] for _ in range(_OUTER_SECTORS)]
    for dist, column, row, cell in indexed:
        if (column, row) in nearest_keys:
            continue
        sectors[_sector_index(cell[0] - point[0], cell[1] - point[1])].append((dist, column, row))
    extra = [item for sector in sectors for item in _sector_near_and_far(sector, _OUTER_PER_SECTOR)]
    links.extend(_emit_start_links(point, obstacles, radius_m, free, extra, checked))
    return links


def _fallback_ring_links(
    point: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
    free: dict[tuple[int, int], tuple[float, float]],
    origin_x: float,
    origin_y: float,
    resolution: float,
    *,
    inner_m: float,
    reach_m: float,
    checked: set[tuple[int, int]],
) -> list[tuple[tuple[Any, ...], float]]:
    """Ray-cast every not-yet-checked free cell in ``(inner_m, reach_m]``.

    Used after an outer ring's capped sample fails to produce a route that
    passes the execution gate. The inner tier is already complete, and a later
    ring does not overlap this one, so skipped cells would otherwise never be
    tried. Cells already ray-cast stay in ``checked`` and are not repeated.
    """
    if resolution <= 0.0 or reach_m <= inner_m or inner_m <= 0.0:
        return []
    pool = [
        (math.hypot(cell[0] - point[0], cell[1] - point[1]), column, row)
        for column, row, cell in _cells_in_ring(
            point, free, origin_x, origin_y, resolution, inner_m, reach_m, checked
        )
    ]
    return _emit_start_links(point, obstacles, radius_m, free, pool, checked)


def _cells_in_ring(
    point: tuple[float, float],
    free: dict[tuple[int, int], tuple[float, float]],
    origin_x: float,
    origin_y: float,
    resolution: float,
    inner_m: float,
    reach_m: float,
    checked: set[tuple[int, int]],
):
    """Free cells whose centres fall in ``(inner_m, reach_m]`` around ``point``."""
    col_lo = int(math.floor((point[0] - reach_m - origin_x) / resolution))
    col_hi = int(math.ceil((point[0] + reach_m - origin_x) / resolution))
    row_lo = int(math.floor((point[1] - reach_m - origin_y) / resolution))
    row_hi = int(math.ceil((point[1] + reach_m - origin_y) / resolution))
    # A 20 m window on a 5 cm grid is hundreds of thousands of empty lookups.
    # Walk the real free cells instead when the window is larger than the grid.
    window = (col_hi - col_lo + 1) * (row_hi - row_lo + 1)
    if window > len(free) * 2 and len(free) > 0:
        pairs = ((key[0], key[1], cell) for key, cell in free.items() if key not in checked)
    else:
        pairs = _window_cells(free, col_lo, col_hi, row_lo, row_hi, checked)
    inner_sq = inner_m * inner_m
    reach_sq = reach_m * reach_m
    for column, row, cell in pairs:
        dx = cell[0] - point[0]
        dy = cell[1] - point[1]
        dist_sq = dx * dx + dy * dy
        if inner_sq < dist_sq <= reach_sq:
            yield column, row, cell


def _window_cells(
    free: dict[tuple[int, int], tuple[float, float]],
    col_lo: int,
    col_hi: int,
    row_lo: int,
    row_hi: int,
    checked: set[tuple[int, int]],
):
    for column in range(col_lo, col_hi + 1):
        for row in range(row_lo, row_hi + 1):
            key = (column, row)
            if key in checked:
                continue
            cell = free.get(key)
            if cell is not None:
                yield column, row, cell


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
    path_length_m: float | None = None,
) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "waypoints": [[point[0], point[1]] for point in (waypoints or [])],
        "goal": [goal[0], goal[1], goal[2]] if goal is not None else None,
        "footprint_radius_m": radius_m,
        "position_tolerance_m": POSITION_TOLERANCE_M,
        "yaw_tolerance_rad": YAW_TOLERANCE_RAD,
        "max_step_m": EXECUTION_STEP_M,
    }
    if path_length_m is not None:
        plan["path_length_m"] = path_length_m
    return plan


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
    *,
    settled: bool,
) -> dict[str, Any]:
    pose_x, pose_y, pose_yaw = _read_pose(env)
    return _finish(
        env,
        ok=False,
        reached=False,
        settled=settled,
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
    # Synchronous mock commands have already stopped the body. Missing the goal
    # is a stationary miss: settled stays true, matching Genesis waypoint_error.
    settled = True
    return _finish(
        env,
        ok=reached and settled,
        reached=reached,
        settled=settled,
        reason="reached" if reached else "goal_not_reached",
        plan=plan,
        position_error_m=position_error,
        yaw_error_rad=yaw_error,
    )
