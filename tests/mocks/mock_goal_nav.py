# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Offline dual-arm mock goal navigation. Not a production ``motion/`` algorithm.

The planner takes an explicit obstacle list and footprint radius. Segment spacing
is derived from that radius. The wrappers below read obstacles and the radius from
``MockDualArmEnv`` (``boxes``, ``footprint_radius_m``); they are not ``BaseRobotEnv``
members. Obstacles are axis-aligned XY boxes: height is ignored. Arrival is the
in-memory pose. ``source`` is ``mock_scene``. A successful ``navigate_relative`` has
already stopped the mock body, so ``settled`` is independent of ``goal_reached``.
``stop_confirmation="measured"`` here means that stationary readback, not a
real-robot or Genesis wheel-odometry stop measurement.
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
# Finer footprints sample at half the radius, but never coarser than
# `_SEGMENT_STEP_M` and never finer than this floor.
_MIN_SEGMENT_STEP_M = 0.005
_SOURCE = "mock_scene"
MAX_GOAL_DISTANCE_M = 20.0
MAX_PATH_LENGTH_M = 20.0
MAX_WAYPOINTS = 64
EXECUTION_STEP_M = 0.6
MIN_STAND_OFF_M = 0.1
MAX_STAND_OFF_M = 2.0
MAX_GRID_CELLS = 250_000
# Intervals of the finest legal step across `MAX_PATH_LENGTH_M`. `segment_clear`
# rejects a longer segment before sampling, and `_segment_step` never goes below
# `_MIN_SEGMENT_STEP_M`, so a fine footprint keeps that step inside the length
# cap. Clamping a long fine segment down to the coarse step would open a gap
# wide enough to miss a thin obstacle, so this bound does not widen the step.
# The default 0.55 m footprint already steps at `_SEGMENT_STEP_M`, which is
# coarser than this bound, so its samples do not move.
_MAX_SEGMENT_SAMPLES = int(math.ceil(MAX_PATH_LENGTH_M / _MIN_SEGMENT_STEP_M))
# Four faces share this cap. A short face keeps every 0.25 m sample, so a
# 0.4 m box (three points a face) stays unchanged. A long face keeps both
# endpoints and, when the start is known, the sample nearest the start's
# projection on that face. If that thinning drops samples and a dropped pose
# could still be reached, `navigate_to_entity` tries the unthinned samples once.
MAX_STAND_OFF_CANDIDATES = 64
# Hard stop for one outer-ring fallback. Nearest-first, not the whole free grid.
_FALLBACK_LINK_CAP = 8192
# Experimental base envelope: 0.6 m chunks, never one step above 1 m, turn at most pi.
_ABSOLUTE_STEP_CAP_M = 1.0
_DEFAULT_TURN_CAP_RAD = math.pi
# Start visibility grows by radius. The inner tier keeps every visible cell.
# Each later ring ray-casts the nearest `_START_LINK_BUDGET` free cells, then
# up to `_OUTER_PER_SECTOR` cells in each of `_OUTER_SECTORS` equal angle bins
# from the rest of that ring: the nearer half of the per-sector budget and the
# farther half. A short bin returns fewer cells; the number is a cap, not a
# quota. There is no connectivity filter. That sample is at most
# `_OUTER_LINK_CAP` segment checks. If it does not produce a route that passes
# the execution gate, the same ring ray-casts at most `_FALLBACK_LINK_CAP`
# further free cells, nearest first, before the radius grows. Cells past that
# cap are not retried on a larger ring. The goal link is not part of the budget.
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


def _segment_step(radius_m: float) -> float:
    """Sample spacing along a segment. Never coarser than ``_SEGMENT_STEP_M``.

    Half of the default 0.55 m footprint is coarser than ``_SEGMENT_STEP_M``,
    so that body still samples every 0.02 m. A smaller footprint samples at
    ``radius_m / 2``, down to ``_MIN_SEGMENT_STEP_M``.
    """
    half = radius_m / 2.0 if radius_m > 0.0 else _SEGMENT_STEP_M
    step = half if half < _SEGMENT_STEP_M else _SEGMENT_STEP_M
    if step < _MIN_SEGMENT_STEP_M:
        return _MIN_SEGMENT_STEP_M
    return step


def segment_clear(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> bool:
    """True when every sample of the disk along the segment stays out of obstacles.

    A segment longer than ``MAX_PATH_LENGTH_M`` is not clear. Spacing is
    ``_segment_step`` for the whole segment: at most ``_SEGMENT_STEP_M``, finer
    for a small footprint, never finer than ``_MIN_SEGMENT_STEP_M``. The length
    cap is the length itself, so a fine step is not widened to stay under a
    coarser sample budget. ``_MAX_SEGMENT_SAMPLES`` is how many finest steps fit
    in that cap; it is not a second, coarser spacing. The default 0.55 m
    footprint already steps at ``_SEGMENT_STEP_M``, so its samples do not move.
    """
    length = math.hypot(goal[0] - start[0], goal[1] - start[1])
    if length > MAX_PATH_LENGTH_M + 1e-9:
        return False
    steps = max(1, int(math.ceil(length / _segment_step(radius_m))))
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


def entity_detection_labels(boxes: list[Any]) -> dict[str, str]:
    """Map each navigation ``entity_id`` to the detector label ``box.name``.

    ``navigate_to_entity`` matches ``WorldBox.entity_id`` only. The mock
    detector reports ``label`` as ``box.name``, and the two strings can differ.
    A missing ``entity_id`` uses ``name``, matching ``WorldBox``.
    """
    labels: dict[str, str] = {}
    for box in boxes:
        name = str(getattr(box, "name", ""))
        ident = str(getattr(box, "entity_id", "") or name).strip()
        if not ident:
            continue
        labels[ident] = name
    return labels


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
    try:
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
            plan=_empty_plan(radius_m),
        )

    obstacles = obstacles_from_boxes(list(getattr(env, "boxes", [])))
    start_x, start_y, start_yaw = _read_pose(env)
    start = (start_x, start_y)
    goal = (goal_x, goal_y)
    if math.hypot(goal_x - start_x, goal_y - start_y) > MAX_GOAL_DISTANCE_M:
        return _blocked(env, "goal_too_far", radius_m, goal_x, goal_y, goal_yaw)
    if disk_blocked(start_x, start_y, obstacles, radius_m):
        return _blocked(env, "start_blocked", radius_m, goal_x, goal_y, goal_yaw)
    if disk_blocked(goal_x, goal_y, obstacles, radius_m):
        return _blocked(env, "goal_blocked", radius_m, goal_x, goal_y, goal_yaw)

    step_m, max_turn = _command_limits(env)
    if route is None:
        planned, failure = _search_route(start, goal, obstacles, radius_m)
        if planned is None:
            return _blocked(env, failure or "no_path", radius_m, goal_x, goal_y, goal_yaw)
    else:
        planned = list(route)
    # Every route is gated here before a command is issued, including one the
    # caller passed in. `_search_route` already drops a route it knows is bad.
    reason, length, waypoints = _execution_gate(start, planned, step_m)
    if reason is not None:
        return _blocked(env, reason, radius_m, goal_x, goal_y, goal_yaw)
    if _yaw_pieces(_wrap(goal_yaw - start_yaw), max_turn) is None:
        return _blocked(env, "path_too_complex", radius_m, goal_x, goal_y, goal_yaw)

    plan = _empty_plan(radius_m, waypoints=waypoints, goal=(goal_x, goal_y, goal_yaw), path_length_m=length)
    for waypoint in waypoints:
        if not _drive_toward(env, waypoint, max_step_m=step_m, max_turn_rad=max_turn):
            return _interrupted(env, "navigate_relative_failed", plan, goal_x, goal_y, goal_yaw, settled=False)
        pose_x, pose_y, _pose_yaw = _read_pose(env)
        if math.hypot(pose_x - waypoint[0], pose_y - waypoint[1]) > POSITION_TOLERANCE_M:
            return _interrupted(env, "waypoint_error", plan, goal_x, goal_y, goal_yaw, settled=True)

    _pose_x, _pose_y, pose_yaw = _read_pose(env)
    yaw_pieces = _yaw_pieces(_wrap(goal_yaw - pose_yaw), max_turn)
    if yaw_pieces is None:
        return _interrupted(env, "path_too_complex", plan, goal_x, goal_y, goal_yaw, settled=True)
    for piece in yaw_pieces:
        if not _drive_toward(env, None, dyaw_rad=piece, max_step_m=step_m, max_turn_rad=max_turn):
            return _interrupted(env, "navigate_relative_failed", plan, goal_x, goal_y, goal_yaw, settled=False)
    return _scored(env, plan, goal_x, goal_y, goal_yaw)


def _point_key(point: tuple[float, float, float]) -> tuple[float, float]:
    return (round(float(point[0]), 9), round(float(point[1]), 9))


def _keeps_nearest_on_each_edge(
    capped: list[tuple[float, float, float]],
    full: list[tuple[float, float, float]],
    start: tuple[float, float],
) -> bool:
    """True when ``capped`` still has the sample closest to ``start`` on each edge.

    The four edges are the minimum and maximum x and y of ``full``. On an
    axis-aligned edge that sample is the one ``_capped_edge_samples`` keeps for
    the start's projection, so a dropped sample on the same edge is no closer.
    """
    if not full:
        return True
    capped_keys = {_point_key(point) for point in capped}
    south = min(point[1] for point in full)
    north = max(point[1] for point in full)
    west = min(point[0] for point in full)
    east = max(point[0] for point in full)
    edges = (
        [point for point in full if abs(point[1] - south) <= 1e-9],
        [point for point in full if abs(point[1] - north) <= 1e-9],
        [point for point in full if abs(point[0] - west) <= 1e-9],
        [point for point in full if abs(point[0] - east) <= 1e-9],
    )
    origin_x, origin_y = start
    for edge in edges:
        nearest = min(
            edge,
            key=lambda point: (math.hypot(point[0] - origin_x, point[1] - origin_y), point[0], point[1]),
        )
        if _point_key(nearest) not in capped_keys:
            return False
    return True


def _uncapped_goal_could_succeed(
    start: tuple[float, float],
    full: list[tuple[float, float, float]],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
    step_m: float,
) -> bool:
    """True when some unthinned pose can be reached without a grid, or can build one.

    A pose whose grid is over ``MAX_GRID_CELLS`` can still succeed when the
    straight segment is clear. A pose whose grid fits might succeed by search,
    so a mix of oversized and still-searchable poses must be retried.
    """
    for goal_x, goal_y, _goal_yaw in full:
        if disk_blocked(goal_x, goal_y, obstacles, radius_m):
            continue
        straight = math.hypot(goal_x - start[0], goal_y - start[1])
        if straight > MAX_GOAL_DISTANCE_M:
            continue
        goal = (goal_x, goal_y)
        if not _grid_exceeds_cap(start, goal, obstacles, radius_m):
            return True
        route: list[tuple[float, float]] = [] if straight <= 1e-9 else [goal]
        if route and not segment_clear(start, goal, obstacles, radius_m):
            continue
        reason, _length, _split = _execution_gate(start, route, step_m)
        if reason is None:
            return True
    return False


def _uncapped_retry_could_reach(
    start: tuple[float, float],
    capped: list[tuple[float, float, float]],
    full: list[tuple[float, float, float]],
    rejected: list[dict[str, Any]],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
    step_m: float,
) -> bool:
    """Whether trying the unthinned stand-offs could still find a reachable pose.

    Every kept pose being ``goal_too_far`` is final when each edge already kept
    its nearest sample: nothing dropped on that edge is closer. Every kept pose
    being ``grid_too_large`` is final only when no unthinned pose can succeed
    either. Any other failure, including some oversized grids beside poses that
    might still work, gets one unthinned pass.
    """
    reasons = [item.get("reason") for item in rejected]
    if reasons and all(reason == "goal_too_far" for reason in reasons):
        return not _keeps_nearest_on_each_edge(capped, full, start)
    if reasons and all(reason == "grid_too_large" for reason in reasons):
        return _uncapped_goal_could_succeed(start, full, obstacles, radius_m, step_m)
    return True


def navigate_to_entity(
    env: Any, entity_id: str, stand_off_m: float = 0.4, *, footprint_radius_m: float | None = None
) -> dict[str, Any]:
    """Stop outside one registered box, facing its centre. Does not grasp or retry.

    ``entity_id`` is ``WorldBox.entity_id`` (defaults to ``name``). It is not a
    case-folded display name and not a Genesis ``sim_list_entities`` id. The
    mock detector's ``label`` is ``box.name``. ``entity_detection_labels`` maps
    each navigation id to that label. A plan for a box that was found includes
    ``detection_label``.

    ``stand_off_m`` is the clearance from the box XY boundary to the footprint
    edge, in ``[0.1, 2]`` metres. ``0`` is invalid, not "touch the object".
    The base centre sits ``footprint + stand_off`` from the box boundary. The
    default 0.4 m plus the default footprint 0.55 m is 0.95 m, which is past
    this mock dual-arm grasp reach of 0.7 m (base to the payload's near face).
    A caller that will grasp afterwards should pass a smaller ``stand_off_m``,
    for example 0.1 (0.65 m from the boundary).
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
        # No stand-off pose has been chosen yet, so the plan goal stays unset.
        logger.debug("mock goal nav stopped before moving: %s", "start_blocked")
        plan = _annotate_entity_plan(_empty_plan(radius_m), chosen, stand_off)
        return _finish(env, ok=False, reached=False, settled=False, reason="start_blocked", plan=plan)

    start = (start_x, start_y)
    step_m, _max_turn = _command_limits(env)
    capped = _stand_off_candidates(chosen, radius_m, stand_off, start=start)
    best_route, best_candidate, rejected = _choose_stand_off_route(start, capped, obstacles, radius_m, step_m)
    # A thinned face can skip a narrow free window. Re-evaluate the unthinned
    # poses only when one of them could still be reached.
    if best_candidate is None or best_route is None:
        full = _stand_off_candidates(chosen, radius_m, stand_off, start=start, apply_cap=False)
        if len(full) > len(capped) and _uncapped_retry_could_reach(
            start, capped, full, rejected, obstacles, radius_m, step_m
        ):
            best_route, best_candidate, rejected = _choose_stand_off_route(start, full, obstacles, radius_m, step_m)
    if best_candidate is None or best_route is None:
        reason = _stand_off_failure(rejected)
        plan = _annotate_entity_plan(_empty_plan(radius_m), chosen, stand_off, rejected)
        return _finish(env, ok=False, reached=False, settled=False, reason=reason, plan=plan)

    goal_x, goal_y, goal_yaw = best_candidate
    result = navigate_to_pose(env, goal_x, goal_y, goal_yaw, footprint_radius_m=radius_m, route=best_route)
    plan = result.get("plan")
    if isinstance(plan, dict):
        result["plan"] = _annotate_entity_plan(plan, chosen, stand_off)
    return result


def plan_xy_route(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> list[tuple[float, float]] | None:
    """Waypoints from just after ``start`` through ``goal``, or None.

    None means there is no route, or every route found failed the length or
    waypoint gate. A route already known to be too long or too complex is not
    returned. ``navigate_to_pose`` and ``navigate_to_entity`` run that same
    gate again before any ``navigate_relative`` call, including a route the
    caller supplied.

    The caller has already rejected a blocked start or goal. A clear straight
    segment is a single waypoint so an empty scene does not grid-search.
    The first radius keeps every visible free cell. Each later ring keeps the
    nearest budget plus a nearer-and-farther sample in every angle bin. If that
    sample does not pass the gates, the same ring ray-casts at most
    ``_FALLBACK_LINK_CAP`` further free cells, nearest first. Cells past that
    cap are not retried on a larger ring. A failing route does not stop the
    search: a larger radius can replace it. Grid cells still expand to their
    eight neighbours. A grid over ``MAX_GRID_CELLS`` is also None.
    """
    route, reason = _search_route(start, goal, obstacles, radius_m)
    if reason is not None:
        return None
    return route


# Identity of the function above. ``_planned_route`` calls ``_search_route``
# directly when this is still the active ``plan_xy_route``, so the miss reason
# stays on the return value. A monkeypatch replaces the global and is called
# instead; None from a patch is ``no_path``.
_PLAN_XY_ROUTE = plan_xy_route
_ROUTE_MISS_REASONS = frozenset({"grid_too_large", "path_too_long", "path_too_complex"})


def _planned_route(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> tuple[list[tuple[float, float]] | None, str | None]:
    """Call ``plan_xy_route`` so a monkeypatch still chooses the route.

    The real planner returns ``(route, reason)`` from ``_search_route``.
    A patch that returns None is ``no_path``, because the public function
    does not carry a reason.
    """
    if plan_xy_route is _PLAN_XY_ROUTE:
        found, reason = _search_route(start, goal, obstacles, radius_m)
        if found is not None and reason is None:
            return found, None
        if isinstance(reason, str) and reason in _ROUTE_MISS_REASONS:
            return None, reason
        return None, "no_path"
    route = plan_xy_route(start, goal, obstacles, radius_m)
    if route is not None:
        return route, None
    return None, "no_path"


def _rejected_candidate(candidate: tuple[float, float, float], reason: str) -> dict[str, Any]:
    return {"goal": [candidate[0], candidate[1], candidate[2]], "reason": reason}


def _choose_stand_off_route(
    start: tuple[float, float],
    candidates: list[tuple[float, float, float]],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
    step_m: float,
) -> tuple[list[tuple[float, float]] | None, tuple[float, float, float] | None, list[dict[str, Any]]]:
    """Shortest stand-off route among ``candidates``, plus every skipped pose."""
    ranked = [
        (math.hypot(cand_x - start[0], cand_y - start[1]), (cand_x, cand_y, cand_yaw))
        for cand_x, cand_y, cand_yaw in candidates
    ]
    ranked.sort(key=lambda item: item[0])

    best_length: float | None = None
    best_route: list[tuple[float, float]] | None = None
    best_candidate: tuple[float, float, float] | None = None
    rejected: list[dict[str, Any]] = []
    for index, (straight, candidate) in enumerate(ranked):
        # Straight distance is a lower bound on path length.
        if best_length is not None and straight + 1e-9 >= best_length:
            break
        cand_x, cand_y, _cand_yaw = candidate
        if disk_blocked(cand_x, cand_y, obstacles, radius_m):
            rejected.append(_rejected_candidate(candidate, "candidate_blocked"))
            continue
        if straight > MAX_GOAL_DISTANCE_M:
            rejected.append(_rejected_candidate(candidate, "goal_too_far"))
            for _later_straight, later in ranked[index + 1 :]:
                later_x, later_y, _later_yaw = later
                if disk_blocked(later_x, later_y, obstacles, radius_m):
                    rejected.append(_rejected_candidate(later, "candidate_blocked"))
                else:
                    rejected.append(_rejected_candidate(later, "goal_too_far"))
            break
        route, failure = _planned_route(start, (cand_x, cand_y), obstacles, radius_m)
        if route is None:
            rejected.append(_rejected_candidate(candidate, failure or "no_path"))
            continue
        # Gate again before this route can be driven. A too-long or too-complex
        # candidate is skipped even if a caller injected it.
        reason, length, _split = _execution_gate(start, route, step_m)
        if reason is not None:
            rejected.append(_rejected_candidate(candidate, reason))
            continue
        if best_length is None or length < best_length:
            best_length = length
            best_route = route
            best_candidate = candidate
    return best_route, best_candidate, rejected


def _stand_off_failure(rejected: list[dict[str, Any]]) -> str:
    """One reason when every stand-off candidate was skipped.

    ``grid_too_large`` wins if any candidate could not build a grid.
    ``path_too_long``, ``path_too_complex`` or ``goal_too_far`` is used only
    when every candidate failed that same way. A mix of those, or of blocked
    and over-long poses, stays ``no_stand_off``.
    """
    reasons = [item.get("reason") for item in rejected]
    if "grid_too_large" in reasons:
        return "grid_too_large"
    if reasons and all(reason == "path_too_long" for reason in reasons):
        return "path_too_long"
    if reasons and all(reason == "path_too_complex" for reason in reasons):
        return "path_too_complex"
    if reasons and all(reason == "goal_too_far" for reason in reasons):
        return "goal_too_far"
    return "no_stand_off"


def _annotate_entity_plan(
    plan: dict[str, Any],
    box: Any,
    stand_off_m: float,
    rejected: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ident = str(getattr(box, "entity_id", "") or getattr(box, "name", ""))
    annotated = {
        **plan,
        "entity_id": ident,
        "stand_off_m": stand_off_m,
        "detection_label": str(getattr(box, "name", "")),
    }
    if rejected is not None:
        annotated["rejected_candidates"] = rejected
    return annotated


def _search_route(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> tuple[list[tuple[float, float]] | None, str | None]:
    """Return ``(route, None)`` or ``(None, reason)``.

    ``(None, None)`` means the search found nothing. ``grid_too_large`` means
    the grid was not built; no route exists to gate. Any other reason means a
    route was found and rejected by the execution gate; that polyline is not
    returned. Gate reasons stay ``path_too_long`` and ``path_too_complex``.
    """
    if segment_clear(start, goal, obstacles, radius_m):
        straight: list[tuple[float, float]] = []
        if math.hypot(goal[0] - start[0], goal[1] - start[1]) > 1e-9:
            straight = [goal]
        return _gated(start, straight)

    grid = _build_grid(start, goal, obstacles, radius_m)
    if grid is None:
        return None, "grid_too_large"
    xmin, ymin, resolution, free = grid
    checked: set[tuple[int, int]] = set()
    start_links: list[tuple[tuple[Any, ...], float]] = []
    inner_m = 0.0
    failure: str | None = None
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
        found, reason = _linked_or_fail(start, goal, obstacles, radius_m, free, xmin, ymin, resolution, start_links)
        if found is not None:
            return found, None
        if reason is not None:
            failure = reason
        # A cell left out of this ring is not inside a larger ring. The inner
        # disk is already complete, so only an outer ring has a capped fallback.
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
                limit=_FALLBACK_LINK_CAP,
            )
            if extra:
                start_links.extend(extra)
                found, reason = _linked_or_fail(
                    start, goal, obstacles, radius_m, free, xmin, ymin, resolution, start_links
                )
                if found is not None:
                    return found, None
                if reason is not None:
                    failure = reason
        inner_m = reach_m
    return None, failure


def _gated(
    start: tuple[float, float],
    route: list[tuple[float, float]],
) -> tuple[list[tuple[float, float]] | None, str | None]:
    """Drop a route that fails the length or waypoint gate."""
    reason, _length, _split = _execution_gate(start, route)
    if reason is not None:
        return None, reason
    return route, None


def _linked_or_fail(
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
    """``(route, None)`` when the gate passes, else ``(None, reason)``."""
    route, reason = _linked_route(start, goal, obstacles, radius_m, free, origin_x, origin_y, resolution, start_links)
    if route is not None and reason is None:
        return route, None
    return None, reason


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
        # Not every caller is ``MockDualArmEnv``. A body without this mock field
        # still navigates at the default radius; an explicit argument wins.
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


def _stand_off_candidates(
    box: Any,
    radius_m: float,
    stand_off_m: float,
    start: tuple[float, float] | None = None,
    *,
    apply_cap: bool = True,
) -> list[tuple[float, float, float]]:
    """Points one footprint plus ``stand_off_m`` outside the box, facing its centre.

    ``start``, when given, keeps the sample on each face nearest that point so
    a long face cannot drop the closest stand-off. Four faces together stay
    within ``MAX_STAND_OFF_CANDIDATES`` when ``apply_cap`` is true. A face that
    already fits is unchanged, including a 0.4 m box sampled every 0.25 m.
    ``apply_cap=False`` keeps every 0.25 m sample.
    """
    lo, hi = box.bounds_mm()
    xmin, ymin = float(lo[0]) / 1000.0, float(lo[1]) / 1000.0
    xmax, ymax = float(hi[0]) / 1000.0, float(hi[1]) / 1000.0
    centre_x = (xmin + xmax) / 2.0
    centre_y = (ymin + ymax) / 2.0
    clear = radius_m + stand_off_m
    per_face = MAX_STAND_OFF_CANDIDATES // 4 if apply_cap else 0
    anchor_x = None if start is None else float(start[0])
    anchor_y = None if start is None else float(start[1])
    candidates: list[tuple[float, float, float]] = []
    for x_m in _capped_edge_samples(xmin, xmax, anchor_x, per_face):
        candidates.append((x_m, ymin - clear, 0.0))
        candidates.append((x_m, ymax + clear, 0.0))
    for y_m in _capped_edge_samples(ymin, ymax, anchor_y, per_face):
        candidates.append((xmin - clear, y_m, 0.0))
        candidates.append((xmax + clear, y_m, 0.0))
    facing: list[tuple[float, float, float]] = []
    for x_m, y_m, _yaw in candidates:
        facing.append((x_m, y_m, math.atan2(centre_y - y_m, centre_x - x_m)))
    return facing


def _samples(low: float, high: float, step_m: float = 0.25) -> list[float]:
    """Points from ``low`` through ``high``, each endpoint once.

    A zero-length span is a single point. The previous ``count + 1`` formula
    repeated that point.
    """
    if high < low:
        low, high = high, low
    span = high - low
    if span <= 1e-12:
        return [low]
    count = max(1, int(math.ceil(span / step_m)))
    return [low + span * index / count for index in range(count + 1)]


def _capped_edge_samples(low: float, high: float, anchor: float | None, limit: int) -> list[float]:
    """``_samples`` of one face, capped at ``limit`` without dropping endpoints.

    When ``anchor`` is the start coordinate along this face, the sample nearest
    that projection stays in the cap. A face that already fits is returned whole.
    """
    full = _samples(low, high)
    count = len(full)
    if count <= limit or limit <= 0:
        return full
    indexes = _even_indexes(count, limit)
    if anchor is None:
        return [full[index] for index in indexes]
    clamped = min(max(anchor, full[0]), full[-1])
    anchor_index = min(range(count), key=lambda index: (abs(full[index] - clamped), index))
    if anchor_index not in indexes:
        indexes = _swap_in_anchor(indexes, anchor_index, count)
    return [full[index] for index in indexes]


def _even_indexes(count: int, limit: int) -> list[int]:
    """Up to ``limit`` indexes from 0 through ``count - 1``, endpoints included."""
    if count <= 0:
        return []
    if limit <= 1:
        return [0]
    last = count - 1
    chosen: set[int] = set()
    for slot in range(limit):
        scaled = slot * last / (limit - 1)
        index = int(math.floor(scaled + 0.5))
        if index > last:
            index = last
        chosen.add(index)
    while len(chosen) < limit:
        ordered = sorted(chosen)
        best_index = -1
        best_gap = 1
        previous = ordered[0]
        for nxt in ordered[1:]:
            gap = nxt - previous
            midpoint = (previous + nxt) // 2
            if gap > best_gap and midpoint not in chosen:
                best_gap = gap
                best_index = midpoint
            previous = nxt
        if best_index < 0:
            break
        chosen.add(best_index)
    return sorted(chosen)


def _swap_in_anchor(indexes: list[int], anchor_index: int, count: int) -> list[int]:
    """Replace the non-endpoint index closest to ``anchor_index``."""
    endpoints = {0, count - 1}
    replaceable = [index for index in indexes if index not in endpoints]
    if not replaceable:
        return indexes
    drop = min(replaceable, key=lambda index: (abs(index - anchor_index), index))
    swapped = [anchor_index if index == drop else index for index in indexes]
    return sorted(set(swapped))


def _execution_gate(
    start: tuple[float, float],
    route: list[tuple[float, float]],
    max_step_m: float = EXECUTION_STEP_M,
) -> tuple[str | None, float, list[tuple[float, float]]]:
    """Shared length and waypoint gate used while choosing a candidate and while driving it.

    ``max_step_m`` is the translation chunk actually issued. A tighter body
    limit produces more waypoints and can fail this gate before any command.
    """
    length = _route_length(start, route)
    if length > MAX_PATH_LENGTH_M:
        return "path_too_long", length, []
    if max_step_m <= 0.0:
        return "path_too_complex", length, []
    split = _split_steps(start, route, max_step_m)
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


def _grid_layout(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> tuple[float, float, int, int]:
    """Origin and cell counts for the grid around ``start``, ``goal`` and ``obstacles``."""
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
    columns = int(math.ceil(width / GRID_RESOLUTION_M)) + 1
    rows = int(math.ceil(height / GRID_RESOLUTION_M)) + 1
    return origin_x, origin_y, columns, rows


def _grid_exceeds_cap(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> bool:
    """True when ``_build_grid`` would refuse this span for ``MAX_GRID_CELLS``."""
    _origin_x, _origin_y, columns, rows = _grid_layout(start, goal, obstacles, radius_m)
    return columns * rows > MAX_GRID_CELLS


def _build_grid(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> tuple[float, float, float, dict[tuple[int, int], tuple[float, float]]] | None:
    origin_x, origin_y, columns, rows = _grid_layout(start, goal, obstacles, radius_m)
    if columns * rows > MAX_GRID_CELLS:
        logger.debug("mock goal nav grid is too large (%s x %s)", columns, rows)
        return None
    resolution = GRID_RESOLUTION_M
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
    """At most ``limit`` cells: the nearer half and the farther half, each cell once.

    A sector no longer than ``limit`` is returned whole, so the count can be
    smaller than ``limit``. A longer sector with unique keys returns exactly
    ``limit`` cells: the two halves do not overlap once the sector is longer
    than ``limit``. The count is a cap, not a promise that every sector
    contributes ``limit`` links. ``limit`` of 4 keeps the nearest 2 and the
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
    its farther half (2 and 2 when the budget is 4 and the bin is longer than
    that). A shorter bin contributes fewer cells; the number is a cap. Nothing
    is dropped for being connected to the nearest cells. Cells left out of this
    sample stay unchecked so the same ring can ray-cast up to
    ``_FALLBACK_LINK_CAP`` of them before the radius grows.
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
    limit: int = _FALLBACK_LINK_CAP,
) -> list[tuple[tuple[Any, ...], float]]:
    """Ray-cast at most ``limit`` not-yet-checked free cells in ``(inner_m, reach_m]``.

    Used after an outer ring's capped sample fails to produce a route that
    passes the execution gate. The nearest remaining cells are cast first.
    The inner tier is already complete, and a later ring does not overlap this
    one, so cells past ``limit`` are not tried again. Cells already ray-cast
    stay in ``checked`` and are not repeated.
    """
    if resolution <= 0.0 or reach_m <= inner_m:
        return []
    if inner_m <= 0.0 or limit <= 0:
        return []
    pool = [
        (math.hypot(cell[0] - point[0], cell[1] - point[1]), column, row)
        for column, row, cell in _cells_in_ring(point, free, origin_x, origin_y, resolution, inner_m, reach_m, checked)
    ]
    if len(pool) > limit:
        pool = heapq.nsmallest(limit, pool)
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


def _positive_limit(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def _limit_pair(raw: Any) -> tuple[float | None, float | None] | None:
    if not isinstance(raw, tuple) or len(raw) != 2:
        return None
    return _positive_limit(raw[0]), _positive_limit(raw[1])


def _command_limits(env: Any) -> tuple[float, float]:
    """Translation chunk and max turn for one ``navigate_relative``.

    Translation stays at ``EXECUTION_STEP_M`` and never above 1 m. A positive
    ``base_step_limits`` pair tightens either cap. Missing or unusable limits
    keep the experimental envelope: 0.6 m and π rad.
    """
    max_step = min(EXECUTION_STEP_M, _ABSOLUTE_STEP_CAP_M)
    max_turn = _DEFAULT_TURN_CAP_RAD
    raw = env.base_step_limits if hasattr(env, "base_step_limits") else None
    pair = _limit_pair(raw)
    if pair is None:
        return max_step, max_turn
    step, turn = pair
    if step is not None:
        max_step = min(max_step, step)
    if turn is not None:
        max_turn = turn
    return max_step, max_turn


def _yaw_pieces(delta: float, max_turn: float) -> list[float] | None:
    """Split one heading change into commands of at most ``max_turn``.

    None means the turn does not fit in ``MAX_WAYPOINTS`` pieces. A wrapped
    angle is at most π, so the experimental π cap is a single command.
    """
    if max_turn <= 0.0:
        return None
    remaining = delta
    pieces: list[float] = []
    while abs(remaining) > 1e-9:
        if len(pieces) >= MAX_WAYPOINTS:
            return None
        step = min(abs(remaining), max_turn)
        pieces.append(math.copysign(step, remaining))
        remaining -= math.copysign(step, remaining)
    return pieces


def _drive_toward(
    env: Any,
    waypoint: tuple[float, float] | None,
    dyaw_rad: float = 0.0,
    *,
    max_step_m: float = _ABSOLUTE_STEP_CAP_M,
    max_turn_rad: float = _DEFAULT_TURN_CAP_RAD,
) -> bool:
    """Issue one base command, or refuse it when it exceeds the step caps.

    Refusal happens before ``navigate_relative``, so an oversized translation
    or turn is not written to the body.
    """
    if abs(dyaw_rad) > max_turn_rad + 1e-9:
        logger.debug("mock goal nav refused a turn of %.3f rad", abs(dyaw_rad))
        return False
    if waypoint is None:
        forward, left = 0.0, 0.0
    else:
        pose_x, pose_y, pose_yaw = _read_pose(env)
        dx_m = waypoint[0] - pose_x
        dy_m = waypoint[1] - pose_y
        cosine, sine = math.cos(pose_yaw), math.sin(pose_yaw)
        forward = cosine * dx_m + sine * dy_m
        left = -sine * dx_m + cosine * dy_m
    if math.hypot(forward, left) > max_step_m + 1e-9:
        logger.debug("mock goal nav refused a step of %.3f m", math.hypot(forward, left))
        return False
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
