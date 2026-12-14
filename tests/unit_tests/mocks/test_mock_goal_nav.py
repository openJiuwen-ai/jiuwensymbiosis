# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Offline mock dual-arm goal navigation. Genesis is not imported."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import math
from contextlib import contextmanager
from pathlib import Path

import pytest

from jiuwensymbiosis.motion.target_approach import TargetApproachTuning
from jiuwensymbiosis.tools.robot_control_tool import _build_action_index
from tests.mocks import mock_goal_nav
from tests.mocks.mock_dual_arm import _GRASP_REACH_MM, MockDualArmEnv, MockDualArmSession, WorldBox, _rot_z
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


def _uncapped_stand_off_candidates(
    box: WorldBox, radius_m: float, stand_off_m: float
) -> list[tuple[float, float, float]]:
    """The pre-cap stand-off set: every 0.25 m sample on each face."""
    lo, hi = box.bounds_mm()
    xmin, ymin = float(lo[0]) / 1000.0, float(lo[1]) / 1000.0
    xmax, ymax = float(hi[0]) / 1000.0, float(hi[1]) / 1000.0
    centre_x = (xmin + xmax) / 2.0
    centre_y = (ymin + ymax) / 2.0
    clear = radius_m + stand_off_m
    facing: list[tuple[float, float, float]] = []
    for x_m in mock_goal_nav._samples(xmin, xmax):
        for y_m in (ymin - clear, ymax + clear):
            facing.append((x_m, y_m, math.atan2(centre_y - y_m, centre_x - x_m)))
    for y_m in mock_goal_nav._samples(ymin, ymax):
        for x_m in (xmin - clear, xmax + clear):
            facing.append((x_m, y_m, math.atan2(centre_y - y_m, centre_x - x_m)))
    return facing


def _over_long_route() -> list[tuple[float, float]]:
    """One waypoint past the public length cap."""
    return [(mock_goal_nav.MAX_PATH_LENGTH_M + 1.0, 0.0)]


def _count_stand_off_routes(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count ``_choose_stand_off_route`` calls made by ``navigate_to_entity``."""
    calls = {"n": 0}
    real = mock_goal_nav._choose_stand_off_route

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(mock_goal_nav, "_choose_stand_off_route", counting)
    return calls


def _too_many_waypoints() -> list[tuple[float, float]]:
    """More execution steps than ``MAX_WAYPOINTS``, still inside the length cap.

    Each hop is shorter than ``EXECUTION_STEP_M``, so the gate cannot merge
    them, and the total length stays inside ``MAX_PATH_LENGTH_M``.
    """
    count = mock_goal_nav.MAX_WAYPOINTS + 1
    hop = mock_goal_nav.EXECUTION_STEP_M
    if count * hop > mock_goal_nav.MAX_PATH_LENGTH_M:
        hop = mock_goal_nav.MAX_PATH_LENGTH_M / (count + 1)
    return [(index * hop, 0.0) for index in range(1, count + 1)]


class _EnvWithoutFootprint:
    """Boxes, observation and relative motion, and no footprint attribute."""

    def __init__(self) -> None:
        self.boxes: list[WorldBox] = []
        self.x_mm = 0.0
        self.y_mm = 0.0
        self.yaw = 0.0

    def get_observation(self) -> dict[str, dict[str, float]]:
        return {"pose": {"x": self.x_mm, "y": self.y_mm, "yaw": self.yaw}}

    def navigate_relative(self, dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0) -> dict[str, float | bool]:
        self.yaw += float(dyaw_rad)
        cosine, sine = math.cos(self.yaw), math.sin(self.yaw)
        self.x_mm += (cosine * float(dx_m) - sine * float(dy_m)) * 1000.0
        self.y_mm += (sine * float(dx_m) + cosine * float(dy_m)) * 1000.0
        return {"ok": True}


def _timeout(seconds: int):
    """Use pytest-timeout when the plugin is installed; otherwise leave the test alone."""
    if importlib.util.find_spec("pytest_timeout") is None:
        return lambda func: func
    return pytest.mark.timeout(seconds)


@contextmanager
def _override_disk_blocked(replacement):
    """Install ``replacement`` as ``disk_blocked`` and restore the previous one.

    Do not use this while ``_bound_fine_footprint_search`` is active. That guard
    wraps ``disk_blocked`` to count samples. Swapping it charges this helper's
    samples to the ceiling and restores the wrapper at the wrong time.
    """
    previous = mock_goal_nav.disk_blocked
    mock_goal_nav.disk_blocked = replacement
    try:
        yield
    finally:
        mock_goal_nav.disk_blocked = previous


def _min_sample_clearance(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[tuple[float, float, float, float]],
    radius_m: float,
) -> float:
    """Smallest gap past ``radius_m`` at a point ``segment_clear`` actually samples.

    The points are the ones ``disk_blocked`` sees during that call, including the
    early return when a sample is blocked. A change to the sampler shows up here.
    A segment longer than ``MAX_PATH_LENGTH_M`` is rejected before any sample, so
    it has no clearance. The swap goes through ``_override_disk_blocked`` and
    must not run under ``_bound_fine_footprint_search``.
    """
    seen: list[tuple[float, float]] = []
    real = mock_goal_nav.disk_blocked

    def recording(x_m: float, y_m: float, boxes: list[tuple[float, float, float, float]], radius: float) -> bool:
        seen.append((float(x_m), float(y_m)))
        return real(x_m, y_m, boxes, radius)

    with _override_disk_blocked(recording):
        mock_goal_nav.segment_clear(start, goal, obstacles, radius_m)
    if not seen:
        return -math.inf
    best = math.inf
    for x_m, y_m in seen:
        for xmin, ymin, xmax, ymax in obstacles:
            nearest_x = min(max(x_m, xmin), xmax)
            nearest_y = min(max(y_m, ymin), ymax)
            best = min(best, math.hypot(x_m - nearest_x, y_m - nearest_y))
    return best - radius_m


def _samples_along(length_m: float, radius_m: float) -> int:
    """How many points ``segment_clear`` visits on a segment of this length.

    Spacing is ``_segment_step`` for ``radius_m``. Callers that budget a search
    keep this step; they do not widen it to shrink the budget. A segment longer
    than ``MAX_PATH_LENGTH_M`` returns 0. ``_bound_fine_footprint_search`` stores
    that 0 as the call's sample allowance. The allowance is valid only because
    ``segment_clear`` rejects that length before it samples. A sampler that
    walked the over-long segment would exceed an allowance of 0 on the first point.
    """
    if length_m > mock_goal_nav.MAX_PATH_LENGTH_M + 1e-9:
        return 0
    step = mock_goal_nav._segment_step(radius_m)
    return max(1, int(math.ceil(length_m / step))) + 1


# Hang-guard slack over the recorded planner and oracle counts, and the same
# fraction for the shortcut point cap. 3/2 replaced a multiple of 4. At 4x, the
# outer planner could keep searching for several extra minutes before the guard
# fired. The factors stay integers; the ceiling is not a binary float.
_FINE_BUDGET_NUMERATOR = 3
_FINE_BUDGET_DENOMINATOR = 2
# Longest route reconstructed into ``_shortcut`` on the three scenes below.
# inner_bridge and outer_bridge reconstructed 3 points and each made 1 shortcut
# call. connected_bridge reconstructed 8 points and made 8 shortcut calls. The
# routes returned after the shortcut are shorter (2, 2 and 3 points). The point
# cap is this length times 3/2 (12). A legal shortcut on a route no longer than
# that cap still fits under the call ceiling; see ``_fine_footprint_limits``.
_MEASURED_ROUTE_POINTS = 8
_SHORTCUT_ROUTE_POINT_CAP = _MEASURED_ROUTE_POINTS * _FINE_BUDGET_NUMERATOR // _FINE_BUDGET_DENOMINATOR
# Planner-only segment_clear calls and disk_blocked samples, from ``_search_route``
# entry through its return. ``plan_xy_route`` calls ``_search_route`` once.
# Outer-ring retries stay inside that call: a sector sample, a fallback, and an
# A* attempt per ring, not another entry. The straight cast at the top of
# ``_search_route`` is the first of these calls. It is already included, so it
# is not added again on top of the shortcut cap. The fine step stays
# ``_segment_step`` (0.005 m for a 0.001 m footprint). Oracle work before the
# entry is outside these counts. Previous totals counted from wrapper install
# were 7761 / 498950, 140727 / 11670768 and 28934 / 1327621; the difference is
# the oracle prefix below.
#   inner_bridge: 2587 calls, 214067 samples, 1.50 s, reconstructed 3, shortcut calls 1
#   outer_bridge: 140725 calls, 11669951 samples, 99.39 s, reconstructed 3, shortcut calls 1
#   connected_bridge: 28353 calls, 1205112 samples, 18.81 s, reconstructed 8, shortcut calls 8
# Wall time is one recorded run of ``_search_route``. The tests check the counts.
# The outer two scenes each ran three A* attempts; only the last found a route.
# There is no wall-clock guard. outer_bridge normally takes about 100 s, and the
# ceiling is 3/2 of these counts. That run is slow, but it is bounded. A clock
# at the same multiple would not fail earlier when time follows the sample
# count, and a slower machine would fail a normal run.
_MEASURED_FINE_CALLS = {
    "inner_bridge": 2_587,
    "outer_bridge": 140_725,
    "connected_bridge": 28_353,
}
_MEASURED_FINE_SAMPLES = {
    "inner_bridge": 214_067,
    "outer_bridge": 11_669_951,
    "connected_bridge": 1_205_112,
}
_MEASURED_SHORTCUT_CALLS = {
    "inner_bridge": 1,
    "outer_bridge": 1,
    "connected_bridge": 8,
}
# Oracle prefix on that same recorded run: segment_clear calls and the
# disk_blocked samples they make, from wrapper install until ``_search_route``
# is entered. inner is the disk scan, flood and goal rays (5174 / 284883);
# outer is two segment checks (2 / 817); connected is one outer-ring scan
# (581 / 122509). The oracle ceiling is the same integer 3/2, and it is not
# the planner ceiling.
_MEASURED_ORACLE_CALLS = {
    "inner_bridge": 5_174,
    "outer_bridge": 2,
    "connected_bridge": 581,
}
_MEASURED_ORACLE_SAMPLES = {
    "inner_bridge": 284_883,
    "outer_bridge": 817,
    "connected_bridge": 122_509,
}
# Sample floor under the recorded planner samples. Calls have no floor: a
# search can do less work, for example one fewer A* retry, and still be right.
# Samples keep 4/5 so a coarser fine step cannot shrink the recorded budget
# without a re-record. The upper side is the in-flight ceiling, not a tighter
# band. The comparison uses only the ``_search_route`` increment, so it does
# not move when oracle asserts before that entry are reordered.
_RECORDED_SAMPLE_FLOOR_NUMERATOR = 4
_RECORDED_SAMPLE_FLOOR_DENOMINATOR = 5


def _shortcut_segment_cap(points: int) -> int:
    """Most ``segment_clear`` calls one ``_shortcut`` can make on ``points`` points.

    From each kept index the loop tries every strictly longer jump and calls
    ``segment_clear`` while that jump is blocked. The next point is kept with
    no call. For ``n`` points that is at most ``(n - 2) * (n - 1) / 2``, and
    none when ``n < 2``.
    """
    if points < 2:
        return 0
    return (points - 2) * (points - 1) // 2


def _outer_rings_for_bridge(start: tuple[float, float], bridge: tuple[float, float]) -> int:
    """Outer rings a bridge this far from ``start`` forces the search to open.

    Index 0 of ``_START_LINK_RADII_M`` is the inner tier, so a bridge inside it
    returns 0. Otherwise the index of the first radius that contains the bridge
    is the ring count. A bridge past the last radius raises ``AssertionError``
    with the distance and that radius. The index comes from the tuple itself.
    """
    distance = math.hypot(bridge[0] - start[0], bridge[1] - start[1])
    radii = mock_goal_nav._START_LINK_RADII_M
    if not radii:
        raise AssertionError("start-link radii are empty")
    for index, radius_m in enumerate(radii):
        if distance <= radius_m:
            return index
    last = radii[-1]
    raise AssertionError(f"bridge is {distance:.3f} m from the start, past the last start-link radius {last:.1f} m")


def _budget_ceiling(measured: int) -> int:
    """Smallest integer at least 3/2 times ``measured``.

    ``(measured * 3 + 1) // 2`` is that ceiling. Both factors stay integers.
    """
    return (measured * _FINE_BUDGET_NUMERATOR + _FINE_BUDGET_DENOMINATOR - 1) // _FINE_BUDGET_DENOMINATOR


def _fine_footprint_limits(
    scene: str,
    start: tuple[float, float],
    bridge: tuple[float, float],
) -> tuple[int, int]:
    """Planner call and sample ceilings for one measured fine-footprint scene.

    Both ceilings are 3/2 times the planner counts recorded for ``scene``.
    They do not read ``_OUTER_LINK_CAP``, ``_FALLBACK_LINK_CAP`` or
    ``_grid_layout``, so raising a link cap or the grid padding does not raise
    the ceiling. Oracle work before ``_search_route`` is not in the record: a
    disk scan, a flood and goal rays on ``inner_bridge``; two segment checks
    on ``outer_bridge``; one outer-ring scan on ``connected_bridge``. The guard
    arms at each ``_search_route`` entry and charges only the increment after
    that entry. ``plan_xy_route``, ``navigate_to_pose`` and the real
    ``_planned_route`` path all enter through that function.

    Measured with the fine step left at ``_segment_step`` (0.005 m for a
    0.001 m footprint), planner only:

    - ``inner_bridge``: 2587 calls, 214067 samples, 1.50 s. One A* route
      reconstructed 3 points and made 1 shortcut call.
    - ``outer_bridge``: 140725 calls, 11669951 samples, 99.39 s. Two A*
      attempts found nothing. The third route reconstructed 3 points and made
      1 shortcut call.
    - ``connected_bridge``: 28353 calls, 1205112 samples, 18.81 s. Two A*
      attempts found nothing. The third route reconstructed 8 points and made
      8 shortcut calls.

    ``_shortcut`` is not one walk of the grid. Each A* attempt that finds a
    route calls it, and every attempt might find one. ``searches`` is 1 for
    the inner tier plus two (sector sample, then fallback) for each outer ring
    ``_outer_rings_for_bridge`` selects from the bridge distance. One call on
    a route of ``n`` points costs at most ``(n - 2) * (n - 1) / 2``
    ``segment_clear`` calls. The longest measured reconstructed route had
    ``_MEASURED_ROUTE_POINTS`` points. ``_SHORTCUT_ROUTE_POINT_CAP`` is that
    length times 3/2. Replacing the measured shortcut calls with this strict
    cap, and keeping the rest of the measured planner calls, still fits under
    the call ceiling, so a legal shortcut on a route no longer than the cap
    does not trip the budget. The straight cast at the top of ``_search_route``
    is already inside the measured calls.

    The sample ceiling is the same multiple of the measured planner
    ``disk_blocked`` samples. Each call is also limited to ``_samples_along``
    for its own length, so the fine step is not widened to make the ceiling
    easier to meet.
    """
    if scene not in _MEASURED_FINE_CALLS:
        raise AssertionError(f"unknown fine-footprint scene {scene!r}")
    rings = _outer_rings_for_bridge(start, bridge)
    searches = 1 + 2 * rings
    measured_calls = _MEASURED_FINE_CALLS[scene]
    call_ceiling = _budget_ceiling(measured_calls)
    sample_ceiling = _budget_ceiling(_MEASURED_FINE_SAMPLES[scene])
    shortcut_cap = searches * _shortcut_segment_cap(_SHORTCUT_ROUTE_POINT_CAP)
    calls_with_strict_shortcut = measured_calls - _MEASURED_SHORTCUT_CALLS[scene] + shortcut_cap
    if calls_with_strict_shortcut > call_ceiling:
        raise AssertionError(
            "strict shortcut bound does not fit the measured call ceiling "
            f"({calls_with_strict_shortcut} > {call_ceiling})"
        )
    return call_ceiling, sample_ceiling


def _oracle_budget(scene: str) -> tuple[int, int]:
    """Oracle call and sample ceilings for one measured fine-footprint scene.

    Both are 3/2 times the prefix recorded before ``_search_route`` was entered:
    inner 5174 calls and 284883 samples, outer 2 and 817, connected 581 and
    122509. Those probes are not in the planner record, so they have this
    separate budget. The multiple is the same integer 3/2 as the planner ceiling.
    """
    if scene not in _MEASURED_ORACLE_CALLS:
        raise AssertionError(f"unknown fine-footprint scene {scene!r}")
    return (
        _budget_ceiling(_MEASURED_ORACLE_CALLS[scene]),
        _budget_ceiling(_MEASURED_ORACLE_SAMPLES[scene]),
    )


def _bound_fine_footprint_search(
    monkeypatch: pytest.MonkeyPatch,
    *,
    scene: str,
    start: tuple[float, float],
    bridge: tuple[float, float],
) -> dict[str, int]:
    """Count segment work, and fail before a fine planner search can hang.

    The planner ceilings come from ``_fine_footprint_limits`` for ``scene``.
    They are 3/2 times the recorded planner run and do not follow link caps or
    grid padding. The guard arms on ``mock_goal_nav._search_route``. That is
    the entry ``plan_xy_route``, ``navigate_to_pose`` and ``_planned_route``
    all use while the real planner is installed, so the ceiling applies no
    matter which of those the caller entered through. Each entry records the
    counters at that moment. Charging uses only the increment after it.

    One ``plan_xy_route`` enters ``_search_route`` once. The outer-ring retries
    are further A* attempts inside that call, not new entries. The baseline is
    therefore taken once per entry and kept for the whole call. Resetting it on
    each ring would give every attempt a fresh ceiling, and the recorded budget
    would no longer cover the search. A later entry, such as another stand-off
    candidate, takes its own baseline so it is not charged for the previous one.

    Oracle ``segment_clear`` calls made before the first entry are counted and
    checked against ``_oracle_budget``. They are not charged to the planner
    ceiling. Samples are the ``disk_blocked`` probes made inside
    ``segment_clear``. A direct disk test, such as building the grid, is not
    part of either budget. Each call may also sample only what ``segment_clear``
    visits at ``_segment_step`` for that segment's own length (nothing at all
    past ``MAX_PATH_LENGTH_M``). A denser step fails on that call, including
    during the oracle. Neither check uses pytest-timeout.

    There is no wall-clock stop. The count ceiling already stops the search at
    3/2 of the recorded run. A clock at that same multiple would not fail
    earlier when time follows the sample count, and a slower machine would fail
    a normal run. ``outer_bridge`` is the slow scene: the recorded planner run
    is about 100 s, and the ceiling is 3/2 of that work. Slow, but bounded.

    ``planner_calls_baseline`` and ``planner_samples_baseline`` stay negative
    until the first entry. After the last entry they are the counters to
    subtract for that call.
    """
    call_limit, sample_limit = _fine_footprint_limits(scene, start, bridge)
    oracle_call_limit, oracle_sample_limit = _oracle_budget(scene)
    counts = {
        "segment_clear": 0,
        "samples": 0,
        "planner_calls_baseline": -1,
        "planner_samples_baseline": -1,
    }
    real_clear = mock_goal_nav.segment_clear
    real_disk = mock_goal_nav.disk_blocked
    real_search = mock_goal_nav._search_route
    state = {"depth": 0, "call_samples": 0, "allowed": 0}

    def _disk(x_m: float, y_m: float, boxes: list[tuple[float, float, float, float]], radius_m: float) -> bool:
        if state["depth"]:
            counts["samples"] += 1
            state["call_samples"] += 1
            if state["call_samples"] > state["allowed"]:
                raise AssertionError(
                    f"segment sampled past the fine step for its length ({state['call_samples']} > {state['allowed']})"
                )
            baseline = counts["planner_samples_baseline"]
            if baseline < 0:
                if counts["samples"] > oracle_sample_limit:
                    raise AssertionError(
                        "oracle disk_blocked samples exceeded the fine-footprint budget "
                        f"({counts['samples']} > {oracle_sample_limit})"
                    )
            else:
                used = counts["samples"] - baseline
                if used > sample_limit:
                    raise AssertionError(
                        f"disk_blocked samples exceeded the fine-footprint budget ({used} > {sample_limit})"
                    )
        return real_disk(x_m, y_m, boxes, radius_m)

    def _clear(
        origin: tuple[float, float],
        end: tuple[float, float],
        boxes: list[tuple[float, float, float, float]],
        radius_m: float,
    ) -> bool:
        counts["segment_clear"] += 1
        baseline = counts["planner_calls_baseline"]
        if baseline < 0:
            if counts["segment_clear"] > oracle_call_limit:
                raise AssertionError(
                    "oracle segment_clear calls exceeded the fine-footprint budget "
                    f"({counts['segment_clear']} > {oracle_call_limit})"
                )
        else:
            used = counts["segment_clear"] - baseline
            if used > call_limit:
                raise AssertionError(f"segment_clear calls exceeded the fine-footprint budget ({used} > {call_limit})")
        length = math.hypot(end[0] - origin[0], end[1] - origin[1])
        state["allowed"] = _samples_along(length, radius_m)
        state["call_samples"] = 0
        state["depth"] += 1
        try:
            return real_clear(origin, end, boxes, radius_m)
        finally:
            state["depth"] -= 1

    def _search(*args, **kwargs):
        # One baseline for this entry. Rings inside the real search keep it.
        counts["planner_calls_baseline"] = counts["segment_clear"]
        counts["planner_samples_baseline"] = counts["samples"]
        return real_search(*args, **kwargs)

    monkeypatch.setattr(mock_goal_nav, "disk_blocked", _disk)
    monkeypatch.setattr(mock_goal_nav, "segment_clear", _clear)
    monkeypatch.setitem(globals(), "segment_clear", _clear)
    monkeypatch.setattr(mock_goal_nav, "_search_route", _search)
    return counts


def _assert_recorded_planner_counts(scene: str, counts: dict[str, int]) -> None:
    """Fail when the last ``_search_route`` leaves its recorded planner budget.

    Call after the route and endpoint asserts, so a missing route is reported
    before a count mismatch. The baseline is the counter at that entry. Oracle
    calls before it are not part of either number. Reordering those asserts
    does not move the comparison.

    Calls have no lower floor. A faster correct search, such as one fewer A*
    retry, must not fail. Samples keep a 4/5 floor so a coarser fine step
    cannot shrink the recorded budget without a re-record. A count over the
    in-flight ceiling fails as over that ceiling, not as a stale record.
    """
    call_base = counts["planner_calls_baseline"]
    sample_base = counts["planner_samples_baseline"]
    if call_base < 0 or sample_base < 0:
        raise AssertionError(f"{scene} planner ceiling was never armed")
    calls = counts["segment_clear"] - call_base
    samples = counts["samples"] - sample_base
    call_ceiling = _budget_ceiling(_MEASURED_FINE_CALLS[scene])
    sample_ceiling = _budget_ceiling(_MEASURED_FINE_SAMPLES[scene])
    if calls > call_ceiling:
        raise AssertionError(
            f"{scene} segment_clear calls {calls} exceeded the fine-footprint ceiling ({calls} > {call_ceiling})"
        )
    if samples > sample_ceiling:
        raise AssertionError(
            f"{scene} disk_blocked samples {samples} exceeded the fine-footprint ceiling ({samples} > {sample_ceiling})"
        )
    recorded_samples = _MEASURED_FINE_SAMPLES[scene]
    floor_n = _RECORDED_SAMPLE_FLOOR_NUMERATOR
    floor_d = _RECORDED_SAMPLE_FLOOR_DENOMINATOR
    if samples * floor_d < recorded_samples * floor_n:
        raise AssertionError(
            f"{scene} disk_blocked samples {samples} is under {floor_n}/{floor_d} of the recorded "
            f"{recorded_samples}; re-record the fine-footprint measurement"
        )


# Opening clearance for the walled dropped-south window, in ``_segment_step``
# units. The straight ray meets a wall corner, so the opening is held this many
# steps past the footprint. ``_dropped_south_window`` uses that same distance
# again as the wall thickness. The long face that blocks other stand-off
# centres with small boxes does not use this margin: it builds no walls.
_WINDOW_CLEARANCE_STEPS = 4


def _select_widest_south_gap(south_capped: list[float], dropped: list[tuple[float, float, float]], accept):
    """Widest dropped south sample ``accept`` keeps, or None.

    ``south_capped`` is the sorted capped x positions on the south edge.
    ``dropped`` is the uncapped south samples the cap removed. Gaps are walked
    left to right. A gap whose nearest dropped sample lies outside it is
    skipped. ``accept(pick)`` returns a payload to keep, or None to skip. A
    skip does not raise the width bar, so a later narrower gap can still win.
    A kept gap must be strictly wider than the last one kept, so an equal
    later gap does not replace it. The long-face window accepts every
    geometric candidate. ``_dropped_south_window`` puts the wall and clearance
    test in ``accept``.
    """
    chosen = None
    widest = -1.0
    for index in range(len(south_capped) - 1):
        left, right = south_capped[index], south_capped[index + 1]
        gap = right - left
        mid = (left + right) / 2.0
        if not dropped or gap <= widest:
            continue
        pick = min(dropped, key=lambda point, mid=mid: abs(point[0] - mid))
        if abs(pick[0] - mid) > gap / 2.0:
            continue
        payload = accept(pick)
        if payload is None:
            continue
        widest = gap
        chosen = payload
    return chosen


def _dropped_south_window(
    box: WorldBox,
    full: list[tuple[float, float, float]],
    capped: list[tuple[float, float, float]],
    start: tuple[float, float],
    radius: float,
    clearance: float,
) -> tuple[tuple[float, float, float], list[WorldBox], list[tuple[float, float, float, float]], float, float]:
    """Widest dropped south sample whose opening still clears by ``clearance``.

    Which gap is widest depends on ``MAX_STAND_OFF_CANDIDATES`` and
    ``_even_indexes``. A denser cap can move the widest gap onto a diagonal
    where the fixed opening clips the wall, or leave a thinned neighbour inside
    the opening. Those gaps are not candidates. The window that is kept has a
    ray-sample margin and an opening clearance both at least ``clearance``.
    Opening clearance is the distance from a capped sample's ray to the opening
    edge. Fewer than two capped south samples is its
    own failure: that edge has no opening. A sample on ``y == 0`` makes the
    ray through the opening undefined. If openings exist and none meet the
    margin, the failure says so.
    """
    capped_xy = {mock_goal_nav._point_key(point) for point in capped}
    south_y = min(point[1] for point in full)
    south_capped = sorted(point[0] for point in capped if abs(point[1] - south_y) <= 1e-6)
    if len(south_capped) < 2:
        raise AssertionError("dropped south window needs at least two capped samples to form an opening")
    dropped = [
        point for point in full if abs(point[1] - south_y) <= 1e-6 and mock_goal_nav._point_key(point) not in capped_xy
    ]

    def _accept(pick: tuple[float, float, float]):
        if pick[1] == 0.0:
            raise AssertionError("dropped south sample lies on y=0, so the ray through the opening is undefined")
        wall_y = south_y - 0.25
        cross = pick[0] * (wall_y / pick[1])
        # Several sample intervals past the footprint. The ray meets a wall
        # corner, so the opening adds the wall thickness on top of that clearance.
        thickness = clearance
        half_gap = radius + clearance + thickness
        walls = [
            WorldBox(
                "wall-west",
                ((-12.0 + (cross - half_gap)) / 2.0 * 1000.0, wall_y * 1000.0, 200.0),
                ((cross - half_gap + 12.0) * 1000.0, thickness * 1000.0, 200.0),
            ),
            WorldBox(
                "wall-east",
                (((cross + half_gap) + 12.0) / 2.0 * 1000.0, wall_y * 1000.0, 200.0),
                ((12.0 - (cross + half_gap)) * 1000.0, thickness * 1000.0, 200.0),
            ),
        ]
        scene = mock_goal_nav.obstacles_from_boxes([box, *walls])
        margin = _min_sample_clearance(start, (pick[0], pick[1]), scene, radius)
        opening_clearance = min(abs(x_m * (wall_y / pick[1]) - cross) - half_gap for x_m in south_capped)
        if margin < clearance or opening_clearance < clearance:
            return None
        return (pick, walls, scene, margin, opening_clearance)

    chosen = _select_widest_south_gap(south_capped, dropped, _accept)
    if chosen is None:
        raise AssertionError("no dropped south window meets the clearance margin")
    return chosen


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


def _slit_key(
    free: dict[tuple[int, int], tuple[float, float]],
    point: tuple[float, float],
) -> tuple[int, int]:
    """Grid cell closest to ``point``, within one cell of the planner resolution."""
    key = min(
        free,
        key=lambda item: math.hypot(free[item][0] - point[0], free[item][1] - point[1]),
    )
    gap = math.hypot(free[key][0] - point[0], free[key][1] - point[1])
    assert gap <= mock_goal_nav.GRID_RESOLUTION_M + 1e-9
    return key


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

    def test_start_blocked_does_not_move(self):
        box = WorldBox("block", (0.0, 0.0, 200.0), (400.0, 400.0, 400.0))
        session = MockDualArmSession([box])
        before = _pose(session.env)

        result = session.api.navigate_to_pose(1.5, 0.0, 0.3)

        assert result["ok"] is False
        assert result["reason"] == "start_blocked"
        assert result["settled"] is False
        assert result["plan"]["goal"] == pytest.approx([1.5, 0.0, 0.3])
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_invalid_pose_reports_the_parsed_footprint(self):
        session = MockDualArmSession([], footprint_radius_m=0.42)
        invalid_x = session.api.navigate_to_pose(math.nan, 0.0, 0.0)
        assert invalid_x["reason"] == "invalid_goal"
        assert invalid_x["plan"]["footprint_radius_m"] == pytest.approx(0.42)
        assert session.env.moves == []

        explicit = mock_goal_nav.navigate_to_pose(session.env, 0.0, math.nan, 0.0, footprint_radius_m=0.31)
        assert explicit["reason"] == "invalid_goal"
        assert explicit["plan"]["footprint_radius_m"] == pytest.approx(0.31)

        illegal = mock_goal_nav.navigate_to_pose(session.env, 0.2, 0.0, 0.0, footprint_radius_m=-0.2)
        assert illegal["reason"] == "invalid_goal"
        assert illegal["plan"]["footprint_radius_m"] == DEFAULT_FOOTPRINT_RADIUS_M

        session.env.footprint_radius_m = math.nan
        from_env = mock_goal_nav.navigate_to_pose(session.env, 0.2, 0.0, 0.0)
        assert from_env["reason"] == "invalid_goal"
        assert from_env["plan"]["footprint_radius_m"] == DEFAULT_FOOTPRINT_RADIUS_M

    def test_grid_too_large_is_not_no_path(self, monkeypatch):
        monkeypatch.setattr(mock_goal_nav, "MAX_GRID_CELLS", 1)
        wall = WorldBox("wall", (1000.0, 0.0, 200.0), (200.0, 3000.0, 400.0))
        session = MockDualArmSession([wall])
        obstacles = mock_goal_nav.obstacles_from_boxes(session.env.boxes)
        radius = session.env.footprint_radius_m
        assert segment_clear((0.0, 0.0), (2.0, 0.0), obstacles, radius) is False
        assert disk_blocked(0.0, 0.0, obstacles, radius) is False
        before = _pose(session.env)

        result = session.api.navigate_to_pose(2.0, 0.0, 0.0)

        assert result["reason"] == "grid_too_large"
        assert result["ok"] is False
        assert result["goal_reached"] is False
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

    def test_missing_footprint_attribute_uses_the_default_radius(self):
        env = _EnvWithoutFootprint()
        assert hasattr(env, "footprint_radius_m") is False

        result = mock_goal_nav.navigate_to_pose(env, 0.4, 0.0, 0.0)

        assert result["ok"] is True
        assert result["plan"]["footprint_radius_m"] == DEFAULT_FOOTPRINT_RADIUS_M
        assert env.x_mm == pytest.approx(400.0, abs=1e-6)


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
        radius = session.env.footprint_radius_m
        nearest = min(
            mock_goal_nav._stand_off_candidates(box, radius, 0.4),
            key=lambda item: math.hypot(item[0], item[1]),
        )
        calls: list[tuple[float, float]] = []
        real = mock_goal_nav.plan_xy_route

        def wrapped(start, goal, obstacles, radius):
            calls.append((float(goal[0]), float(goal[1])))
            return real(start, goal, obstacles, radius)

        monkeypatch.setattr(mock_goal_nav, "plan_xy_route", wrapped)
        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["ok"] is True
        assert len(calls) == 1
        assert calls[0] == pytest.approx((nearest[0], nearest[1]), abs=1e-6)
        arrived = (_pose(session.env)[0] / 1000.0, _pose(session.env)[1] / 1000.0)
        assert arrived == pytest.approx(calls[0], abs=1e-6)

    def test_far_side_when_near_stand_off_is_blocked(self):
        """West, north and south stand-offs are blocked; the east face is still chosen."""
        target = WorldBox("crate", (3000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        # Long wall between start and the crate, covering the west stand-off strip.
        wall = WorldBox("wall", (1500.0, 0.0, 200.0), (200.0, 6000.0, 400.0))
        # Lids over the north and south stand-off lines, clear of the east face.
        north = WorldBox("north", (3000.0, 1150.0, 200.0), (1200.0, 500.0, 400.0))
        south = WorldBox("south", (3000.0, -1150.0, 200.0), (1200.0, 500.0, 400.0))
        session = MockDualArmSession([target, wall, north, south])
        obstacles = mock_goal_nav.obstacles_from_boxes(session.env.boxes)
        radius = session.env.footprint_radius_m
        assert disk_blocked(0.0, 0.0, obstacles, radius) is False
        assert disk_blocked(1.85, 0.0, obstacles, radius) is True
        assert disk_blocked(3.0, 1.15, obstacles, radius) is True
        assert disk_blocked(3.0, -1.15, obstacles, radius) is True

        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["ok"] is True, result
        assert result["goal_reached"] is True
        assert result["plan"]["entity_id"] == "crate"
        x_m = _pose(session.env)[0] / 1000.0
        y_m = _pose(session.env)[1] / 1000.0
        lo, hi = target.bounds_mm()
        xmax = float(hi[0]) / 1000.0
        ymin = float(lo[1]) / 1000.0
        ymax = float(hi[1]) / 1000.0
        # East face: past the box, and not the north or south stand-off line.
        assert x_m > xmax
        assert ymin - 1e-6 <= y_m <= ymax + 1e-6
        assert _gap_m(x_m, y_m, target) == pytest.approx(radius + 0.4, abs=1e-6)
        yaw = _pose(session.env)[2]
        assert yaw == pytest.approx(math.atan2(0.0 - y_m, 3.0 - x_m), abs=1e-6)

    def test_over_long_candidate_is_skipped(self, monkeypatch):
        box = WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        session = MockDualArmSession([box])
        radius = session.env.footprint_radius_m
        nearest = min(
            mock_goal_nav._stand_off_candidates(box, radius, 0.4),
            key=lambda item: math.hypot(item[0], item[1]),
        )
        calls: list[tuple[float, float]] = []
        real = mock_goal_nav.plan_xy_route

        def _same(goal: tuple[float, float], candidate: tuple[float, float, float]) -> bool:
            return abs(goal[0] - candidate[0]) <= 1e-6 and abs(goal[1] - candidate[1]) <= 1e-6

        def wrapped(start, goal, obstacles, radius):
            calls.append((float(goal[0]), float(goal[1])))
            if _same(goal, nearest):
                # Longer than the public length cap, so the entity gate must skip it.
                return _over_long_route()
            return real(start, goal, obstacles, radius)

        monkeypatch.setattr(mock_goal_nav, "plan_xy_route", wrapped)
        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["ok"] is True
        assert result["reason"] == "reached"
        assert calls
        assert _same(calls[0], nearest)
        arrived = (_pose(session.env)[0] / 1000.0, _pose(session.env)[1] / 1000.0)
        assert _same(arrived, nearest) is False
        assert any(_same(call, (arrived[0], arrived[1], 0.0)) for call in calls[1:])

    def test_default_stand_off_is_beyond_grasp_reach(self):
        box = WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        session = MockDualArmSession([box])
        result = session.api.navigate_to_entity("crate")
        assert result["ok"] is True
        x_m, y_m = _pose(session.env)[0] / 1000.0, _pose(session.env)[1] / 1000.0
        gap = _gap_m(x_m, y_m, box)
        reach_m = _GRASP_REACH_MM / 1000.0
        default_stand_off = inspect.signature(mock_goal_nav.navigate_to_entity).parameters["stand_off_m"].default
        assert gap == pytest.approx(session.env.footprint_radius_m + default_stand_off, abs=1e-6)
        assert gap > reach_m

        closer = MockDualArmSession([box])
        near_stand_off = mock_goal_nav.MIN_STAND_OFF_M
        near = closer.api.navigate_to_entity("crate", stand_off_m=near_stand_off)
        assert near["ok"] is True
        near_x, near_y = _pose(closer.env)[0] / 1000.0, _pose(closer.env)[1] / 1000.0
        near_gap = _gap_m(near_x, near_y, box)
        assert near_gap == pytest.approx(closer.env.footprint_radius_m + near_stand_off, abs=1e-6)
        assert near_gap <= reach_m

    def test_detection_label_maps_navigation_id_to_box_name(self):
        crate = WorldBox("Crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate-17")
        other = WorldBox("Bin", (0.0, 3000.0, 250.0), (300.0, 300.0, 400.0), entity_id="bin-2")
        session = MockDualArmSession([crate, other])
        assert mock_goal_nav.entity_detection_labels(session.env.boxes) == {"crate-17": "Crate", "bin-2": "Bin"}

        by_name = session.api.navigate_to_entity("Crate")
        assert by_name["reason"] == "unknown_entity"
        assert "detection_label" not in by_name["plan"]
        assert session.env.moves == []

        result = session.api.navigate_to_entity("crate-17", stand_off_m=0.4)
        assert result["ok"] is True
        assert result["plan"]["entity_id"] == "crate-17"
        assert result["plan"]["detection_label"] == "Crate"
        assert "rejected_candidates" not in result["plan"]

    def test_entity_start_blocked_leaves_goal_unset(self):
        box = WorldBox("Crate", (0.0, 0.0, 250.0), (1600.0, 1600.0, 500.0), entity_id="crate-17")
        session = MockDualArmSession([box])
        before = _pose(session.env)

        result = session.api.navigate_to_entity("crate-17")

        assert result["reason"] == "start_blocked"
        assert result["ok"] is False
        assert result["plan"]["goal"] is None
        assert result["plan"]["detection_label"] == "Crate"
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_surrounded_entity_is_no_stand_off(self):
        target = WorldBox("crate", (3000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        walls = [
            WorldBox("west", (1850.0, 0.0, 200.0), (1000.0, 2500.0, 400.0)),
            WorldBox("east", (4150.0, 0.0, 200.0), (1000.0, 2500.0, 400.0)),
            WorldBox("north", (3000.0, 1150.0, 200.0), (3000.0, 1000.0, 400.0)),
            WorldBox("south", (3000.0, -1150.0, 200.0), (3000.0, 1000.0, 400.0)),
        ]
        session = MockDualArmSession([target, *walls])
        obstacles = mock_goal_nav.obstacles_from_boxes(session.env.boxes)
        radius = session.env.footprint_radius_m
        candidates = mock_goal_nav._stand_off_candidates(target, radius, 0.4, start=(0.0, 0.0))
        assert candidates
        assert all(disk_blocked(point[0], point[1], obstacles, radius) for point in candidates)
        assert disk_blocked(0.0, 0.0, obstacles, radius) is False
        before = _pose(session.env)

        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["reason"] == "no_stand_off"
        assert result["ok"] is False
        assert result["plan"]["goal"] is None
        assert result["plan"]["detection_label"] == "crate"
        rejected = result["plan"]["rejected_candidates"]
        assert rejected
        assert all(item["reason"] == "candidate_blocked" for item in rejected)
        assert all(len(item["goal"]) == 3 for item in rejected)
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_entity_path_too_long_when_every_route_is_too_long(self, monkeypatch):
        monkeypatch.setattr(mock_goal_nav, "MAX_PATH_LENGTH_M", 0.05)
        box = WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        session = MockDualArmSession([box])
        before = _pose(session.env)

        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["reason"] == "path_too_long"
        assert result["ok"] is False
        assert result["plan"]["goal"] is None
        rejected = result["plan"]["rejected_candidates"]
        assert rejected
        assert all(item["reason"] == "path_too_long" for item in rejected)
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_entity_grid_too_large_when_a_candidate_cannot_build_a_grid(self, monkeypatch):
        monkeypatch.setattr(mock_goal_nav, "MAX_GRID_CELLS", 1)
        target = WorldBox("crate", (3000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        walls = [
            WorldBox("east", (900.0, 0.0, 200.0), (200.0, 2200.0, 400.0)),
            WorldBox("west", (-900.0, 0.0, 200.0), (200.0, 2200.0, 400.0)),
            WorldBox("north", (0.0, 900.0, 200.0), (2200.0, 200.0, 400.0)),
            WorldBox("south", (0.0, -900.0, 200.0), (2200.0, 200.0, 400.0)),
        ]
        session = MockDualArmSession([target, *walls])
        obstacles = mock_goal_nav.obstacles_from_boxes(session.env.boxes)
        radius = session.env.footprint_radius_m
        assert disk_blocked(0.0, 0.0, obstacles, radius) is False
        candidates = mock_goal_nav._stand_off_candidates(target, radius, 0.4, start=(0.0, 0.0))
        assert candidates
        assert all(segment_clear((0.0, 0.0), (point[0], point[1]), obstacles, radius) is False for point in candidates)
        assert all(disk_blocked(point[0], point[1], obstacles, radius) is False for point in candidates)
        before = _pose(session.env)

        result = session.api.navigate_to_entity("crate")

        assert result["reason"] == "grid_too_large"
        assert result["ok"] is False
        assert any(item["reason"] == "grid_too_large" for item in result["plan"]["rejected_candidates"])
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_mixed_candidate_failures_stay_no_stand_off(self, monkeypatch):
        box = WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        session = MockDualArmSession([box])

        def wrapped(start, goal, obstacles, radius):
            del start, obstacles, radius
            if float(goal[0]) < 0.0:
                return _over_long_route()
            return None

        monkeypatch.setattr(mock_goal_nav, "plan_xy_route", wrapped)
        before = _pose(session.env)
        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["reason"] == "no_stand_off"
        reasons = {item["reason"] for item in result["plan"]["rejected_candidates"]}
        assert "path_too_long" in reasons
        assert "no_path" in reasons
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_entity_path_too_complex_when_every_route_overflows_waypoints(self, monkeypatch):
        box = WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        session = MockDualArmSession([box])

        def wrapped(start, goal, obstacles, radius):
            del start, goal, obstacles, radius
            return _too_many_waypoints()

        monkeypatch.setattr(mock_goal_nav, "plan_xy_route", wrapped)
        before = _pose(session.env)
        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["reason"] == "path_too_complex"
        assert result["ok"] is False
        rejected = result["plan"]["rejected_candidates"]
        assert rejected
        assert all(item["reason"] == "path_too_complex" for item in rejected)
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_mixed_path_too_complex_stays_no_stand_off(self, monkeypatch):
        box = WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        session = MockDualArmSession([box])

        def wrapped(start, goal, obstacles, radius):
            del start, obstacles, radius
            if float(goal[0]) < 0.0:
                return _too_many_waypoints()
            return None

        monkeypatch.setattr(mock_goal_nav, "plan_xy_route", wrapped)
        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["reason"] == "no_stand_off"
        reasons = {item["reason"] for item in result["plan"]["rejected_candidates"]}
        assert "path_too_complex" in reasons
        assert "no_path" in reasons
        assert session.env.moves == []

    def test_entity_goal_too_far_when_every_stand_off_is_beyond_the_distance_cap(self):
        far_mm = (mock_goal_nav.MAX_GOAL_DISTANCE_M + 10.0) * 1000.0
        box = WorldBox("crate", (far_mm, 0.0, 250.0), (400.0, 400.0, 500.0), entity_id="crate")
        session = MockDualArmSession([box])
        before = _pose(session.env)
        result = session.api.navigate_to_entity("crate", stand_off_m=0.4)

        assert result["ok"] is False
        assert result["reason"] == "goal_too_far"
        rejected = result["plan"]["rejected_candidates"]
        assert rejected
        assert all(item["reason"] == "goal_too_far" for item in rejected)
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_small_box_stand_off_candidates_are_unchanged(self):
        box = WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0))
        radius = 0.55
        full = _uncapped_stand_off_candidates(box, radius, 0.4)
        assert len(full) == 12
        assert mock_goal_nav._stand_off_candidates(box, radius, 0.4) == full
        assert mock_goal_nav._stand_off_candidates(box, radius, 0.4, start=(0.0, 0.0)) == full

    def test_large_box_stand_off_candidates_keep_the_nearest(self):
        box = WorldBox("slab", (0.0, 5000.0, 250.0), (10000.0, 400.0, 500.0))
        radius = 0.55
        start = (0.0, 0.0)
        full = _uncapped_stand_off_candidates(box, radius, 0.4)
        capped = mock_goal_nav._stand_off_candidates(box, radius, 0.4, start=start)
        assert len(full) > mock_goal_nav.MAX_STAND_OFF_CANDIDATES
        assert len(capped) <= mock_goal_nav.MAX_STAND_OFF_CANDIDATES
        assert len(capped) < len(full)

        def _distance(point: tuple[float, float, float]) -> float:
            return math.hypot(point[0] - start[0], point[1] - start[1])

        nearest_full = min(full, key=_distance)
        nearest_capped = min(capped, key=_distance)
        assert _distance(nearest_capped) == pytest.approx(_distance(nearest_full))
        assert nearest_capped == pytest.approx(nearest_full)
        capped_xy = {mock_goal_nav._point_key(point) for point in capped}
        full_xy = {mock_goal_nav._point_key(point) for point in full}
        assert capped_xy <= full_xy

    def test_long_face_narrow_free_window_is_still_reached(self):
        """A thinned long face can miss the only free stand-off; the uncapped retry must find it."""
        radius = 0.05
        stand_off = 0.4
        box = WorldBox("slab", (0.0, 2000.0, 250.0), (10000.0, 400.0, 500.0), entity_id="slab")
        start = (0.0, 0.0)
        full = _uncapped_stand_off_candidates(box, radius, stand_off)
        capped = mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start)
        assert mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start, apply_cap=False) == full
        assert len(full) > len(capped)

        capped_xy = {mock_goal_nav._point_key(point) for point in capped}
        south_y = min(point[1] for point in full)
        south_capped = sorted(point[0] for point in capped if abs(point[1] - south_y) <= 1e-6)
        dropped = [
            point
            for point in full
            if abs(point[1] - south_y) <= 1e-6 and mock_goal_nav._point_key(point) not in capped_xy
        ]
        assert len(south_capped) >= 2
        assert dropped

        def _keep(pick: tuple[float, float, float]) -> tuple[float, float, float]:
            return pick

        window = _select_widest_south_gap(south_capped, dropped, _keep)
        assert window is not None
        assert mock_goal_nav._point_key(window) not in capped_xy

        # A 2 cm box on every other pose blocks that centre. Sample spacing is
        # 0.25 m, so the box does not reach the free window one sample away.
        blockers = [
            WorldBox(
                f"block-{index}",
                (point[0] * 1000.0, point[1] * 1000.0, 200.0),
                (20.0, 20.0, 200.0),
            )
            for index, point in enumerate(full)
            if mock_goal_nav._point_key(point) != mock_goal_nav._point_key(window)
        ]
        obstacles = mock_goal_nav.obstacles_from_boxes([box, *blockers])
        assert disk_blocked(start[0], start[1], obstacles, radius) is False
        assert disk_blocked(window[0], window[1], obstacles, radius) is False
        assert all(disk_blocked(point[0], point[1], obstacles, radius) for point in capped)
        assert segment_clear(start, (window[0], window[1]), obstacles, radius) is True

        session = MockDualArmSession([box, *blockers], footprint_radius_m=radius)
        result = session.api.navigate_to_entity("slab", stand_off_m=stand_off)

        assert result["ok"] is True
        assert result["reason"] == "reached"
        arrived = (_pose(session.env)[0] / 1000.0, _pose(session.env)[1] / 1000.0)
        assert arrived == pytest.approx((window[0], window[1]), abs=1e-6)
        assert _gap_m(arrived[0], arrived[1], box) == pytest.approx(radius + stand_off, abs=1e-6)

    def test_goal_too_far_does_not_retry_when_each_edge_keeps_its_nearest(self, monkeypatch):
        """Dropped samples on a face are farther than the kept nearest, so they stay out of range."""
        far_m = mock_goal_nav.MAX_GOAL_DISTANCE_M + 15.0
        box = WorldBox("slab", (far_m * 1000.0, 0.0, 250.0), (10000.0, 400.0, 500.0), entity_id="slab")
        radius = 0.55
        stand_off = 0.4
        start = (0.0, 0.0)
        full = mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start, apply_cap=False)
        capped = mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start)
        assert len(full) > len(capped)
        assert mock_goal_nav._keeps_nearest_on_each_edge(capped, full, start)
        assert all(math.hypot(point[0], point[1]) > mock_goal_nav.MAX_GOAL_DISTANCE_M for point in full)

        calls = _count_stand_off_routes(monkeypatch)
        session = MockDualArmSession([box])
        before = _pose(session.env)
        result = session.api.navigate_to_entity("slab", stand_off_m=stand_off)

        assert calls["n"] == 1
        assert result["ok"] is False
        assert result["reason"] == "goal_too_far"
        rejected = result["plan"]["rejected_candidates"]
        assert len(rejected) == len(capped)
        assert all(item["reason"] == "goal_too_far" for item in rejected)
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_mixed_far_and_blocked_skips_retry_when_dropped_points_cannot_reach(self, monkeypatch):
        """goal_too_far mixed with candidate_blocked does not retry when geometry cannot recover.

        Every edge still holds its nearest sample, and every dropped sample is
        still beyond the distance cap or blocked, so the unthinned set adds nothing.
        """
        far_m = mock_goal_nav.MAX_GOAL_DISTANCE_M + 15.0
        box = WorldBox("slab", (far_m * 1000.0, 0.0, 250.0), (10000.0, 400.0, 500.0), entity_id="slab")
        radius = 0.55
        stand_off = 0.4
        start = (0.0, 0.0)
        full = mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start, apply_cap=False)
        capped = mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start)
        assert len(full) > len(capped)
        assert mock_goal_nav._keeps_nearest_on_each_edge(capped, full, start)
        assert all(math.hypot(point[0], point[1]) > mock_goal_nav.MAX_GOAL_DISTANCE_M for point in full)

        blocked = max(capped, key=lambda point: math.hypot(point[0] - start[0], point[1] - start[1]))
        blocker = WorldBox("blocker", (blocked[0] * 1000.0, blocked[1] * 1000.0, 200.0), (20.0, 20.0, 200.0))
        obstacles = mock_goal_nav.obstacles_from_boxes([box, blocker])
        assert disk_blocked(start[0], start[1], obstacles, radius) is False
        assert disk_blocked(blocked[0], blocked[1], obstacles, radius) is True
        free_capped = [point for point in capped if not disk_blocked(point[0], point[1], obstacles, radius)]
        assert free_capped
        kept = {mock_goal_nav._point_key(point) for point in capped}
        dropped = [point for point in full if mock_goal_nav._point_key(point) not in kept]
        assert dropped
        assert all(
            disk_blocked(point[0], point[1], obstacles, radius)
            or math.hypot(point[0] - start[0], point[1] - start[1]) > mock_goal_nav.MAX_GOAL_DISTANCE_M
            for point in dropped
        )

        calls = _count_stand_off_routes(monkeypatch)
        session = MockDualArmSession([box, blocker])
        before = _pose(session.env)
        result = session.api.navigate_to_entity("slab", stand_off_m=stand_off)

        assert calls["n"] == 1
        assert result["ok"] is False
        assert result["reason"] == "no_stand_off"
        reasons = {item["reason"] for item in result["plan"]["rejected_candidates"]}
        assert reasons == {"goal_too_far", "candidate_blocked"}
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_goal_too_far_retries_when_an_edge_lost_its_nearest_sample(self, monkeypatch):
        """A closer dropped sample can fall inside the distance cap, so the unthinned set is tried."""
        far_m = mock_goal_nav.MAX_GOAL_DISTANCE_M + 15.0
        box = WorldBox("slab", (far_m * 1000.0, 0.0, 250.0), (10000.0, 400.0, 500.0), entity_id="slab")
        radius = 0.55
        stand_off = 0.4
        start = (0.0, 0.0)
        real = mock_goal_nav._stand_off_candidates

        def drop_nearest(*args, **kwargs):
            points = real(*args, **kwargs)
            if kwargs.get("apply_cap", True):
                nearest = min(points, key=lambda point: math.hypot(point[0] - start[0], point[1] - start[1]))
                return [point for point in points if point is not nearest]
            return points

        monkeypatch.setattr(mock_goal_nav, "_stand_off_candidates", drop_nearest)
        capped = drop_nearest(box, radius, stand_off, start=start)
        full = real(box, radius, stand_off, start=start, apply_cap=False)
        assert not mock_goal_nav._keeps_nearest_on_each_edge(capped, full, start)

        calls = _count_stand_off_routes(monkeypatch)
        session = MockDualArmSession([box])
        result = session.api.navigate_to_entity("slab", stand_off_m=stand_off)

        assert calls["n"] == 2
        assert result["reason"] == "goal_too_far"
        assert len(result["plan"]["rejected_candidates"]) == len(full)
        assert session.env.moves == []

    def test_grid_too_large_skips_retry_when_no_uncapped_pose_can_succeed(self, monkeypatch):
        """Every face's grid is already too large and no straight segment is clear."""
        monkeypatch.setattr(mock_goal_nav, "MAX_GRID_CELLS", 1)
        radius = 0.05
        stand_off = 0.4
        box = WorldBox("slab", (0.0, 2000.0, 250.0), (10000.0, 400.0, 500.0), entity_id="slab")
        start = (0.0, 0.0)
        full = mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start, apply_cap=False)
        capped = mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start)
        assert len(full) > len(capped)
        south_y = min(point[1] for point in full)
        wall = WorldBox("wall", (0.0, (south_y - 0.25) * 1000.0, 200.0), (24000.0, 40.0, 200.0))
        obstacles = mock_goal_nav.obstacles_from_boxes([box, wall])
        assert mock_goal_nav.disk_blocked(start[0], start[1], obstacles, radius) is False
        assert all(mock_goal_nav.disk_blocked(point[0], point[1], obstacles, radius) is False for point in full)
        assert all(not segment_clear(start, (point[0], point[1]), obstacles, radius) for point in full)
        assert mock_goal_nav._build_grid(start, start, obstacles, radius) is None

        calls = _count_stand_off_routes(monkeypatch)
        session = MockDualArmSession([box, wall], footprint_radius_m=radius)
        before = _pose(session.env)
        result = session.api.navigate_to_entity("slab", stand_off_m=stand_off)

        assert calls["n"] == 1
        assert result["ok"] is False
        assert result["reason"] == "grid_too_large"
        rejected = result["plan"]["rejected_candidates"]
        assert len(rejected) == len(capped)
        assert all(item["reason"] == "grid_too_large" for item in rejected)
        assert _pose(session.env) == before
        assert session.env.moves == []

    def test_grid_too_large_still_retries_a_clear_dropped_segment(self, monkeypatch):
        """Kept poses cannot build a grid, but a thinned-out sample still has a clear segment."""
        monkeypatch.setattr(mock_goal_nav, "MAX_GRID_CELLS", 1)
        radius = 0.05
        stand_off = 0.4
        box = WorldBox("slab", (0.0, 2000.0, 250.0), (10000.0, 400.0, 500.0), entity_id="slab")
        start = (0.0, 0.0)
        full = mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start, apply_cap=False)
        capped = mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start)
        assert len(full) > len(capped)

        step = mock_goal_nav._segment_step(radius)
        clearance = _WINDOW_CLEARANCE_STEPS * step
        window, walls, obstacles, window_margin, opening_clearance = _dropped_south_window(
            box, full, capped, start, radius, clearance
        )

        assert mock_goal_nav._point_key(window) not in {mock_goal_nav._point_key(point) for point in capped}
        assert disk_blocked(start[0], start[1], obstacles, radius) is False
        assert disk_blocked(window[0], window[1], obstacles, radius) is False
        assert segment_clear(start, (window[0], window[1]), obstacles, radius) is True
        assert all(not segment_clear(start, (point[0], point[1]), obstacles, radius) for point in capped)
        assert mock_goal_nav._build_grid(start, (window[0], window[1]), obstacles, radius) is None
        assert window_margin >= clearance
        assert opening_clearance >= clearance

        calls = _count_stand_off_routes(monkeypatch)
        session = MockDualArmSession([box, *walls], footprint_radius_m=radius)
        result = session.api.navigate_to_entity("slab", stand_off_m=stand_off)

        assert calls["n"] == 2
        assert result["ok"] is True
        assert result["reason"] == "reached"
        arrived = (_pose(session.env)[0] / 1000.0, _pose(session.env)[1] / 1000.0)
        assert arrived == pytest.approx((window[0], window[1]), abs=1e-6)

    def test_mixed_grid_too_large_still_retries_uncapped_samples(self, monkeypatch):
        """An oversized grid on some poses does not skip poses that might still be reached.

        ``grid_too_large`` still wins as the reported reason when any pose could
        not build a grid. The unthinned pass is what shows the skip was not taken.
        """
        box = WorldBox("slab", (0.0, 2000.0, 250.0), (10000.0, 400.0, 500.0), entity_id="slab")
        radius = 0.55
        stand_off = 0.4
        start = (0.0, 0.0)
        full = mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start, apply_cap=False)
        capped = mock_goal_nav._stand_off_candidates(box, radius, stand_off, start=start)
        assert len(full) > len(capped)

        def search(_start, goal, _obstacles, _radius):
            if float(goal[0]) > 0.0:
                return None, "grid_too_large"
            return None, "no_path"

        monkeypatch.setattr(mock_goal_nav, "_search_route", search)
        calls = _count_stand_off_routes(monkeypatch)
        session = MockDualArmSession([box])
        result = session.api.navigate_to_entity("slab", stand_off_m=stand_off)

        assert calls["n"] == 2
        assert result["reason"] == "grid_too_large"
        rejected = result["plan"]["rejected_candidates"]
        assert len(rejected) == len(full)
        assert len(rejected) > len(capped)
        reasons = {item["reason"] for item in rejected}
        assert reasons == {"grid_too_large", "no_path"}
        assert session.env.moves == []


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

    def test_search_route_arms_the_ceiling_for_every_entry(self, monkeypatch):
        """The hang guard arms on ``_search_route``, not on this module's ``plan_xy_route`` name.

        ``plan_xy_route``, ``navigate_to_pose`` and ``_planned_route`` each call the
        module-global ``_search_route`` while the real planner is installed. An open
        floor is one straight cast, so this stays far under the recorded inner-bridge
        ceiling. Each entry records the counters at that moment, and the cast after
        that baseline is what shows the entry was charged.
        """
        start = (0.0, 0.0)
        goal = (0.3, 0.0)
        counts = _bound_fine_footprint_search(
            monkeypatch,
            scene="inner_bridge",
            start=start,
            bridge=goal,
        )
        route = plan_xy_route(start, goal, [], 0.2)
        assert route is not None
        assert route[-1] == pytest.approx(goal, abs=1e-6)
        assert counts["planner_calls_baseline"] == 0
        assert counts["segment_clear"] > counts["planner_calls_baseline"]

        before_pose = counts["segment_clear"]
        session = MockDualArmSession([])
        result = session.api.navigate_to_pose(goal[0], goal[1], 0.0)
        assert result["ok"] is True
        assert counts["planner_calls_baseline"] == before_pose
        assert counts["segment_clear"] > before_pose

        before_planned = counts["segment_clear"]
        found, reason = mock_goal_nav._planned_route(start, goal, [], 0.2)
        assert reason is None
        assert found is not None
        assert found[-1] == pytest.approx(goal, abs=1e-6)
        assert counts["planner_calls_baseline"] == before_planned
        assert counts["segment_clear"] > before_planned

    def test_inner_tier_keeps_the_bridge_past_the_nearest_budget(self, monkeypatch):
        """Nearest free cells are a sealed pocket. The only line of sight out is past the budget.

        The bridge is inside the first search radius and outside the nearest 64 free cells.
        Those 64 cells cannot walk to the goal, so trimming the inner tier reports no path.
        The inner tier ray-casts every free cell in that disk. ``_START_LINK_BUDGET`` does
        not limit the cast. ``_bound_fine_footprint_search`` stops the test when the
        planner's segment checks or samples pass this scene's recorded ceiling, or
        when one call samples finer than its own length allows. The ceiling arms at
        ``_search_route``, so ``navigate_to_pose`` and ``navigate_to_entity`` are held
        to the same budget. Oracle work before that entry has its own ceiling and is
        not charged to the planner. pytest-timeout is not required.

        No wall-clock stop is installed. ``outer_bridge`` normally takes about 100 s,
        and its ceiling is 3/2 of that recorded work. The run is slow, but it is
        bounded by the count ceiling. A clock at the same multiple would not fail
        sooner when time follows the sample count, and a slower machine would fail
        a normal run.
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
        counts = _bound_fine_footprint_search(
            monkeypatch,
            scene="inner_bridge",
            start=start,
            bridge=bridge,
        )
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
        bridge_key = _slit_key(free, bridge)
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
        assert bridge_key in visible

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
        _assert_recorded_planner_counts("inner_bridge", counts)

    def test_outer_tier_keeps_the_bridge_past_the_nearest_budget(self, monkeypatch):
        """The only line of sight out of the ring sits past that ring's nearest 64 cells.

        The slit is in the 1.5–3 m band. Closer free cells fill the sealed room, so a
        nearest-64 sample never rays the bridge. The bridge is not on the free-grid
        component of those 64 cells. Sector samples or the same-ring full ray-cast
        still link it, and the route uses that outer-tier link.

        Sector rays stay within ``_OUTER_LINK_CAP`` and the fallback stays within
        ``_FALLBACK_LINK_CAP``. Those caps limit how many rays run. They do not
        limit the fine step along each ray, and the inner disk is not under either
        cap. The recorded casts are asserted against those caps. The hang guard is
        a recorded planner ceiling that does not grow when the caps do, plus the
        fine step on each call. It arms at ``_search_route`` and does not charge
        the oracle checks above. Those checks have their own ceiling.

        No wall-clock stop is installed. This scene's recorded planner run is about
        100 s, and the ceiling is 3/2 of that work. The run is slow, but it is
        bounded by the count ceiling. A clock at the same multiple would not fail
        sooner when time follows the sample count, and a slower machine would fail
        a normal run.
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
        counts = _bound_fine_footprint_search(
            monkeypatch,
            scene="outer_bridge",
            start=start,
            bridge=bridge,
        )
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
        bridge_key = _slit_key(free, bridge)
        nearest_keys = {item[1] for item in ring[:budget]}
        assert bridge_key not in nearest_keys
        pocket = _free_grid_component(free, [key for _dist, key, _point in ring[:budget]])
        assert bridge_key not in pocket

        tier_links: list[tuple[float, set[tuple[int, int]], str]] = []
        fallback_casts: list[int] = []
        real_links = mock_goal_nav._budgeted_start_links
        real_fallback = mock_goal_nav._fallback_ring_links

        def _record_links(*args, **kwargs):
            links = real_links(*args, **kwargs)
            tier_links.append((float(kwargs["inner_m"]), _link_keys(links), "sample"))
            return links

        def _record_fallback(*args, **kwargs):
            checked = kwargs["checked"]
            before = len(checked)
            links = real_fallback(*args, **kwargs)
            tier_links.append((float(kwargs["inner_m"]), _link_keys(links), "fallback"))
            fallback_casts.append(len(checked) - before)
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
        assert fallback_casts
        assert all(count <= mock_goal_nav._FALLBACK_LINK_CAP for count in fallback_casts)
        _assert_recorded_planner_counts("outer_bridge", counts)

    def test_outer_tier_keeps_a_connected_bridge_past_the_nearest_budget(self, monkeypatch):
        """The ring's only line of sight shares a free-grid component with its nearest 64 cells.

        The slit is in the 1.5–3 m band and ranks past those 64. They sit in a hidden
        chamber of the same eight-neighbour component, so dropping every connected
        cell leaves the slit unlinked. The nearer-and-farther sector sample also
        misses it. The same-ring capped ray-cast is what links the slit.

        That fallback is at most ``_FALLBACK_LINK_CAP`` rays, and the sector sample
        is at most ``_OUTER_LINK_CAP``. The fine step along each ray is a separate
        check, and the inner disk is not under either ray cap. The recorded casts
        are asserted against those caps. ``_bound_fine_footprint_search`` stops a
        planner run that passes the recorded call or sample ceiling. The ring scan
        above is oracle work: it is outside the planner record and is held by the
        oracle ceiling instead.

        No wall-clock stop is installed. ``outer_bridge`` normally takes about 100 s,
        and its ceiling is 3/2 of that recorded work. The run is slow, but it is
        bounded by the count ceiling. A clock at the same multiple would not fail
        sooner when time follows the sample count, and a slower machine would fail
        a normal run.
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
        counts = _bound_fine_footprint_search(
            monkeypatch,
            scene="connected_bridge",
            start=start,
            bridge=bridge,
        )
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
        bridge_key = _slit_key(free, bridge)
        nearest_keys = {item[1] for item in ring[:budget]}
        assert bridge_key not in nearest_keys
        assert ring[budget - 1][0] + 1e-6 < bridge_dist
        assert bridge_key in _free_grid_component(free, [key for _dist, key, _point in ring[:budget]])
        visible = [key for _dist, key, point in ring if segment_clear(start, point, obstacles, radius)]
        assert bridge_key in visible
        assert all(key not in nearest_keys for key in visible)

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
        fallback_casts: list[int] = []
        real_links = mock_goal_nav._budgeted_start_links
        real_fallback = mock_goal_nav._fallback_ring_links

        def _record_links(*args, **kwargs):
            links = real_links(*args, **kwargs)
            tier_links.append((float(kwargs["inner_m"]), _link_keys(links), "sample"))
            return links

        def _record_fallback(*args, **kwargs):
            checked = kwargs["checked"]
            before = len(checked)
            links = real_fallback(*args, **kwargs)
            tier_links.append((float(kwargs["inner_m"]), _link_keys(links), "fallback"))
            fallback_casts.append(len(checked) - before)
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
        assert fallback_casts
        assert all(count <= mock_goal_nav._FALLBACK_LINK_CAP for count in fallback_casts)
        _assert_recorded_planner_counts("connected_bridge", counts)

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

        counts = {"segment_clear": 0, "start_links": 0, "link_clear": 0, "fallback_calls": 0, "fallback_clear": 0}
        depth = {"links": 0, "fallback": 0}
        real_clear = mock_goal_nav.segment_clear
        real_links = mock_goal_nav._budgeted_start_links
        real_fallback = mock_goal_nav._fallback_ring_links

        def _clear(*args, **kwargs):
            counts["segment_clear"] += 1
            if depth["links"]:
                counts["link_clear"] += 1
            if depth["fallback"]:
                counts["fallback_clear"] += 1
            return real_clear(*args, **kwargs)

        def _links(*args, **kwargs):
            counts["start_links"] += 1
            depth["links"] += 1
            try:
                return real_links(*args, **kwargs)
            finally:
                depth["links"] -= 1

        def _fallback(*args, **kwargs):
            counts["fallback_calls"] += 1
            depth["fallback"] += 1
            try:
                return real_fallback(*args, **kwargs)
            finally:
                depth["fallback"] -= 1

        monkeypatch.setattr(mock_goal_nav, "segment_clear", _clear)
        monkeypatch.setattr(mock_goal_nav, "_budgeted_start_links", _links)
        monkeypatch.setattr(mock_goal_nav, "_fallback_ring_links", _fallback)
        result = session.api.navigate_to_pose(4.0, 0.0, 0.0)

        assert result["ok"] is True
        assert result["goal_reached"] is True
        assert result["reason"] == "reached"
        assert _pose(session.env) == pytest.approx((4000.0, 0.0, 0.0), abs=1e-6)
        assert 4.0 < result["plan"]["path_length_m"] <= mock_goal_nav.MAX_PATH_LENGTH_M
        # The detour is connected inside the first disk, so outer rings are not scanned.
        assert counts["start_links"] == 1
        assert counts["fallback_calls"] == 0
        assert counts["fallback_clear"] == 0
        span = int(math.ceil(mock_goal_nav._START_LINK_RADII_M[0] / mock_goal_nav.GRID_RESOLUTION_M))
        disk_cap = (2 * span + 3) ** 2
        assert 1 <= counts["link_clear"] <= disk_cap
        grid = mock_goal_nav._build_grid((0.0, 0.0), (4.0, 0.0), obstacles, radius)
        assert grid is not None
        # Bound by this wall's free cells, not MAX_GRID_CELLS. A* casts neighbours
        # from the cells it expands; three neighbour-sets cover the measured search.
        assert counts["segment_clear"] <= len(grid[3]) * 3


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


class TestRouteContract:
    def test_segment_clear_rejects_past_the_length_bound(self):
        limit = mock_goal_nav.MAX_PATH_LENGTH_M
        assert segment_clear((0.0, 0.0), (limit, 0.0), [], 0.1) is True
        assert segment_clear((0.0, 0.0), (limit + mock_goal_nav._SEGMENT_STEP_M, 0.0), [], 0.1) is False

    @_timeout(5)
    def test_fine_footprint_keeps_its_step_on_a_max_length_segment(self, monkeypatch):
        """A max-length fine segment keeps the fine step, and stops at that sample count.

        The finest step across 20 m is about 4001 samples. The counter fails the
        test as soon as a change samples past that, so the case cannot hang.
        """
        limit = mock_goal_nav.MAX_PATH_LENGTH_M
        seen: list[float] = []
        budget = {"limit": 0}
        real = mock_goal_nav.disk_blocked

        def counting(x_m, y_m, obstacles, radius_m):
            seen.append(x_m)
            if len(seen) > budget["limit"]:
                raise AssertionError("segment sampling exceeded the length-cap sample count")
            return real(x_m, y_m, obstacles, radius_m)

        monkeypatch.setattr(mock_goal_nav, "disk_blocked", counting)
        default_steps = int(math.ceil(limit / mock_goal_nav._SEGMENT_STEP_M))
        budget["limit"] = default_steps + 1
        assert segment_clear((0.0, 0.0), (limit, 0.0), [], DEFAULT_FOOTPRINT_RADIUS_M) is True
        assert len(seen) == default_steps + 1
        assert seen == pytest.approx([limit * index / default_steps for index in range(default_steps + 1)])
        finest_steps = int(math.ceil(limit / mock_goal_nav._MIN_SEGMENT_STEP_M))
        assert default_steps < finest_steps

        seen.clear()
        fine = 0.001
        fine_step = mock_goal_nav._segment_step(fine)
        assert fine_step == mock_goal_nav._MIN_SEGMENT_STEP_M
        fine_steps = int(math.ceil(limit / fine_step))
        budget["limit"] = fine_steps + 1
        assert segment_clear((0.0, 0.0), (limit, 0.0), [], fine) is True
        assert len(seen) == fine_steps + 1
        assert seen == pytest.approx([limit * index / fine_steps for index in range(fine_steps + 1)])

    @_timeout(5)
    def test_long_fine_segment_rejects_obstacle_narrower_than_the_coarse_gap(self):
        """A speck between coarse samples still blocks a max-length fine segment."""
        radius = 0.001
        limit = mock_goal_nav.MAX_PATH_LENGTH_M
        fine_step = mock_goal_nav._segment_step(radius)
        coarse = mock_goal_nav._SEGMENT_STEP_M
        assert fine_step < coarse
        fine_steps = int(math.ceil(limit / fine_step))
        coarse_steps = int(math.ceil(limit / coarse))
        left = limit * (coarse_steps // 2) / coarse_steps
        right = limit * (coarse_steps // 2 + 1) / coarse_steps
        centre = (left + right) / 2.0
        index = min(range(fine_steps + 1), key=lambda item: abs(limit * item / fine_steps - centre))
        sample = limit * index / fine_steps
        assert left < sample < right
        half = fine_step * 0.4
        obstacle = [(sample - half, -0.01, sample + half, 0.01)]
        assert obstacle[0][2] - obstacle[0][0] < right - left
        assert disk_blocked(left, 0.0, obstacle, radius) is False
        assert disk_blocked(right, 0.0, obstacle, radius) is False
        assert disk_blocked(sample, 0.0, obstacle, radius) is True
        assert segment_clear((0.0, 0.0), (limit, 0.0), obstacle, radius) is False

    def test_plan_xy_route_drops_a_route_that_fails_the_gate(self, monkeypatch):
        monkeypatch.setattr(mock_goal_nav, "MAX_PATH_LENGTH_M", 0.2)
        assert plan_xy_route((0.0, 0.0), (1.0, 0.0), [], 0.1) is None
        session = MockDualArmSession([])
        result = session.api.navigate_to_pose(1.0, 0.0, 0.0)
        assert result["reason"] == "path_too_long"
        assert result["ok"] is False
        assert session.env.moves == []

    def test_execution_gate_rejects_too_many_waypoints(self):
        start = (0.0, 0.0)
        route = [(index * 0.01, 0.0) for index in range(1, mock_goal_nav.MAX_WAYPOINTS + 2)]
        reason, _length, split = mock_goal_nav._execution_gate(start, route)
        assert reason == "path_too_complex"
        assert len(split) == mock_goal_nav.MAX_WAYPOINTS + 1

    def test_samples_include_each_endpoint_once(self):
        assert mock_goal_nav._samples(1.0, 1.0) == [1.0]
        assert mock_goal_nav._samples(0.5, 0.0, step_m=0.25) == mock_goal_nav._samples(0.0, 0.5, step_m=0.25)
        points = mock_goal_nav._samples(0.0, 0.5, step_m=0.25)
        assert points[0] == pytest.approx(0.0)
        assert points[-1] == pytest.approx(0.5)
        assert len(points) == len(set(points))

    def test_sector_sample_is_a_cap_not_a_quota(self):
        short = [(0.2, 1, 0), (0.1, 0, 0)]
        assert mock_goal_nav._sector_near_and_far(short, 4) == [(0.1, 0, 0), (0.2, 1, 0)]
        longer = [(float(index), index, 0) for index in range(6)]
        picked = mock_goal_nav._sector_near_and_far(longer, 4)
        assert len(picked) == 4
        assert [item[0] for item in picked] == [0.0, 1.0, 4.0, 5.0]

    def test_fallback_ray_cast_stops_at_the_limit(self):
        start = (0.0, 0.0)
        goal = (4.0, 0.0)
        grid = mock_goal_nav._build_grid(start, goal, [], 0.05)
        assert grid is not None
        origin_x, origin_y, resolution, free = grid
        checked: set[tuple[int, int]] = set()
        links = mock_goal_nav._fallback_ring_links(
            start,
            [],
            0.05,
            free,
            origin_x,
            origin_y,
            resolution,
            inner_m=1.5,
            reach_m=3.0,
            checked=checked,
            limit=7,
        )
        assert len(checked) == 7
        assert len(links) <= 7

    def test_final_turn_is_split_to_the_base_limit(self):
        session = MockDualArmSession([])
        session.env.base_step_limits = (1.0, 0.5)
        result = session.api.navigate_to_pose(0.3, 0.0, 1.2)
        assert result["ok"] is True
        assert _pose(session.env) == pytest.approx((300.0, 0.0, 1.2), abs=1e-6)
        yaw_moves = [move for move in session.env.moves if abs(float(move["dyaw_rad"])) > 1e-9]
        assert len(yaw_moves) >= 3
        for move in session.env.moves:
            assert math.hypot(float(move["dx_m"]), float(move["dy_m"])) <= 1.0 + 1e-9
            assert abs(float(move["dyaw_rad"])) <= 0.5 + 1e-9

    def test_tighter_step_limit_blocks_before_any_command(self):
        session = MockDualArmSession([])
        session.env.base_step_limits = (0.01, math.pi)
        result = session.api.navigate_to_pose(1.2, 0.0, 0.0)
        assert result["reason"] == "path_too_complex"
        assert result["ok"] is False
        assert session.env.moves == []

    @_timeout(5)
    def test_small_footprint_samples_finer_without_shrinking_the_length_cap(self):
        assert mock_goal_nav._segment_step(DEFAULT_FOOTPRINT_RADIUS_M) == mock_goal_nav._SEGMENT_STEP_M
        assert mock_goal_nav._segment_step(10.0) == mock_goal_nav._SEGMENT_STEP_M
        radius = 0.002
        step = mock_goal_nav._segment_step(radius)
        assert step == pytest.approx(mock_goal_nav._MIN_SEGMENT_STEP_M)
        assert step < mock_goal_nav._SEGMENT_STEP_M
        speck = [(0.0095, -0.0005, 0.0105, 0.0005)]
        assert disk_blocked(0.0, 0.0, speck, radius) is False
        assert disk_blocked(0.02, 0.0, speck, radius) is False
        assert disk_blocked(0.01, 0.0, speck, radius) is True
        assert segment_clear((0.0, 0.0), (0.02, 0.0), speck, radius) is False
        assert segment_clear((0.0, 0.0), (mock_goal_nav.MAX_PATH_LENGTH_M, 0.0), [], radius) is True
        assert segment_clear((0.0, 0.0), (mock_goal_nav.MAX_PATH_LENGTH_M + 0.05, 0.0), [], radius) is False
        assert mock_goal_nav._segment_step(0.001) == mock_goal_nav._MIN_SEGMENT_STEP_M


class TestNavigationResultSurface:
    def test_result_is_json_and_has_navigation_fields(self):
        session = MockDualArmSession([])
        result = session.api.navigate_to_pose(0.3, -0.1, 0.2)
        parsed = json.loads(json.dumps(result, allow_nan=False))
        for key in ("ok", "goal_reached", "settled", "stop_confirmation", "reason"):
            assert key in parsed
        assert parsed["ok"] is True
        assert parsed["goal_reached"] is True
        assert parsed["reason"] == "reached"

    def test_action_index_dispatches_navigation(self):
        box = WorldBox("crate", (1000.0, 0.0, 250.0), (400.0, 400.0, 500.0))
        session = MockDualArmSession([box])
        index = _build_action_index(session.api)
        assert "navigate_to_pose" in index
        assert "navigate_to_entity" in index

        pose = index["navigate_to_pose"](0.2, 0.0, 0.0)
        entity = index["navigate_to_entity"]("crate", stand_off_m=0.4)
        json.dumps(pose, allow_nan=False)
        json.dumps(entity, allow_nan=False)
        assert pose["ok"] is True
        assert entity["ok"] is True
        assert entity["plan"]["detection_label"] == "crate"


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
