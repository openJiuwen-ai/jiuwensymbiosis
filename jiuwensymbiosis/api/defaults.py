# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Reusable action implementations, as plain functions.

Most actions have an implementation that works on any body meeting the Env
contract: ``goto_xyzr`` is ``env.move_to_flange(...)``, ``navigate_relative`` is
``env.navigate_relative(...)``. Those live here so a new adapter does not rewrite
them — but as **functions it calls**, not as a base class it inherits:

    class PiperApi(BaseRobotApi):
        @implements(MOVE_DIRECTION)
        def move_direction(self, direction: str, distance_mm: float) -> dict:
            return defaults.move_direction(self, direction, distance_mm)

Inheritance would bundle: taking ``goto_xyzr`` would mean taking ``get_pose``,
``get_home_pose`` and ``move_direction`` too, and the MRO decided which of two
mixins won when both defined a name. A function has neither problem, and — the
point of the shape — **the adapter file lists every action the body offers**,
instead of that list being spread across a base-class tuple.

Each function takes the api object first (``api``) and reads ``api.env``.
Adapter-specific geometry can be supplied explicitly as an implementation-only
callback; it does not change the action's public signature.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

from jiuwensymbiosis.errors import PreDispatchRefusal

logger = logging.getLogger(__name__)


def pose_to_dict(pose: Any) -> dict:
    """Best-effort vendor-pose object → dict.

    Tolerates both the SCARA convention (``.r``) and the 6-DoF convention
    (``.rx/.ry/.rz``); only the fields the pose actually exposes are emitted.
    A Mapping is read by key, so a dict-shaped pose is not silently empty.
    """
    out: dict[str, float] = {}
    for key in ("x", "y", "z", "rx", "ry", "rz", "r"):
        val = pose_coord(pose, key, default=None)
        if val is not None:
            out[key] = float(val)
    return out


def pose_coord(pose: Any, name: str, default: Any = ...) -> Any:
    """Read one pose field from an attribute object or a Mapping."""
    if isinstance(pose, Mapping):
        if name in pose:
            return pose[name]
        if default is not ...:
            return default
        raise PreDispatchRefusal(f"current pose unreadable (missing {name})")
    if hasattr(pose, name) or default is not ...:
        val = getattr(pose, name, default if default is not ... else None)
        if val is not ...:
            return val
    raise PreDispatchRefusal(f"current pose unreadable (missing {name})")


# Base-frame unit offsets per direction word (arm faces +x; +y is left; +z up).
DIRECTION_OFFSETS: dict[str, tuple[float, float, float]] = {
    "forward": (1.0, 0.0, 0.0),
    "back": (-1.0, 0.0, 0.0),
    "backward": (-1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0),
    "right": (0.0, -1.0, 0.0),
    "up": (0.0, 0.0, 1.0),
    "down": (0.0, 0.0, -1.0),
}

# One-shot stash used by SafetyRail: the rail resolves the flange target from
# a single pose sample during before_tool_call, and move_direction consumes it
# so a later live read cannot invent a different command.
_APPROVED_DIRECTION_TARGET_ATTR = "_jw_approved_direction_target"


def store_approved_direction_target(api: Any, target: Any) -> None:
    """Remember one resolved ``direction_target`` result for the next move."""
    if api is None:
        return
    setattr(api, _APPROVED_DIRECTION_TARGET_ATTR, target)


def take_approved_direction_target(
    api: Any,
    direction: Any = None,
    distance_mm: Any = None,
) -> Any | None:
    """Pop the stashed target, or ``None`` when the caller must resolve live.

    When ``direction`` / ``distance_mm`` are given, a leftover target for a
    different request is discarded so this call resolves itself again.
    """
    if api is None:
        return None
    target = getattr(api, _APPROVED_DIRECTION_TARGET_ATTR, None)
    try:
        delattr(api, _APPROVED_DIRECTION_TARGET_ATTR)
    except AttributeError:
        pass
    if target is None:
        return None
    if direction is None and distance_mm is None:
        return target
    if not _target_matches_request(target, direction, distance_mm):
        logger.info(
            "discarding stashed move_direction target: stored %s/%s, this call is %s/%s",
            getattr(target, "direction", None),
            getattr(target, "distance_mm", None),
            direction,
            distance_mm,
        )
        return None
    return target


def _target_matches_request(target: Any, direction: Any, distance_mm: Any) -> bool:
    try:
        key, dist = parse_direction_distance(direction, distance_mm)
    except Exception:
        return False
    try:
        return str(target.direction) == key and float(target.distance_mm) == dist
    except (TypeError, ValueError, AttributeError):
        return False


def clear_approved_direction_target(api: Any) -> None:
    """Drop a leftover stash (tool skipped or hook finished)."""
    take_approved_direction_target(api)


def parse_direction_distance(direction: Any, distance_mm: Any) -> tuple[str, float]:
    """Normalize a ``move_direction`` pair, or refuse before any motion.

    Non-string ``direction`` values are stringified so a typo like ``5`` is a
    marked ``ValueError``, not an ``AttributeError``.
    """
    key = str(direction or "").strip().lower()
    if key not in DIRECTION_OFFSETS:
        raise PreDispatchRefusal(f"unknown direction {direction!r}; expected one of {sorted(DIRECTION_OFFSETS)}")
    try:
        dist = float(distance_mm)
    except (TypeError, ValueError) as exc:
        raise PreDispatchRefusal("distance_mm must be finite and positive; the direction controls the sign") from exc
    if not math.isfinite(dist) or dist <= 0:
        raise PreDispatchRefusal("distance_mm must be finite and positive; the direction controls the sign")
    return key, dist


def direction_target(
    api: Any,
    direction: Any,
    distance_mm: Any,
    *,
    flange_to_tip: Callable[[Any], dict[str, float]] | None = None,
    pose: Any = None,
) -> SimpleNamespace:
    """Resolve direction and distance against one flange sample.

    Returns ``direction``, ``distance_mm``, ``flange`` (the command pose) and
    ``tip`` (xyz in the frame ``flange_to_tip`` produces, or the flange itself).
    A failed live read raises :class:`PreDispatchRefusal`: nothing has been sent.
    """
    key, dist = parse_direction_distance(direction, distance_mm)
    if flange_to_tip is None:
        maybe = getattr(api, "flange_to_tip", None)
        if callable(maybe):
            flange_to_tip = maybe
    if pose is None:
        env = getattr(api, "env", None)
        getter = getattr(env, "get_flange_pose", None)
        if not callable(getter):
            raise PreDispatchRefusal("current pose unreadable (no get_flange_pose)")
        try:
            pose = getter()
        except PreDispatchRefusal:
            raise
        except Exception as exc:
            raise PreDispatchRefusal(f"current pose unreadable ({exc})") from exc
    ux, uy, uz = DIRECTION_OFFSETS[key]
    try:
        tx = float(pose_coord(pose, "x")) + ux * dist
        ty = float(pose_coord(pose, "y")) + uy * dist
        tz = float(pose_coord(pose, "z")) + uz * dist

        def _orient(name: str, fallback: float) -> float:
            val = pose_coord(pose, name, default=fallback)
            return fallback if val is None else float(val)

        rz_default = _orient("r", 0.0)
        target = SimpleNamespace(
            x=tx,
            y=ty,
            z=tz,
            rx=_orient("rx", 180.0),
            ry=_orient("ry", 0.0),
            rz=_orient("rz", rz_default),
        )
        reported = flange_to_tip(target) if flange_to_tip is not None else pose_to_dict(target)
        tip_xyz = {axis: float(reported[axis]) for axis in ("x", "y", "z")}
    except PreDispatchRefusal:
        raise
    except Exception as exc:
        raise PreDispatchRefusal(f"current pose unreadable ({exc})") from exc
    return SimpleNamespace(direction=key, distance_mm=dist, flange=target, tip=tip_xyz)


def _coerce_envelope_number(name: str, raw: Any) -> float:
    """Parse one envelope value as a finite float; malformed config is a refusal."""
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise PreDispatchRefusal(f"move blocked: {name} is not a number: {raw!r}") from exc
    if not math.isfinite(value):
        raise PreDispatchRefusal(f"move blocked: {name} is not a number: {raw!r}")
    return value


def _check_translation_bounds(env: Any, x: float, y: float, z: float) -> None:
    """Reject a target below ``env.z_min_safe`` or outside ``env.workspace_bounds``.

    ``None`` disables that check. A present but malformed or non-finite envelope
    is refused (fail-closed), not skipped.
    """
    if not all(math.isfinite(value) for value in (x, y, z)):
        raise PreDispatchRefusal(f"move blocked: target coordinates must be finite, got x={x}, y={y}, z={z}")
    z_floor = getattr(env, "z_min_safe", None)
    if z_floor is not None:
        floor = _coerce_envelope_number("z_min_safe", z_floor)
        if z < floor:
            raise PreDispatchRefusal(f"move blocked: z={z:.1f} below z_min_safe={floor:.1f}")
    bounds = getattr(env, "workspace_bounds", None)
    if bounds is not None:
        try:
            xmin, ymin, xmax, ymax = bounds
        except (TypeError, ValueError) as exc:
            raise PreDispatchRefusal(f"move blocked: workspace_bounds is malformed: {bounds!r}") from exc
        xmin = _coerce_envelope_number("workspace_bounds xmin", xmin)
        ymin = _coerce_envelope_number("workspace_bounds ymin", ymin)
        xmax = _coerce_envelope_number("workspace_bounds xmax", xmax)
        ymax = _coerce_envelope_number("workspace_bounds ymax", ymax)
        if not xmin <= x <= xmax:
            raise PreDispatchRefusal(f"move blocked: x={x:.1f} out of [{xmin}, {xmax}]")
        if not ymin <= y <= ymax:
            raise PreDispatchRefusal(f"move blocked: y={y:.1f} out of [{ymin}, {ymax}]")


# =============================================================================
# Posture / Cartesian motion
# =============================================================================
def home(api: Any) -> None:
    """Return to the home pose (delegates to the Env verb)."""
    api.env.home()


def get_pose(api: Any) -> dict:
    """Current pose. Reports the flange pose — assumes tip == flange, so a body with
    a tool offset overrides this rather than calling it.
    """
    return pose_to_dict(api.env.get_flange_pose())


def get_home_pose(api: Any) -> dict:
    """Home pose constants, read from the env."""
    return pose_to_dict(api.env.home_pose)


def goto_xyzr(
    api: Any,
    x: float,
    y: float,
    z: float,
    r: float | None = None,
    *,
    orientation_policy: str = "top_down",
) -> None:
    """Move to an absolute Cartesian pose (tip == flange), tilt chosen by ``orientation_policy``.

    ``top_down`` commands rx=180 / ry=0; ``preserve`` keeps the tilt the arm is already in, so
    the move is a pure translation. ``top_down`` is the default here only because it is what
    this function has always done — the contract does not promise it, and a body states its own
    default by what it passes.

    A body with a tool offset or a tilted tool writes its own instead of calling this: the
    flange conversion then depends on the resolved tilt, which this tip==flange form has not got.
    """
    # Read the live pose only when something actually needs it — an explicit r with top_down
    # needs no hardware round-trip, which is the common path.
    try:
        cur = api.env.get_flange_pose() if (r is None or orientation_policy == "preserve") else None
        if r is None:
            r = getattr(cur, "rz", getattr(cur, "r", 0.0))
        if orientation_policy == "top_down":
            rx, ry = 180.0, 0.0
        elif orientation_policy == "preserve":
            rx = float(getattr(cur, "rx", 180.0))
            ry = float(getattr(cur, "ry", 0.0))
        else:
            raise PreDispatchRefusal(
                f"goto_xyzr: orientation_policy must be 'top_down' or 'preserve', got "
                f"{orientation_policy!r}. A calibrated 'grasp' tilt is a per-body policy."
            )
        target = SimpleNamespace(x=float(x), y=float(y), z=float(z), rx=rx, ry=ry, rz=float(r))
    except PreDispatchRefusal:
        raise
    except Exception as exc:
        raise PreDispatchRefusal(f"goto_xyzr: current pose unreadable ({exc})") from exc
    api.env.move_to_flange(target)


def move_direction(
    api: Any,
    direction: str,
    distance_mm: float,
    *,
    flange_to_tip: Callable[[Any], dict[str, float]] | None = None,
    resolved_target: Any | None = None,
) -> dict:
    """Relative Cartesian nudge with a self-contained bounds check.

    SafetyRail also watches this action: it turns direction and distance into an
    absolute tip target and applies any tighter rail floor or XY box before the
    tool starts. This check remains for a direct call and for a rail that is
    off. Refusals raise ``ValueError`` with ``skip_recovery`` so RecoveryRail
    does not home or release a gripper that never moved. Translation preserves
    the full flange orientation. A body with a tool offset supplies
    ``flange_to_tip`` so absolute bounds and returned XYZ use TIP coordinates.
    The target and its TIP come from a single source: an explicit
    ``resolved_target``, a target already resolved by SafetyRail whose
    direction and distance match this call, or one live flange sample.
    When ``flange_to_tip`` is omitted, a callable ``api.flange_to_tip`` is
    used. A failed read is a pre-dispatch refusal.
    """
    target = resolved_target
    if target is None:
        target = take_approved_direction_target(api, direction, distance_mm)
    if target is None:
        target = direction_target(api, direction, distance_mm, flange_to_tip=flange_to_tip)
    _check_translation_bounds(api.env, **target.tip)
    api.env.move_to_flange(target.flange)
    return {
        "ok": True,
        "direction": target.direction,
        "distance_mm": target.distance_mm,
        "pose": target.tip,
    }


# =============================================================================
# Joint motion
# =============================================================================
def move_joint(api: Any, targets: dict[str, float]) -> Any:
    """Move the named joints to absolute positions (delegates to the Env verb)."""
    return api.env.move_joint(targets)


# =============================================================================
# End effector
# =============================================================================
def activate_suction(api: Any) -> dict:
    """Turn suction ON (delegates to the Env end-effector verb)."""
    api.env.set_end_effector(True)
    return {"ok": True, "state": "on"}


def deactivate_suction(api: Any) -> dict:
    """Turn suction OFF (delegates to the Env end-effector verb)."""
    api.env.set_end_effector(False)
    return {"ok": True, "state": "off"}


def open_gripper(api: Any, width_mm: float = 80.0) -> dict:
    """Open the gripper. ``width_mm`` is accepted for contract parity and ignored —
    a body with real width control writes its own.
    """
    del width_mm
    api.env.set_end_effector(False)
    return {"ok": True, "state": "open"}


def close_gripper(api: Any, force_n: float | None = None) -> dict:
    """Close the gripper. ``force_n`` is accepted for contract parity and ignored —
    a body with real force control writes its own.
    """
    del force_n
    api.env.set_end_effector(True)
    return {"ok": True, "state": "closed"}


def _checked_access_name(object_name: Any) -> str | dict:
    """A usable barrier name, or a failure result. Non-strings are not coerced."""
    if not isinstance(object_name, str):
        return {"ok": False, "object_name": "", "state": "closed", "reason": "bad object_name"}
    name = object_name.strip()
    if not name:
        return {"ok": False, "object_name": "", "state": "closed", "reason": "missing object_name"}
    return name


def _fail_closed_access(api: Any, object_name: str) -> dict:
    """No mechanism is driven. A body that declares the capability overrides this."""
    del api
    named = _checked_access_name(object_name)
    if isinstance(named, dict):
        return named
    return {"ok": False, "object_name": named, "state": "closed", "reason": "no mechanism"}


def open_access(api: Any, object_name: str) -> dict:
    """Fail closed. Declaring ``manipulation.access`` means the body overrides this."""
    return _fail_closed_access(api, object_name)


def close_access(api: Any, object_name: str) -> dict:
    """Fail closed. Declaring ``manipulation.access`` means the body overrides this."""
    return _fail_closed_access(api, object_name)


# =============================================================================
# Camera
# =============================================================================
def get_image(api: Any) -> Any:
    """Latest RGB frame, or None when the body has no camera (delegates to the env)."""
    return api.env.grab_rgb()


# =============================================================================
# Mobile base / torso
# =============================================================================
def navigate_relative(api: Any, dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0) -> dict:
    """Relative base move (delegates to the Env verb)."""
    return api.env.navigate_relative(float(dx_m), float(dy_m), float(dyaw_rad))


def rotate_base(api: Any, dyaw_rad: float) -> dict:
    """Turn in place — the same Env verb with the translation pinned to zero, which is
    exactly the guarantee ``rotate_base`` makes over ``navigate_relative``.
    """
    return api.env.navigate_relative(0.0, 0.0, float(dyaw_rad))


def drive_arc(api: Any, radius_m: float, dyaw_rad: float) -> dict:
    """One constant-curvature arc (delegates to the Env verb)."""
    return api.env.navigate_arc(float(radius_m), float(dyaw_rad))


def set_lift_pose(api: Any, q_lifter: dict) -> dict:
    """Set lifter joints (delegates to the Env verb)."""
    return api.env.set_lifter(q_lifter)


def turn_waist(api: Any, delta_rad: float) -> dict:
    """Rotate waist (delegates to the Env verb)."""
    return api.env.turn_waist(float(delta_rad))


# =============================================================================
# Approach — motion.goal / vision.search
# =============================================================================
# One hop, like every other action here: the implementation and its algorithm both live in
# ``motion/approach.py``. They used to reach it through an ``Approach`` component the adapter
# held, which made these three the only actions in the vocabulary whose implementation path
# differed from the other twenty-seven.
def search_target(api: Any, object_name: str = "box", reference: str | None = None, relation: str = "on") -> dict:
    """Look through every camera at the current heading; report the first bearing found."""
    from jiuwensymbiosis.motion import approach

    return approach.search_target(api, object_name, reference, relation)


def approach_for_grasp(api: Any, object_name: str = "box", reference: str | None = None, relation: str = "on") -> dict:
    """Find the target, face it, drive square to its face at the work distance."""
    from jiuwensymbiosis.motion import approach

    return approach.approach_target_for_grasp(api, object_name, reference, relation)


def approach_for_place(
    api: Any, object_name: str = "table", reference: str | None = None, relation: str = "on"
) -> dict:
    """Find the surface, face it, drive to its near edge at placing distance."""
    from jiuwensymbiosis.motion import approach

    return approach.approach_target_for_place(api, object_name, reference, relation)


# =============================================================================
# 3-D scene sensing — vision.detection
# =============================================================================
# Same one hop as everything else: the pipeline and its orchestration both live in
# ``perception/scene3d.py``. These three used to reach it through a ``Scene3D`` component
# the adapter held.
def locate_for_grasp(api: Any, object_name: str = "box", reference: str | None = None, relation: str = "on") -> dict:
    """Measure a target and return what PICKING IT UP needs, in the base frame."""
    from jiuwensymbiosis.perception import scene3d

    return scene3d.locate_for_grasp(api, object_name, reference, relation)


def locate_for_place(api: Any, object_name: str = "table", reference: str | None = None, relation: str = "on") -> dict:
    """Measure a support surface and return what PUTTING SOMETHING ON IT needs."""
    from jiuwensymbiosis.perception import scene3d

    return scene3d.locate_for_place(api, object_name, reference, relation)


def analyze_scene(api: Any, object_name: str = "box") -> dict:
    """Every instance of ``object_name`` in the current frame, with base-frame geometry."""
    from jiuwensymbiosis.perception import scene3d

    return scene3d.analyze_scene(api, object_name)
