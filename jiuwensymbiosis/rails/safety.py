# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""SafetyRail — software pre-flight checks before motion tools fire.

This rail does NOT replace hardware E-stop. It's a cheap second line of
defense against LLM hallucinations like "goto_xyzr(0, 0, -50)" when the
table is at z=0. The env-level driver should already enforce these limits;
we just reject earlier with a clearer message so the LLM can self-correct without raising.

Which tools are watched is derived from the body's declared capabilities
(``_CAPABILITY_WATCH_TOOLS``), so a mobile manipulator gets its base / lifter /
waist commands checked without anyone re-listing tool names per adapter.

Currently checks:
- ``motion.cartesian`` — Z floor: explicit ``z_floor_mm``, else the env's
  ``z_min_safe``; XY bounds: explicit ``xy_bounds_mm``, else the env's
  ``workspace_bounds`` (unless ``enforce_xy_from_env=False``).
  ``goto_xyzr`` / ``goto_pose`` already carry absolute XYZ. ``move_direction``
  only carries a direction word and a distance; the rail resolves one absolute
  target from a single flange sample and ``api.flange_to_tip``, checks that
  tip against the same box, and — when the action goes through
  ``defaults.move_direction`` or is given ``resolved_target=`` — hands the
  same target to the action. An unreadable pose, a converter or shape error,
  or a tool offset with no callable ``flange_to_tip`` at all, is refused.
- ``motion.joint`` — joint soft limits on ``move_joint(q)`` and on
  ``move_named_joint(joint_name, position_rad)``: explicit ``joint_limits``, else the
  env's. Each rejected branch (missing q / wrong type / wrong length / non-finite /
  out of range) gets its own message.
- ``motion.base`` — per-command translation / turn cap from the env's
  ``base_step_limits``, so a hallucinated "drive 50 m" never reaches the wheels.
- ``motion.lift`` — lifter joint range from the env's ``lift_limits``.
- ``motion.waist`` — per-command torso yaw cap from ``waist_step_limit_rad``.

Absent limits mean "no range check" (the type / finite checks still run) —
same contract as ``joint_limits``, so a body opts in by declaring an envelope.
A present but malformed or non-finite limit is a refusal, not a skip.

Reject mechanism: ``ctx.request_force_finish`` is not appropriate here (we
only want to skip the one tool, not the whole loop). Instead
``before_tool_call`` raises a ``SafetyViolationError`` wrapped in openjiuwen's
``AbortError``. That wrapper is load-bearing: the callback framework swallows
every other exception a before-hook raises (logs it, then runs the tool body
anyway), so a plain ``ValueError`` let rejected commands reach the hardware.
``AbortError`` aborts the chain and re-raises its ``cause``, so callers still
see the typed ``SafetyViolationError`` (and its ``skip_recovery`` marker).
Synchronous callers that bypass the callback framework — ``validate_motion`` /
``validate_pose`` — keep raising ``SafetyViolationError`` directly.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any

from openjiuwen.core.runner.callback.errors import AbortError

from jiuwensymbiosis.agent.abstractions import AgentRail
from jiuwensymbiosis.agent.trace import TraceEventSink
from jiuwensymbiosis.errors import SAFETY_ERROR_CODE_KEY, PreDispatchRefusal, SafetyViolationError
from jiuwensymbiosis.kinematics.urdf_chain import MalformedJointLimit
from jiuwensymbiosis.rails.tool_args import coerce_tool_args

logger = logging.getLogger(__name__)

# Capability → the tools whose policy that capability switches on. Adding a mobile
# body means declaring its capabilities, not editing a tool-name list here.
_CAPABILITY_WATCH_TOOLS: dict[str, frozenset[str]] = {
    "motion.cartesian": frozenset({"goto_xyzr", "goto_pose", "move_direction"}),
    # move_named_joint drives ONE joint to an absolute angle — the same hardware reach as
    # move_joint, and the only way a plan can say "raise the arm", so it is checked too.
    "motion.joint": frozenset({"move_joint", "move_named_joint"}),
    "motion.base": frozenset({"navigate_relative", "rotate_base", "drive_arc"}),
    "motion.lift": frozenset({"set_lift_pose"}),
    "motion.waist": frozenset({"turn_waist"}),
}

# Always watched on top of the derived set. These predate capability-derived
# watching and some envs under-declare the arm capability behind them; watching a
# tool a body does not have is free (it never fires), missing one it does have is a hole.
_ALWAYS_WATCHED: frozenset[str] = frozenset({"goto_xyzr", "goto_pose", "move_joint", "move_direction"})

_BASE_TOOLS: frozenset[str] = _CAPABILITY_WATCH_TOOLS["motion.base"]


class SafetyRail(AgentRail):
    """Reject obviously unsafe motion-tool calls before the env sees them."""

    def __init__(
        self,
        session: Any,
        *,
        z_floor_mm: float | None = None,
        xy_bounds_mm: tuple[float, float, float, float] | None = None,  # (xmin, ymin, xmax, ymax)
        joint_limits: dict[str, tuple[float, float]] | None = None,
        watch_tools: set[str] | None = None,
        enforce_xy_from_env: bool = True,
        trace_sink: TraceEventSink | None = None,
    ) -> None:
        """Initialize the safety rail with optional bounds.

        When ``xy_bounds_mm`` is not given, XY bounds fall back to the env's
        ``workspace_bounds`` property unless ``enforce_xy_from_env`` is False.
        When ``joint_limits`` is not given, it falls back to the env's
        ``joint_limits`` property.

        ``watch_tools``, when given, replaces the derived set entirely.
        Leaving a tool out means this rail neither envelope-checks it nor
        rewrites its command: an excluded ``move_direction`` still runs, and
        resolves its own target.

        ``trace_sink`` (optional) receives a structured event when this rail
        rejects a call — injected by ``build_robot_agent`` when tracing is on.
        """
        super().__init__()
        self.session = session
        self.z_floor = z_floor_mm
        self.xy_bounds = xy_bounds_mm
        self.joint_limits = joint_limits
        self.enforce_xy_from_env = enforce_xy_from_env
        # Default: whatever the body's capabilities imply. ``home`` is always safe.
        self.watch_tools = set(watch_tools) if watch_tools is not None else self._derive_watch_tools(session)
        self.trace_sink = trace_sink
        self._pending_direction_target = None

    @staticmethod
    def _derive_watch_tools(session: Any) -> set[str]:
        """Tools to intercept, from the session's declared capabilities.

        Reads env ∪ api rather than the tool-gating intersection: a capability
        either side declares is hardware that can move, and over-watching costs
        nothing (the tool simply never fires).
        """
        caps: set[str] = set()
        for holder in (getattr(session, "env", None), getattr(session, "api", None)):
            declared = getattr(holder, "capabilities", None)
            if declared:
                caps |= set(declared)
        watched = set(_ALWAYS_WATCHED)
        for cap in caps:
            watched |= _CAPABILITY_WATCH_TOOLS.get(cap, frozenset())
        return watched

    def _notify_reject(self, tool_name: str, reason: str) -> None:
        sink = self.trace_sink
        if sink is None:
            return
        try:
            sink.record_rail_event(
                rail_name="SafetyRail",
                kind="reject",
                detail={"tool_name": tool_name, "reason": reason},
                success=False,
            )
        except Exception:
            # tracing must never break safety enforcement
            pass

    async def before_tool_call(self, ctx: Any) -> None:
        """Reject unsafe motion tool calls before execution.

        When ``RobotControlTool`` is used, the tool name is ``"robot_control"``
        and the actual action / params live inside ``tool_args``.  We unwrap
        this so that motion actions dispatched through the single entry point
        are still safety-checked.

        openjiuwen delivers ``tool_args`` as a **JSON string** (``ToolCall.arguments``
        is typed ``str``), not a dict — the dict only materialises inside the
        tool's ``invoke`` *after* rails run. So we parse the string here;
        unparseable / non-dict args fall back to ``{}`` (→ no motion params →
        no rejection, same as before, never a false positive).
        """
        # ``ctx.extra`` persists for the whole invoke, so a code parked by an
        # earlier rejection must not survive into this call: a later abort
        # without its own code would otherwise be mislabelled as that
        # rejection.
        try:
            ctx.extra.pop(SAFETY_ERROR_CODE_KEY, None)
        except (AttributeError, TypeError):
            pass

        inputs = getattr(ctx, "inputs", None)
        tool_name = getattr(inputs, "tool_name", "") or ""
        args = coerce_tool_args(getattr(inputs, "tool_args", None))

        # Unwrap robot_control dispatch: tool_name="robot_control", action inside args
        if tool_name == "robot_control":
            action = args.get("action", "")
            params = args.get("params", {})
            if isinstance(params, dict) and action:
                tool_name = str(action)
                args = params

        if tool_name == "move_direction":
            # Drop a leftover stash from a cancelled previous call.
            # openjiuwen skips after_tool_call on CancelledError.
            self._cleanup_move_direction_sample()
        try:
            self.validate_motion(tool_name, args)
            if tool_name == "move_direction" and tool_name in self.watch_tools:
                self._stash_move_direction_target(args)
        except SafetyViolationError as exc:
            # The callback framework only propagates AbortError out of a
            # before-hook; anything else is logged and the wrapped tool runs
            # anyway. Wrap the typed violation as the abort cause so the tool
            # body is skipped and the caller/RecoveryRail still receives the
            # original SafetyViolationError.
            # The aborted call produces no ToolOutput, so park the code on the
            # context for the fast executor (same extra dict across tool ctx).
            self._cleanup_move_direction_sample()
            try:
                ctx.extra[SAFETY_ERROR_CODE_KEY] = exc.code
            except (AttributeError, TypeError):
                pass
            raise AbortError(str(exc), cause=exc) from exc
        except AbortError:
            raise
        except Exception as exc:
            # The framework only propagates AbortError; any other exception
            # would be logged and the tool body would still run.
            self._cleanup_move_direction_sample()
            violation = self._reject(tool_name, f"precheck failed ({exc})")
            try:
                ctx.extra[SAFETY_ERROR_CODE_KEY] = violation.code
            except (AttributeError, TypeError):
                pass
            raise AbortError(str(violation), cause=violation) from exc

    async def after_tool_call(self, ctx: Any) -> None:
        """Drop any unused resolved target once the tool has finished."""
        self._cleanup_move_direction_sample()

    async def on_tool_exception(self, ctx: Any) -> None:
        """Same cleanup as ``after_tool_call`` when the tool body fails."""
        self._cleanup_move_direction_sample()

    def _direction_converter(self) -> Any:
        api = getattr(self.session, "api", None)
        converter = getattr(api, "flange_to_tip", None)
        return converter if callable(converter) else None

    def _tool_offset_mm(self, tool_name: str) -> float:
        env = getattr(self.session, "env", None)
        try:
            raw = getattr(env, "tool_offset_mm", 0)
            value = float(raw or 0)
        except Exception as exc:
            raise self._reject(tool_name, f"tool_offset_mm unreadable ({exc})") from exc
        if not math.isfinite(value):
            raise self._reject(tool_name, f"tool_offset_mm is not a number: {raw!r}")
        return value

    def _stash_move_direction_target(self, args: dict[str, Any]) -> None:
        """Hand the action the same absolute target the rail just approved."""
        from jiuwensymbiosis.api.defaults import store_approved_direction_target

        resolved = getattr(self, "_pending_direction_target", None)
        self._pending_direction_target = None
        if resolved is None:
            raise self._reject("move_direction", "resolved target unavailable")
        store_approved_direction_target(getattr(self.session, "api", None), resolved)

    def _cleanup_move_direction_sample(self) -> None:
        from jiuwensymbiosis.api.defaults import clear_approved_direction_target

        self._pending_direction_target = None
        clear_approved_direction_target(getattr(self.session, "api", None))

    def validate_motion(self, tool_name: str, args: dict[str, Any]) -> None:
        """Synchronously apply the rail's motion policy without callback overhead.

        Real-time servo bindings call :meth:`validate_pose` (the flat-key fast
        path) on every target pose before dispatch. The normal tool path
        delegates here from ``before_tool_call``, so both paths share one
        Z/XY/joint policy implementation.
        """

        if tool_name not in self.watch_tools:
            return

        if tool_name == "move_joint":
            self._check_joint_limits(tool_name, args)
            return
        if tool_name == "move_named_joint":
            self._check_named_joint(tool_name, args)
            return
        if tool_name in _BASE_TOOLS:
            self._check_base_step(tool_name, args)
            return
        if tool_name == "set_lift_pose":
            self._check_lift_pose(tool_name, args)
            return
        if tool_name == "turn_waist":
            self._check_waist_step(tool_name, args)
            return
        if tool_name == "move_direction":
            # Relative args have no absolute XYZ. Resolve them from the live tip
            # before the tool body runs, so a tighter rail floor than env.z_min_safe
            # still refuses the call. Missing pose fails closed.
            x, y, z = self._resolve_move_direction(tool_name, args)
            self._apply_xyz_policy(x, y, z, tool_name=tool_name)
            return

        # goto_pose ships x/y/z inside a nested ``pose`` object (one Cartesian
        # pose as a value object); goto_xyzr keeps them top-level. Flatten the
        # nested pose so the Z/XY checks below cover the shared ``goto_pose``
        # schema, currently implemented by SO-101. Piper uses ``goto_xyzr``.
        # Missing fields fall through to None — same "no param → no rejection"
        # path as a flat call missing a coordinate.
        pose_obj = args.get("pose") if tool_name == "goto_pose" else None
        if isinstance(pose_obj, dict):
            x, y, z = pose_obj.get("x"), pose_obj.get("y"), pose_obj.get("z")
        else:
            x, y, z = args.get("x"), args.get("y"), args.get("z")

        self._apply_xyz_policy(x, y, z, tool_name=tool_name)

    def validate_pose(self, pose: Any, *, tool_name: str = "servo_to_pose") -> None:
        """Flat-key fast path for real-time servo ticks.

        ``ServoBinding.servo_to`` calls this on every target pose. Unlike
        :meth:`validate_motion`, it takes the pose dict directly (no ``{"pose": …}``
        wrapper, no tool-name dispatch) and skips the string-arg coercion the
        ``before_tool_call`` path needs — so a 30–200 Hz servo loop pays only
        the finite + Z-floor + XY-bounds check, with the correct ``tool_name``
        in any trace reject event (not a synthesized ``goto_pose``).
        """
        if isinstance(pose, dict):
            x, y, z = pose.get("x"), pose.get("y"), pose.get("z")
        else:
            x = getattr(pose, "x", None)
            y = getattr(pose, "y", None)
            z = getattr(pose, "z", None)
        self._apply_xyz_policy(x, y, z, tool_name=tool_name)

    def _apply_xyz_policy(self, x: Any, y: Any, z: Any, *, tool_name: str) -> None:
        """Shared Z-floor + XY-bounds + finite check for one Cartesian target.

        ``x``/``y``/``z`` are the raw coordinate values (numbers, numeric
        strings, or ``None`` for "absent"). ``None`` means "no coordinate
        supplied" → that axis is skipped (same "no param → no rejection"
        contract as the tool path). Non-numeric / non-finite values raise.
        """

        cx = self._coerce_number(tool_name, "x", x)
        cy = self._coerce_number(tool_name, "y", y)
        cz = self._coerce_number(tool_name, "z", z)

        z_floor = self._resolve_z_floor(tool_name)
        if cz is not None and z_floor is not None and cz < z_floor:
            reason = f"z={z} below z_floor={z_floor}"
            self._notify_reject(tool_name, reason)
            raise SafetyViolationError(
                f"SafetyRail: refusing {tool_name}: {reason}. Either raise z, or call home() first."
            )

        xy_bounds = self._resolve_xy_bounds(tool_name)
        if xy_bounds is not None:
            xmin, ymin, xmax, ymax = xy_bounds
            if cx is not None and not xmin <= cx <= xmax:
                reason = f"x={x} out of bounds [{xmin}, {xmax}]"
                self._notify_reject(tool_name, reason)
                raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")
            if cy is not None and not ymin <= cy <= ymax:
                reason = f"y={y} out of bounds [{ymin}, {ymax}]"
                self._notify_reject(tool_name, reason)
                raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")

    def _resolve_move_direction(self, tool_name: str, args: dict[str, Any]) -> tuple[float, float, float]:
        """Turn a relative nudge into the absolute tip the arm will move to.

        One ``direction_target`` result is used for the envelope check and
        then stashed for the action. A tool offset with no callable
        ``flange_to_tip`` is refused, so flange coordinates are never
        silently treated as tip.
        """
        from jiuwensymbiosis.api.defaults import direction_target

        converter = self._direction_converter()
        if self._tool_offset_mm(tool_name) != 0.0 and converter is None:
            raise self._reject(
                tool_name,
                "current tip pose unavailable; refusing flange fallback while tool_offset_mm is set",
            )
        env = getattr(self.session, "env", None)
        getter = getattr(env, "get_flange_pose", None)
        if not callable(getter):
            raise self._reject(tool_name, "current pose unreadable (no get_flange_pose)")
        try:
            pose = getter()
        except PreDispatchRefusal as exc:
            raise self._reject(tool_name, str(exc)) from exc
        except Exception as exc:
            raise self._reject(tool_name, f"current pose unreadable ({exc})") from exc
        try:
            resolved = direction_target(
                getattr(self.session, "api", None),
                args.get("direction"),
                args.get("distance_mm"),
                flange_to_tip=converter,
                pose=pose,
            )
            self._pending_direction_target = resolved
            tip = resolved.tip
            x = self._coerce_number(tool_name, "x", tip.get("x"))
            y = self._coerce_number(tool_name, "y", tip.get("y"))
            z = self._coerce_number(tool_name, "z", tip.get("z"))
            if x is None or y is None or z is None:
                raise self._reject(tool_name, "resolved tip pose is missing a coordinate")
            return x, y, z
        except PreDispatchRefusal as exc:
            raise self._reject(tool_name, str(exc)) from exc
        except SafetyViolationError:
            raise
        except Exception as exc:
            raise self._reject(tool_name, f"current pose unreadable ({exc})") from exc

    def _coerce_number(self, tool_name: str, name: str, raw: Any) -> float | None:
        """One motion argument as a finite float. ``None`` stays ``None`` ("absent → skip")."""
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            reason = f"{name} is not a number: {raw!r}"
            self._notify_reject(tool_name, reason)
            raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.") from None
        if not math.isfinite(value):
            reason = f"{name} is non-finite: {raw!r}"
            self._notify_reject(tool_name, reason)
            raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")
        return value

    def _reject(self, tool_name: str, reason: str) -> SafetyViolationError:
        """Notify the trace sink and build the rejection to raise."""
        self._notify_reject(tool_name, reason)
        return SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")

    def _check_base_step(self, tool_name: str, args: dict[str, Any]) -> None:
        """Cap one mobile-base command's translation and turn.

        Relative verbs have no absolute frame to bound, so the envelope is a
        per-command step cap: it stops a hallucinated "drive 50 m" without
        constraining where the base may legitimately end up.
        """
        dyaw = self._coerce_number(tool_name, "dyaw_rad", args.get("dyaw_rad"))
        if tool_name == "drive_arc":
            radius = self._coerce_number(tool_name, "radius_m", args.get("radius_m"))
            # Arc length is what the wheels actually travel; radius alone says nothing.
            distance = None if radius is None or dyaw is None else abs(radius * dyaw)
        elif tool_name == "rotate_base":
            distance = 0.0
        else:
            dx = self._coerce_number(tool_name, "dx_m", args.get("dx_m"))
            dy = self._coerce_number(tool_name, "dy_m", args.get("dy_m"))
            if dy and self._env_limit("supports_lateral") is False:
                raise self._reject(tool_name, "this base does not support lateral motion")
            distance = None if dx is None and dy is None else math.hypot(dx or 0.0, dy or 0.0)

        limits = self._resolve_base_step_limits(tool_name)
        if limits is None:
            return
        max_step, max_turn = limits
        if distance is not None and distance > max_step:
            raise self._reject(tool_name, f"base step {distance:.3f}m exceeds max {max_step}m")
        if dyaw is not None and abs(dyaw) > max_turn:
            raise self._reject(tool_name, f"base turn {abs(dyaw):.3f}rad exceeds max {max_turn}rad")

    def _check_lift_pose(self, tool_name: str, args: dict[str, Any]) -> None:
        """Validate an absolute lifter target, the ``move_joint`` analogue for the torso."""
        q_lifter = args.get("q_lifter")
        if q_lifter is None:
            raise self._reject(tool_name, "missing required lifter joint map q_lifter")
        if not isinstance(q_lifter, dict):
            raise self._reject(tool_name, f"q_lifter must be a mapping, got {type(q_lifter).__name__}")

        limits = self._resolve_lift_limits(tool_name)
        for name, raw in q_lifter.items():
            value = self._coerce_number(tool_name, str(name), raw)
            if value is None or limits is None:
                continue
            bounds = limits.get(str(name))
            if bounds is None:
                raise self._reject(tool_name, f"unknown lifter joint {name!r} (known: {sorted(limits)})")
            lo, hi = float(bounds[0]), float(bounds[1])
            if not lo <= value <= hi:
                raise self._reject(tool_name, f"{name}={value} out of limits [{lo}, {hi}]")

    def _check_waist_step(self, tool_name: str, args: dict[str, Any]) -> None:
        """Cap one torso-yaw command; ``turn_waist`` is a delta, so the envelope is a step cap."""
        delta = self._coerce_number(tool_name, "delta_rad", args.get("delta_rad"))
        limit = self._resolve_waist_step_limit(tool_name)
        if delta is not None and limit is not None and abs(delta) > limit:
            raise self._reject(tool_name, f"waist turn {abs(delta):.3f}rad exceeds max {limit}rad")

    def _env_limit(self, attr: str) -> Any:
        """Read one safety-envelope value off the env; missing / unreadable → None."""
        return getattr(getattr(self.session, "env", None), attr, None)

    def _coerce_limit_number(self, tool_name: str, name: str, raw: Any) -> float:
        """One envelope value as a finite float; malformed config is a refusal."""
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise self._reject(tool_name, f"{name} is not a number: {raw!r}") from None
        if not math.isfinite(value):
            raise self._reject(tool_name, f"{name} is not a number: {raw!r}")
        return value

    def _coerce_bound_pair(self, tool_name: str, name: str, bounds: Any) -> tuple[float, float]:
        try:
            lo, hi = bounds
        except (TypeError, ValueError):
            raise self._reject(tool_name, f"{name} is malformed: {bounds!r}") from None
        return (
            self._coerce_limit_number(tool_name, f"{name} low", lo),
            self._coerce_limit_number(tool_name, f"{name} high", hi),
        )

    def _coerce_named_limits(self, tool_name: str, name: str, limits: Any) -> dict[str, tuple[float, float]]:
        if not isinstance(limits, Mapping):
            raise self._reject(tool_name, f"{name} must be a mapping, got {type(limits).__name__}")
        coerced: dict[str, tuple[float, float]] = {}
        for joint, bounds in limits.items():
            coerced[str(joint)] = self._coerce_bound_pair(tool_name, f"{name}[{joint!r}]", bounds)
        return coerced

    def _resolve_base_step_limits(self, tool_name: str) -> tuple[float, float] | None:
        """Base step cap from the env's ``base_step_limits``, else None."""
        limits = self._env_limit("base_step_limits")
        if limits is None:
            return None
        try:
            max_step, max_turn = limits
        except (TypeError, ValueError):
            raise self._reject(tool_name, f"base_step_limits is malformed: {limits!r}") from None
        return (
            self._coerce_limit_number(tool_name, "base_step_limits max step", max_step),
            self._coerce_limit_number(tool_name, "base_step_limits max turn", max_turn),
        )

    def _resolve_lift_limits(self, tool_name: str) -> dict[str, tuple[float, float]] | None:
        """Lifter joint limits from the env's ``lift_limits``, else None."""
        limits = self._env_limit("lift_limits")
        if limits is None:
            return None
        return self._coerce_named_limits(tool_name, "lift_limits", limits)

    def _resolve_waist_step_limit(self, tool_name: str) -> float | None:
        """Waist step cap from the env's ``waist_step_limit_rad``, else None."""
        limit = self._env_limit("waist_step_limit_rad")
        if limit is None:
            return None
        return self._coerce_limit_number(tool_name, "waist_step_limit_rad", limit)

    def _resolve_z_floor(self, tool_name: str) -> float | None:
        """Z floor: explicit ``z_floor``, else the env's ``z_min_safe``, else None."""
        if self.z_floor is not None:
            return self._coerce_limit_number(tool_name, "z_floor", self.z_floor)
        env = getattr(self.session, "env", None)
        val = getattr(env, "z_min_safe", None)
        if val is None:
            return None
        return self._coerce_limit_number(tool_name, "z_min_safe", val)

    def _resolve_xy_bounds(self, tool_name: str) -> tuple[float, float, float, float] | None:
        """XY bounds: explicit ``xy_bounds``, else the env's ``workspace_bounds``."""
        if self.xy_bounds is not None:
            bounds = self.xy_bounds
            source = "xy_bounds"
        elif not self.enforce_xy_from_env:
            return None
        else:
            env = getattr(self.session, "env", None)
            bounds = getattr(env, "workspace_bounds", None)
            source = "workspace_bounds"
            if bounds is None:
                return None
        try:
            xmin, ymin, xmax, ymax = bounds
        except (TypeError, ValueError):
            raise self._reject(tool_name, f"{source} is malformed: {bounds!r}") from None
        return (
            self._coerce_limit_number(tool_name, f"{source} xmin", xmin),
            self._coerce_limit_number(tool_name, f"{source} ymin", ymin),
            self._coerce_limit_number(tool_name, f"{source} xmax", xmax),
            self._coerce_limit_number(tool_name, f"{source} ymax", ymax),
        )

    def _resolve_joint_limits(self, tool_name: str) -> dict[str, tuple[float, float]] | None:
        """Joint limits: explicit ``joint_limits``, else the env's, else None.

        A malformed URDF envelope (``MalformedJointLimit``) is fail-closed: the
        rail refuses this call rather than letting the exception escape the
        before-hook (the framework would log it and still run the tool body).
        """
        if self.joint_limits is not None:
            limits = self.joint_limits
            source = "joint_limits"
        else:
            env = getattr(self.session, "env", None)
            source = "joint_limits"
            try:
                limits = getattr(env, "joint_limits", None)
            except MalformedJointLimit as exc:
                reason = f"joint envelope is unreadable: {exc}"
                self._notify_reject(tool_name, reason)
                raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.") from exc
            if limits is None:
                return None
        return self._coerce_named_limits(tool_name, source, limits)

    def _check_joint_limits(self, tool_name: str, args: dict[str, Any]) -> None:
        """Validate a ``move_joint(targets)`` call before it reaches the env.

        ``targets`` maps joint NAME to absolute position, so this is the per-name range check
        ``move_named_joint`` already ran, applied to every entry — one encoding, one check.
        Distinct messages per failure so the LLM does not misread "unknown joint" as "angle
        out of range". A joint the body states no limit for passes the range check, the same
        "no range stated → no range check" rule the rest of this rail follows.
        """
        targets = args.get("targets")
        if targets is None:
            reason = "missing required joint targets"
            self._notify_reject(tool_name, reason)
            raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")
        if not isinstance(targets, Mapping):
            reason = f"targets must be a mapping of joint name to position, got {type(targets).__name__}"
            self._notify_reject(tool_name, reason)
            raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")
        if not targets:
            reason = "targets is empty — name at least one joint to move"
            self._notify_reject(tool_name, reason)
            raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")

        limits = self._resolve_joint_limits(tool_name) or {}
        for name, raw in targets.items():
            if not isinstance(name, str) or not name:
                reason = f"joint name must be a non-empty string, got {name!r}"
                self._notify_reject(tool_name, reason)
                raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")
            try:
                v = float(raw)
            except (TypeError, ValueError):
                reason = f"{name} is not a number: {raw!r}"
                self._notify_reject(tool_name, reason)
                raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.") from None
            if not math.isfinite(v):
                reason = f"{name} is non-finite: {raw!r}"
                self._notify_reject(tool_name, reason)
                raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")
            bounds = limits.get(name)
            if bounds is None:
                continue
            lo, hi = bounds
            if not float(lo) <= v <= float(hi):
                reason = f"{name}={v} out of limits [{float(lo)}, {float(hi)}]"
                self._notify_reject(tool_name, reason)
                raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")

    def _check_named_joint(self, tool_name: str, args: dict[str, Any]) -> None:
        """Validate a ``move_named_joint(joint_name, position_rad)`` call before dispatch.

        A joint the body states no limit for is passed through, the same "no range stated →
        no range check" rule the rest of this rail follows: inventing a limit the hardware
        never declared would reject reachable poses.
        """
        name = args.get("joint_name")
        if not isinstance(name, str) or not name:
            reason = f"joint_name must be a non-empty string, got {name!r}"
            self._notify_reject(tool_name, reason)
            raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")
        try:
            v = float(args.get("position_rad"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            reason = f"position_rad is not a number: {args.get('position_rad')!r}"
            self._notify_reject(tool_name, reason)
            raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.") from None
        if not math.isfinite(v):
            reason = f"{name} target is non-finite: {v!r}"
            self._notify_reject(tool_name, reason)
            raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")

        limits = self._resolve_joint_limits(tool_name) or {}
        bounds = limits.get(name)
        if bounds is None:
            return
        lo, hi = bounds
        if not float(lo) <= v <= float(hi):
            reason = f"{name}={v} out of limits [{float(lo)}, {float(hi)}]"
            self._notify_reject(tool_name, reason)
            raise SafetyViolationError(f"SafetyRail: refusing {tool_name}: {reason}.")
