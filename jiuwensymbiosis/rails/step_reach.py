# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""StepReachRail — cap how far one motion call may move the end effector.

Card tasks have their targets taught into a fixture; a conversation computes them
from a sentence. So this rail guards the error only the latter can produce: one
extra zero or one flipped sign in a Cartesian target sweeping the tip across the
whole bench.

The cap applies to each ``goto_xyzr`` / ``goto_pose`` / ``move_direction`` call on its
own; it keeps no distance budget across calls. A model that splits a refused target
into several shorter calls would walk around it, so a rejection is latched for the
rest of the invocation: once this rail refuses a call, every later call to an action
that moves the robot or what it holds (``motion`` / ``grasp`` / ``manipulation`` in
the ``ActionSpec`` tags the session's api implements it with, in the shared vocabulary
or not) is refused the same way until the next invocation starts — in
a conversation, the operator's next sentence. Reads and perception stay allowed, so
the model can still look and explain; the rejection tells it to stop moving, state
the target it wanted, and leave the decision to the operator. Joint-space motion
(``move_joint``, ``move_named_joint``) has no distance cap here; ``SafetyRail`` checks
it against joint soft limits when the body declares them, and the latch covers it.

``SafetyRail`` asks a different question — "is this target point itself legal?"
(z-floor and XY workspace), and a body that declares no workspace gets no check
at all. This rail asks "how far is it from where the arm stands right now?".
The two do not overlap, which is why this is a separate rail rather than extra
envelope fields: adding a workspace bound would silently change card-task
behaviour too.

The driver cannot cover this either. It refuses unreachable targets (no IK
solution) and flange-through-table descents (``check_flange_z``), but a long,
reachable, above-table sweep is exactly what it will happily execute.

**Rejections must raise ``AbortError``, not a bare ``ValueError``.** openjiuwen's
callback framework (``runner/callback/framework.py: trigger``) logs an ordinary
exception and then keeps going; only ``AbortError`` is re-raised (its ``cause``
when it has one). A naked ``raise ValueError`` inside ``before_tool_call``
therefore stops nothing — measured on a real agent loop, an over-limit
``goto_xyzr`` still ran. Wrapped as ``AbortError(cause=...)``, ``@rail`` turns it
into an ON_TOOL_EXCEPTION, the tool does not execute, and the model sees the
rejection as the tool's error. The ``cause`` stays a
``SafetyViolationError`` (a ``ValueError``), so callers that branch on the type
are unaffected.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from jiuwensymbiosis.agent.abstractions import AbortError, AgentRail
from jiuwensymbiosis.agent.trace import TraceEventSink
from jiuwensymbiosis.api.actions import MOVING_TAGS
from jiuwensymbiosis.errors import SafetyViolationError
from jiuwensymbiosis.limits import DEFAULT_MAX_STEP_MM
from jiuwensymbiosis.rails.tool_args import action_tags, coerce_tool_args, dispatched_action
from jiuwensymbiosis.tools.dispatch import reject_call
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["DEFAULT_MAX_STEP_MM", "RAIL_NAME", "StepReachRail"]

# Name in rejection messages and trace events; hosts match on it rather than on the wording.
RAIL_NAME = "StepReachRail"

# What a refused call tells the model to do next. Split into shorter calls the target would pass the
# per-call cap, so the decision goes to the operator instead (and the latch refuses the split anyway).
_ASK_OPERATOR = "不要再发运动指令，也不要拆成几次更短的运动绕过上限；请说明想去的目标位置，交给操作员确认。"

_ABSOLUTE_TOOLS = frozenset({"goto_xyzr", "goto_pose"})
_RELATIVE_TOOL = "move_direction"


class StepReachRail(AgentRail):
    """Reject a Cartesian motion call that moves the tip further than ``max_step_mm``.

    After a rejection, every later moving call in the same invocation is rejected too (see the
    module docstring); :meth:`before_invoke` clears that when the next invocation starts.
    """

    # Above UIBridge-style observers (1) and below SafetyRail (50): let SafetyRail judge
    # whether the target point is legal first, then judge how far this one step goes, so
    # the order of the two rejection reasons matches their severity.
    priority = 40

    def __init__(
        self,
        session: Any,
        *,
        max_step_mm: float = DEFAULT_MAX_STEP_MM,
        trace_sink: TraceEventSink | None = None,
    ) -> None:
        """Bind the session (read for the current pose) and the per-call cap.

        ``trace_sink`` receives a structured event per rejection; ``build_robot_agent``
        injects it when tracing is on, as for ``SafetyRail``.
        """
        super().__init__()
        message = f"{RAIL_NAME}: max_step_mm must be a positive number, got {max_step_mm!r}"
        if isinstance(max_step_mm, bool) or not isinstance(max_step_mm, int | float):
            raise ValueError(message)
        try:
            cap = float(max_step_mm)
        except OverflowError:
            raise ValueError(message) from None
        if not math.isfinite(cap) or cap <= 0.0:
            raise ValueError(message)
        self.session = session
        self.max_step_mm = cap
        self.trace_sink = trace_sink
        # The call this rail refused in the current invocation; while set, moving calls are refused.
        self._refused: str | None = None

    async def before_invoke(self, ctx: Any) -> None:
        """A new invocation (in a conversation, the operator's next sentence) starts with no refusal."""
        del ctx
        self._refused = None

    async def before_tool_call(self, ctx: Any) -> None:
        """Abort this tool call when it moves the tip too far, or moves at all after a refusal.

        The distance is not judged when the current pose is unreadable.
        """
        inputs = getattr(ctx, "inputs", None)
        name = getattr(inputs, "tool_name", "") or ""
        name, params = dispatched_action(name, coerce_tool_args(getattr(inputs, "tool_args", None)))
        if self._refused is not None and not MOVING_TAGS.isdisjoint(action_tags(self.session, name)):
            raise self._reject(
                ctx,
                name,
                params,
                f"本轮已拒绝过一次运动（{self._refused}），操作员确认前本轮不再执行 {name}。" + _ASK_OPERATOR,
            )
        try:
            distance = self._displacement(name, params)
        except Exception as exc:  # an ordinary exception here would let the call run unchecked
            detail = f"无法判断 {name} 这次调用的末端位移({type(exc).__name__}: {exc})，已拒绝。"
            raise self._reject(ctx, name, params, detail + _ASK_OPERATOR) from exc
        if distance is None or distance <= self.max_step_mm:
            return
        raise self._reject(
            ctx,
            name,
            params,
            f"{name} 要把末端挪 {distance:.0f}mm，超过单次运动上限 {self.max_step_mm:.0f}mm，已拒绝。" + _ASK_OPERATOR,
        )

    def _reject(self, ctx: Any, tool_name: str, params: dict, detail: str) -> AbortError:
        """Latch the refusal, log, report to the trace and build the abort; the cause keeps ``SafetyViolationError``."""
        if self._refused is None:
            self._refused = tool_name
        reason = f"{RAIL_NAME}: {detail}"
        reject_call(tool_name, params, "step_reach_rejected", ctx=ctx)
        logger.warning("拦下一次运动:%s", reason)
        sink = self.trace_sink
        if sink is not None:
            try:
                sink.record_rail_event(
                    rail_name=RAIL_NAME, kind="reject", detail={"tool_name": tool_name, "reason": reason}, success=False
                )
            except Exception as exc:  # tracing must never weaken the rejection
                logger.debug("%s trace event failed: %s", RAIL_NAME, exc)
        return AbortError(reason, cause=SafetyViolationError(reason))

    def _displacement(self, name: str, params: dict) -> float | None:
        """How far (mm) this call moves the tip; ``None`` when it cannot be judged."""
        if name == _RELATIVE_TOOL:
            distance = _number(params.get("distance_mm"))
            return None if distance is None else abs(distance)
        if name not in _ABSOLUTE_TOOLS:
            return None
        target = _target_xyz(name, params)
        current = self._current_xyz()
        if target is None or current is None:
            return None
        return math.dist(current, target)

    def _current_xyz(self) -> tuple[float, float, float] | None:
        """Current tip position; ``None`` when unreadable.

        A failed pose read never blocks motion: not judging a step is the safe
        default, and refusing to move because a read failed would strangle the
        very turns that most need to work. "Unreadable" covers a getter that raises,
        a pose whose fields raise or are missing, and a non-finite reading; in each
        case this rail does not judge the step and the other rails still apply.
        """
        api = getattr(self.session, "api", None)
        getter = getattr(api, "get_pose", None)
        if not callable(getter):
            return None
        try:
            # A non-finite reading is an unreadable pose, not a far one.
            return _xyz(getter(), _finite)
        except Exception as exc:
            logger.debug("StepReachRail: 读取当前位姿失败,跳过本次判断: %s", exc)
            return None


def _target_xyz(name: str, params: dict) -> tuple[float, float, float] | None:
    """Target xyz from tool params; ``goto_pose`` keeps the pose under ``pose``."""
    source = params if name == "goto_xyzr" else params.get("pose")
    return _xyz(source, _number) if isinstance(source, dict) else None


def _xyz(source: Any, read: Callable[[Any], float | None]) -> tuple[float, float, float] | None:
    """Read a pose (dict or object with x/y/z) as ``(x, y, z)``; ``None`` when incomplete."""
    if isinstance(source, dict):
        values = [read(source.get(k)) for k in ("x", "y", "z")]
    else:
        values = [read(getattr(source, k, None)) for k in ("x", "y", "z")]
    x, y, z = values
    if x is None or y is None or z is None:
        return None
    return (x, y, z)


def _number(value: Any) -> float | None:
    """A requested quantity as a float; ``None`` when it is not a number at all.

    Values a tool would still accept as a float stay judgeable and count as beyond any
    cap: an integer too large for a float becomes ``±inf``, an infinite value stays
    infinite, and NaN (JSON accepts the literal) becomes ``inf`` rather than escaping
    the check as "not judged".
    """
    try:
        out = float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf
    except (TypeError, ValueError):
        return None
    return math.inf if math.isnan(out) else out


def _finite(value: Any) -> float | None:
    """Coerce to a finite float; ``None`` when impossible or non-finite."""
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None
