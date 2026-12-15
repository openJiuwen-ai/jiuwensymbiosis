# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""StepReachRail — cap how far one instruction may move the end effector.

Card tasks have their targets taught into a fixture; a conversation computes them
from a sentence. So this rail guards the error only the latter can produce: one
extra zero or one flipped sign sweeping the tip across the whole bench.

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
into an ON_TOOL_EXCEPTION, the tool does not execute, and the model sees a tool
error and retries with a smaller step. The ``cause`` stays a
``SafetyViolationError`` (a ``ValueError``), so callers that branch on the type
are unaffected.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from openjiuwen.core.runner.callback.errors import AbortError

from jiuwensymbiosis.agent.abstractions import AgentRail
from jiuwensymbiosis.errors import SafetyViolationError
from jiuwensymbiosis.rails.tool_args import coerce_tool_args
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["StepReachRail", "DEFAULT_MAX_STEP_MM"]

# Largest end-effector displacement (mm) one instruction may request. Chosen as
# "enough to be useful, not enough to wreck something": normal conversational steps
# between two observation poses are a few hundred mm; sweeping from one side of a
# bench to the other is 700mm+. Any new body or bench needs this re-estimated.
DEFAULT_MAX_STEP_MM = 350.0

_ABSOLUTE_TOOLS = frozenset({"goto_xyzr", "goto_pose"})
_RELATIVE_TOOL = "move_direction"


class StepReachRail(AgentRail):
    """Reject Cartesian motion that moves the tip further than ``max_step_mm``."""

    # Above UIBridge-style observers (1) and below SafetyRail (50): let SafetyRail judge
    # whether the target point is legal first, then judge how far this one step goes, so
    # the order of the two rejection reasons matches their severity.
    priority = 40

    def __init__(self, session: Any, *, max_step_mm: float = DEFAULT_MAX_STEP_MM) -> None:
        """Bind the session (read for the current pose) and the per-step cap."""
        super().__init__()
        self.session = session
        self.max_step_mm = float(max_step_mm)

    async def before_tool_call(self, ctx: Any) -> None:
        """Abort this tool call when the step is too long; skip if the pose is unreadable."""
        inputs = getattr(ctx, "inputs", None)
        name = getattr(inputs, "tool_name", "") or ""
        params = coerce_tool_args(getattr(inputs, "tool_args", None))
        if name == "robot_control":  # RobotControlTool: the action and its params live in the payload
            action, inner = params.get("action", ""), params.get("params", {})
            if action and isinstance(inner, dict):
                name, params = str(action), inner
        try:
            distance = self._displacement(name, params)
        except Exception as exc:  # an ordinary exception here would let the call run unchecked
            reason = f"StepReachRail: 无法判断 {name} 的单步位移({type(exc).__name__}: {exc})，已拒绝。"
            logger.warning("对话拦下一次无法判断的运动:%s", reason)
            raise AbortError(reason, cause=SafetyViolationError(reason)) from exc
        if distance is None or distance <= self.max_step_mm:
            return
        reason = (
            f"StepReachRail: {name} 要把末端挪 {distance:.0f}mm，超过对话模式单步上限 "
            f"{self.max_step_mm:.0f}mm。请分几步走，或确认这个目标点是对的。"
        )
        logger.warning("对话拦下一次超限运动:%s", reason)
        raise AbortError(reason, cause=SafetyViolationError(reason))

    def _displacement(self, name: str, params: dict) -> float | None:
        """How far (mm) this instruction moves the tip; ``None`` when it cannot be judged."""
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
        very turns that most need to work.
        """
        api = getattr(self.session, "api", None)
        getter = getattr(api, "get_pose", None)
        if not callable(getter):
            return None
        try:
            pose = getter()
        except Exception as exc:
            logger.debug("StepReachRail: 读取当前位姿失败,跳过本次判断: %s", exc)
            return None
        return _xyz(pose, _finite)  # a non-finite reading is an unreadable pose, not a far one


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
    """A requested quantity as a float; ``None`` when not a number or NaN.

    Out-of-range values stay judgeable: an integer too large for a float becomes ``±inf``
    and an infinite value stays infinite, so either counts as beyond any cap instead of
    escaping the check.
    """
    try:
        out = float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) else out


def _finite(value: Any) -> float | None:
    """Coerce to a finite float; ``None`` when impossible or non-finite."""
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None
