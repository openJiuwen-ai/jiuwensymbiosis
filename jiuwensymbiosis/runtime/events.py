# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Headless task events collected from agent tool-call hooks.

The rail emits machine-readable execution facts through a small emitter
interface. Presentation-specific labels and narration belong to consumers.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from jiuwensymbiosis.agent.abstractions import AgentRail
from jiuwensymbiosis.agent.observation import action_observation, begin_action_observation, tool_call_outcome
from jiuwensymbiosis.api.actions import ACTIONS
from jiuwensymbiosis.runtime.log_capture import MAX_TEXT, TRUNCATED, Sanitizer, truncate_text
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["TaskEventRail", "summarize_output"]


@dataclass
class _OpenStep:
    ctx: Any
    index: int
    started_at: float


def summarize_output(result: Any, redact: Callable[[str], Any] | None = None) -> str:
    """Return a bounded representation of a tool result for event consumers.

    ``redact`` (the host's ``Sanitizer``) is applied to the whole representation before it is cut, so a credential
    the cut would split leaves none of its beginning behind. A text longer than :data:`MAX_TEXT` keeps its first
    ``MAX_TEXT`` characters and ends with the Sanitizer's truncation marker (:data:`TRUNCATED` without one), cut by
    the Sanitizer's own rule: an unbounded Sanitizer and one bounded at ``MAX_TEXT`` give the same summary, and
    sanitizing it again (as the runtime worker does with each event) leaves it unchanged, except where a
    credential containing a marker character is spelled across a marker's edge (see :class:`Sanitizer`).
    """
    text = repr(result) if redact is None else str(redact(repr(result)))
    marker = redact.truncated if isinstance(redact, Sanitizer) else TRUNCATED
    return truncate_text(text, MAX_TEXT, marker)


def _extract(ctx: Any) -> tuple[str, dict[str, Any]]:
    """Read the effective action name and parameters from a rail context, as the rails judge them.

    A JSON string cut short is repaired the way the executor repairs it before running
    (``coerce_tool_args``), and a ``robot_control`` call is the action it dispatches
    (``dispatched_action``), so the step shows what ran. Imported here, not with the module: importing this module
    must not load the rails package (every rail and what it imports).
    """
    from jiuwensymbiosis.rails.tool_args import coerce_tool_args, dispatched_action

    inputs = getattr(ctx, "inputs", None)
    name = getattr(inputs, "tool_name", "") or ""
    return dispatched_action(name, coerce_tool_args(getattr(inputs, "tool_args", None)))


def _event_class(tool_name: str) -> str | None:
    """Classify actions from the shared ActionSpec vocabulary.

    Motion/grasp actions trigger an ordinary post-action frame. Their shared
    ActionSpec capability identifies the domain; the matching action tag
    distinguishes state-changing calls from reads such as ``get_pose``.
    Detection capability consumes the API's detection overlay instead. Home
    has no capability gate, so its explicit motion tag supplies that fact.
    """
    spec = ACTIONS.get(tool_name)
    if spec is None:
        return None
    capability = spec.capability
    if capability == "vision.detection":
        return "detection"
    if capability is not None and capability.startswith("motion.") and "motion" in spec.tags:
        return "frame"
    if capability is not None and capability.startswith("grasp.") and "grasp" in spec.tags:
        return "frame"
    if capability is None and "motion" in spec.tags:
        return "frame"
    return None


class TaskEventRail(AgentRail):
    """Emit structured step, safety, assistant-text and frame facts.

    ``emitter`` must provide ``step_started(dict)``, ``step_finished(dict)``,
    ``frame(rgb)``, ``step_frame(index, rgb)`` and ``safety_event(dict)``.
    Failures from those methods propagate so a caller that persists events can
    stop execution when it cannot record a fact. Camera/overlay acquisition is
    best-effort and does not turn an otherwise valid action into a failure.
    ``redact`` (the emitter's ``Sanitizer``) redacts a step's output before it is
    cut to its bound (``summarize_output``).
    """

    # Observe after SafetyRail (priority 50); preserve the outcome or rejection.
    priority = 1

    def __init__(
        self, emitter: Any, session: Any, should_stop: Any = None, *, redact: Callable[[str], Any] | None = None
    ) -> None:
        self.emitter = emitter
        self.session = session
        self.should_stop = should_stop
        self.redact = redact
        self._counter = 0
        self._turn_text = ""
        # Core may share ctx.extra between sibling calls, but each tool gets
        # its own context. Keep that context until the matching finish event.
        self._pending: dict[int, _OpenStep] = {}

    @staticmethod
    def _response_text(ctx: Any, field: str) -> str:
        """Python Core passes a message object and Rust Core passes its wire dictionary."""
        response = getattr(getattr(ctx, "inputs", None), "response", None)
        value = response.get(field) if isinstance(response, dict) else getattr(response, field, None)
        return value.strip() if isinstance(value, str) else ""

    async def after_model_call(self, ctx: Any) -> None:
        """Attach the latest textual model response to subsequent step facts."""
        self._turn_text = self._response_text(ctx, "content")

    async def before_tool_call(self, ctx: Any) -> None:
        """Emit a step-start fact, or request the agent to stop before a step."""
        begin_action_observation(ctx)
        if self.should_stop is not None and self.should_stop():
            ctx.request_force_finish({"output": "stopped", "result_type": "stopped"})
            return
        self._start(ctx)

    def _start(self, ctx: Any) -> None:
        name, params = _extract(ctx)
        self._counter += 1
        self._pending[id(ctx)] = _OpenStep(ctx, self._counter, time.monotonic())
        self.emitter.step_started(
            {
                "index": self._counter,
                "tool": name,
                "params": params,
                "assistant_text": self._turn_text,
            }
        )

    async def after_tool_call(self, ctx: Any) -> None:
        """Emit a completed step and any associated frame fact.

        Core can fire this after an exception or a pre-dispatch stop. Only
        finish steps that this rail opened and has not already closed.
        """
        if id(ctx) not in self._pending or getattr(ctx, "exception", None) is not None:
            return
        self._finish(ctx)

    async def after_invoke(self, ctx: Any) -> None:
        """Core skips AFTER_TOOL_CALL on cancellation. Finish without reading the device."""
        for step in list(self._pending.values()):
            self._finish(step.ctx, interrupted=True)

    def _finish(self, ctx: Any, *, interrupted: bool = False) -> None:
        name, params = _extract(ctx)
        index, duration = self._close(ctx)
        result, ok, error = tool_call_outcome(ctx, self.session, interrupted=interrupted)
        info: dict[str, Any] = {
            "index": index,
            "tool": name,
            "ok": ok,
            "duration_s": duration,
            "output": summarize_output(result, self.redact),
            "params": params,
            "assistant_text": self._turn_text,
        }
        if not ok and error:
            info["error"] = error
        self.emitter.step_finished(info)

        if interrupted:
            return
        event_class = _event_class(name)
        if event_class == "frame":
            self._emit_frame(ctx)
        elif event_class == "detection":
            self._emit_detection_overlay(index)

    async def on_tool_exception(self, ctx: Any) -> None:
        """Emit a failed step and a separate fact for SafetyRail rejections."""
        name, params = _extract(ctx)
        if id(ctx) not in self._pending:
            # A higher-priority rail may reject before this rail observes the call.
            self._start(ctx)
        index, duration = self._close(ctx)
        error = str(getattr(ctx, "exception", "") or "")
        self.emitter.step_finished(
            {
                "index": index,
                "tool": name,
                "ok": False,
                "duration_s": duration,
                "error": error,
                "params": params,
                "assistant_text": self._turn_text,
            }
        )
        if "SafetyRail" in error:
            self.emitter.safety_event({"rail": "SafetyRail", "kind": "reject", "detail": error})

    def _close(self, ctx: Any) -> tuple[int, float]:
        """Return the current step index and elapsed time, then close it."""
        step = self._pending.pop(id(ctx))
        return step.index, round(time.monotonic() - step.started_at, 3)

    def _emit_frame(self, ctx: Any) -> None:
        """Capture one observation frame; emitter errors remain fatal."""
        try:
            rgb = getattr(action_observation(ctx, self.session.env, session=self.session), "rgb", None)
        except Exception as exc:  # a missing preview frame must not fail the action
            logger.debug("capture task frame failed: %s", exc)
            return
        if rgb is not None:
            self.emitter.frame(rgb)

    def _emit_detection_overlay(self, index: int) -> None:
        """Pin the latest API overlay to its producing step when available."""
        api = getattr(self.session, "api", None)
        pop = getattr(api, "pop_last_detection_overlay", None)
        if not callable(pop):
            return
        try:
            overlay = pop()
        except Exception as exc:  # a missing diagnostic overlay must not fail the action
            logger.debug("pop detection overlay failed: %s", exc)
            return
        if overlay is not None:
            self.emitter.step_frame(index, overlay)
