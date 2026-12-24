# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Ability-manager-backed executor — run fast-path ops through the agent's rails.

This is what unifies the fast and agent paths. Instead of fast calling api
methods directly (bypassing the rail stack), each primitive op is dispatched via
the SAME ``agent.ability_manager.execute`` the agent loop uses — so SafetyRail,
VisualFeedbackRail and RecoveryRail all fire, with NO per-step LLM call.

The op is wrapped as a ``robot_control`` ToolCall ``{action, params}`` (the same
shape the agent's LLM emits); SafetyRail unwraps and bounds-checks it, the
``RobotControlTool`` dispatches it, and rails wrap the call. Returns the same
``{ok, result?, reason?}`` contract the runner's ``Executor`` expects.

openjiuwen symbols are imported lazily so the slow path never pays for them.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled, cancellable_await
from jiuwensymbiosis.agent.harness.types import unwrap_tool_output
from jiuwensymbiosis.api.receipt_log import bind_log, current_log, record_call
from jiuwensymbiosis.errors import SAFETY_ERROR_CODE_KEY, error_code
from jiuwensymbiosis.rails.recovery import RECOVERY_PERFORMED_KEY
from jiuwensymbiosis.tools.dispatch import dispatch_scope, recovery_allowed, recovery_vetoed

logger = logging.getLogger(__name__)


def _failure_reason(output: Any, result_pair: Any) -> str:
    """Best available failure text for a call that produced no successful ToolOutput.

    ``ability_manager.execute`` returns ``(None, ToolMessage)`` when the call raised
    before a ToolOutput existed (unknown action, malformed args, a rail that aborts).
    Falling back to the ToolMessage keeps the real cause instead of "tool failed".
    """
    error = getattr(output, "error", None)
    if error:
        return str(error)
    content = getattr(result_pair[1] if len(result_pair) > 1 else None, "content", "")
    return str(content) or "tool failed"


def _failure_code(output: Any, extra: Any = None) -> str:
    """The failure's machine code from the ToolOutput, else from the rail context.

    An aborted call has no ToolOutput; SafetyRail parks its code in the shared
    ``ctx.extra`` exactly so this branch can still report ``safety_rejected``.
    """
    data = getattr(output, "data", None)
    code = data.get("error_code") if isinstance(data, dict) else None
    if not code and isinstance(extra, dict):
        code = extra.get(SAFETY_ERROR_CODE_KEY)
    return str(code) if code else ""


def _execution_failure(op: str, params: dict[str, Any], exc: Exception) -> dict[str, Any]:
    logger.warning("[ability_exec] %s(%s) raised: %s", op, params, exc)
    # Infrastructure or conversion errors never authorize a second physical operation.
    return {
        "ok": False,
        "reason": f"{type(exc).__name__}: {exc}",
        "error_code": error_code(exc),
        "recovery_managed": True,
    }


@dataclass(frozen=True)
class AbilityExecutor:
    """Drive Core on the calling thread. Only the synchronous adapter may be abandoned."""

    execute: Callable[[str, dict[str, Any]], Coroutine[Any, Any, dict[str, Any]]]
    runner: asyncio.Runner | None

    def __call__(self, op: str, params: dict[str, Any], *, token: CancelToken | None = None) -> dict[str, Any]:
        # A shared Runner keeps the context from its first use. Bind only the caller's
        # recorder (including None), preserving Core's other task-local context.
        log = current_log()

        async def invoke() -> dict[str, Any]:
            with bind_log(log):
                return await self.execute(op, params)

        try:
            run = self.runner.run if self.runner is not None else asyncio.run
            return run(cancellable_await(invoke, token))
        except RunCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - surface as structured failure
            return _execution_failure(op, params, exc)


def build_ability_executor(agent: Any, *, session: Any, runner: asyncio.Runner | None = None) -> AbilityExecutor:
    """Build an ``Executor`` that runs ops via ``agent.ability_manager.execute``.

    Args:
        agent: an initialized robot agent.
        session: the active Core session for this task.
        runner: optional event loop owner shared with the task callbacks.

    Returns:
        ``run(op, params) -> {ok, result?, reason?, error_code?, recovery_managed?}``
        — dispatches one op through the agent's rails + tool index, no LLM.
        Failures also report the machine ``error_code`` and whether a recovery
        rail already owns the failure (``recovery_managed``).
    """
    from jiuwensymbiosis.agent.abstractions import AgentCallbackContext, ToolCall

    ability_manager = agent.ability_manager
    react_agent = agent.react_agent

    async def _execute(op: str, params: dict[str, Any]) -> dict[str, Any]:
        tc = ToolCall(
            id=f"fast-{op}",
            type="function",
            name="robot_control",
            arguments=json.dumps({"action": op, "params": params}),
        )
        # A fresh per-call context whose .agent carries the registered rails
        # (ctx.fire → react_agent.agent_callback_manager → rails).
        ctx = AgentCallbackContext(agent=react_agent, session=session)
        # Core skips AFTER_TOOL_CALL on CancelledError; keep the task-local
        # dispatch binding scoped to this execute call.
        with dispatch_scope(action=op) as call_id:
            try:
                results = await ability_manager.execute(ctx, [tc], session)
                response = _response(op, ctx, results)
            except (RunCancelled, asyncio.CancelledError):
                record_call(call_id, op, params, None, status="cancelled")
                raise
            except Exception as exc:
                if call_id is None:
                    raise
                # Keep the reservation for an interrupted call even when Core gives us no result.
                response = _execution_failure(op, params, exc)
        if call_id is not None:
            response["call_id"] = call_id
        return response

    def _response(op: str, ctx: Any, results: Any) -> dict[str, Any]:
        output = unwrap_tool_output(results[0][0])  # ToolOutput, or None when the call never produced one
        if output is None:
            # A rail aborted the call before the tool produced a ToolOutput, so
            # the rail stack (SafetyRail reject / RecoveryRail) settled it; the
            # fast runner must not repeat release/home.
            return {
                "ok": False,
                "reason": _failure_reason(output, results[0]),
                "error_code": _failure_code(output, getattr(ctx, "extra", None)),
                "recovery_managed": True,
            }
        recovered = bool((getattr(ctx, "extra", None) or {}).get(RECOVERY_PERFORMED_KEY))
        if not output.success:
            data = output.data if isinstance(output.data, dict) else {}
            # Only a failure that reached the adapter can leave the arm
            # mid-motion. RecoveryRail sees that case at ``after_tool_call`` and
            # leaves a marker on the context once it has released/homed; when the
            # rail declined (or is disabled) the runner still owes its own
            # retreat. A rejected/malformed call never ran anything, so homing
            # over it would be motion nobody asked for.
            failure: dict[str, Any] = {
                "ok": False,
                "reason": _failure_reason(output, results[0]),
                "error_code": _failure_code(output),
            }
            failure["dispatched"] = data.get("dispatched") is True
            if recovered or not recovery_allowed(data):
                failure["recovery_managed"] = True
            return failure
        # RobotControlTool wraps the api return under data["result"].
        data = output.data or {}
        result = data.get("result", data)
        # A tool that ran without raising can still report business ok=False
        # (e.g. approach_for_grasp nav_failed/too_close); surface it as a step
        # failure like direct_executor so the runner aborts instead of grasping
        # an unreached target. Only the action knows if a command was sent.
        ok = result.get("ok", True) if isinstance(result, dict) else True
        if not ok:
            dispatched = result.get("dispatched") is True and data.get("dispatched", True) is True
            failure = {
                "ok": False,
                "reason": result.get("reason") or f"{op} reported not-ok",
                "result": result,
                "dispatched": dispatched,
            }
            if recovered or recovery_vetoed(data, result):
                failure["recovery_managed"] = True
            return failure
        return {"ok": True, "result": result}

    return AbilityExecutor(_execute, runner)
