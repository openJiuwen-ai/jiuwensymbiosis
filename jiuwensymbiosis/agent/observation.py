"""Share one post-action observation between execution-event consumers."""

from typing import Any

from jiuwensymbiosis.agent.harness.types import unwrap_tool_output

__all__ = [
    "action_observation",
    "begin_action_observation",
    "observation_cancelled",
    "tool_call_outcome",
    "tool_outcome",
    "unwrap_tool_output",
]

_KEY = "jiuwen_post_action_observation"


def begin_action_observation(ctx: Any) -> None:
    """Called before a tool executes; never reuse a preceding action's frame."""
    ctx.extra.pop(_KEY, None)


def observation_cancelled(session: Any) -> bool:
    """A timed-out driver may still hold the device lock. Do not queue a read."""
    token = getattr(session, "cancel_token", None)
    return token is not None and token.is_set() is True


def action_observation(ctx: Any, env: Any, *, session: Any = None) -> Any:
    """Capture lazily once; trace, feedback and runtime reuse the same fact."""
    if observation_cancelled(session):
        return None
    if _KEY not in ctx.extra:
        ctx.extra[_KEY] = env.get_observation()
    return ctx.extra[_KEY]


def tool_call_outcome(ctx: Any, session: Any, *, interrupted: bool = False) -> tuple[Any, bool, str]:
    """Keep completed calls intact even if cancellation interrupts a later hook."""
    inputs = getattr(ctx, "inputs", None)
    result = getattr(inputs, "tool_result", None)
    # A successful void action (e.g. home) returns None. Core still sets
    # tool_msg on completion, unlike an interrupted or skipped tool body.
    if result is None and getattr(inputs, "tool_msg", None) is None:
        if observation_cancelled(session):
            return None, False, "Task cancelled before tool outcome was confirmed"
        if interrupted:
            return None, False, "Tool interrupted before outcome was confirmed"
        if hasattr(inputs, "tool_msg"):
            # Core consumes force_finish before the after hooks run. A skipped
            # call has neither a result nor the message produced by a void tool.
            return None, False, "Tool stopped before outcome was confirmed"
    return result, *tool_outcome(result)


def tool_outcome(raw: Any) -> tuple[bool, str]:
    """Combine the tool envelope and the robot action's business result for observers."""
    output = unwrap_tool_output(raw)
    if output is None:
        return True, ""
    if not output.success:
        reason = raw.get("reason") if isinstance(raw, dict) else None
        return False, str(output.error or reason or "")
    data = output.data
    if isinstance(data, dict):
        inner = data.get("result", data)
        if isinstance(inner, dict) and inner.get("ok") is False:
            return False, str(inner.get("reason") or inner.get("error") or "")
    return True, ""
