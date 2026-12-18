# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""One coercion for the ``tool_args`` shape every rail receives.

openjiuwen types ``ToolCall.arguments`` as ``str`` and hands that JSON string to
``before_tool_call`` / ``on_tool_exception``; only the tool's ``invoke`` ever
sees a dict. A rail that checks ``isinstance(tool_args, dict)`` therefore misses
every ``robot_control`` dispatch (the action lives in the parsed payload), which
is exactly the class of bug this module prevents from being re-invented per rail.

A rail must also judge the arguments that will actually run. openjiuwen's
executor parses them only *after* ``before_tool_call`` and, when the JSON is
cut short, closes the brackets left open and runs the result
(``AbilityManager._parse_tool_arguments_with_repair``). Parsing strictly here
would read such a call as "no params" and wave it through, so the same repair is
applied before giving up.

``coerce_tool_args`` never raises: unparseable / non-dict / absent input becomes
``{}``, so enforcement degrades to "no params → no rejection" — the same
contract ``SafetyRail`` documented before this helper existed. Input that stays
unparseable after the repair is rejected by the executor itself, so nothing runs.

What kind of action a call runs (``action_tags``) is what the rails that ask "does
this call move the robot?" read: ``StepReachRail``'s latch and ``RecoveryRail``. It
comes from the session's own implementation of the action, resolved the way the tools
are named and bound, not from the shared vocabulary, so an action a body declares
outside that vocabulary is judged like any other.
"""

from __future__ import annotations

import json
from typing import Any

from jiuwensymbiosis.api.decorators import implemented_actions

__all__ = ["action_tags", "coerce_tool_args", "dispatched_action"]


def coerce_tool_args(value: Any) -> dict[str, Any]:
    """Return ``value`` as a params dict, parsing a JSON string when needed.

    Args:
        value: Whatever the callback delivered — dict, JSON string, ``None``.

    Returns:
        The dict payload, or ``{}`` when the value is absent or not object-like.
    """
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value:
        parsed = _loads_as_executed(value)
        return parsed if isinstance(parsed, dict) else {}
    return {}


def dispatched_action(tool_name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The action a call runs and its params; ``robot_control`` carries both in its payload.

    Read as ``RobotControlTool`` runs it: a payload naming an action (a non-empty string) runs that action
    with ``params or {}``, so missing, null or empty params count as no params. Params that are present
    but not an object make the tool refuse the call without running anything; that call, like one naming
    no action, stays the ``robot_control`` call it is.
    """
    if tool_name == "robot_control":
        action, params = args.get("action"), args.get("params") or {}
        if isinstance(action, str) and action and isinstance(params, dict):
            return action, params
    return tool_name, args


def action_tags(session: Any, name: str) -> frozenset[str]:
    """The ``ActionSpec`` tags of the action a call named ``name`` runs on ``session``'s api; empty if none.

    Resolved by spec name over ``implemented_actions``, as ``build_robot_tools`` names its tools and
    ``RobotControlTool`` dispatches: a body may implement an action under another method name, and a subclass
    override that does not repeat ``@implements`` is judged by its base's spec here (as tool emission and
    dispatch take it, unlike readers of the method's own ``__tool_meta__``; see ``implemented_actions``). Whether
    or not that spec is in ``ACTIONS``, its tags are the ones ``@implements`` pinned.
    """
    api = getattr(session, "api", None)
    if api is None:
        return frozenset()
    tags = {meta.name: meta.tags for _attr_name, meta in implemented_actions(api)}
    return frozenset(tags.get(name, ()))


def _loads_as_executed(text: str) -> Any:
    """Parse like the executor: strict JSON first, then with open brackets closed; ``None`` if neither."""
    parsed = _json_or_none(text)
    if parsed is not None:
        return parsed
    repaired = _close_open_brackets(text)
    if repaired is None or repaired == text:
        return None
    return _json_or_none(repaired)


def _json_or_none(text: str) -> Any:
    """``json.loads``, with ``None`` for text that is not JSON (or nests too deeply to parse)."""
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def _close_open_brackets(text: str) -> str | None:
    """Append the closers for brackets left open outside strings; ``None`` when that cannot fix it."""
    text = text.strip()
    if not text:
        return None
    stack: list[str] = []
    in_string = escape = False
    for char in text:
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack or stack.pop() != ("{" if char == "}" else "["):
                return None
    if in_string:
        return None
    return text + "".join("}" if opener == "{" else "]" for opener in reversed(stack))
