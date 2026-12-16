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
"""

from __future__ import annotations

import json
from typing import Any

__all__ = ["coerce_tool_args"]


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
