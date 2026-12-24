# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Normalize wrapped task results to runtime terminal phase names."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, Literal, NotRequired, TypedDict, TypeGuard

__all__ = ["RunPhase", "normalize_result"]

RunPhase = Literal["succeeded", "failed", "incomplete", "cancelled"]
_STATUSES = ("passed", "failed", "insufficient_evidence")


class WrappedResult(TypedDict):
    """The host records the request even when the task returned no verdict."""

    ok: bool
    outcome_requested: NotRequired[Literal[True]]
    result: NotRequired[object]
    error: NotRequired[str]
    error_type: NotRequired[str]
    error_code: NotRequired[str | None]
    conversation_id: NotRequired[str]
    workspace: NotRequired[str]
    log_tail: NotRequired[str]


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _number(value: object) -> bool:
    try:
        return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _point(value: object) -> bool:
    return isinstance(value, list) and len(value) == 3 and all(map(_number, value))


def _valid_check(item: Any) -> bool:
    """Validate the published evidence shape without running the task evaluator again."""
    if not isinstance(item, Mapping) or not {"check", "expected", "actual", "source", "status"} <= item.keys():
        return False
    name, source, status = item["check"], item["source"], item["status"]
    if not isinstance(name, str) or not _text(name) or not _text(source) or status not in _STATUSES:
        return False
    if status != "passed":
        return _text(item.get("code")) and _text(item.get("reason"))
    expected, actual = item["expected"], item["actual"]
    if name == "sequence_ok":
        return source == "run_result" and expected is True and actual is True
    if name.startswith(("requires.", "forbids.")):
        from jiuwensymbiosis.api.state import KNOWN_STATE_TOKENS

        return (
            name.partition(".")[2] in KNOWN_STATE_TOKENS
            and source in ("device_observation", "action_feedback")
            and expected is name.startswith("requires.")
            and actual is expected
        )
    if (
        source != "simulation.truth"
        or item.get("frame", "world") != "world"
        or not re.fullmatch(r"entities\[[0-9]+\]\.(exists|min_height_mm|center_mm)", name)
    ):
        return False
    if name.endswith(".exists"):
        return isinstance(expected, bool) and actual is expected
    if name.endswith(".min_height_mm"):
        return _number(expected) and _number(actual) and actual >= expected
    return (
        isinstance(expected, Mapping)
        and _point(expected.get("center_mm"))
        and _number(expected.get("tolerance_mm"))
        and _point(actual)
        and math.dist(actual, expected["center_mm"]) <= expected["tolerance_mm"]
    )


def valid_task_outcome(value: Any) -> TypeGuard[Mapping[str, Any]]:
    """Detect missing, contradictory or damaged task facts at the host boundary."""
    if not isinstance(value, Mapping) or not _text(value.get("run_id")):
        return False
    checks = value.get("checks")
    status = value.get("status")
    if (
        value.get("environment") not in ("hardware", "simulation", "mock", "unknown")
        or status not in _STATUSES
        or value.get("task_success") is not (status == "passed")
        or "execution_ok" not in value
        or (value["execution_ok"] is not None and not isinstance(value["execution_ok"], bool))
        or not isinstance(checks, list)
        or not checks
        or not all(map(_valid_check, checks))
        or len({item["check"] for item in checks}) != len(checks)
    ):
        return False
    return status != "passed" or (
        value["execution_ok"] is True
        and all(item["status"] == "passed" for item in checks)
        and any(item["check"] != "sequence_ok" for item in checks)
    )


def normalize_result(wrapped_result: Any) -> RunPhase:
    """Map a run-engine result wrapper to its machine-readable terminal phase.

    An outer failure means execution raised. The fast planner can instead
    complete without raising while reporting an unsuccessful action sequence;
    that is ``incomplete``. A stopped result is a cancellation, and an agent
    error result (for example, exhausted iterations) is incomplete rather than
    successful.
    """
    if not isinstance(wrapped_result, Mapping) or not wrapped_result.get("ok"):
        return "failed"

    payload = wrapped_result.get("result")
    if "outcome_requested" in wrapped_result:
        if not isinstance(payload, Mapping):
            return "incomplete"
        if payload.get("result_type") == "stopped":
            return "cancelled"
        if (
            wrapped_result["outcome_requested"] is not True
            or wrapped_result["ok"] is not True
            or payload.get("result_type", "answer") != "answer"
            or payload.get("ok", True) is not True
            or ("ok" not in payload and ("steps_done" in payload or "result_type" not in payload))
        ):
            return "incomplete"
        task_outcome = payload.get("outcome")
        if valid_task_outcome(task_outcome) and task_outcome["status"] == "passed":
            return "succeeded"
        return "incomplete"

    if isinstance(payload, Mapping) and "steps_done" in payload:
        return "succeeded" if payload.get("ok") else "incomplete"

    result_type = payload.get("result_type") if isinstance(payload, Mapping) else ""
    if result_type == "stopped":
        return "cancelled"
    if result_type == "error":
        return "incomplete"

    # A compile that returns without raising ({ok: False, reason: compile_failed}
    # or no_model_spec) has no steps_done and no result_type. The worker still
    # wraps it as ok=True because nothing was thrown. Treating that as success
    # shows a green badge for a plan that never ran.
    # Treat a present but falsy ok (False/0) like the steps_done branch, without
    # treating a missing ok as failure: answer-style payloads have no ok field.
    if isinstance(payload, Mapping) and "ok" in payload and not payload.get("ok"):
        return "incomplete"
    return "succeeded"
