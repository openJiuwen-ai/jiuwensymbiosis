# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Normalize wrapped task results to runtime terminal phase names."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, NotRequired, TypedDict

from jiuwensymbiosis.api.outcome_result import valid_task_outcome

__all__ = ["RunPhase", "normalize_result"]

RunPhase = Literal["succeeded", "failed", "incomplete", "cancelled"]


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


def wrap_task_result(result: object, *, outcome_requested: bool) -> WrappedResult:
    """Preserve the host request independently of the verdict returned by the task."""
    wrapped: WrappedResult = {"ok": True, "result": result}
    if outcome_requested:
        wrapped["outcome_requested"] = True
    return wrapped


def _valid_execution(payload: Mapping[str, Any]) -> bool:
    if payload.get("result_type", "answer") != "answer" or payload.get("ok", True) is not True:
        return False
    # Fast tasks need a successful sequence even when the receipt is intact.
    return "ok" in payload or ("steps_done" not in payload and "result_type" in payload)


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
        if wrapped_result["outcome_requested"] is not True or wrapped_result["ok"] is not True:
            return "incomplete"
        if not _valid_execution(payload):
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
