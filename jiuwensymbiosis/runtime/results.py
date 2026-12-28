# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Normalize wrapped task results to runtime terminal phase names."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal, NotRequired, TypedDict

from jiuwensymbiosis.api.outcome_result import valid_task_outcome
from jiuwensymbiosis.api.outcome_spec import OutcomeSpec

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
    # Fast tasks need a successful sequence even when the task outcome is intact.
    return "ok" in payload or ("steps_done" not in payload and "result_type" in payload)


def prepare_publication(
    wrapped: WrappedResult, sanitize: Callable[[WrappedResult], dict[str, Any]], *, spec: OutcomeSpec | None
) -> tuple[dict[str, Any], RunPhase]:
    """Bound once and validate each side of redaction before publishing the result and phase."""
    clean = sanitize(wrapped)
    payload = clean.get("result")
    if spec is not None and isinstance(payload, dict) and "outcome" in payload:
        original = wrapped.get("result")
        if not isinstance(original, Mapping) or not valid_task_outcome(original.get("outcome"), spec=spec):
            del payload["outcome"]
    phase, verdict = _classify(clean, spec)
    if spec is not None:
        # Downstream consumers only see the wrapper. Keep a missing marker from enabling step-only success.
        clean["outcome_requested"] = True
    if "outcome_requested" in clean and isinstance(payload, dict) and verdict is None:
        payload.pop("outcome", None)
    return clean, phase


def normalize_result(wrapped_result: Any, *, spec: OutcomeSpec | None = None) -> RunPhase:
    """Validate an external result independently of the Runtime publication path."""
    return _classify(wrapped_result, spec)[0]


def _classify(wrapped: Any, spec: OutcomeSpec | None) -> tuple[RunPhase, Mapping[str, Any] | None]:
    """Return the phase and the verified verdict, sharing one check between both publication decisions."""
    if not isinstance(wrapped, Mapping) or not wrapped.get("ok"):
        return "failed", None

    payload = wrapped.get("result")
    if spec is not None or "outcome_requested" in wrapped:
        if not isinstance(payload, Mapping):
            return "incomplete", None
        if payload.get("result_type") == "stopped":
            return "cancelled", None
        if wrapped.get("outcome_requested") is not True or wrapped["ok"] is not True:
            return "incomplete", None
        outcome = payload.get("outcome")
        if not valid_task_outcome(outcome, spec=spec):
            return "incomplete", None
        if _valid_execution(payload) and outcome["status"] == "passed":
            return "succeeded", outcome
        return "incomplete", outcome

    return _execution_phase(payload), None


def _execution_phase(payload: Any) -> RunPhase:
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
