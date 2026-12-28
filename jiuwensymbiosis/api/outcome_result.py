# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Serializable task checks shared by preflight and final evaluation."""

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, NotRequired, TypedDict, TypeGuard, get_args

from jiuwensymbiosis.api.outcome_spec import OutcomeSpec
from jiuwensymbiosis.api.state import KNOWN_STATE_TOKENS, PAYLOAD_TOKENS
from jiuwensymbiosis.env.final_state import Environment

Status = Literal["passed", "failed", "insufficient_evidence"]


class Check(TypedDict):
    check: str
    status: Status
    source: str
    expected: object
    actual: object
    code: NotRequired[str]
    reason: NotRequired[str]
    effector: NotRequired[str]
    entity_id: NotRequired[str]
    snapshot_id: NotRequired[str]
    frame: NotRequired[str]
    sampled_at: NotRequired[float]
    step: NotRequired[int]
    scene_instance_id: NotRequired[str]
    reset_generation: NotRequired[int]


class TaskOutcome(TypedDict):
    run_id: str
    environment: Environment
    execution_ok: bool | None
    status: Status
    task_success: bool
    checks: list[Check]


def expected_checks(spec: OutcomeSpec) -> list[Check]:
    """Expand conditions in declaration order. No unobserved check starts as a success."""
    checks: list[Check] = []

    def add(name: str, source: str, expected: object) -> Check:
        check: Check = {
            "check": name,
            "source": source,
            "expected": expected,
            "actual": None,
            "status": "insufficient_evidence",
            "code": "not_executed",
            "reason": "任务未执行",
        }
        checks.append(check)
        return check

    if spec.sequence_ok:
        add("sequence_ok", "run_result", True)
    for field, tokens, positive in (("requires", spec.requires, True), ("forbids", spec.forbids, False)):
        for token in tokens:
            check = add(f"{field}.{token}", "device_observation", positive)
            if spec.effector is not None and token in PAYLOAD_TOKENS:
                check["effector"] = spec.effector
    for index, item in enumerate(spec.entities):
        prefix = f"entities[{index}]"
        start = len(checks)
        add(f"{prefix}.exists", item.evidence, item.exists)
        if item.min_height_mm is not None:
            add(f"{prefix}.min_height_mm", item.evidence, item.min_height_mm)["frame"] = "world"
        if item.center_mm is not None:
            target = {"center_mm": list(item.center_mm), "tolerance_mm": item.tolerance_mm}
            add(f"{prefix}.center_mm", item.evidence, target)["frame"] = "world"
        if item.entity_id is not None:
            for check in checks[start:]:
                check["entity_id"] = item.entity_id
    return checks


def preflight_failure(spec: OutcomeSpec, *, run_id: str, environment: Environment, code: str) -> dict[str, object]:
    """Report an admission refusal or a failed scene binding without making up steps."""
    state_refusal = code == "final_state_unavailable"
    status: Status = "failed" if state_refusal or code == "simulation_truth_unavailable" else "insufficient_evidence"
    reason = {
        "final_state_unavailable": "当前环境无法测量所需的终态条件，任务未执行",
        "simulation_truth_unavailable": "当前环境不允许或不支持仿真真值验收，任务未执行",
        "read_timeout": "读取仿真场景起点超时，任务未执行",
    }.get(code, "无法确认仿真场景起点，任务未执行")
    checks = expected_checks(spec)
    for check in checks:
        if check["source"] == ("device_observation" if state_refusal else "simulation.truth"):
            check.update({"status": status, "code": code, "reason": reason})
    task_outcome: TaskOutcome = {
        "run_id": run_id,
        "environment": environment,
        "execution_ok": None,
        "status": status,
        "task_success": False,
        "checks": checks,
    }
    return {"ok": False, "reason": code, "outcome": task_outcome}


def outcome_failure_reason(task_outcome: object) -> str:
    """Prefer concrete geometric failures over related state symptoms and missing evidence."""
    if not isinstance(task_outcome, dict) or task_outcome.get("execution_ok") is False:
        return ""
    checks = task_outcome.get("checks")
    if not isinstance(checks, list):
        return ""
    for status in ("failed", "insufficient_evidence"):
        first = ""
        for item in checks:
            if not isinstance(item, dict) or item.get("status") != status or item.get("code") == "not_executed":
                continue
            reason = item.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                continue
            if str(item.get("check")).endswith((".min_height_mm", ".center_mm")):
                return reason
            first = first or reason
        if first:
            return first
    return ""


def nonempty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def finite_number(value: object) -> bool:
    try:
        return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _point(value: object) -> bool:
    return isinstance(value, list) and len(value) == 3 and all(map(finite_number, value))


def min_height_met(height_mm: float, minimum_mm: float) -> bool:
    return height_mm >= minimum_mm


def check_center(actual: Sequence[float], expected: Sequence[float], tolerance_mm: float) -> tuple[bool, float]:
    """Return both the decision and the distance for the user-facing explanation."""
    distance = math.dist(actual, expected)
    return distance <= tolerance_mm, distance


def _valid_check(item: Any) -> bool:
    """Validate the published evidence shape without running the task evaluator again."""
    if not isinstance(item, Mapping) or not {"check", "expected", "actual", "source", "status"} <= item.keys():
        return False
    name, source, status = item["check"], item["source"], item["status"]
    if not isinstance(name, str) or not name.strip():
        return False
    if not nonempty_text(source) or status not in get_args(Status):
        return False
    if status != "passed":
        return nonempty_text(item.get("code")) and nonempty_text(item.get("reason"))
    expected, actual = item["expected"], item["actual"]
    if name == "sequence_ok":
        return source == "run_result" and expected is True and actual is True
    if name.startswith(("requires.", "forbids.")):
        token = name.partition(".")[2]
        return (
            token in KNOWN_STATE_TOKENS
            and ("effector" not in item or (token in PAYLOAD_TOKENS and nonempty_text(item["effector"])))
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
        return finite_number(expected) and finite_number(actual) and min_height_met(actual, expected)
    return (
        isinstance(expected, Mapping)
        and _point(expected.get("center_mm"))
        and finite_number(expected.get("tolerance_mm"))
        and _point(actual)
        and check_center(actual, expected["center_mm"], expected["tolerance_mm"])[0]
    )


def _matches_spec(checks: list[Any], spec: OutcomeSpec) -> bool:
    """Keep declared targets and scopes intact, allowing the reader to resolve names and hands."""
    expected = expected_checks(spec)
    return len(checks) == len(expected) and all(
        item["check"] == target["check"]
        and item["expected"] == target["expected"]
        and ("effector" not in target or item.get("effector") == target["effector"])
        and ("entity_id" not in target or item.get("entity_id") == target["entity_id"])
        for item, target in zip(checks, expected, strict=True)
    )


def valid_task_outcome(value: Any, *, spec: OutcomeSpec | None = None) -> TypeGuard[Mapping[str, Any]]:
    """Detect missing, contradictory or damaged task facts at the host boundary."""
    if not isinstance(value, Mapping) or not nonempty_text(value.get("run_id")):
        return False
    checks = value.get("checks")
    status = value.get("status")
    if value.get("environment") not in get_args(Environment) or status not in get_args(Status):
        return False
    if value.get("task_success") is not (status == "passed") or "execution_ok" not in value:
        return False
    if value["execution_ok"] is not None and not isinstance(value["execution_ok"], bool):
        return False
    if not isinstance(checks, list) or not checks or not all(map(_valid_check, checks)):
        return False
    if spec is not None and not _matches_spec(checks, spec):
        return False
    if len({item["check"] for item in checks}) != len(checks):
        return False
    passed_states: set[tuple[str, str | None]] = set()
    for item in checks:
        if item["source"] == "simulation.truth" and value["environment"] not in ("mock", "simulation"):
            # Preflight can report the requested source without measuring it.
            if not (
                value["execution_ok"] is None
                and item["status"] == "failed"
                and item.get("code") == "simulation_truth_unavailable"
                and item["actual"] is None
            ):
                return False
        if item["status"] == "passed" and item["check"].startswith(("requires.", "forbids.")):
            # A given token can only have one truth value in each scope.
            state = (item["check"].partition(".")[2], item.get("effector"))
            if state in passed_states:
                return False
            passed_states.add(state)
    return status != "passed" or (
        value["execution_ok"] is True
        and all(item["status"] == "passed" for item in checks)
        and any(item["check"] != "sequence_ok" for item in checks)
    )
