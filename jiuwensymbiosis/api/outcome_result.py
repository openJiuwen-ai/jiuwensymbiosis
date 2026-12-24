# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Serializable task checks shared by preflight and final evaluation."""

from typing import Literal, NotRequired, TypedDict

from jiuwensymbiosis.api.outcome_spec import OutcomeSpec
from jiuwensymbiosis.api.state import PAYLOAD_TOKENS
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
    status: Status = "failed" if code == "simulation_truth_unavailable" else "insufficient_evidence"
    reason = {
        "simulation_truth_unavailable": "当前环境不允许或不支持仿真真值验收，任务未执行",
        "read_timeout": "读取仿真场景起点超时，任务未执行",
    }.get(code, "无法确认仿真场景起点，任务未执行")
    checks = expected_checks(spec)
    for check in checks:
        if check["source"] == "simulation.truth":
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
