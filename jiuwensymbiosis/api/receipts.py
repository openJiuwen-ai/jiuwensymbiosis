# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Construct motion receipts and interpret one action without reading the device."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Literal, cast

from jiuwensymbiosis.api.memory import action_succeeded
from jiuwensymbiosis.contracts import MotionResult

Evidence = Literal["measured", "simulated", "unknown"]
CallStatus = Literal["returned", "rejected", "raised", "cancelled", "interrupted"]
_StopConfirmation = Literal["measured", "unknown"]


@dataclass(frozen=True, slots=True)
class ActionResult:
    """Facts about a call. Completion, dispatch, stopping and arrival are independent."""

    run_id: str | None
    call_id: int | None
    action: str
    subject: str | None
    effector: str | None
    status: CallStatus
    ok: bool | None
    dispatched: bool | None
    goal_reached: bool | None
    settled: bool | None
    stop_confirmation: _StopConfirmation | None
    evidence: Evidence
    actual_pose: tuple[tuple[str, float], ...]
    grasp_confirmed: bool | None
    reason: str | None


def _copy_pose(value: object) -> dict[str, float] | None:
    """Keep the entire sample or discard it. Never fill gaps from the target."""
    if not isinstance(value, Mapping) or not value:
        return None
    pose = {}
    for key, coord in value.items():
        if not isinstance(key, str) or isinstance(coord, bool) or not isinstance(coord, Real):
            return None
        try:
            number = float(coord)
        except (OverflowError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        pose[key] = number
    return pose


def motion_result(
    *,
    goal_reached: bool | None,
    evidence: Evidence,
    actual_pose: Mapping[str, float] | None = None,
    dispatched: bool | None = None,
    reason: str | None = None,
    skip_recovery: bool = False,
) -> MotionResult:
    """Package an adapter's verdict. Only use this for motions requiring confirmation."""
    pose = _copy_pose(actual_pose)
    if (
        not isinstance(goal_reached, bool)
        or evidence not in ("measured", "simulated")
        or (actual_pose is not None and pose is None)
    ):
        goal_reached, evidence, pose = None, "unknown", None
        skip_recovery = True
        reason = reason or "feedback_unavailable"
    elif not goal_reached:
        reason = reason or "goal_not_reached"

    result: MotionResult = {"ok": goal_reached is True, "goal_reached": goal_reached, "evidence": evidence}
    if pose is not None:
        result["actual_pose"] = pose
    if dispatched is not None:
        result["dispatched"] = dispatched
    if reason is not None:
        result["reason"] = reason
    if skip_recovery:
        result["skip_recovery"] = True
    return result


def _boolean(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def interpret_action(
    action: str,
    params: Mapping[str, object],
    result: object,
    *,
    status: CallStatus = "returned",
    dispatched: bool | None = None,
    grasp_confirmed: bool | None = None,
    reason: str | None = None,
    run_id: str | None = None,
    call_id: int | None = None,
) -> ActionResult:
    """Read explicit action fields without changing the raw result or recovery policy."""
    data = result if status == "returned" and isinstance(result, Mapping) else {}
    if dispatched is None:
        dispatched = _boolean(data.get("dispatched"))
        if status == "rejected" or (action == "home" and data.get("skipped") == "already_home"):
            dispatched = False

    ok = action_succeeded(result) if status == "returned" else None
    if status in ("rejected", "raised"):
        ok = False
    source = _text(data.get("evidence"))
    stop = _text(data.get("stop_confirmation"))
    goal = _boolean(data.get("goal_reached"))
    pose = _copy_pose(data.get("actual_pose"))
    # An invalid supplied measurement cannot support arrival. Preserve business ok.
    if "actual_pose" in data and pose is None:
        goal, source = None, None
    subject = _text(params.get("object_name")) or _text(params.get("entity_id")) or _text(params.get("target"))
    return ActionResult(
        run_id=run_id,
        call_id=call_id,
        action=action,
        subject=subject or _text(data.get("object")),
        effector=_text(params.get("effector")),
        status=status,
        ok=ok,
        dispatched=dispatched,
        goal_reached=goal,
        settled=_boolean(data.get("settled")),
        stop_confirmation=cast(_StopConfirmation, stop) if stop in ("measured", "unknown") else None,
        evidence=cast(Evidence, source) if source in ("measured", "simulated") else "unknown",
        actual_pose=tuple(sorted(pose.items())) if pose else (),
        grasp_confirmed=grasp_confirmed,
        reason=reason or _text(data.get("reason")) or _text(data.get("skipped")),
    )
