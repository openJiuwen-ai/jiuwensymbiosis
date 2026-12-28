# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Run-end status + narration: map a ``run_finished`` result to a status badge and one-line narration.

Key rule: when the agent loop ends without truly completing the task (``result_type=="error"``, most
often hitting the max step count) it must show as a **non-green "incomplete"** state, not success.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from jiuwensymbiosis.api.outcome_result import outcome_failure_reason
from jiuwensymbiosis.runtime import normalize_result
from jiuwensymbiosis_gui.workbench import humanize

__all__ = ["STATUS_COLORS", "Outcome", "incomplete_message", "outcome_from_result"]

# Status badge colors (match the run page badges). "Incomplete" uses orange-red to clearly distinguish
# it from green "success".
STATUS_COLORS: dict[str, str] = {
    "准备中": "#888",
    "运行中": "#2a6bd0",
    "成功": "#1a9a4a",
    "失败": "#c0392b",
    "已停止": "#c67a00",
    "未完成": "#d35400",
}


@dataclass(frozen=True)
class Outcome:
    """How a finished run is presented: status label, narration text, and whether to open diagnostics.

    ``detail`` holds the detailed cause (often an English technical string): the area under the camera
    shows only the short ``narration``; ``detail`` is routed to the 「错误诊断」 tab + raw log so a long
    English string doesn't clutter the main view. ``error_code`` is that same failure's machine code
    (``jiuwensymbiosis.errors``) when the failure site set one — diagnostics looks it up directly
    instead of re-deriving the cause from ``detail``.
    """

    status: str
    narration: str
    is_failure: bool
    detail: str = ""
    error_code: str = ""


def incomplete_message(summary: str) -> str:
    """Turn the agent's "incomplete" fallback result into one user-facing Chinese sentence."""
    if "Max iterations reached without completion" in summary:
        return (
            "未完成:达到最大步数仍未完成任务。可在「执行方式 → 最大步数」调高上限;"
            "若是反复识别不到物体,多为相机/检测异常,请先确认视觉是否正常。"
        )
    return f"未完成:{summary}" if summary else "未完成:agent 结束但未确认任务已完成。"


def _incomplete_goal(payload: dict[str, Any]) -> Outcome | None:
    """Keep execution failures on the original step/agent diagnostic path."""
    task_outcome = payload.get("outcome")
    reason = outcome_failure_reason(task_outcome)
    if not reason or not isinstance(task_outcome, dict):
        if payload.get("result_type") == "error" or payload.get("ok") is False:
            return None
        message = "任务验收结果缺失或无效。"
        return Outcome("未完成", message, False, detail=message)
    if task_outcome.get("execution_ok") is None and payload.get("ok") is False:
        title = "任务预检未通过"
    elif task_outcome.get("status") == "insufficient_evidence":
        title = "验收证据不足"
    else:
        title = "任务未达成"
    count = payload.get("steps_done")
    prefix = f"{count} 步已执行，" if type(count) is int and count >= 0 else ""
    narration = f"{prefix}{title}。{reason.rstrip('。')}。"
    return Outcome("未完成", narration, False, detail=reason)


def outcome_from_result(result: dict[str, Any]) -> Outcome:
    """Derive the status badge and narration from a ``run_finished`` result.

    On failure (``ok`` false) the caller runs ``diagnose`` to render the diagnostics page, so
    ``is_failure=True``.
    """
    phase = normalize_result(result)
    if phase == "failed":
        return Outcome(
            "失败",
            "运行失败,已在下方「错误诊断」给出原因与处理建议。",
            True,
            error_code=str(result.get("error_code") or ""),
        )
    payload = result.get("result")
    if phase == "cancelled":
        # A stop never opens the failure diagnostics. Localize it here so both the event
        # and the restored snapshot retain the complete, original Runtime result.
        summary = payload.get("output") if isinstance(payload, dict) else ""
        if summary == "cancelled":
            summary = "用户已停止运行"
        return Outcome("已停止", f"已停止:{summary}" if summary else "已停止", False)
    if phase == "incomplete" and "outcome_requested" in result:
        goal = _incomplete_goal(payload if isinstance(payload, dict) else {})
        if goal is not None:
            return goal
    # The fast path's result shape is {"ok", "steps_done", "steps":[...], ...} with no result_type;
    # the outer RunEngine ok only means "no exception raised", so real success/failure is this inner
    # ok — otherwise a failed step would fall through to the final "success" branch.
    if isinstance(payload, dict) and "steps_done" in payload:
        if phase == "succeeded":
            return Outcome("成功", "完成", False)
        failed = next((s for s in payload.get("steps", []) if isinstance(s, dict) and not s.get("ok")), None)
        if failed is not None:
            reason = str(failed.get("reason", "")).strip()
            # Keep only a short 「未完成」 under the camera; the failed op + reason (often English) go
            # into detail, routed to 「错误诊断」. Use the same friendly name as the timeline, not fast's
            # internal step index (0-based, includes off-timeline track_detect, so it wouldn't match).
            label = humanize.friendly_label(str(failed.get("op", "")), {})
            detail = f"{label} 这一步失败:{reason}" if reason else f"{label} 这一步失败。"
            return Outcome(
                "未完成",
                "未完成",
                False,
                detail=detail,
                error_code=str(failed.get("error_code") or ""),
            )
        return Outcome("未完成", "未完成", False, detail="动作序列未跑完。")
    summary = payload.get("output") if isinstance(payload, dict) else payload
    reason = str(payload.get("reason") or "").strip() if isinstance(payload, dict) else ""
    error_text = str(payload.get("error") or "").strip() if isinstance(payload, dict) else ""
    result_type = payload.get("result_type") if isinstance(payload, dict) else ""
    # None must not become the literal "None" in "未完成:None".
    summary = "" if summary is None else str(summary)
    if phase == "incomplete":
        # Technical reasons such as compile_failed belong in detail (错误诊断), not
        # the short line under the camera. result_type=error stores the same
        # technical string in output/error, not reason.
        if result_type == "error":
            detail_parts = []
            for text in (summary, error_text):
                if text and text not in detail_parts:
                    detail_parts.append(text)
            detail = "\n".join(detail_parts)
            if not detail:
                return Outcome("未完成", incomplete_message(""), False)
            narration = (
                incomplete_message(summary) if "Max iterations reached without completion" in summary else "未完成"
            )
            return Outcome("未完成", narration, False, detail=detail)
        if summary:
            return Outcome("未完成", incomplete_message(summary), False, detail=reason)
        if reason:
            return Outcome("未完成", "未完成", False, detail=reason)
        return Outcome("未完成", incomplete_message(""), False)
    return Outcome("成功", f"完成:{summary}" if summary else "完成", False)
