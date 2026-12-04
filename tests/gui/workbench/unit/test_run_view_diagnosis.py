# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""run_view routes non-empty detail through diagnose(..., status=badge).

The page itself needs NiceGUI, so this covers the title contract that
``_route_to_diagnosis`` now forwards, without starting the UI.
"""

from __future__ import annotations

from jiuwensymbiosis_gui.workbench import run_status
from jiuwensymbiosis_gui.workbench.diagnostics import diagnose


def test_incomplete_detail_does_not_use_run_failed_title():
    msg = "Max iterations reached without completion"
    outcome = run_status.outcome_from_result(
        {"ok": True, "result": {"result_type": "error", "output": msg, "error": msg}}
    )
    assert outcome.status == "未完成"
    assert outcome.detail
    card = diagnose(outcome.detail, status=outcome.status)
    assert card.title == "未完成"
    assert card.title != "运行失败"
    assert "暂时无法自动判断" in card.cause
    assert msg in card.cause


def test_compile_failed_fallback_title_matches_incomplete_badge():
    outcome = run_status.outcome_from_result(
        {"ok": True, "result": {"ok": False, "reason": "compile_failed: planner down"}}
    )
    assert outcome.status == "未完成"
    card = diagnose(outcome.detail, status=outcome.status)
    assert card.title == "未完成"
