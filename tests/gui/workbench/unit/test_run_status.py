# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""run_status:结束结果 → 徽章/叙述判定(纯逻辑,不实例化任何 UI 控件)。"""

from __future__ import annotations

import pytest

from jiuwensymbiosis_gui.workbench import run_status


def test_incomplete_message_explains_max_iterations_in_chinese():
    msg = run_status.incomplete_message("Max iterations reached without completion")
    assert "未完成" in msg
    assert "最大步数" in msg
    assert "Max iterations" not in msg  # 不把英文兜底串原样丢给用户


def test_incomplete_message_passthrough_for_other_text():
    assert run_status.incomplete_message("some other reason") == "未完成:some other reason"


def test_incomplete_message_empty():
    assert run_status.incomplete_message("") == "未完成:agent 结束但未确认任务已完成。"


def test_outcome_success_is_green_status():
    outcome = run_status.outcome_from_result({"ok": True, "result": {"result_type": "answer", "output": "好了"}})
    assert outcome.status == "成功"
    assert outcome.is_failure is False
    assert "完成:好了" in outcome.narration


def test_outcome_success_without_summary_drops_none_suffix():
    outcome = run_status.outcome_from_result({"ok": True, "result": {"result_type": "answer", "output": None}})
    assert outcome.status == "成功"
    assert outcome.narration == "完成"
    assert "None" not in outcome.narration


def test_outcome_max_iterations_is_incomplete_not_success():
    outcome = run_status.outcome_from_result(
        {"ok": True, "result": {"result_type": "error", "output": "Max iterations reached without completion"}}
    )
    assert outcome.status == "未完成"
    assert run_status.STATUS_COLORS["未完成"] != run_status.STATUS_COLORS["成功"]  # 非绿色
    assert "最大步数" in outcome.narration


def test_outcome_stopped():
    outcome = run_status.outcome_from_result(
        {"ok": True, "result": {"result_type": "stopped", "output": "用户已停止运行"}}
    )
    assert outcome.status == "已停止"
    assert "已停止" in outcome.narration


def test_outcome_failure_flags_diagnosis():
    outcome = run_status.outcome_from_result({"ok": False, "error": "boom"})
    assert outcome.status == "失败"
    assert outcome.is_failure is True


def test_outcome_fast_path_step_failure_is_not_success():
    # fast 结果形状：外层 ok=True(没抛异常)，但内层 steps 有 failed → 不能显示成功。
    result = {
        "ok": True,
        "result": {
            "ok": False,
            "steps_done": 8,
            "steps": [
                {"i": 6, "op": "goto_xyzr", "ok": True},
                {"i": 7, "op": "get_grasp_info_simple", "ok": False, "reason": "no_valid_depth"},
            ],
        },
    }
    outcome = run_status.outcome_from_result(result)
    assert outcome.status == "未完成"  # 非绿色「成功」
    assert outcome.narration == "未完成"  # 相机下方只留简短「未完成」,不糊长英文
    # 详细原因(失败动作 + reason)放进 detail,由界面转交「错误诊断」;不引用对不上时间线的步序号。
    assert "第 7 步" not in outcome.detail
    assert "识别并定位物体" in outcome.detail and "no_valid_depth" in outcome.detail


def test_outcome_fast_path_track_detect_failure_names_action_and_reason_in_detail():
    result = {
        "ok": True,
        "result": {
            "ok": False,
            "steps_done": 1,
            "steps": [{"i": 0, "op": "track_detect", "ok": False, "reason": "target 'red block' not detected"}],
        },
    }
    outcome = run_status.outcome_from_result(result)
    assert outcome.status == "未完成" and outcome.narration == "未完成"
    assert "识别并定位物体" in outcome.detail  # 友好动作名
    assert "red block" in outcome.detail  # reason 里的物体名对用户可见


def test_outcome_carries_the_failed_step_error_code():
    result = {
        "ok": True,
        "result": {
            "ok": False,
            "steps_done": 1,
            "steps": [{"i": 0, "op": "track_grasp", "ok": False, "reason": "not detected", "error_code": "no_camera"}],
        },
    }
    assert run_status.outcome_from_result(result).error_code == "no_camera"


def test_outcome_carries_the_engine_error_code():
    outcome = run_status.outcome_from_result({"ok": False, "error": "boom", "error_code": "detector_start_timeout"})
    assert outcome.error_code == "detector_start_timeout"


def test_outcome_error_code_defaults_to_empty():
    assert run_status.outcome_from_result({"ok": False, "error": "boom"}).error_code == ""


def test_compile_failure_without_steps_is_not_success():
    outcome = run_status.outcome_from_result(
        {"ok": True, "result": {"ok": False, "reason": "compile_failed: planner down", "query": "pick"}}
    )
    assert outcome.status == "未完成"
    assert outcome.narration == "未完成"
    assert "compile_failed: planner down" in outcome.detail
    assert "compile_failed" not in outcome.narration
    assert "None" not in outcome.narration


def test_stopped_with_inner_ok_false_stays_cancelled():
    outcome = run_status.outcome_from_result(
        {"ok": True, "result": {"ok": False, "result_type": "stopped", "output": "用户已停止运行"}}
    )
    assert outcome.status == "已停止"
    assert "已停止" in outcome.narration
    assert outcome.status != "未完成"


def test_incomplete_without_reason_does_not_show_none():
    outcome = run_status.outcome_from_result({"ok": True, "result": {"ok": False}})
    assert outcome.status == "未完成"
    assert outcome.narration == "未完成:agent 结束但未确认任务已完成。"
    assert "None" not in outcome.narration
    assert "None" not in outcome.detail


def test_outcome_fast_path_success_is_green():
    result = {"ok": True, "result": {"ok": True, "steps_done": 13, "steps": [{"i": 0, "op": "home", "ok": True}]}}
    outcome = run_status.outcome_from_result(result)
    assert outcome.status == "成功" and outcome.narration == "完成"


def test_all_steps_ok_but_outcome_incomplete():
    height = {
        "check": "entities[0].min_height_mm",
        "status": "failed",
        "source": "simulation.truth",
        "entity_id": "cube",
        "snapshot_id": "snap",
        "frame": "world",
        "expected": 180,
        "actual": 30,
        "code": "below_min_height",
        "reason": "方块中心高度 30 mm，目标至少 180 mm",
    }
    task_outcome = {
        "run_id": "run",
        "environment": "simulation",
        "execution_ok": True,
        "status": "failed",
        "task_success": False,
        "checks": [height],
    }
    payload = {"ok": True, "steps_done": 4, "steps": [{"ok": True}] * 4, "outcome": task_outcome}
    shown = run_status.outcome_from_result({"ok": True, "outcome_requested": True, "result": payload})
    assert shown.status == "未完成" and not shown.is_failure
    assert shown.narration == "4 步已执行，任务未达成。方块中心高度 30 mm，目标至少 180 mm。"
    assert shown.detail == height["reason"]
    assert run_status.outcome_from_result({"ok": True, "result": payload}).status == "成功"


@pytest.mark.parametrize("task_outcome", [None, "bad", {}, {"status": "passed", "task_success": True}])
def test_missing_or_broken_requested_outcome_never_uses_step_fallback(task_outcome):
    payload = {"ok": True, "steps_done": 1, "steps": [{"ok": True}], "outcome": task_outcome}
    shown = run_status.outcome_from_result({"ok": True, "outcome_requested": True, "result": payload})
    assert shown.status == "未完成" and not shown.is_failure
    assert "验收结果" in shown.narration and "验收结果" in shown.detail
    assert "动作序列未跑完" not in shown.detail


@pytest.mark.parametrize("preflight", [False, True])
def test_task_reason_precedes_model_answer_but_never_stop_or_exception(preflight):
    reason = "本体未提供归位测量" if not preflight else "当前环境不允许读取仿真真值"
    status = "failed" if preflight else "insufficient_evidence"
    check = {
        "check": "entities[0].exists" if preflight else "requires.body.home",
        "status": status,
        "source": "simulation.truth" if preflight else "device_observation",
        "code": "simulation_truth_unavailable" if preflight else "missing_state",
        "reason": reason,
        "expected": True,
        "actual": None,
    }
    task_outcome = {
        "run_id": "run",
        "environment": "hardware",
        "execution_ok": None if preflight else True,
        "status": status,
        "task_success": False,
        "checks": [check],
    }
    payload = {"ok": False, "reason": check["code"]} if preflight else {"result_type": "answer", "output": "完成"}
    wrapped = {"ok": True, "outcome_requested": True, "result": {**payload, "outcome": task_outcome}}
    shown = run_status.outcome_from_result(wrapped)
    assert shown.status == "未完成" and not shown.is_failure and shown.detail == reason
    assert ("预检未通过" if preflight else "证据不足") in shown.narration
    failed = run_status.outcome_from_result({**wrapped, "ok": False, "error": "exception"})
    assert failed.status == "失败" and failed.is_failure
    stopped = run_status.outcome_from_result(
        {**wrapped, "result": {"result_type": "stopped", "output": "cancelled", "outcome": task_outcome}}
    )
    assert stopped.status == "已停止" and not stopped.detail


def test_incomplete_with_output_and_reason_keeps_both():
    outcome = run_status.outcome_from_result(
        {
            "ok": True,
            "result": {
                "ok": False,
                "output": "agent finished early",
                "reason": "compile_failed: planner down",
            },
        }
    )
    assert outcome.status == "未完成"
    assert outcome.narration == "未完成:agent finished early"
    assert outcome.detail == "compile_failed: planner down"
    assert "compile_failed" not in outcome.narration


def test_cancelled_does_not_put_reason_in_detail():
    # This payload shape has no in-repo producer today; even if reason is
    # present, detail stays empty so the run view does not open the fallback
    # "运行失败" card on a user-initiated stop.
    outcome = run_status.outcome_from_result(
        {
            "ok": True,
            "result": {"result_type": "stopped", "output": "用户已停止运行", "reason": "operator_abort"},
        }
    )
    assert outcome.status == "已停止"
    assert "已停止" in outcome.narration
    assert outcome.detail == ""


def test_error_result_with_empty_output_falls_back_to_incomplete_message():
    outcome = run_status.outcome_from_result(
        {"ok": True, "result": {"result_type": "error", "output": "", "error": ""}}
    )
    assert outcome.status == "未完成"
    assert outcome.narration == run_status.incomplete_message("")
    assert outcome.detail == ""


def test_error_result_output_goes_to_detail():
    outcome = run_status.outcome_from_result(
        {
            "ok": True,
            "result": {
                "result_type": "error",
                "output": "RuntimeError: planner exploded",
                "error": "RuntimeError: planner exploded",
            },
        }
    )
    assert outcome.status == "未完成"
    assert outcome.narration == "未完成"
    assert "RuntimeError: planner exploded" in outcome.detail
    assert "RuntimeError" not in outcome.narration


def test_error_max_iterations_keeps_friendly_narration():
    msg = "Max iterations reached without completion"
    outcome = run_status.outcome_from_result(
        {"ok": True, "result": {"result_type": "error", "output": msg, "error": msg}}
    )
    assert outcome.status == "未完成"
    assert "达到最大步数" in outcome.narration
    assert msg in outcome.detail
