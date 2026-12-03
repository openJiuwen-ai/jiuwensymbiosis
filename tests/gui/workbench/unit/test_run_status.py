# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Presentation of run status, tool results, and image previews."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from PIL import Image

from jiuwensymbiosis_gui.workbench import humanize, imaging, run_status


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


def test_outcome_fast_path_success_is_green():
    result = {"ok": True, "result": {"ok": True, "steps_done": 13, "steps": [{"i": 0, "op": "home", "ok": True}]}}
    outcome = run_status.outcome_from_result(result)
    assert outcome.status == "成功" and outcome.narration == "完成"


def test_friendly_label_known_tool():
    assert humanize.friendly_label("goto_xyzr", {"x": 1}) == "移动机械臂"
    assert humanize.friendly_label("home") == "回到初始位置"
    assert humanize.friendly_label("close_gripper") == "闭合夹爪抓取"


def test_friendly_label_unknown_falls_back_to_name():
    assert humanize.friendly_label("some_new_tool") == "some_new_tool"


def test_object_hint_appended_for_detection():
    label = humanize.friendly_label("get_grasp_info_simple", {"object_name": "black box"})
    assert label == "识别并定位物体「black box」"


def test_unwrap_robot_control():
    name, params = humanize.unwrap_robot_control("robot_control", {"action": "goto_xyzr", "params": {"x": 5}})
    assert name == "goto_xyzr"
    assert params == {"x": 5}


def test_unwrap_passthrough_for_plain_tool():
    name, params = humanize.unwrap_robot_control("home", {})
    assert name == "home"
    assert params == {}


def test_label_unwraps_robot_control():
    assert humanize.friendly_label("robot_control", {"action": "close_gripper", "params": {}}) == "闭合夹爪抓取"


def test_narration_is_a_sentence():
    assert humanize.narration("home").startswith("正在")
    assert "回到初始位置" in humanize.narration("home")


def test_frame_after_tools_contains_motion_and_grasp():
    assert "goto_xyzr" in humanize.FRAME_AFTER_TOOLS
    assert "close_gripper" in humanize.FRAME_AFTER_TOOLS
    assert "get_pose" not in humanize.FRAME_AFTER_TOOLS


def test_unwrap_parses_json_string_tool_args():
    """openjiuwen 常以 JSON 字符串传 tool_args;应解析出真实参数而非丢成 {}。"""
    name, params = humanize.unwrap_robot_control("goto_xyzr", '{"x": 385.8, "y": -6.0, "z": 148.0}')
    assert name == "goto_xyzr"
    assert params == {"x": 385.8, "y": -6.0, "z": 148.0}


def test_unwrap_parses_json_string_robot_control():
    """robot_control 以 JSON 字符串传入时也应解包出 action + params。"""
    name, params = humanize.unwrap_robot_control(
        "robot_control", '{"action": "goto_xyzr", "params": {"x": 1, "y": 2, "z": 80}}'
    )
    assert name == "goto_xyzr"
    assert params == {"x": 1, "y": 2, "z": 80}


def test_unwrap_bad_json_string_falls_back_to_empty():
    """非法 JSON 字符串不应抛异常,回落到空参数。"""
    name, params = humanize.unwrap_robot_control("goto_xyzr", "not json{")
    assert name == "goto_xyzr"
    assert params == {}


def test_friendly_label_from_json_string_args():
    """标签也应能从 JSON 字符串参数里提取物体名。"""
    label = humanize.friendly_label("get_grasp_info_simple", '{"object_name": "black box"}')
    assert label == "识别并定位物体「black box」"


def test_jpeg_bytes_have_jpeg_magic():
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    data = imaging.ndarray_to_jpeg_bytes(frame)
    assert data[:2] == b"\xff\xd8"  # JPEG SOI marker


def test_data_uri_prefix_and_roundtrip_size():
    frame = np.zeros((8, 5, 3), dtype=np.uint8)
    uri = imaging.to_data_uri(frame)
    assert uri.startswith("data:image/jpeg;base64,")
    decoded = base64.b64decode(uri.split(",", 1)[1])
    img = Image.open(io.BytesIO(decoded))
    assert img.size == (5, 8)  # PIL size is (width, height)


def test_grayscale_frame_supported():
    frame = np.zeros((4, 4), dtype=np.uint8)
    uri = imaging.to_data_uri(frame)
    assert uri.startswith("data:image/jpeg;base64,")


def test_rgba_frame_flattened_to_rgb():
    frame = np.zeros((4, 4, 4), dtype=np.uint8)
    assert imaging.ndarray_to_jpeg_bytes(frame)[:2] == b"\xff\xd8"


def test_non_uint8_frame_is_clipped():
    frame = np.full((3, 3, 3), 300, dtype=np.int32)
    assert imaging.ndarray_to_jpeg_bytes(frame)[:2] == b"\xff\xd8"


def test_unsupported_shape_raises():
    with pytest.raises(ValueError, match="unsupported frame shape"):
        imaging.ndarray_to_jpeg_bytes(np.zeros((2, 2, 5), dtype=np.uint8))
