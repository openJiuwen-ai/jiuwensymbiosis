# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Action receipts preserve the distinction between dispatch, stopping and arrival."""

import pytest

from jiuwensymbiosis.api.actions import ACTIONS
from jiuwensymbiosis.api.defaults import motion_result


def test_motion_receipt_copies_the_measured_pose_and_preserves_business_result():
    pose = {"x": 201.0, "y": 0.0, "z": 149.0}
    raw = motion_result(goal_reached=False, evidence="measured", actual_pose=pose, dispatched=True)
    assert raw == {
        "ok": False,
        "goal_reached": False,
        "reason": "goal_not_reached",
        "evidence": "measured",
        "actual_pose": pose,
        "dispatched": True,
    }
    pose["z"] = 0
    assert raw["actual_pose"]["z"] == 149


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True])
def test_invalid_measurement_cannot_report_success_or_authorize_recovery(value):
    raw = motion_result(goal_reached=True, evidence="measured", actual_pose={"x": 1, "y": 2, "z": value})
    assert raw == {
        "ok": False,
        "goal_reached": None,
        "evidence": "unknown",
        "reason": "feedback_unavailable",
        "skip_recovery": True,
    }


def test_no_pose_is_required_for_a_non_cartesian_verdict():
    raw = motion_result(goal_reached=True, evidence="measured", dispatched=False)
    assert raw == {"ok": True, "goal_reached": True, "evidence": "measured", "dispatched": False}


def test_planned_motion_has_no_gripper_specific_outputs():
    schema = ACTIONS["move_tool_poses"].result_schema()
    assert schema["required"] == ["ok"]
    assert set(schema["properties"]) == {
        "ok",
        "plan_success",
        "goal_reached",
        "settled",
        "stop_confirmation",
        "reason",
        "holding_payload",
        "grasp_confirmed",
    }


@pytest.mark.parametrize("action", ["home", "goto_xyzr", "goto_pose", "move_direction"])
def test_motion_vocabulary_exposes_optional_feedback(action):
    schema = ACTIONS[action].result_schema()
    fields = schema["properties"]
    assert fields["ok"] == {"type": "boolean"}
    assert fields["actual_pose"] == {"type": "object"}
    assert set(fields["goal_reached"]["type"]) == {"boolean", "null"}
    assert set(fields["dispatched"]["type"]) == {"boolean", "null"}
    assert fields["settled"] == fields["skip_recovery"] == {"type": "boolean"}
    assert set(fields["stop_confirmation"]["enum"]) == {"measured", "unknown"}
    assert set(fields["evidence"]["enum"]) == {"measured", "simulated", "unknown"}
    if action == "move_direction":
        assert schema["type"] == "object"
        assert set(schema["required"]) == {"ok", "direction", "distance_mm", "pose"}
    else:
        assert set(schema["type"]) == {"object", "null"}
        assert schema["required"] == ["ok"]
