# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Action receipts preserve the distinction between dispatch, stopping and arrival."""

from types import MappingProxyType

import pytest

from jiuwensymbiosis.api.receipts import interpret_action, motion_result
from jiuwensymbiosis.contracts import MeasuredBaseMotionResult, NavigationResult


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
    receipt = interpret_action("goto_xyzr", {"x": 200, "z": 150}, MappingProxyType(raw))
    assert receipt.ok is False and receipt.goal_reached is False
    assert receipt.dispatched is True and receipt.reason == "goal_not_reached"
    assert receipt.evidence == "measured" and receipt.settled is None
    raw["actual_pose"].clear()
    assert dict(receipt.actual_pose) == {"x": 201, "y": 0, "z": 149}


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


def test_malformed_external_pose_cannot_confirm_arrival_or_change_raw_ok():
    raw = {"ok": True, "goal_reached": True, "evidence": "measured", "actual_pose": {"x": float("inf")}}
    receipt = interpret_action("goto_pose", {}, raw)
    assert receipt.ok is True and raw["goal_reached"] is True
    assert receipt.goal_reached is None and receipt.evidence == "unknown" and not receipt.actual_pose


def test_no_pose_is_required_for_a_non_cartesian_verdict():
    raw = motion_result(goal_reached=True, evidence="measured", dispatched=False)
    assert raw == {"ok": True, "goal_reached": True, "evidence": "measured", "dispatched": False}
    assert interpret_action("home", {}, raw).dispatched is False


@pytest.mark.parametrize("raw,ok", [(None, True), (False, True), ({"ok": False, "skip_recovery": True}, False)])
def test_legacy_and_unavailable_feedback(raw, ok):
    receipt = interpret_action("home", {}, raw)
    assert receipt.ok is ok and receipt.status == "returned"
    assert receipt.dispatched is None and receipt.goal_reached is None
    assert not receipt.actual_pose and receipt.evidence == "unknown"


def test_measured_zero_distance_stop_does_not_imply_arrival():
    raw: MeasuredBaseMotionResult = {"ok": True, "dispatched": False, "settled": True, "stop_confirmation": "measured"}
    receipt = interpret_action("navigate_relative", {}, raw)
    assert receipt.dispatched is False and receipt.goal_reached is None
    assert receipt.settled is True and receipt.stop_confirmation == "measured"


@pytest.mark.parametrize("reached,settled", [(True, False), (False, True)])
def test_navigation_keeps_goal_and_stopping_independent(reached, settled):
    raw: NavigationResult = {
        "ok": False,
        "goal_reached": reached,
        "settled": settled,
        "stop_confirmation": "measured" if settled else "unknown",
        "reason": "goal_missed" if settled else "stop_unconfirmed",
        "position_error_m": 0.4,
    }
    receipt = interpret_action("navigate_to_entity", {"entity_id": "box"}, raw)
    assert receipt.subject == "box" and receipt.ok is False
    assert receipt.goal_reached is reached and receipt.settled is settled
    assert receipt.stop_confirmation == raw["stop_confirmation"] and receipt.dispatched is None
    assert raw["position_error_m"] == 0.4


def test_caller_supplies_confirmation_and_dispatch_independently():
    receipt = interpret_action(
        "close_gripper",
        {"object_name": "box", "effector": "right"},
        {"ok": True, "state": "closed"},
        dispatched=True,
        grasp_confirmed=False,
        run_id="run",
        call_id=3,
    )
    assert (receipt.run_id, receipt.call_id, receipt.action) == ("run", 3, "close_gripper")
    assert (receipt.subject, receipt.effector) == ("box", "right")
    assert receipt.ok is True and receipt.dispatched is True and receipt.grasp_confirmed is False


@pytest.mark.parametrize("status", ["raised", "cancelled", "interrupted", "rejected"])
def test_no_success_or_implicit_dispatch_for_an_aborted_call(status):
    receipt = interpret_action("home", {}, None, status=status, reason="stopped")
    assert receipt.status == status and receipt.reason == "stopped"
    assert receipt.ok is not True
    assert receipt.dispatched is (False if status == "rejected" else None)


@pytest.mark.parametrize("action", ["home", "goto_xyzr", "goto_pose", "move_direction"])
def test_motion_vocabulary_exposes_optional_feedback(action):
    from jiuwensymbiosis.api.actions import ACTIONS

    schema = ACTIONS[action].result_schema()
    fields = schema["properties"]
    assert fields["ok"] == {"type": "boolean"}
    assert fields["actual_pose"] == {"type": "object"}
    assert set(fields["goal_reached"]["type"]) == {"boolean", "null"}
    assert set(fields["evidence"]["enum"]) == {"measured", "simulated", "unknown"}
    if action == "move_direction":
        assert schema["type"] == "object"
        assert set(schema["required"]) == {"ok", "direction", "distance_mm", "pose"}
    else:
        assert set(schema["type"]) == {"object", "null"}
        assert schema["required"] == ["ok"]
