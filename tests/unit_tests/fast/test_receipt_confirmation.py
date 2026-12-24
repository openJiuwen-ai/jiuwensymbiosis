# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""FastAgent keeps one receipt per attempt across settling, retries and loops."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig, run_robot_task
from jiuwensymbiosis.agent.cancel import RunCancelled
from jiuwensymbiosis.agent.fast import PlanResult, runner
from jiuwensymbiosis.agent.fast.ability_exec import build_ability_executor
from jiuwensymbiosis.agent.fast.runner import TrackingConfig, direct_executor, run_sequence
from jiuwensymbiosis.agent.fast.sequence import TRACK_DETECT, TRACK_GRASP, ActionStep, LoopStep
from jiuwensymbiosis.agent.mock_model import build_mock_model
from jiuwensymbiosis.api.receipt_log import current_log, receipt_scope
from tests.mocks.mock_suction import make_suction_session
from tests.mocks.scripted_agent import MOVE, counts, robot, stub_fast_plan


def test_settle_and_retry_keep_call_ids(monkeypatch):
    session = robot()
    confirm = Mock(side_effect=[True, False, False, True, True])
    session.api.is_grasp_confirmed = confirm
    track = Mock(return_value={"position": [100, 20, 70], "grasp_z": 40})
    monkeypatch.setattr(runner, "_track_grasp", track)
    steps = [ActionStep(TRACK_GRASP, {"object_name": "box", "approach_mm": 30}), ActionStep("close_gripper")]
    with session, receipt_scope("retry") as log:
        result = run_sequence(session, steps, config=TrackingConfig(settle_grip_s=0, max_grasp_retries=1))
    assert result["ok"] and result["steps_done"] == 2
    assert result["steps"][1]["result"] == {"ok": True, "state": "closed", "grasp_retry_attempts": 1}
    assert counts(session) == (0, 3, 1)
    assert track.call_count == 2 and confirm.call_count == 5
    receipts = log.freeze()
    assert [r.result.action for r in receipts] == [
        TRACK_GRASP,
        "close_gripper",
        "open_gripper",
        "home",
        TRACK_GRASP,
        "close_gripper",
    ]
    assert [r.result.call_id for r in receipts] == list(range(1, 7))
    assert all(r.invalidates_state and r.completed_at is not None for r in receipts)
    first, last = receipts[1], receipts[-1]
    assert [(c.phase, c.value) for c in first.confirmations] == [("immediate", True), ("settled", False)]
    assert [(c.phase, c.value) for c in last.confirmations] == [
        ("immediate", False),
        ("settled", True),
        ("settled", True),
    ]
    assert first.result.grasp_confirmed is False and last.result.grasp_confirmed is True
    assert all(c.sampled_at is None for r in receipts for c in r.confirmations)
    assert all(r.result.grasp_confirmed is None for r in receipts if r.result.action == TRACK_GRASP)


@pytest.mark.parametrize("settled", [None, RuntimeError("sensor offline"), RunCancelled()])
def test_suction_recheck_cannot_reuse_immediate_success(settled):
    session = make_suction_session()
    session.api.trust_command_grasp = False
    session.api.is_grasp_confirmed = Mock(side_effect=[True, settled])
    with session, receipt_scope("cup") as log:

        def run():
            return run_sequence(
                session,
                [ActionStep("activate_suction")],
                config=TrackingConfig(settle_grip_s=0),
                recovery_enabled=False,
            )

        if isinstance(settled, RunCancelled):
            with pytest.raises(RunCancelled):
                run()
        else:
            result = run()
            assert not result["ok"]
            if settled is not None:
                assert "sensor offline" in result["steps"][0]["reason"]
    (receipt,) = log.freeze()
    assert [c.value for c in receipt.confirmations] == [True, None]
    assert receipt.result.grasp_confirmed is None
    assert session.api._call_log == ["activate_suction"]
    assert "payload.held" in session.api.memory.self_state


def test_direct_rejection_failure_and_cancellation():
    def fail():
        raise RuntimeError("home failed")

    def cancel():
        raise RunCancelled

    execute = direct_executor({"home": fail, "open_gripper": cancel})
    with receipt_scope("direct") as log:
        assert execute("missing", {})["call_id"] == 1
        assert execute("home", {"x": 3})["call_id"] == 2
        failed = execute("home", {})
        assert failed["call_id"] == 3 and failed["dispatched"]
        with pytest.raises(RunCancelled):
            execute("open_gripper", {})
    receipts = log.freeze()
    assert [r.result.status for r in receipts] == ["rejected", "rejected", "raised", "cancelled"]
    assert [r.invalidates_state for r in receipts] == [False, False, True, True]
    assert all(r.completed_at is not None for r in receipts)
    assert all(r.result.dispatched is False for r in receipts[:2])
    assert receipts[2].result.dispatched is None


@pytest.mark.parametrize("miss", [False, True])
def test_prescan_and_tracking_are_separate_from_servo_ticks(monkeypatch, miss):
    session = robot()
    if miss:
        session.env.home.side_effect = RuntimeError("home unavailable")
        session.api._detection_result = {"ok": False, "reason": "no_detection"}

    def track(_session, _name, _cfg, cache, *, occluded, motion):
        motion.dispatched = True
        if miss:
            raise RuntimeError("tracking stopped")
        return cache["box"]

    monkeypatch.setattr(runner, "_track_detect", track)
    step = ActionStep(TRACK_DETECT, {"object_name": "box"})
    with session, receipt_scope("prescan") as log:
        result = run_sequence(session, [step], recovery_enabled=False)
    assert result["ok"] is not miss and result["steps_done"] == 1
    home, detect, tracking = log.freeze()
    assert [r.result.action for r in (home, detect, tracking)] == ["home", "get_grasp_info_simple", TRACK_DETECT]
    assert home.invalidates_state and not detect.invalidates_state and tracking.invalidates_state
    assert tracking.result.dispatched is True and tracking.completed_at is not None
    assert detect.result.subject == tracking.result.subject == "box"
    assert detect.result.ok is not miss
    assert home.result.status == tracking.result.status == ("raised" if miss else "returned")


def test_loop_records_each_detection_and_body_call():
    detect = Mock(side_effect=[{"ok": True, "position": [1, 2, 3]}] * 2 + [{"ok": False, "reason": "no_detection"}])
    session = robot()
    step = LoopStep("get_grasp_info_simple", {"object_name": "box"}, body=[ActionStep("home")])
    with session, receipt_scope("loop") as log:
        result = run_sequence(session, [step], action_index={step.detect_op: detect, "home": session.api.home})
    assert result["ok"] and result["steps_done"] == 5
    assert [r.result.action for r in log.freeze()] == [step.detect_op, "home", step.detect_op, "home", step.detect_op]
    assert log.freeze()[-1].result.reason == "no_detection"
    assert session.env.home.call_count == 2 and detect.call_count == 3


def _core_run(tmp_path, monkeypatch, session, steps):
    stub_fast_plan(monkeypatch, PlanResult(sequence=steps, tier="action"))
    config = RobotAgentConfig(model=build_mock_model(), model_spec=ModelSpec(), workspace=str(tmp_path))
    config.execution.fastagent.tracking.settle_grip_s = 0
    with session, receipt_scope("core") as log:
        result = run_robot_task(session, "test", config)
    assert "call_id" not in str(result["steps"])
    return result, log.freeze()


def test_core_repeated_close_binds_each_settled_check(tmp_path, monkeypatch):
    session = robot()
    session.api.is_grasp_confirmed = Mock(return_value=True)
    steps = [{"op": action} for action in ("close_gripper", "open_gripper", "close_gripper")]
    result, receipts = _core_run(tmp_path, monkeypatch, session, steps)
    assert result["ok"]
    assert counts(session) == (0, 3, 0)
    first, release, last = receipts
    assert [r.result.call_id for r in (first, release, last)] == [1, 2, 3]
    assert all([c.phase for c in r.confirmations] == ["immediate", "settled"] for r in (first, last))
    assert not release.confirmations and session.api.is_grasp_confirmed.call_count == 4


@pytest.mark.parametrize("rejected", [True, False])
def test_fast_failure_keeps_dispatch_and_recovery_counts(tmp_path, monkeypatch, rejected):
    session = robot()
    session.env.move.side_effect = RuntimeError("driver failure")
    params = dict(MOVE, z=-1) if rejected else MOVE
    result, receipts = _core_run(tmp_path, monkeypatch, session, [{"op": "goto_xyzr", "params": params}])
    assert not result["ok"]
    assert counts(session) == ((0, 0, 0) if rejected else (1, 1, 1))
    if rejected:
        (attempt,) = receipts
        assert result["steps"][0]["error_code"] == "safety_rejected"
        assert attempt.result.status == "rejected" and attempt.result.dispatched is False
        assert not attempt.invalidates_state
    else:
        assert [r.result.action for r in receipts] == ["goto_xyzr", "deactivate_suction", "home"]
        assert receipts[0].result.status == "raised"
        assert all(r.invalidates_state and r.completed_at is not None for r in receipts)


def test_reused_runner_scopes_ids_without_changing_tool_calls():
    calls = []

    async def fail(ctx, tools, session):
        (tool,) = tools
        calls.append((current_log(), json.loads(tool.arguments)))
        raise RuntimeError("Core failed")

    manager = SimpleNamespace(execute=fail)
    agent = SimpleNamespace(ability_manager=manager, react_agent=object())
    loop = asyncio.Runner()  # Deliberately initialize lazily inside the first receipt scope.
    try:
        execute = build_ability_executor(agent, session=None, runner=loop)
        with receipt_scope("first") as log:
            assert execute("home", {})["call_id"] == 1
        assert "call_id" not in execute("home", {})
        with receipt_scope("next") as another:
            assert execute("home", {})["call_id"] == 1
    finally:
        loop.close()
    (receipt,) = log.freeze()
    assert receipt.result.status == "interrupted"
    assert calls == [(scope, {"action": "home", "params": {}}) for scope in (log, None, another)]
    with pytest.raises(RuntimeError, match="Core failed"):
        asyncio.run(execute.execute("home", {}))
