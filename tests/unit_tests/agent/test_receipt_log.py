"""Exercise the task recorder through both Core dispatch strategies and real rails."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from jiuwensymbiosis.agent import run_robot_task
from jiuwensymbiosis.agent.abstractions import (
    AbortError,
    AgentCallbackContext,
    AgentRail,
    ToolCall,
    create_agent_session,
)
from jiuwensymbiosis.agent.cancel import RunCancelled
from jiuwensymbiosis.agent.harness.robot_agent import _ReceiptRail, _ToolGuard, create_agent
from jiuwensymbiosis.agent.mock_model import build_mock_model
from jiuwensymbiosis.api.actions import CLOSE_GRIPPER, GET_GRASP_INFO_SIMPLE, implements
from jiuwensymbiosis.api.receipt_log import Confirmation, current_log, receipt_scope
from jiuwensymbiosis.api.receipts import interpret_action
from jiuwensymbiosis.rails.step_reach import StepReachRail
from jiuwensymbiosis.tools.builder import _recording, build_robot_tools
from jiuwensymbiosis.tools.dispatch import (
    ActionDispatch,
    begin_dispatch,
    current_call_id,
    dispatch_for,
    dispatch_scope,
    take_pending,
)
from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool
from tests.mocks.scripted_agent import CONTROL, MOVE, Script, counts, robot


@pytest.mark.parametrize(
    "name,params",
    [
        ("goto_xyzr", dict(MOVE, z=-1)),
        ("robot_control", {"action": "goto_xyzr", "params": dict(MOVE, z=-1)}),
        ("robot_control", {"action": "unknown"}),
        ("robot_control", {"action": "goto_xyzr", "params": {"x": 0}}),
        ("robot_control", {"action": "goto_xyzr", "params": [1]}),
        ("robot_control", {}),
        ("goto_xyzr", {}),  # Core may reject missing fields before signature.bind.
        ("goto_xyzr", "{"),
        ("unknown", {}),
    ],
)
def test_rejection_recorded_once_before_adapter(tmp_path, name, params):
    session = robot()
    with receipt_scope("task") as log:
        (event,) = Script(tmp_path, (name, params), skills=name == "robot_control").run(session)
    (receipt,) = log.freeze()
    assert counts(session) == (0, 0, 0)
    assert not event.success
    assert receipt.result.status == "rejected" and receipt.result.dispatched is False
    assert receipt.result.run_id == "task" and receipt.result.call_id == 1 and receipt.result.reason
    assert receipt.completed_at is not None and not receipt.invalidates_state


def test_step_reach_latch_and_following_read_have_distinct_ids(tmp_path):
    session = robot()
    script = Script(tmp_path, ("goto_xyzr", MOVE), ("home", {}), ("get_pose", {}))
    script.config.extra_rails = [StepReachRail(session, max_step_mm=1.0)]
    with receipt_scope("step") as log:
        entries = script.run(session)
    assert [e.success for e in entries] == [False, False, True]
    assert counts(session) == (0, 0, 0)
    assert [(r.result.call_id, r.result.action, r.result.status) for r in log.freeze()] == [
        (1, "goto_xyzr", "rejected"),
        (2, "home", "rejected"),
        (3, "get_pose", "returned"),
    ]
    assert not any(r.invalidates_state for r in log.freeze())


def test_unexplained_callback_interruption_is_not_a_rejection(tmp_path):
    class Interrupt(AgentRail):
        async def before_tool_call(self, ctx):
            raise AbortError("not a validation result")

    session = robot()
    script = Script(tmp_path, ("goto_xyzr", MOVE))
    script.config.extra_rails = [Interrupt()]
    with receipt_scope("callback") as log:
        script.run(session)
    (receipt,) = log.freeze()
    assert counts(session) == (0, 0, 0)
    assert receipt.result.status == "interrupted" and receipt.result.dispatched is None
    assert receipt.invalidates_state and receipt.completed_at is None


@pytest.mark.parametrize("control", [True, False])
def test_cooperative_cancellation_without_signal_is_not_a_driver_failure(tmp_path, control):
    session = robot()
    session.env.move.side_effect = RunCancelled("private details")
    call = ("robot_control", CONTROL) if control else ("goto_xyzr", MOVE)
    with receipt_scope("cancel") as log:
        Script(tmp_path, call, skills=control).run(session)
    (receipt,) = log.freeze()
    assert not session.cancel_token.is_set() and counts(session) == (1, 0, 0)
    assert receipt.result.status == "cancelled" and receipt.result.reason == "RunCancelled"
    assert receipt.invalidates_state and receipt.completed_at is not None


@pytest.mark.parametrize("control", [True, False])
def test_tool_thread_and_events_unchanged(tmp_path, control):
    session = robot()
    session.cancel_token = None
    observed = []
    session.env.move.side_effect = lambda *args: observed.append((threading.current_thread(), current_call_id()))
    call = ("robot_control", CONTROL) if control else ("goto_xyzr", MOVE)
    script = Script(tmp_path, call, ("get_pose", {}), skills=control)
    with receipt_scope("thread") as log, session:
        result = run_robot_task(session, "test", script.config)
    assert result["output"] == "done" and session.cancel_token is None
    move, read = log.freeze()
    assert observed == [(threading.current_thread(), move.result.call_id)]
    assert counts(session) == (1, 0, 0)
    assert len(script.requests) == 3
    assert '"call_id"' not in str(script.requests) and '"call_id"' not in str(script.tools)
    assert move.result.action == "goto_xyzr" and move.result.status == "returned"
    assert move.result.dispatched is None and move.invalidates_state and move.completed_at is not None
    assert read.result.action == "get_pose" and not read.invalidates_state


@pytest.mark.parametrize("control", [True, False])
def test_adapter_type_error_cannot_be_retried_and_recovery_is_separate(tmp_path, control):
    class Retry(AgentRail):
        async def on_tool_exception(self, ctx):
            ctx.request_retry()

    session = robot()
    session.env.move.side_effect = TypeError("driver failed")
    call = ("robot_control", CONTROL) if control else ("goto_xyzr", MOVE)
    script = Script(tmp_path, call, skills=control)
    script.config.extra_rails = [Retry()]
    with receipt_scope("retry") as log:
        (entry,) = script.run(session)
    assert not entry.success and counts(session) == (1, 1, 1)
    records = log.freeze()
    assert [(r.result.action, r.result.status) for r in records] == [
        ("goto_xyzr", "raised"),
        ("deactivate_suction", "returned"),
        ("home", "returned"),
    ]
    assert all(r.invalidates_state and r.completed_at is not None for r in records)
    assert records[0].result.dispatched is None


def test_script_exception_invalidates_samples(tmp_path):
    session = robot()
    script = Script(tmp_path, ("run_python", {"code": "api.home()\nraise ValueError('interrupted')"}))
    script.config.execution.stepagent.mode = "hybrid"
    with receipt_scope("script") as log:
        (entry,) = script.run(session)
    (receipt,) = log.freeze()
    assert not entry.success and counts(session) == (0, 0, 1)
    assert receipt.result.action == "run_python" and receipt.result.status == "raised"
    assert receipt.invalidates_state and receipt.affected_effector is None and receipt.completed_at is not None


async def test_direct_binding_and_immediate_confirmation(monkeypatch):
    session = robot()
    probe = Mock(return_value=True)

    @implements(CLOSE_GRIPPER)
    def grip(self, force_n=None, *, effector=None):
        return {"ok": True}

    monkeypatch.setattr(type(session.api), "close_gripper", grip)
    monkeypatch.setattr(session.api, "is_grasp_confirmed", probe, raising=False)
    tool = RobotControlTool(session.api)
    with receipt_scope("direct") as log:
        with pytest.raises(TypeError):
            await _recording(session.api, session.api.goto_xyzr)(x=1)
        output = await tool.invoke({"action": "close_gripper", "params": {"effector": "left"}})
    reject, grasp = log.freeze()
    assert reject.result.status == "rejected" and reject.result.dispatched is False
    assert output.success and output.data == {"action": "close_gripper", "result": {"ok": True}}
    probe.assert_called_once_with({"ok": True})
    (sample,) = grasp.confirmations
    assert (sample.phase, sample.value, sample.sampled_at) == ("immediate", True, None)
    assert grasp.result.grasp_confirmed is True and grasp.affected_effector == "left"
    assert "payload.held:left" in session.api.memory.self_state


async def test_same_action_in_sibling_core_tasks(tmp_path, monkeypatch):
    session = robot()
    started = asyncio.Event()
    release = asyncio.Event()
    observed = {}

    @implements(GET_GRASP_INFO_SIMPLE)
    async def locate(self, object_name: str):
        if object_name == "first":
            started.set()
            await release.wait()
        else:
            release.set()
        observed[object_name] = current_call_id()
        return {"ok": True}

    monkeypatch.setattr(type(session.api), "get_grasp_info_simple", locate)
    with receipt_scope("parallel") as log:
        agent = create_agent(build_mock_model(), tools=build_robot_tools(session.api), workspace=tmp_path)
        try:
            await agent.ensure_initialized()
            task = create_agent_session(session_id=uuid4().hex, card=agent.react_agent.card)
            await task.pre_run()
            ctx = AgentCallbackContext(agent=agent.react_agent, session=task)

            async def execute(subject):
                call = ToolCall(
                    id="same",
                    type="function",
                    name="get_grasp_info_simple",
                    arguments=json.dumps({"object_name": subject}),
                )
                with dispatch_scope():
                    await agent.ability_manager.execute(ctx, [call], task)

            try:
                async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
                    tasks.create_task(execute("first"))
                    await started.wait()
                    tasks.create_task(execute("second"))
                # Rust Core owns the openjiuwen.tool_dispatched flag.
                assert set(ctx.extra) <= {"openjiuwen.tool_dispatched"}
            finally:
                await task.post_run()
        finally:
            await agent.close()
    assert observed == {"first": 1, "second": 2}
    assert [(r.result.subject, r.result.call_id) for r in log.freeze()] == [("first", 1), ("second", 2)]


@pytest.mark.parametrize("stop", ["cancelled", "interrupted"])
async def test_early_stop_clears_only_its_pending_call(stop):
    session = robot()
    guard = _ToolGuard(session)
    ctx = AgentCallbackContext(agent=SimpleNamespace(), inputs=SimpleNamespace(tool_name="home", tool_args={}))
    if stop == "cancelled":
        session.cancel_token.set()
    else:
        ctx.request_force_finish({"output": "stop"})
    with receipt_scope("outer") as outer, dispatch_scope(action="read") as outer_id:
        with receipt_scope("inner") as inner, dispatch_scope():
            await _ReceiptRail().before_tool_call(ctx)
            await guard.before_tool_call(ctx)
            assert dispatch_for(ctx) is None and take_pending(ctx) is None and not ctx.extra
        assert current_log() is outer and take_pending(ctx) == outer_id
    (receipt,) = inner.freeze()
    assert receipt.result.status == stop and receipt.result.dispatched is False
    assert current_log() is None


async def test_cancelled_adapter_restores_dispatch_and_invalidates_state(monkeypatch):
    session = robot()

    @implements(CLOSE_GRIPPER)
    async def cancelled(self, force_n=None, *, effector=None):
        raise asyncio.CancelledError

    monkeypatch.setattr(type(session.api), "close_gripper", cancelled)
    with receipt_scope("cancel") as log, dispatch_scope():
        outer = object()
        begin_dispatch(outer, ActionDispatch(call_id=99))
        with pytest.raises(asyncio.CancelledError), dispatch_scope():
            await RobotControlTool(session.api).invoke({"action": "close_gripper"})
        assert current_call_id() == 99
    (receipt,) = log.freeze()
    assert current_call_id() is None and receipt.result.status == "cancelled"
    assert receipt.invalidates_state and receipt.completed_at is not None and receipt.result.ok is None


def test_unclosed_call_and_late_writes_fail_closed():
    with receipt_scope("run") as log:
        call_id = log.reserve("home")
        frozen = log.freeze()
        log.record(interpret_action("home", {}, None, run_id="run", call_id=call_id))
        log.complete(call_id, at=42.0)
        log.confirm(call_id, Confirmation("settled", True, 42.0, None))
    assert frozen is log.freeze()
    (receipt,) = frozen
    assert receipt.result.status == "interrupted" and receipt.result.dispatched is None
    assert receipt.invalidates_state and receipt.completed_at is None and receipt.confirmations == ()


def test_recorder_failure_cannot_replay_or_recover(tmp_path, monkeypatch):
    session = robot()
    with receipt_scope("broken") as log:
        monkeypatch.setattr(log, "record", Mock(side_effect=ValueError("lost receipt")))
        (event,) = Script(tmp_path, ("home", {})).run(session)
    assert event.success and counts(session) == (0, 0, 1) and "body.home" in session.api.memory.self_state
    assert any(r.invalidates_state and r.result.status == "interrupted" for r in log.freeze())
