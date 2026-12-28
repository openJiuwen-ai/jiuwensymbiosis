# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Check the boundary between Core callbacks and task acceptance."""

from time import monotonic
from unittest.mock import Mock

import pytest

from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig, run_robot_task
from jiuwensymbiosis.agent.abstractions import AbortError, AgentRail
from jiuwensymbiosis.agent.cancel import RunCancelled
from jiuwensymbiosis.agent.mock_model import build_mock_model
from jiuwensymbiosis.api.actions import CLOSE_GRIPPER, implements
from jiuwensymbiosis.env.final_state import FinalState, StateSample
from jiuwensymbiosis.rails.step_reach import StepReachRail
from jiuwensymbiosis.tools.builder import _recording
from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool
from tests.mocks.scripted_agent import CONTROL, MOVE, Script, counts, robot, stub_fast_plan

HOME = {"requires": ["body.home"]}


def test_external_abort_blocks_final_read_even_after_next_call(tmp_path):
    class Interrupt(AgentRail):
        priority = 10000

        async def before_tool_call(self, ctx):
            if ctx.inputs.tool_name == "goto_xyzr":
                raise AbortError("external callback interrupted")

    session = robot()
    session.env.read_final_state = Mock(wraps=session.env.read_final_state)
    script = Script(tmp_path, ("goto_xyzr", MOVE), ("get_pose", {}))
    script.config.extra_rails = [Interrupt()]
    with session:
        result = run_robot_task(session, "move", script.config, outcome=HOME)
        assert result["output"] == "done" and len(script.requests) == 3
        verdict = result["outcome"]
        assert verdict["execution_ok"] and verdict["status"] == "insufficient_evidence"
        assert verdict["checks"][0]["code"] == "unfinished_change" and not verdict["task_success"]
        session.env.read_final_state.assert_not_called()
        # A new task on the same session and config owns its own admission state.
        assert run_robot_task(session, "read", script.config, outcome=HOME)["outcome"]["task_success"]
    assert counts(session) == (0, 0, 0)


@pytest.mark.parametrize("hook", ["on_tool_exception", "after_tool_call"])
def test_interruption_before_recovery_cannot_certify_a_task(tmp_path, hook):
    class Interrupt(AgentRail):
        priority = 10000

        async def on_tool_exception(self, ctx):
            if hook == "on_tool_exception":
                raise AbortError("recovery interrupted")

        async def after_tool_call(self, ctx):
            if hook == "after_tool_call":
                raise AbortError("recovery interrupted")

    session = robot()
    session.env.move.side_effect = TypeError("driver failed")
    session.env.read_final_state = Mock(wraps=session.env.read_final_state)
    control = hook == "after_tool_call"
    call = ("robot_control", CONTROL) if control else ("goto_xyzr", MOVE)
    script = Script(tmp_path, call, skills=control)
    script.config.extra_rails = [Interrupt()]
    with session:
        try:
            result = run_robot_task(session, "move", script.config, outcome=HOME)
        except AbortError as error:
            # Some Core versions propagate the callback failure to the caller.
            assert "recovery interrupted" in str(error)
        else:
            assert result["outcome"]["status"] == "insufficient_evidence"
    assert counts(session) == (1, 0, 0)
    session.env.read_final_state.assert_not_called()


@pytest.mark.parametrize("mode", ["fastagent", "stepagent"])
@pytest.mark.parametrize("when", ["callback", "boundary", "fresh"])
def test_only_readings_after_all_callbacks_can_pass(tmp_path, monkeypatch, mode, when):
    class Observe(AgentRail):
        async def after_invoke(self, ctx):
            self.at = monotonic()

    session = robot()
    observer = Observe()
    if mode == "fastagent":
        stub_fast_plan(monkeypatch)
        config = RobotAgentConfig(workspace=str(tmp_path), model=build_mock_model(), model_spec=ModelSpec())
    else:
        config = Script(tmp_path, ("home", {})).config
    config.extra_rails = [observer]
    boundaries = []

    def read(tokens, *, effector, sampled_after, deadline):
        boundaries.append(sampled_after)
        now = monotonic()
        at = {"callback": observer.at, "boundary": sampled_after, "fresh": now}[when]
        return FinalState((StateSample("body.home", None, True, "encoder", at, deadline, source="action_feedback"),))

    session.env.read_final_state = read
    with session:
        verdict = run_robot_task(session, "home", config, outcome=HOME)["outcome"]
    assert counts(session) == (0, 0, 1)
    assert len(boundaries) == 1 and boundaries[0] >= observer.at
    assert verdict["status"] == ("passed" if when == "fresh" else "insufficient_evidence")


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
def test_known_rejection_permits_a_fresh_measurement(tmp_path, name, params):
    session = robot()
    script = Script(tmp_path, (name, params), skills=name == "robot_control")
    with session:
        result = run_robot_task(session, "test", script.config, outcome=HOME)
    assert counts(session) == (0, 0, 0)
    assert result["outcome"]["task_success"]


def test_step_reach_latch_and_following_read(tmp_path):
    session = robot()
    script = Script(tmp_path, ("goto_xyzr", MOVE), ("home", {}), ("get_pose", {}))
    script.config.extra_rails = [StepReachRail(session, max_step_mm=1.0)]
    with session:
        result = run_robot_task(session, "test", script.config, outcome=HOME)
    assert counts(session) == (0, 0, 0)
    assert result["outcome"]["task_success"] and len(script.requests) == 4


@pytest.mark.parametrize("control", [True, False])
def test_cooperative_cancellation_without_signal_never_recovers(tmp_path, control):
    session = robot()
    session.env.move.side_effect = RunCancelled("private details")
    call = ("robot_control", CONTROL) if control else ("goto_xyzr", MOVE)
    Script(tmp_path, call, skills=control).run(session)
    assert not session.cancel_token.is_set() and counts(session) == (1, 0, 0)


@pytest.mark.parametrize("control", [True, False])
def test_recovery_finishes_before_final_measurement(tmp_path, control):
    class Retry(AgentRail):
        async def on_tool_exception(self, ctx):
            ctx.request_retry()

    session = robot()
    session.env.move.side_effect = TypeError("driver failed")
    call = ("robot_control", CONTROL) if control else ("goto_xyzr", MOVE)
    script = Script(tmp_path, call, skills=control)
    script.config.extra_rails = [Retry()]
    order = Mock()
    order.attach_mock(session.env.home, "home")
    session.env.read_final_state = Mock(wraps=session.env.read_final_state)
    order.attach_mock(session.env.read_final_state, "read")
    with session:
        result = run_robot_task(session, "test", script.config, outcome=HOME)
    assert counts(session) == (1, 1, 1)
    assert [c[0] for c in order.mock_calls] == ["home", "read"]
    assert result["outcome"]["task_success"]


def test_script_side_effect_is_measured_even_after_exception(tmp_path):
    session = robot()
    session.env.move(**MOVE)
    script = Script(tmp_path, ("run_python", {"code": "api.home()\nraise ValueError('interrupted')"}))
    script.config.execution.stepagent.mode = "hybrid"
    with session:
        result = run_robot_task(session, "test", script.config, outcome=HOME)
    assert counts(session) == (1, 0, 1)
    assert result["outcome"]["task_success"]


async def test_direct_binding_and_immediate_confirmation(monkeypatch):
    session = robot()
    probe = Mock(return_value=True)

    @implements(CLOSE_GRIPPER)
    def grip(self, force_n=None, *, effector=None):
        return {"ok": True}

    monkeypatch.setattr(type(session.api), "close_gripper", grip)
    monkeypatch.setattr(session.api, "is_grasp_confirmed", probe, raising=False)
    tool = RobotControlTool(session.api)
    with pytest.raises(TypeError):
        await _recording(session.api, session.api.goto_xyzr)(x=1)
    assert counts(session) == (0, 0, 0)
    output = await tool.invoke({"action": "close_gripper", "params": {"effector": "left"}})
    assert output.success and output.data == {"action": "close_gripper", "result": {"ok": True}}
    probe.assert_called_once_with({"ok": True})
    assert "payload.held:left" in session.api.memory.self_state
