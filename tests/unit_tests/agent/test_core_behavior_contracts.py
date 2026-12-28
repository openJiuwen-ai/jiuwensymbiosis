# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Single-robot contracts. Only the model transport and physical driver are scripted."""

import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from jiuwensymbiosis.agent import RobotAgentConfig, abstractions, build_robot_agent, run_robot_task
from jiuwensymbiosis.agent.abstractions import create_agent_session
from jiuwensymbiosis.agent.builder import _build_fast_agent
from jiuwensymbiosis.agent.cancel import RunCancelled
from jiuwensymbiosis.agent.execution_config import TrackingConfig
from jiuwensymbiosis.agent.fast.ability_exec import build_ability_executor
from jiuwensymbiosis.agent.fast.runner import run_sequence
from jiuwensymbiosis.agent.fast.sequence import ActionStep, LoopStep
from jiuwensymbiosis.agent.mock_model import build_mock_model
from jiuwensymbiosis.skills import SKILLS_DIR
from tests.mocks.scripted_agent import CONTROL, MOVE, Script, counts, robot, stub_fast_plan


def test_step_and_safety_correction(tmp_path):
    session = robot()
    script = Script(tmp_path, ("goto_xyzr", dict(MOVE, z=-10)), ("goto_xyzr", MOVE))
    rejected, accepted = script.run(session)
    assert counts(session) == (1, 0, 0)
    assert not rejected.success and "SafetyRail" in rejected.error
    assert "SafetyRail" in str(script.requests[1])
    assert "list_skill" not in script.requests[0][0] and "skill_tool" not in script.requests[0][0]
    assert accepted.success and not accepted.error
    assert accepted.duration_s is not None and rejected.duration_s is not None


@pytest.mark.parametrize("control", [True, False])
@pytest.mark.parametrize("state", ["empty", "holding", "cancel"])
def test_driver_failure(tmp_path, control, state):
    session = robot()

    def fail(*args):
        if state == "cancel":
            session.cancel_token.set()
        raise TypeError("driver failure")

    session.env.move.side_effect = fail
    session.env.holding_payload = state == "holding"
    call = ("robot_control", CONTROL) if control else ("goto_xyzr", MOVE)
    (entry,) = Script(tmp_path, call, skills=control).run(session)
    assert counts(session) == (1, int(state == "empty"), int(state != "cancel"))
    assert not entry.success and "driver failure" in entry.error and entry.duration_s is not None


@pytest.mark.parametrize(
    "name,params",
    [
        ("robot_control", {"action": "unknown"}),
        ("robot_control", {"action": "goto_xyzr", "params": {"x": 0}}),
        ("goto_xyzr", {}),
        ("goto_xyzr", "{"),
        ("goto_xyzr", json.dumps(MOVE)[:-1]),  # Core can repair a missing brace.
        ("unknown", {}),
    ],
)
def test_pre_dispatch(tmp_path, name, params):
    session = robot()
    Script(tmp_path, (name, params), skills=name == "robot_control").run(session)
    assert counts(session) == (0, 0, 0)


def test_same_request_feedback_once(tmp_path):
    session = robot()
    session.env.move.side_effect = ValueError("blocked")
    script = Script(tmp_path, ("robot_control", CONTROL), ("get_pose", {}), skills=True, feedback=True)
    script.run(session)
    for marker in ("[diagnosis]", "Frame captured after"):
        assert [str(turn).count(marker) for turn in script.requests] == [0, 1, 1], (
            marker,
            [[m[:90] for m in turn] for turn in script.requests],
        )


def test_skill_workflows(tmp_path, monkeypatch):
    session = robot()
    monkeypatch.setattr(type(session.api), "capability", "motion.base", raising=False)
    session.env.capabilities |= {"motion.base"}
    names = ["transport", "visual_pick", "visual_place"]
    script = Script(
        tmp_path,
        ("list_skill", {}),
        *(("skill_tool", {"skill_name": name}) for name in names),
        ("robot_control", CONTROL),
        skills=True,
    )
    entries = script.run(session)
    assert counts(session) == (1, 0, 0)
    assert len(entries) == 5 and all(e.success for e in entries), [e.error for e in entries]
    assert "list_skill" in script.requests[0][0] and "skill_tool" in script.requests[0][0]
    for index, name in enumerate(names, start=2):
        assert name in str(script.requests[1])
        content = (SKILLS_DIR / name / "SKILL.md").read_text()
        assert content in script.requests[index], name
    for tool in ("bash", "read_file", "write_file"):
        assert tool not in script.tools[0]


def test_instance_isolation(tmp_path):
    a, b = robot(), robot()
    with a, b:
        first, second = [
            build_robot_agent(s, Script(tmp_path / str(i), ("goto_xyzr", MOVE)).config) for i, s in enumerate((a, b))
        ]
        try:
            for agent in (first, second):
                asyncio.run(agent.ensure_initialized())
            assert first.owner_id != second.owner_id
            asyncio.run(first.invoke({"query": "a", "conversation_id": uuid4().hex}))
            assert counts(a) == (1, 0, 0) and counts(b) == (0, 0, 0)
            asyncio.run(first.close())
            asyncio.run(second.invoke({"query": "b", "conversation_id": uuid4().hex}))
            assert counts(a) == (1, 0, 0) and counts(b) == (1, 0, 0)
        finally:
            asyncio.run(first.close())
            asyncio.run(second.close())


@contextmanager
def _fast_executor(tmp_path, session, *, recovery=True):
    config = RobotAgentConfig(model=build_mock_model(), workspace=str(tmp_path))
    config.modules.recovery.enabled = recovery
    with session, asyncio.Runner() as runner:
        agent = _build_fast_agent(session, config)
        try:
            runner.run(agent.ensure_initialized())
            task = create_agent_session(session_id=uuid4().hex, card=agent.react_agent.card)
            runner.run(task.pre_run())
            try:
                yield build_ability_executor(agent, session=task, runner=runner)
            finally:
                runner.run(task.post_run())
        finally:
            runner.run(agent.close())


def test_fast_success_and_rejection(tmp_path):
    session = robot()
    with _fast_executor(tmp_path, session) as execute:
        assert execute("goto_xyzr", MOVE)["ok"]
        failure = execute("goto_xyzr", dict(MOVE, z=-1))
        assert not failure["ok"] and failure["error_code"] == "safety_rejected", failure
        assert counts(session) == (1, 0, 0)


@pytest.mark.parametrize("loop", [True, False])
def test_fast_context_failure(loop):
    session = robot()
    manager = SimpleNamespace(execute=AsyncMock(side_effect=RuntimeError("context failed")))
    execute = build_ability_executor(SimpleNamespace(ability_manager=manager, react_agent=object()), session=None)
    step = LoopStep("get_grasp_info_simple", {"object_name": "box"}) if loop else ActionStep("goto_xyzr", MOVE)
    with session:
        result = run_sequence(session, [step], executor=execute)
    assert not result["ok"] and "context failed" in str(result)
    assert counts(session) == (0, 0, 0)


@pytest.mark.parametrize("fast", [False, True])
def test_no_global_fallback(tmp_path, fast):
    from jiuwensymbiosis.agent.abstractions import AgentCallbackContext, ToolCall

    a, b = robot(), robot()
    with a, b:
        first = build_robot_agent(a, Script(tmp_path / "a").config)
        asyncio.run(first.ensure_initialized())
        foreign_id = next(c.id for c in first.ability_manager.list() if c.name == "goto_xyzr")
        script = Script(tmp_path / "b", (foreign_id, MOVE))
        second = (
            _build_fast_agent(b, RobotAgentConfig(model=build_mock_model()))
            if fast
            else build_robot_agent(b, script.config)
        )
        try:
            if fast:
                asyncio.run(second.ensure_initialized())
                task = create_agent_session(session_id=uuid4().hex, card=second.react_agent.card)
                asyncio.run(task.pre_run())
                try:
                    ctx = AgentCallbackContext(agent=second.react_agent, session=task)
                    call = ToolCall(id="other", type="function", name=foreign_id, arguments=json.dumps(MOVE))
                    (result,) = asyncio.run(second.ability_manager.execute(ctx, [call], task))
                    assert result[0] is None and "Unregistered tool" in str(result[1].content)
                finally:
                    asyncio.run(task.post_run())
            else:
                asyncio.run(second.invoke({"conversation_id": uuid4().hex, "query": "b"}))
                assert "Unregistered tool" in str(script.requests[1])
            assert counts(a) == counts(b) == (0, 0, 0)
        finally:
            asyncio.run(second.close())
            asyncio.run(first.close())


def test_initialization_rolls_back_partial_registration(tmp_path):
    from jiuwensymbiosis.agent.abstractions import AgentCallbackEvent, AgentRail

    registered = []
    resources = abstractions.Runner.resource_mgr if abstractions.CORE_BACKEND == "python" else None

    class Broken(AgentRail):
        priority = 0

        def init(self, agent):
            registered.extend(card.id for card in agent.ability_manager.list())
            assert registered
            if resources is not None:
                assert all(resources.get_tool(key) for key in registered)
            raise RuntimeError("init failed")

    session = robot()
    script = Script(tmp_path, skills=True)
    script.config.extra_rails = [Broken()]
    with session:
        agent = build_robot_agent(session, script.config)
        with pytest.raises(RuntimeError, match="init failed"):
            asyncio.run(agent.ensure_initialized())
        assert not agent.ability_manager.list()
        if resources is not None:
            assert all(not resources.get_tool(key) for key in registered)
        assert not agent.react_agent.agent_callback_manager.has_hooks(AgentCallbackEvent.BEFORE_TOOL_CALL)
        assert session.cleanup_report().connected
        asyncio.run(agent.close())
        with pytest.raises(RuntimeError, match="closed"):
            asyncio.run(agent.ensure_initialized())


@pytest.mark.parametrize("mode", ["stepagent", "fastagent"])
@pytest.mark.parametrize("fail", [False, True])
def test_entrypoint_owns_teardown(tmp_path, monkeypatch, mode, fail):
    from jiuwensymbiosis.agent import ModelSpec, builder, fast, run

    session = robot()
    script = Script(tmp_path, ("goto_xyzr", MOVE))
    config = script.config
    agents = []
    create = builder.create_agent

    def capture(**kwargs):
        agent = create(**kwargs)
        agents.append(agent)
        if mode == "fastagent":
            engine = agent.react_agent.context_engine
            monkeypatch.setattr(engine, "clear_context", AsyncMock(wraps=engine.clear_context))
        if fail and mode == "stepagent":
            agent.react_agent.invoke = AsyncMock(side_effect=RuntimeError("task failed"))

        return agent

    monkeypatch.setattr(builder, "create_agent", capture)
    if mode == "fastagent":
        if fail:
            monkeypatch.setattr(fast, "run_sequence", Mock(side_effect=RuntimeError("task failed")))
        config = RobotAgentConfig(
            model=build_mock_model(),
            model_spec=ModelSpec(),
            workspace=str(tmp_path),
            modules={"tracing": {"enabled": True}},
        )
        stub_fast_plan(monkeypatch, fast.PlanResult(sequence=[{"op": "goto_xyzr", "params": MOVE}], tier="action"))
        tasks = []

        def new_session(**kwargs):
            task = create_agent_session(**kwargs)
            task.pre_run = AsyncMock(wraps=task.pre_run)
            task.post_run = AsyncMock(wraps=task.post_run)
            tasks.append(task)
            return task

        monkeypatch.setattr(run, "create_agent_session", new_session)
    with session:
        cid = uuid4().hex
        if fail:
            with pytest.raises(RuntimeError, match="task failed"):
                run_robot_task(session, "move", config, conversation_id=cid)
        else:
            result = run_robot_task(session, "move", config, conversation_id=cid)
            assert result.get("ok") is True if mode == "fastagent" else result["output"] == "done"
            assert counts(session) == (1, 0, 0)
        if mode == "fastagent":
            (task,) = tasks
            assert task.get_session_id() != cid
            task.pre_run.assert_awaited_once()
            task.post_run.assert_awaited_once()
        (agent,) = agents
        assert session.cleanup_report().connected
        assert not agent.ability_manager.list()
        assert not agent.conversations.owned
        if mode == "fastagent":
            agent.react_agent.context_engine.clear_context.assert_not_awaited()
            store = abstractions.CheckpointerFactory.get_checkpointer()
            assert not asyncio.run(store.session_exists(task.get_session_id()))


def _fast_step(tmp_path, session, step, *, recovery=True):
    with _fast_executor(tmp_path, session, recovery=recovery) as execute:
        return run_sequence(
            session, [step], executor=execute, config=TrackingConfig(settle_grip_s=0), recovery_enabled=recovery
        )


@pytest.mark.parametrize("action", ["move_direction", "goto_xyzr"])
def test_fast_pose_failure_skips_motion_and_recovery(tmp_path, monkeypatch, action):
    from jiuwensymbiosis.api import defaults
    from jiuwensymbiosis.api.actions import GOTO_XYZR, MOVE_DIRECTION, implements

    @implements(MOVE_DIRECTION)
    def move_direction(self, direction: str, distance_mm: float):
        return defaults.move_direction(self, direction, distance_mm)

    @implements(GOTO_XYZR)
    def goto_xyzr(self, x: float, y: float, z: float, r=None, orientation_policy="top_down"):
        return defaults.goto_xyzr(self, x, y, z, r, orientation_policy=orientation_policy)

    session = robot()
    monkeypatch.setattr(type(session.api), "move_direction", move_direction, raising=False)
    monkeypatch.setattr(type(session.api), "goto_xyzr", goto_xyzr)
    session.env.get_flange_pose = Mock(side_effect=OSError("encoder offline"))
    params = {"direction": "up", "distance_mm": 10} if action == "move_direction" else {"x": 150, "y": 0, "z": 100}
    result = _fast_step(tmp_path, session, ActionStep(action, params))
    assert not result["ok"] and result["steps"][-1]["error_code"] == "pose_feedback_unavailable", result
    session.env.get_flange_pose.assert_called_once_with()
    assert counts(session) == (0, 0, 0)


@pytest.mark.parametrize("mode", ["fastagent", "stepagent"])
def test_post_motion_conversion_failure_never_recovers(tmp_path, monkeypatch, mode):
    from jiuwensymbiosis.api import defaults
    from jiuwensymbiosis.api.actions import GOTO_XYZR, implements
    from jiuwensymbiosis.env.protocol import MotionSample

    class ConversionError(Exception):
        pass

    @implements(GOTO_XYZR)
    def goto_xyzr(self, x: float, y: float, z: float, r: float | None = None, orientation_policy: str = "top_down"):
        return defaults.motion_receipt(self, self.env.move(x, y, z, r))

    session = robot()
    monkeypatch.setattr(type(session.api), "goto_xyzr", goto_xyzr)
    session.env.move.return_value = MotionSample(MOVE, goal_reached=True, dispatched=True)
    session.api.flange_to_tip = Mock(side_effect=ConversionError("bad calibration"))
    if mode == "fastagent":
        result = _fast_step(tmp_path, session, ActionStep("goto_xyzr", MOVE))
        assert not result["ok"]
    else:
        (entry,) = Script(tmp_path, ("goto_xyzr", MOVE)).run(session)
        assert not entry.success and entry.error == "feedback_unavailable"
    session.api.flange_to_tip.assert_called_once_with(MOVE)
    assert counts(session) == (1, 0, 0)


@pytest.mark.parametrize("failure", ["adapter", "inner", "unmarked", "conversion", "skipped", "stop_unknown"])
def test_fast_recovery_exactly_once(tmp_path, monkeypatch, failure):
    from jiuwensymbiosis.agent.fast import ability_exec
    from jiuwensymbiosis.errors import PreDispatchRefusal

    session = robot()
    if failure == "adapter":
        session.env.move.side_effect = TypeError("driver failure")
    elif failure in {"inner", "unmarked", "stop_unknown"}:
        from jiuwensymbiosis.api.actions import GOTO_XYZR, implements

        @implements(GOTO_XYZR)
        def goto_xyzr(self, x, y, z, r=None, orientation_policy="top_down"):
            if failure == "unmarked":
                return {"ok": False, "reason": "unreachable"}
            self.env.move(x, y, z, r)
            if failure == "stop_unknown":
                return {"ok": False, "dispatched": True, "stop_confirmation": "unknown"}
            return {"ok": False, "reason": "motion failed", "dispatched": True}

        monkeypatch.setattr(type(session.api), "goto_xyzr", goto_xyzr)
    elif failure == "skipped":
        session.env.move.side_effect = PreDispatchRefusal("refused by adapter")
    else:
        monkeypatch.setattr(ability_exec, "unwrap_tool_output", Mock(side_effect=ValueError("conversion failed")))
    result = _fast_step(tmp_path, session, ActionStep("goto_xyzr", MOVE))
    assert result["ok"] is False
    recover = int(failure in {"adapter", "inner"})
    assert counts(session) == (int(failure != "unmarked"), recover, recover)


def test_each_close_has_immediate_and_settled_confirmation(tmp_path):
    session = robot()
    checks = []

    def confirm(result):
        checks.append(session.env.set_suction.call_count)
        return True

    session.api.is_grasp_confirmed = confirm
    steps = [ActionStep(op) for op in ("close_gripper", "open_gripper", "close_gripper")]
    with _fast_executor(tmp_path, session) as execute:
        result = run_sequence(session, steps, executor=execute, config=TrackingConfig(settle_grip_s=0))
    assert result["ok"] and counts(session) == (0, 3, 0)
    assert checks == [1, 1, 3, 3]


@pytest.mark.parametrize("state", ["unknown", "holding", "disabled", "skipped", "cancel"])
def test_grasp_sensor_failure_after_successful_close(tmp_path, state):
    session = robot()
    session.api.trust_command_grasp = False
    session.env.holding_payload = True if state == "holding" else None

    def confirm(_result):
        error = OSError("contact sensor unavailable")
        if state == "skipped":
            error.skip_recovery = True
        if state == "cancel":
            session.cancel_token.set()
        raise error

    session.api.is_grasp_confirmed = confirm
    step = ActionStep("close_gripper")
    if state == "cancel":
        with pytest.raises(RunCancelled):
            _fast_step(tmp_path, session, step)
    else:
        result = _fast_step(tmp_path, session, step, recovery=state != "disabled")
        assert not result["ok"]
        assert "OSError: contact sensor unavailable" in result["steps"][0]["reason"]
    expected = ["close_gripper"]
    if state == "unknown":
        expected.append("deactivate_suction")
    if state in {"unknown", "holding"}:
        expected.append("home")
    assert session.api._call_log == expected


@pytest.mark.parametrize("route", ["step", "skills", "fast", "direct"])
@pytest.mark.parametrize("raises", [False, True])
def test_failed_home_is_never_retried(tmp_path, monkeypatch, route, raises):
    from jiuwensymbiosis.api.actions import HOME, implements

    session = robot()

    @implements(HOME)
    def home(self):
        self.env.home()
        if raises:
            raise OSError("home stalled")
        return {"ok": False, "reason": "home stalled", "dispatched": True}

    monkeypatch.setattr(type(session.api), "home", home)
    if route == "fast":
        assert not _fast_step(tmp_path, session, ActionStep("home"))["ok"]
    elif route == "direct":
        with session:
            assert not run_sequence(session, [ActionStep("home")])["ok"]
    else:
        call = ("robot_control", {"action": "home"}) if route == "skills" else ("home", {})
        (entry,) = Script(tmp_path, call, skills=route == "skills").run(session)
        assert not entry.success
    assert counts(session) == (0, 1, 1)


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_fast_retreat_requires_evidence(loop, raises):
    def execute(*args):
        if raises:
            raise RuntimeError("executor unavailable")
        return {"ok": False, "reason": "failed"}

    session = robot()
    step = LoopStep("get_grasp_info_simple", {"object_name": "box"}) if loop else ActionStep("goto_xyzr", MOVE)
    with session:
        result = run_sequence(session, [step], executor=execute)
    assert not result["ok"]
    assert counts(session) == (0, 0, 0)


def test_callback_cannot_replay_failed_action(tmp_path):
    from jiuwensymbiosis.agent.abstractions import AgentRail

    class Retry(AgentRail):
        async def on_tool_exception(self, ctx):
            if not ctx.retry_attempt:
                ctx.request_retry()

    session = robot()
    session.env.move.side_effect = RuntimeError("driver failed")
    script = Script(tmp_path, ("goto_xyzr", MOVE))
    script.config.extra_rails = [Retry()]
    (entry,) = script.run(session)
    assert not entry.success and "driver failed" in entry.error and entry.duration_s is not None
    assert counts(session) == (1, 1, 1)


@pytest.mark.parametrize("skills", [True, False])
@pytest.mark.parametrize("dispatched", [True, False, None])
def test_inner_failure_visible_to_trace_and_diagnosis(tmp_path, monkeypatch, skills, dispatched):
    from jiuwensymbiosis.api.actions import GOTO_XYZR, implements

    session = robot()

    @implements(GOTO_XYZR)
    def goto_xyzr(self, x: float, y: float, z: float, r: float | None = None, orientation_policy: str = "top_down"):
        if dispatched:
            self.env.move(x, y, z, r)
        result = {"ok": False, "reason": "position not reached"}
        if dispatched is not None:
            result["dispatched"] = dispatched
        return result

    monkeypatch.setattr(type(session.api), "goto_xyzr", goto_xyzr)
    call = ("robot_control", CONTROL) if skills else ("goto_xyzr", MOVE)
    script = Script(tmp_path, call, skills=skills, feedback=True)
    (entry,) = script.run(session)
    assert not entry.success and entry.error == "position not reached"
    assert "[diagnosis]" in str(script.requests[1])
    assert counts(session) == ((1, 1, 1) if dispatched else (0, 0, 0))


@pytest.mark.parametrize(
    "params", [{"skill_name": 42}, {"skill_name": None}, {"skill_name": "visual_pick", "relative_file_path": 42}]
)
def test_skill_type_errors_are_reported_to_the_model(tmp_path, params):
    session = robot()
    script = Script(tmp_path, ("skill_tool", params), skills=True)
    (entry,) = script.run(session)
    assert not entry.success and entry.error
    assert "AttributeError" not in entry.error
    assert "has no attribute" not in str(script.requests[1])
    assert counts(session) == (0, 0, 0)


@pytest.mark.parametrize("control", [True, False])
def test_cli_actions_without_cancel_token_keep_calling_thread(tmp_path, control):
    import threading

    script = Script(tmp_path, ("robot_control", CONTROL) if control else ("goto_xyzr", MOVE), skills=control)
    session = robot()
    session.cancel_token = None
    threads = []
    session.env.move.side_effect = lambda *args, **kwargs: threads.append(threading.current_thread())
    with session:
        result = run_robot_task(session, "move", script.config)
    assert result["output"] == "done"
    assert threads == [threading.current_thread()]
    assert session.cancel_token is None


def test_step_failure_remains_primary_on_close_failure(tmp_path, monkeypatch):
    from jiuwensymbiosis.agent import run

    agent = SimpleNamespace(
        invoke=AsyncMock(side_effect=ValueError("action")), close=AsyncMock(side_effect=OSError("close"))
    )
    monkeypatch.setattr(run, "build_robot_agent", lambda *args: agent)
    with pytest.raises(ValueError, match="action") as caught:
        run_robot_task(robot(), "move", Script(tmp_path).config)
    assert "close" in str(caught.value.__notes__)


def test_failed_factory_preserves_caller_sinks_and_session_trace(tmp_path, monkeypatch):
    from jiuwensymbiosis.agent import builder
    from jiuwensymbiosis.agent.abstractions import AgentRail

    extra = AgentRail()
    original_trace = extra.trace_sink = object()
    original_frame = extra.frame_sink = object()
    cfg = Script(tmp_path).config
    cfg.extra_rails = [extra]
    previous = Mock()
    monkeypatch.setattr(builder, "create_agent", Mock(side_effect=ValueError("factory failed")))
    with robot() as session:
        session.attach_trace_rail(previous)
        with pytest.raises(ValueError, match="factory failed"):
            build_robot_agent(session, cfg)
        assert session._trace_rail is previous
        previous.close.assert_not_called()
        assert extra.trace_sink is original_trace and extra.frame_sink is original_frame


def test_trace_rollback_failure_keeps_primary_error_and_retries_on_disconnect(tmp_path, monkeypatch):
    from jiuwensymbiosis.agent import builder

    close = Mock(side_effect=[OSError("close failed"), None])

    def fail_attachment(trace, *args):
        monkeypatch.setattr(trace, "close", close)
        raise RuntimeError("attach failed")

    monkeypatch.setattr(builder, "_attach_trace_log_handlers", fail_attachment)
    with robot() as session:
        with pytest.raises(RuntimeError, match="attach failed") as caught:
            build_robot_agent(session, Script(tmp_path).config)
        assert "close failed" in str(caught.value.__notes__)
        assert session._trace_rail is not None
        close.assert_called_once()
    assert close.call_count == 2
    assert session._trace_rail is None


def test_failed_prior_trace_close_keeps_reference_until_disconnect(tmp_path):
    previous = Mock()
    previous.close.side_effect = [OSError("previous trace"), None]
    with robot() as session:
        session.attach_trace_rail(previous)
        with pytest.raises(OSError, match="previous trace"):
            build_robot_agent(session, Script(tmp_path).config)
        assert session._trace_rail is previous
    assert previous.close.call_count == 2
    assert session._trace_rail is None
