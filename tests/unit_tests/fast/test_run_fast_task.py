# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for the unified fast entry (``run_fast_task``) — in particular that the
TraceRail records + persists a trace JSON under the fast path, which (unlike the
agent path) never calls ``agent.invoke()``.

Use the real Python Core callback manager, builder and executor with an
offline model. Stub only planning and the physical device.
"""

from __future__ import annotations

import asyncio
import json
import threading
from functools import wraps
from types import SimpleNamespace
from unittest import mock
from unittest.mock import AsyncMock

import pytest

from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig
from jiuwensymbiosis.agent.fast import PlanResult
from jiuwensymbiosis.agent.fast.sequence import SequenceError
from jiuwensymbiosis.agent.mock_model import build_mock_model
from jiuwensymbiosis.agent.run import run_fast_task
from jiuwensymbiosis.api.actions import MOVE_JOINT, implements
from tests.helpers import make_mock_session
from tests.mocks.scripted_agent import stub_fast_plan

# A minimal pick-like sequence (no track_detect → no servo threads, deterministic).
_FIXED_SEQUENCE = [
    {"op": "home"},
    {"op": "open_gripper"},
    {"op": "get_grasp_info_simple", "params": {"object_name": "box"}, "bind": "b"},
    {"op": "goto_xyzr", "params": {"x": "b.x", "y": "b.y", "z": "b.z"}},
    {"op": "close_gripper"},
]


def _make_session():
    session = make_mock_session(name="piper_mock")
    # This trace fixture simulates a confirmed grip; it does not exercise contact physics.
    session.api.is_grasp_confirmed = lambda result: result.get("state") == "closed"
    return session


def _patched_run_fast_task(monkeypatch, session, cfg, query, conv_id):
    cfg.model = build_mock_model()
    stub_fast_plan(monkeypatch, PlanResult(sequence=_FIXED_SEQUENCE, tier="skill", skills=("visual_pick",)))
    return run_fast_task(session, query, cfg, conversation_id=conv_id)


def test_skills_disabled_changes_planning_without_disabling_execution(monkeypatch, tmp_path):
    session = _make_session()
    cfg = RobotAgentConfig(
        model_spec=ModelSpec(),
        workspace=str(tmp_path),
        execution={"fastagent": {"max_replans": 0}},
        modules={"skills": {"enabled": False}},
    )
    cfg.model = build_mock_model()
    plan = stub_fast_plan(monkeypatch)
    with session:
        result = run_fast_task(session, "home", cfg)
    assert result["ok"] is True
    assert plan.call_args.kwargs["skills_md"] == []


def test_move_joint_params_checked_before_first_action(monkeypatch, tmp_path):
    @implements(MOVE_JOINT)
    def move_joint(self, targets):
        self._call_log.append("move_joint")

    session = _make_session()
    session.env.capabilities |= {"motion.joint"}
    monkeypatch.setattr(type(session.api), "move_joint", move_joint, raising=False)
    cfg = RobotAgentConfig(model_spec=ModelSpec(), workspace=str(tmp_path), model=build_mock_model())
    params = {}
    sequence = [{"op": "open_gripper"}, {"op": "move_joint", "params": params}]
    stub_fast_plan(monkeypatch, PlanResult(sequence=sequence, tier="action"))
    with session:
        with pytest.raises(SequenceError, match=r"step 1: move_joint missing required .*'targets'"):
            run_fast_task(session, "move", cfg)
        params["target"] = {"j1": 0.1}
        with pytest.raises(SequenceError, match=r"step 1: move_joint got unknown .*'target'"):
            run_fast_task(session, "move", cfg)
        assert "open_gripper" not in session.api._call_log

        params["targets"] = params.pop("target")
        assert run_fast_task(session, "move", cfg)["ok"]
        assert session.api._call_log.count("open_gripper") == session.api._call_log.count("move_joint") == 1


@pytest.mark.parametrize("second_look", ["cleared", "blocked", "failed"])
def test_replan_and_final_validation_use_the_same_obstruction_evidence(monkeypatch, tmp_path, caplog, second_look):
    session = _make_session()
    cfg = RobotAgentConfig(model_spec=ModelSpec(), workspace=str(tmp_path), model=build_mock_model())
    plan = stub_fast_plan(monkeypatch)
    # Model replies are deliberately identical across the three re-plans. The
    # final parser must accept the grasp only once the cabinet is no longer blocking.
    grasp = [{"op": "get_grasp_info_simple", "params": {"object_name": "box"}}, {"op": "close_gripper"}]
    plan.side_effect = [PlanResult(sequence=[{"op": "home"}], tier="action"), PlanResult(sequence=grasp, tier="action")]
    intent = {"targets": ["box"], "grounding": {"box": {"reference": "cabinet", "relation": "in"}}}
    monkeypatch.setattr("jiuwensymbiosis.agent.fast.planner.parse_task", lambda *a, **kw: intent)
    blocked = {"missing": ["box"], "references": [{"object": "cabinet"}]}
    clear = {"objects": [{"object": "box"}]}
    scenes = {"cleared": [blocked, clear], "blocked": [clear, blocked], "failed": [blocked, OSError("offline")]}
    monkeypatch.setattr("jiuwensymbiosis.agent.run._perceive_scene", mock.Mock(side_effect=scenes[second_look]))

    # Trigger one replan. The actual runner must reject a blocked replacement
    # without discarding the original home step, which needs no cabinet access.
    monkeypatch.setattr(
        "jiuwensymbiosis.agent.fast.runner._drift", lambda step, *_: "drift" if step.op == "home" else None
    )
    with session:
        result = run_fast_task(session, "pick", cfg)
    assert plan.call_count == 2
    assert plan.call_args.kwargs["blocked_access"] == ({} if second_look == "cleared" else {"box": "cabinet"})
    assert result["ok"], result
    executed = [step["op"] for step in result["steps"]]
    if second_look == "cleared":
        assert executed == ["<replan>", "get_grasp_info_simple", "close_gripper"]
    else:
        assert executed == ["home"]
        assert any("cabinet" in message and "in the way" in message for message in caplog.messages)


def test_tracking_uses_effective_env_even_with_an_env_only_servo(monkeypatch, tmp_path):
    session = _make_session()
    cfg = RobotAgentConfig(model_spec=ModelSpec(), workspace=str(tmp_path), model=build_mock_model())
    cfg.execution.fastagent.tracking.enabled = True
    monkeypatch.setattr("jiuwensymbiosis.agent.fast.planner.parse_task", lambda *a, **kw: {"targets": []})
    monkeypatch.setattr(session.api, "get_pose", lambda: {}, raising=False)
    monkeypatch.setattr(session.env, "servo_to_flange", lambda pose: None, raising=False)
    session.env.capabilities = frozenset({"motion.servo", "vision.detection"})
    for caps, expected in [(session.env.capabilities, {"track_detect"}), (frozenset(), set())]:
        monkeypatch.setattr(type(session.env), "effective_capabilities", caps)
        with mock.patch("jiuwensymbiosis.agent.fast.plan_task", side_effect=RuntimeError("stop at plan")) as plan:
            run_fast_task(session, "track", cfg)
        assert plan.call_args.kwargs["special_ops"] == expected


class TestFastTracePersistence:
    """The fast path must persist a non-empty trace when tracing is on."""

    def test_trace_json_persisted_with_one_entry_per_step(self, tmp_path, monkeypatch):
        session = _make_session()
        cfg = RobotAgentConfig(model_spec=ModelSpec(), workspace=str(tmp_path), modules={"tracing": {"enabled": True}})
        conv_id = "lookup-me-123"
        with session:
            result = _patched_run_fast_task(monkeypatch, session, cfg, "pick the box", conv_id)

        assert result["ok"] is True
        assert result["steps_done"] == len(_FIXED_SEQUENCE)

        (path,) = (tmp_path / "traces").glob("*.json")
        assert path.name.startswith(conv_id)  # Replay lookup uses the conversation ID.
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["conversation_id"] == conv_id
        assert data["query"] == "pick the box"
        # One trace entry per discrete sequence step (servo ticks are NOT traced —
        # they bypass ability_manager and call api.servo_to_* directly).
        assert len(data["entries"]) == len(_FIXED_SEQUENCE)
        # Every entry corresponds to a robot_control dispatch of one sequence op.
        assert all(e["success"] for e in data["entries"])
        assert [e["step"] for e in data["entries"]] == list(range(1, len(_FIXED_SEQUENCE) + 1))

    def test_no_trace_written_when_tracing_off(self, tmp_path, monkeypatch):
        session = _make_session()
        cfg = RobotAgentConfig(model_spec=ModelSpec(), workspace=str(tmp_path), modules={"tracing": {"enabled": False}})
        with session:
            result = _patched_run_fast_task(monkeypatch, session, cfg, "noop", "fast-off")

        assert result["ok"] is True
        assert not list((tmp_path / "traces").glob("*.json"))


@pytest.fixture
def built_agents(monkeypatch):
    from jiuwensymbiosis.agent import run

    build = run._build_fast_agent
    agents = []

    def capture(*args):
        agent = build(*args)
        agent.close = AsyncMock(wraps=agent.close)
        agents.append(agent)
        return agent

    monkeypatch.setattr(run, "_build_fast_agent", capture)
    return agents


def test_pre_run_failure_skips_commit_and_still_closes_agent(monkeypatch, tmp_path, built_agents):
    task = SimpleNamespace(
        pre_run=AsyncMock(side_effect=RuntimeError("pre_run failed")),
        post_run=AsyncMock(side_effect=RuntimeError("unexpected commit")),
    )
    monkeypatch.setattr("jiuwensymbiosis.agent.run.create_agent_session", lambda **kw: task)
    cfg = RobotAgentConfig(model_spec=ModelSpec(), workspace=str(tmp_path))
    with _make_session() as session, pytest.raises(RuntimeError, match="pre_run failed"):
        _patched_run_fast_task(monkeypatch, session, cfg, "test", "pre-run")
    task.post_run.assert_not_awaited()
    (agent,) = built_agents
    agent.close.assert_awaited_once()


def test_fast_callbacks_share_context_and_private_session(tmp_path, monkeypatch):
    from jiuwensymbiosis.agent.abstractions import AgentRail

    events = []

    class Observer(AgentRail):
        async def before_invoke(self, ctx):
            self.loop = asyncio.get_running_loop()
            ctx.extra["future"] = self.loop.create_future()
            events.append((ctx.inputs.conversation_id, ctx.session.get_session_id()))

        async def before_tool_call(self, ctx):
            events.append(asyncio.get_running_loop())

        async def after_invoke(self, ctx):
            future = ctx.extra["future"]
            asyncio.get_running_loop().call_soon(future.set_result, "active")
            events.append((await future, ctx.inputs.result["steps_done"]))

    cfg = RobotAgentConfig(model_spec=ModelSpec(), workspace=str(tmp_path), extra_rails=[Observer()])
    with _make_session() as session:
        result = _patched_run_fast_task(monkeypatch, session, cfg, "pick", "public-id")
    assert result["ok"]
    before, *tool_loops, after = events
    assert tool_loops == [cfg.extra_rails[0].loop] * len(_FIXED_SEQUENCE)
    assert before[0] == "public-id" and before[1] != before[0]
    assert after == ("active", len(_FIXED_SEQUENCE))


@pytest.mark.parametrize("cancelled", [False, True])
def test_fast_commit_failure_preserves_primary_error(tmp_path, monkeypatch, cancelled):
    from jiuwensymbiosis.agent import fast, run
    from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled

    cfg = RobotAgentConfig(model_spec=ModelSpec(), workspace=str(tmp_path))
    create = run.create_agent_session

    def broken_commit(**kwargs):
        session = create(**kwargs)
        session.post_run = AsyncMock(side_effect=OSError("commit failed"))
        return session

    monkeypatch.setattr(run, "create_agent_session", broken_commit)

    def fail_step(session, *args, **kwargs):
        if cancelled:
            session.cancel_token.set()
            session.cancel_token.raise_if_set()
        raise ValueError("step failed")

    monkeypatch.setattr(fast, "run_sequence", fail_step)
    with _make_session() as session:
        session.cancel_token = CancelToken()
        with pytest.raises(RunCancelled if cancelled else ValueError) as caught:
            _patched_run_fast_task(monkeypatch, session, cfg, "pick", "public-id")
    if not cancelled:
        assert str(caught.value) == "step failed"
    assert "commit failed" in str(caught.value.__notes__)


@pytest.mark.parametrize(
    "stage", ["before_invoke", "driver", "async_action", "after_tool", "last_callback", "after_invoke"]
)
def test_fast_cancel_finishes_core_before_releasing_hardware(tmp_path, monkeypatch, stage, built_agents):
    from jiuwensymbiosis.agent import abstractions, run
    from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled

    session = _make_session()
    token = CancelToken()
    release = threading.Event()
    owner = threading.get_ident()
    events = []
    create = run.create_agent_session

    def new_task(**kwargs):
        task = create(**kwargs)
        task.post_run = AsyncMock(wraps=task.post_run)
        return task

    async def interrupt():
        token.set()
        try:
            await asyncio.wait_for(asyncio.Event().wait(), timeout=2)
        except asyncio.CancelledError:
            await asyncio.sleep(0)  # Teardown must wait for asynchronous cancellation cleanup.
            events.append("unwound")
            raise

    class Observer(abstractions.AgentRail):
        async def before_invoke(self, ctx):
            self.task = ctx.session
            self.ids = [card.id for card in ctx.agent.ability_manager.list()]
            if stage == "before_invoke":
                await interrupt()

        async def before_tool_call(self, ctx):
            events.append(threading.get_ident())

        async def after_tool_call(self, ctx):
            if stage == "after_tool":
                await interrupt()
            if stage == "last_callback":
                token.set()  # No further await or step to observe the stop.

        async def after_invoke(self, ctx):
            if stage == "after_invoke":
                token.set()
                await asyncio.sleep(0)
            events.append("after")

    def home():
        if stage == "driver":
            token.set()
            release.wait(5)

    @wraps(type(session.api).home)
    async def async_home(self):
        await interrupt()

    observer = Observer()
    monkeypatch.setattr(run, "create_agent_session", new_task)
    cfg = RobotAgentConfig(
        model=build_mock_model(), model_spec=ModelSpec(), workspace=str(tmp_path), extra_rails=[observer]
    )
    stub_fast_plan(monkeypatch)
    if stage == "async_action":
        monkeypatch.setattr(type(session.api), "home", async_home)
    session.env.home = mock.Mock(side_effect=home)
    with session:
        try:
            with pytest.raises(RunCancelled) as caught:
                run_fast_task(session, "home", cfg, cancel_token=token)
            assert not getattr(caught.value, "__notes__", [])
            expected = [] if stage == "before_invoke" else [owner]
            if stage in {"before_invoke", "async_action", "after_tool"}:
                expected.append("unwound")
            assert events == [*expected, "after"]
            assert session.cancel_token is None
            assert session.cleanup_report().pending_work == token.pending_work
            assert bool(token.pending_work) == (stage == "driver")
            assert session.env.home.call_count == int(stage not in {"before_invoke", "async_action"})
            (agent,) = built_agents
            observer.task.post_run.assert_awaited_once()
            agent.close.assert_awaited_once()
            assert not agent.conversations.owned and not agent.ability_manager.list()
            if abstractions.CORE_BACKEND == "python":
                assert observer.ids and not any(abstractions.Runner.resource_mgr.get_tool(i) for i in observer.ids)
            store = abstractions.CheckpointerFactory.get_checkpointer()
            assert not asyncio.run(store.session_exists(observer.task.get_session_id()))
        finally:
            release.set()
            assert token.wait_for_idle(timeout=2)
