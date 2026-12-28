# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Exercise acceptance inside the original task scope on both Core backends."""

import asyncio
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig, RobotSession, run_fast_task, run_robot_task
from jiuwensymbiosis.agent import run as entry
from jiuwensymbiosis.agent.abstractions import AgentRail
from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.fast import PlanResult
from jiuwensymbiosis.agent.mock_model import build_mock_model
from jiuwensymbiosis.env.final_state import FinalState, StateSample
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.runtime.results import normalize_result
from tests.mocks.mock_api import MockApi
from tests.mocks.mock_scene import MockObject, MockScene
from tests.mocks.scripted_agent import MOVE, Script, counts, robot, stub_fast_plan

ENTITIES = [
    {
        "name": "cube",
        "evidence": "simulation.truth",
        "min_height_mm": 40,
        "center_mm": [120, -35, 40],
        "tolerance_mm": 0,
    }
]
HELD = {"requires": ["payload.held"]}
HOME = {"requires": ["body.home"]}


def _fast(tmp_path):
    config = RobotAgentConfig(workspace=str(tmp_path), model=build_mock_model(), model_spec=ModelSpec())
    config.execution.fastagent.tracking.settle_grip_s = 0
    return config


def _held(value=True, *, at=None):
    now = monotonic()
    return FinalState(
        (StateSample("payload.held", "arm", value, "contact", now if at is None else at, now + 2),), ("arm",)
    )


@pytest.mark.parametrize(
    ("measurement", "status"),
    [
        ("empty", "failed"),
        ("old", "insufficient_evidence"),
        ("slip", "insufficient_evidence"),
        ("absent", "insufficient_evidence"),
    ],
)
def test_lift_invalidates_initial_grasp(tmp_path, monkeypatch, measurement, status):
    session = robot()
    confirmations = []

    def confirm(result):
        confirmations.append(monotonic())
        return True

    session.api.is_grasp_confirmed = confirm
    steps = [{"op": "close_gripper"}, {"op": "goto_xyzr", "params": MOVE}]
    stub_fast_plan(monkeypatch, PlanResult(sequence=steps, tier="action"))

    def read(*args, sampled_after, **kwargs):
        if measurement == "old":
            return _held(at=confirmations[-1])
        if measurement == "absent":
            return FinalState()
        return _held(False if measurement == "empty" else None)

    monkeypatch.setattr(session.env, "final_state_tokens", frozenset({"payload.held"}))
    monkeypatch.setattr(session.env, "read_final_state", read)
    with session:
        result = run_fast_task(session, "lift", _fast(tmp_path), outcome={"sequence_ok": True, **HELD})
    assert result["ok"] and result["steps_done"] == 2 and counts(session) == (1, 1, 0)
    assert len(confirmations) == 2
    verdict = result["outcome"]
    assert verdict["status"] == status and not verdict["task_success"]
    sequence, held = verdict["checks"]
    assert sequence["actual"] is True
    if measurement == "empty":
        assert held["actual"] is False and "空" in held["reason"]
    else:
        assert held["actual"] is None


@pytest.mark.parametrize("tracing", [True, False])
@pytest.mark.parametrize("mode", ["fast", "step"])
def test_all_goals_pass_in_original_session(tmp_path, monkeypatch, mode, tracing):
    scene = MockScene([MockObject("cube", (120, -35), (20, 30, 80), (10, 10, 10))])
    env = MockArmEnv(scene=scene)
    close = Mock(wraps=env.set_suction)
    monkeypatch.setattr(env, "set_suction", close)
    session = RobotSession(env, MockApi(env), environment="mock")
    session.api.is_grasp_confirmed = Mock(return_value=True)
    token = CancelToken()
    query = env.query_truth

    def inspect_scope():
        assert env._connected and session.cancel_token is token

    def read(*args, **kwargs):
        inspect_scope()
        close.assert_called_once_with(True)
        return _held()

    def truth(op, params):
        inspect_scope()
        return query(op, params)

    monkeypatch.setattr(env, "final_state_tokens", frozenset({"payload.held"}))
    monkeypatch.setattr(env, "read_final_state", Mock(side_effect=read))
    monkeypatch.setattr(env, "query_truth", Mock(side_effect=truth))
    spec = {**HELD, "entities": ENTITIES}
    if mode == "fast":
        config = _fast(tmp_path)
        stub_fast_plan(monkeypatch, PlanResult(sequence=[{"op": "close_gripper"}], tier="action"))
        spec["sequence_ok"] = True
    else:
        script = Script(tmp_path, ("close_gripper", {}))
        config = script.config
    config.modules.tracing.enabled = tracing
    with session:
        result = run_robot_task(session, "test", config, cancel_token=token, outcome=spec)
        assert session.cancel_token is None and not token.pending_work
    # The scripted terminal observation alone cannot prove the command ran.
    close.assert_called_once_with(True)
    verdict = result["outcome"]
    assert verdict["status"] == "passed" and verdict["execution_ok"] and verdict["environment"] == "mock"
    assert normalize_result({"ok": True, "outcome_requested": True, "result": result}) == "succeeded"
    assert len(verdict["checks"]) == (5 if mode == "fast" else 4)
    assert [c.args[0] for c in env.query_truth.call_args_list] == ["list_entities", "list_entities", "entity_state"]
    env.read_final_state.assert_called_once()
    if mode == "step":
        assert result["output"] == "done" and len(script.requests) == 2
        assert "min_height_mm" not in str(script.requests)


@pytest.mark.parametrize("run", [run_robot_task, run_fast_task])
def test_truth_refusal_in_connected_session(monkeypatch, run):
    session = robot()
    session.environment = "mock"
    query = Mock()
    monkeypatch.setattr(session.env, "query_truth", query)
    plan = stub_fast_plan(monkeypatch)
    model = Mock()
    monkeypatch.setattr(entry, "_perceive_scene", model)
    monkeypatch.setattr(entry, "build_robot_agent", model)
    monkeypatch.setattr("jiuwensymbiosis.agent.fast.planner.parse_task", model)
    with session:
        for mode in ("fastagent", "stepagent") if run is run_robot_task else ("fastagent",):
            config = RobotAgentConfig(model_spec=ModelSpec(), execution={"mode": mode})
            result = run(session, "x", config, outcome={"sequence_ok": True, "entities": ENTITIES})
            assert result["reason"] == "simulation_truth_unavailable" and "steps" not in result
            verdict = result["outcome"]
            assert verdict["execution_ok"] is None and verdict["status"] == "failed"
            assert verdict["checks"][0]["code"] == "not_executed"
            assert verdict["checks"][1]["code"] == "simulation_truth_unavailable"
    assert counts(session) == (0, 0, 0)
    for fn in (query, plan, model):
        fn.assert_not_called()


@pytest.mark.parametrize("run", [run_robot_task, run_fast_task])
def test_validation_before_scope_and_early_return(monkeypatch, run):
    session = robot()
    scope = Mock(wraps=session.task_scope)
    read = Mock()
    monkeypatch.setattr(session, "task_scope", scope)
    monkeypatch.setattr(session.env, "read_final_state", read)
    with session:
        with pytest.raises(ValueError):
            run(session, "test", RobotAgentConfig(), outcome={"sequence_ok": True})
        scope.assert_not_called()
        result = run(session, "test", RobotAgentConfig(), outcome={"sequence_ok": True, **HOME})
        assert scope.call_count == 1
    assert result["reason"] == "no_model_spec" and result["outcome"]["status"] == "failed"
    assert result["outcome"]["checks"][0]["code"] == "missing_run_result"
    read.assert_not_called()


def test_binding_timeout_prevents_planning_and_final_reads(monkeypatch):
    env = MockArmEnv(scene=MockScene())
    session = RobotSession(env, MockApi(env), environment="mock")
    query, read = Mock(side_effect=TimeoutError), Mock()
    monkeypatch.setattr(env, "query_truth", query)
    monkeypatch.setattr(env, "read_final_state", read)
    plan = stub_fast_plan(monkeypatch)
    with session:
        result = run_fast_task(
            session, "x", RobotAgentConfig(model_spec=ModelSpec()), outcome={**HOME, "entities": ENTITIES}
        )
    assert result["reason"] == "read_timeout" and "steps" not in result
    verdict = result["outcome"]
    assert verdict["execution_ok"] is None and verdict["status"] == "insufficient_evidence"
    assert verdict["checks"][0]["code"] == "not_executed"
    assert verdict["checks"][1]["code"] == "read_timeout"
    query.assert_called_once_with("list_entities", {"limit": 1})
    plan.assert_not_called()
    read.assert_not_called()
    assert session.cleanup_report().released


def _step(monkeypatch, raw):
    agent = SimpleNamespace(invoke=AsyncMock(return_value=raw), close=AsyncMock())
    monkeypatch.setattr(entry, "build_robot_agent", lambda *_: agent)
    return agent


@pytest.mark.parametrize(
    ("condition", "reported", "measured", "status"),
    [
        ({"requires": ["payload.clear"]}, ("left",), "left", "insufficient_evidence"),
        ({"requires": ["payload.clear"]}, ("left", "right"), "left", "insufficient_evidence"),
        ({**HELD, "effector": "left"}, ("right",), "left", "insufficient_evidence"),
        (HELD, ("left", "right"), "other", "insufficient_evidence"),
        (HELD, ("right", "left"), "left", "passed"),
    ],
)
def test_payload_uses_preflight_roster(monkeypatch, condition, reported, measured, status):
    class TwoHands(MockArmEnv):
        final_state_tokens = frozenset({"payload.clear", "payload.held"})
        final_state_effectors = frozenset({"left", "right"})

        def read_final_state(self, tokens, **kwargs):
            now = monotonic()
            sample = StateSample(condition["requires"][0], measured, True, "contact", now, now + 2)
            return FinalState((sample,), reported)

    env = TwoHands()
    session = RobotSession(env, MockApi(env), environment="mock")
    agent = _step(monkeypatch, None)

    async def invoke(*args):
        # A changed declaration during execution cannot shrink the admitted body.
        env.final_state_effectors = frozenset(reported)
        return {"result_type": "answer"}

    agent.invoke.side_effect = invoke
    with session:
        result = run_robot_task(session, "test", RobotAgentConfig(execution={"mode": "stepagent"}), outcome=condition)
    assert result["outcome"]["status"] == status


def test_pre_task_snapshot_cannot_prove_removed_entity(tmp_path, monkeypatch):
    scene = MockScene([MockObject("cube", (120, -35), (20, 30, 80), (0, 0, 0))])
    env = MockArmEnv(scene=scene)
    session = RobotSession(env, MockApi(env), environment="mock")
    query, move = env.query_truth, env.move
    cached = query("list_entities", {})
    assert cached["step"] == 0 and cached["entities"][0]["name"] == "cube"

    def remove_cube(*args, **kwargs):
        result = move(*args, **kwargs)
        scene.objects.clear()
        return result

    def replay(operation, params):
        return query(operation, {**params, "snapshot_id": cached["snapshot_id"]})

    monkeypatch.setattr(env, "move", remove_cube)
    monkeypatch.setattr(env, "query_truth", replay)
    with session:
        script = Script(tmp_path, ("goto_xyzr", MOVE))
        verdict = run_robot_task(session, "test", script.config, outcome={"entities": ENTITIES})["outcome"]
        current = query("list_entities", {})
    assert current["step"] == 1 and current["entities"] == []
    assert verdict["execution_ok"] is True and verdict["status"] == "insufficient_evidence"
    assert not verdict["task_success"] and all(c["actual"] is None for c in verdict["checks"])


@pytest.mark.parametrize("mode", ["stepagent", "fastagent"])
def test_failed_execution_skips_final_read_despite_callback_result(tmp_path, monkeypatch, mode):
    class ChangeResult(AgentRail):
        async def before_invoke(self, ctx):
            if mode == "stepagent":
                ctx.request_force_finish({"result_type": "answer", "ok": False, "output": "failed"})

        async def after_invoke(self, ctx):
            if mode == "fastagent":
                ctx.inputs.result["ok"] = True

    session = robot()
    read = Mock(wraps=session.env.read_final_state)
    monkeypatch.setattr(session.env, "read_final_state", read)
    if mode == "fastagent":
        rejected = {"op": "goto_xyzr", "params": dict(MOVE, z=-1)}
        stub_fast_plan(monkeypatch, PlanResult(sequence=[rejected], tier="action"))
        config = _fast(tmp_path)
    else:
        config = Script(tmp_path).config
    config.extra_rails = [ChangeResult()]
    with session:
        result = run_robot_task(session, "test", config, outcome=HOME)
    assert counts(session) == (0, 0, 0)
    assert result["ok"] is (mode == "fastagent")
    if mode == "stepagent":
        assert result["result_type"] == "answer"
    verdict = result["outcome"]
    assert verdict["execution_ok"] is False and verdict["status"] == "failed"
    assert verdict["checks"][0]["code"] == "not_executed"
    assert normalize_result({"ok": True, "outcome_requested": True, "result": result}) == "incomplete"
    read.assert_not_called()


@pytest.mark.parametrize(
    "raw",
    [
        "answer",
        {"outcome": {"task_success": True}, "result_type": "answer", "output": "ok", "extra": "private"},
        SimpleNamespace(result_type="answer", output="ok"),
        {"result_type": "answer", "output": "ok"},
    ],
)
def test_wrap_non_dict_and_reserved_key(monkeypatch, raw):
    session = robot()
    session.env.move(200, 0, 100)  # Away from home, independent of the model's answer.
    agent = _step(monkeypatch, raw)
    cfg = RobotAgentConfig(execution={"mode": "stepagent"})
    with session:
        assert run_robot_task(session, "x", cfg) is raw
        result = run_robot_task(session, "x", cfg, outcome=HOME)
    assert agent.close.await_count == 2 and result is not raw
    assert not result["outcome"]["task_success"]
    if isinstance(raw, dict) and "outcome" not in raw:
        assert "raw_result" not in result and len(raw) == 2
    else:
        assert result["raw_result"] is raw
    if isinstance(raw, dict) and "outcome" in raw:
        assert raw["outcome"] == {"task_success": True} and "extra" not in result
    if isinstance(raw, str):
        assert result["outcome"]["execution_ok"] is None
    else:
        assert result["output"] == "ok" and result["outcome"]["execution_ok"] is True


@pytest.mark.parametrize("kind", ["pending", "stopped", "error", "cancel", "async_cancel", "cleanup"])
def test_no_read_on_pending_stop_or_failure(monkeypatch, kind):
    session = robot()
    token = CancelToken()
    read = Mock()
    monkeypatch.setattr(session.env, "read_final_state", read)
    finishes = []

    async def invoke(*args):
        if kind == "pending":
            finishes.append(token.register_work("driver"))
        if kind == "cancel":
            token.set()
        if kind == "async_cancel":
            raise asyncio.CancelledError
        return {"result_type": kind if kind in ("stopped", "error") else "answer"}

    agent = _step(monkeypatch, None)
    agent.invoke.side_effect = invoke
    if kind == "cleanup":
        agent.close.side_effect = RuntimeError("close")
    cfg = RobotAgentConfig(execution={"mode": "stepagent"})
    host = session.cancel_token

    def run():
        return run_robot_task(session, "x", cfg, cancel_token=token, outcome=HOME)

    with session:
        try:
            if kind in ("cancel", "async_cancel", "cleanup"):
                exception = {"cancel": RunCancelled, "async_cancel": asyncio.CancelledError, "cleanup": RuntimeError}[
                    kind
                ]
                with pytest.raises(exception):
                    run()
            elif kind == "stopped":
                assert run() == {"result_type": "stopped"}
            else:
                result = run()
                assert result["outcome"]["status"] == ("failed" if kind == "error" else "insufficient_evidence")
                if kind == "pending":
                    assert result["outcome"]["checks"][0]["code"] == "pending_work"
                    assert "driver" in session.cleanup_report().pending_work
        finally:
            for finish in finishes:
                finish()
    read.assert_not_called()
    agent.close.assert_awaited_once()
    assert session.cancel_token is host and session.cleanup_report().released


def test_repeated_conversation_never_reuses_a_run(monkeypatch):
    session = robot()
    _step(monkeypatch, {"result_type": "answer"})
    monkeypatch.setattr(session.env, "final_state_tokens", frozenset({"payload.held"}))
    samples = iter((_held, FinalState))
    read = Mock(side_effect=lambda *a, **kw: next(samples)())
    monkeypatch.setattr(session.env, "read_final_state", read)
    cfg = RobotAgentConfig(execution={"mode": "stepagent"})
    with session:

        def run(spec):
            return run_robot_task(session, "x", cfg, conversation_id="same", outcome=spec)

        first = run(HELD)["outcome"]
        assert "outcome" not in run(None)
        second = run(HELD)["outcome"]
    assert first["run_id"] != second["run_id"] and first["task_success"] and not second["task_success"]
    assert read.call_count == 2


@pytest.mark.parametrize("mode", ["stepagent", "fastagent"])
@pytest.mark.parametrize("field", ["requires", "forbids"])
def test_unsupported_state_rejected_in_connected_session(mode, field, monkeypatch):
    session = robot()
    model = Mock(side_effect=AssertionError("must not plan"))
    monkeypatch.setattr(entry, "build_robot_agent", model)
    monkeypatch.setattr(entry, "_run_fast_task", model)
    cfg = RobotAgentConfig(execution={"mode": mode})
    with session:
        result = run_robot_task(session, "lift", cfg, outcome={field: ["payload.held"]})
    assert result["reason"] == "final_state_unavailable"
    verdict = result["outcome"]
    assert verdict["execution_ok"] is None and verdict["status"] == "failed"
    assert verdict["checks"][0]["code"] == "final_state_unavailable"
    assert counts(session) == (0, 0, 0) and session.cleanup_report().released
    model.assert_not_called()


@pytest.mark.parametrize("home", [True, False])
def test_mock_home_observed_after_last_move(tmp_path, home):
    env = MockArmEnv()
    session = RobotSession(env, MockApi(env), environment="mock")
    steps = [("goto_xyzr", MOVE)]
    if home:
        steps.append(("home", {}))
    script = Script(tmp_path, *steps)
    with session:
        result = run_robot_task(session, "test", script.config, outcome=HOME)
    verdict = result["outcome"]
    assert verdict["execution_ok"] is True and verdict["task_success"] is home
    assert verdict["checks"][0]["actual"] is home
    assert len(env._move_log) == len(steps)
