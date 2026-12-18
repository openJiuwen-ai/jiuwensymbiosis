# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""run_robot_task: the public cancel token reaches both the fast path and rails."""

from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import pytest

from jiuwensymbiosis.agent import ModelSpec, fast
from jiuwensymbiosis.agent import run as run_module
from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.config import RobotAgentConfig
from jiuwensymbiosis.agent.fast import planner
from tests.helpers import make_mock_session

FAST_ENTRIES = [run_module.run_robot_task, run_module.run_fast_task]


@pytest.mark.parametrize("run", FAST_ENTRIES)
@pytest.mark.parametrize("host_bound", [True, False])
def test_fast_token_is_scoped_to_one_task(monkeypatch, run, host_bound):
    session = make_mock_session()
    host = CancelToken() if host_bound else None
    session.cancel_token = host
    temporary = CancelToken()
    seen = []

    def parse(*args, cancel_token, **kwargs):
        seen.append((session.cancel_token, cancel_token))
        return {"targets": []}

    monkeypatch.setattr(planner, "parse_task", parse)
    monkeypatch.setattr(fast, "plan_task", Mock(side_effect=RuntimeError("offline")))
    cfg = RobotAgentConfig(model_spec=ModelSpec())
    with session:
        assert run(session, "home", cfg, cancel_token=temporary)["reason"] == "compile_failed: offline"
        assert session.cancel_token is host
        temporary.set()
        run(session, "home", cfg, cancel_token=None)
        run(session, "home", cfg)
        assert seen == [(temporary, temporary), (host, host), (host, host)]
        assert session.cancel_token is host


@pytest.mark.parametrize("run", FAST_ENTRIES)
def test_pre_cancel_does_not_parse_or_perceive(monkeypatch, run):
    token = CancelToken()
    token.set()
    parse = Mock()
    monkeypatch.setattr(planner, "parse_task", parse)
    with make_mock_session() as session:
        with pytest.raises(RunCancelled):
            run(session, "home", RobotAgentConfig(model_spec=ModelSpec()), cancel_token=token)
        parse.assert_not_called()
        assert session.cancel_token is None
        assert run(session, "home", RobotAgentConfig(), cancel_token=CancelToken())["reason"] == "no_model_spec"
        assert session.cancel_token is None


@pytest.mark.parametrize("stage", ["parser", "detector"])
def test_cancellation_is_not_a_scene_blind_fallback(monkeypatch, stage):
    token = CancelToken()
    plan = Mock()
    monkeypatch.setattr(fast, "plan_task", plan)
    parse = Mock(return_value={"targets": ["cup", "ball"], "references": ["drawer"]})
    if stage == "parser":
        parse.side_effect = RunCancelled
    monkeypatch.setattr(planner, "parse_task", parse)
    with make_mock_session() as session:
        detector = Mock(side_effect=lambda name: token.set())
        monkeypatch.setattr(session.api, "analyze_scene", detector)
        with pytest.raises(RunCancelled):
            run_module.run_fast_task(session, "find", RobotAgentConfig(model_spec=ModelSpec()), cancel_token=token)
        assert detector.call_count == int(stage == "detector")
        plan.assert_not_called()
        assert session.cancel_token is None


@pytest.mark.parametrize("run", FAST_ENTRIES)
def test_busy_session_keeps_lease_until_abandoned_work_finishes(run):
    host, task = CancelToken(), CancelToken()
    session = make_mock_session()
    session.cancel_token = host
    session.env.disconnect = Mock(wraps=session.env.disconnect)
    cfg = RobotAgentConfig()
    with session:
        with session.task_scope(task):
            with pytest.raises(RuntimeError, match="busy"):
                run(session, "second", cfg)
            session.disconnect()
            session.env.disconnect.assert_not_called()
            finish = task.register_work("driver")
            task.set()
        try:
            assert session.cancel_token is host
            with pytest.raises(RuntimeError, match="busy"):
                run(session, "second", cfg, cancel_token=CancelToken())
            session.disconnect()
            session.env.disconnect.assert_not_called()
            assert session.cleanup_report().pending_work == ("driver",)
        finally:
            finish()
        assert run(session, "second", cfg)["reason"] == "no_model_spec"
    session.env.disconnect.assert_called_once()
    assert session.cleanup_report().released


@pytest.mark.parametrize("fail", [False, True])
def test_step_token_covers_build_invoke_and_close(monkeypatch, fail):
    host, task = CancelToken(), CancelToken()
    session = make_mock_session()
    session.cancel_token = host
    seen = []

    async def invoke(*args):
        seen.append(session.cancel_token)
        if fail:
            raise ValueError("invoke failed")
        return "done"

    def build(*args):
        seen.append(session.cancel_token)
        return Mock(invoke=invoke, close=AsyncMock(side_effect=lambda: seen.append(session.cancel_token)))

    monkeypatch.setattr(run_module, "build_robot_agent", build)
    cfg = RobotAgentConfig(execution={"mode": "stepagent"})
    with session:
        if fail:
            with pytest.raises(ValueError, match="invoke failed"):
                run_module.run_robot_task(session, "home", cfg, cancel_token=task)
        else:
            assert run_module.run_robot_task(session, "home", cfg, cancel_token=task) == "done"
        assert seen == [task, task, task]
        assert session.cancel_token is host
