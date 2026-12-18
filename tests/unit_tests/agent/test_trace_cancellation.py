# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Check cancellation across Core's real tool and invocation lifecycles."""

import asyncio
import json
import threading
from unittest.mock import Mock

import pytest

from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig, run_robot_task
from jiuwensymbiosis.agent.abstractions import AgentRail
from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.mock_model import build_mock_model
from jiuwensymbiosis.agent.run import run_fast_task
from jiuwensymbiosis.runtime.events import TaskEventRail
from tests.helpers import make_mock_session
from tests.mocks.scripted_agent import Script, stub_fast_plan


def _read_step(tmp_path, emitter):
    (path,) = (tmp_path / "traces").glob("*.json")
    (entry,) = json.loads(path.read_text(encoding="utf-8"))["entries"]
    emitter.step_started.assert_called_once()
    emitter.step_finished.assert_called_once()
    finished = emitter.step_finished.call_args.args[0]
    started = emitter.step_started.call_args.args[0]
    assert started["index"] == finished["index"] == entry["step"] == 1
    assert started["tool"] == finished["tool"] == entry["tool_name"] == "home"
    return entry, finished


def test_cancel_fast_task_while_driver_still_busy(tmp_path, monkeypatch):
    token = CancelToken()
    release = threading.Event()
    emitter = Mock()
    stub_fast_plan(monkeypatch)
    with make_mock_session() as session:
        observation = Mock(wraps=session.env.get_observation)

        def hold():
            observation.reset_mock()
            token.set()
            release.wait(8)

        session.env.get_observation = observation
        session.env.home = hold
        config = RobotAgentConfig(
            model_spec=ModelSpec(),
            model=build_mock_model(),
            workspace=str(tmp_path),
            extra_rails=[TaskEventRail(emitter, session, should_stop=token.is_set)],
            modules={"tracing": {"enabled": True, "save_frames": True}},
        )
        try:
            with pytest.raises(RunCancelled):
                run_fast_task(session, "home", config, cancel_token=token)
            assert token.pending_work
            entry, finished = _read_step(tmp_path, emitter)
            assert entry["success"] is finished["ok"] is False
            assert "cancel" in entry["error"].lower()
            assert finished["error"] == entry["error"]
            assert entry["duration_s"] > 0
            assert entry["observation"] is entry["frame_path"] is None
            observation.assert_not_called()
            emitter.frame.assert_not_called()
        finally:
            release.set()
            assert token.wait_for_idle(3)
        emitter.step_finished.assert_called_once()


@pytest.mark.parametrize("interrupt_priority", [110, 75])  # Before or after TraceRail, before TaskEventRail.
def test_stepagent_interrupted_after_tool_return_preserves_success(tmp_path, interrupt_priority):
    class InterruptFeedback(AgentRail):
        priority = interrupt_priority

        async def after_tool_call(self, ctx):
            observation.reset_mock()
            raise asyncio.CancelledError

    emitter = Mock()
    script = Script(tmp_path, ("home", {}))
    with make_mock_session() as session:
        observation = Mock(wraps=session.env.get_observation)
        session.env.get_observation = observation
        script.config.extra_rails = [InterruptFeedback(), TaskEventRail(emitter, session)]
        with pytest.raises(asyncio.CancelledError):
            run_robot_task(session, "home", script.config)
        observation.assert_not_called()
    entry, finished = _read_step(tmp_path, emitter)
    assert entry["success"] is finished["ok"] is True
    assert finished["output"]
    emitter.frame.assert_not_called()


def test_force_finish_before_dispatch_does_not_report_success(tmp_path):
    script = Script(tmp_path, ("home", {}))
    emitter = Mock()
    with make_mock_session() as session:
        session.env.home = Mock()
        script.config.extra_rails = [TaskEventRail(emitter, session, should_stop=lambda: True)]
        run_robot_task(session, "home", script.config)
        session.env.home.assert_not_called()
    (path,) = (tmp_path / "traces").glob("*.json")
    (entry,) = json.loads(path.read_text(encoding="utf-8"))["entries"]
    assert entry["success"] is False
    emitter.step_started.assert_not_called()
    emitter.step_finished.assert_not_called()
