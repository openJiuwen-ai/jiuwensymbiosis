"""Offline single-robot session and deterministic model transport for Core tests."""

import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from jiuwensymbiosis.agent import RobotAgentConfig, run_robot_task
from jiuwensymbiosis.agent.cancel import CancelToken
from jiuwensymbiosis.agent.mock_model import AssistantMessage, build_mock_model
from tests.helpers import make_mock_session

MOVE = {"x": 200, "y": 0, "z": 100}
CONTROL = {"action": "goto_xyzr", "params": MOVE}


def stub_fast_plan(monkeypatch, result=None):
    """Keep the real fast executor, with a deterministic plan and no model calls."""
    from jiuwensymbiosis.agent.fast import PlanResult

    if result is None:
        result = PlanResult(sequence=[{"op": "home"}], tier="action")
    plan = Mock(return_value=result)
    monkeypatch.setattr("jiuwensymbiosis.agent.fast.planner.parse_task", lambda *a, **kw: {"targets": []})
    monkeypatch.setattr("jiuwensymbiosis.agent.fast.plan_task", plan)
    return plan


def robot():
    session = make_mock_session()
    session.env.move = Mock(wraps=session.env.move)
    session.env.home = Mock(wraps=session.env.home)
    session.env.set_suction = Mock(wraps=session.env.set_suction)
    session.cancel_token = CancelToken()
    return session


def counts(session):
    return tuple(fn.call_count for fn in (session.env.move, session.env.set_suction, session.env.home))


class Script:
    def __init__(self, path, *calls, skills=False, feedback=False):
        self.requests = []
        self.tools = []
        self.calls = iter(calls)
        model = build_mock_model()
        model._client.invoke = self.invoke
        self.config = RobotAgentConfig(
            workspace=str(path),
            model=model,
            execution={"mode": "stepagent", "stepagent": {"mode": "tool"}},
            modules={
                "skills": {"enabled": skills},
                "tracing": {"enabled": True},
                "diagnosis": {"enabled": feedback},
                "visual_feedback": {"enabled": feedback},
            },
        )

    async def invoke(self, messages, *, tools=None, **kwargs):
        self.requests.append([str(getattr(m, "content", m)) for m in messages])
        self.tools.append(str(tools))
        call = next(self.calls, None)
        if not call:
            return AssistantMessage(content="done")
        name, args = call
        return AssistantMessage(
            content="",
            tool_calls=[
                {
                    "id": uuid4().hex,
                    "type": "function",
                    "name": name,
                    "arguments": args if isinstance(args, str) else json.dumps(args),
                }
            ],
        )

    def run(self, session):
        with session:
            response = run_robot_task(session, "test", self.config)
            (path,) = session._trace_rail.traces_dir.glob("*.json")
            entries = json.loads(path.read_text())["entries"]
        if session.cancel_token.is_set():
            assert response["result_type"] == "stopped"
        else:
            assert response["output"] == "done"
        return [SimpleNamespace(**e) for e in entries]
