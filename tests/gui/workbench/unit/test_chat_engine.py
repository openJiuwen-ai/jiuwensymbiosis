# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""ChatEngine: one connected session, many turns, and the hardware always let go.

The behaviours worth pinning are the ones that decide whether a conversation is safe
and usable: the session stays connected across turns (home and memory depend on it),
one conversation id reaches every turn (the context pool keys history off it), a
failed preflight still releases the hardware, and stopping ends the whole session
rather than one turn.
"""

import threading
import time
from types import SimpleNamespace

import pytest

from jiuwensymbiosis.agent import CHAT_PROMPT_TEMPLATE
from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.runtime.jobs import Runtime
from jiuwensymbiosis_gui.workbench import registry
from jiuwensymbiosis_gui.workbench.chat_engine import ChatEngine
from jiuwensymbiosis_gui.workbench.maintenance import MaintenanceOwner


@pytest.fixture(autouse=True)
def temporary_resource_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(tmp_path / "locks"))


class _Env:
    capabilities = frozenset({"motion.cartesian"})

    def __init__(self, rgb=None):
        self._rgb = rgb

    def get_observation(self):
        return SimpleNamespace(rgb=self._rgb, joints=[0.0])


class _Session:
    """A session double that records connect/disconnect and nothing else."""

    def __init__(self, env=None):
        self.env = env or _Env()
        self.api = SimpleNamespace()
        self.cancel_token = None
        self.motion_log_dir = None
        self.connected = False
        self.disconnected = False

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.disconnected = True

    def cleanup_report(self):
        return CleanupReport()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.disconnect()
        return False


class _Agent:
    """Fake agent: records each turn's inputs, streams a thought then an answer."""

    def __init__(self):
        self.calls: list[dict] = []
        self.replies: list[str] = []
        self.gate = threading.Event()

    async def stream(self, inputs):
        self.calls.append(dict(inputs))
        for piece in "想一想":
            yield SimpleNamespace(type="llm_reasoning", payload={"content": piece})
        self.gate.wait(2.0)
        reply = self.replies.pop(0) if self.replies else "好了"
        yield SimpleNamespace(type="llm_output", payload={"content": reply})
        yield SimpleNamespace(type="answer", payload={"output": reply, "result_type": "answer"})


class _Binding:
    """Binding double: hands back a session and exposes the prepared config."""

    binding_id = "binding"

    def __init__(self, session, config_data):
        self._session = session
        self._config_data = config_data

    def build_session(self):
        return self._session

    def config_data(self):
        return dict(self._config_data)

    def without_sidecars(self):
        return self


class _Admission:
    """Maintenance lease double; counts acquire/finish so release is observable."""

    def __init__(self, binding):
        self._binding = binding
        self.acquired = 0
        self.finished: list[CleanupReport] = []
        self.stop = None
        self.config_snapshot = None
        self.include_sidecars = None

    def acquire(self, config_snapshot, operation, *, stop=None, include_sidecars=False):
        self.acquired += 1
        self.stop = stop
        self.config_snapshot = dict(config_snapshot)
        self.include_sidecars = include_sidecars
        return self._binding, SimpleNamespace(released=False)

    def finish(self, lease, report):
        # Like the Runtime: only a clear report releases the reservation.
        self.finished.append(report)
        return report.released


_CONFIG = {
    "adapter": "piper",
    "env": {"cfg": {"low_level": {"ip": "0.0.0.0"}, "prompt": "把蓝铁片放进凹槽"}},
    "model": {"provider": "mock", "api_base": "mock", "api_key": "mock", "model_name": "mock"},
    "agent": {"execution": {"mode": "fastagent"}, "modules": {"skills": {"enabled": True}}},
}


def _engine(tmp_path, *, session=None, agent=None, config=None):
    """Wire a ChatEngine with a fake binding/admission, plus a patched agent builder."""
    session = session or _Session()
    agent = agent or _Agent()
    binding = _Binding(session, config or _CONFIG)
    admission = _Admission(binding)
    engine = ChatEngine(
        "piper",
        config or _CONFIG,
        workspace=str(tmp_path),
        admission=admission,
    )
    engine._session_factory = lambda: session
    engine._agent_factory = lambda _session, _cfg: agent
    return engine, session, agent, admission


def _wait(engine, predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_chat_prompt_tells_the_model_not_to_home_first():
    """The task prompt's "home before any motion" would undo the operator's setup."""
    assert "不要擅自先回 home" in CHAT_PROMPT_TEMPLATE
    assert "{robot_name}" in CHAT_PROMPT_TEMPLATE


def test_config_is_forced_into_conversation_shape(tmp_path):
    engine, _session, _agent, _admission = _engine(tmp_path)
    config = engine._build_agent_config()
    assert config.execution.mode == "stepagent"
    # A conversation is per-step LLM work; there is no task to compile.
    assert config.execution.stepagent.mode == "tool"
    assert config.execution.stepagent.system_prompt == CHAT_PROMPT_TEMPLATE.format(robot_name="piper")
    # A text-only endpoint tears itself apart if frames enter the history.
    assert config.modules.visual_feedback.enabled is False


def test_visual_feedback_stays_on_when_the_config_asks_for_it(tmp_path):
    config = dict(_CONFIG)
    config["agent"] = {**_CONFIG["agent"], "modules": {"visual_feedback": {"enabled": True}}}
    engine, _s, _a, _d = _engine(tmp_path, config=config)
    assert engine._build_agent_config().modules.visual_feedback.enabled is True


def test_conversation_id_is_stable_for_the_session(tmp_path):
    engine, _s, _a, _d = _engine(tmp_path)
    first = engine.conversation_id
    assert first == engine.conversation_id
    assert first.startswith("chat-")


def test_lease_is_released_even_when_preflight_fails(tmp_path):
    """A camera-less body that declares vision.camera must not keep the hardware."""
    session = _Session(env=_Env(rgb=None))
    session.env.capabilities = frozenset({"vision.camera"})
    engine, _s, _a, admission = _engine(tmp_path, session=session)
    engine.start()
    assert _wait(engine, lambda: not engine.is_running())
    events = engine.drain()
    assert admission.finished, "cleanup report must reach the lease"
    finished = [data for kind, data in events if kind == "chat_finished"]
    assert finished and finished[0]["ok"] is False


def test_runtime_lease_is_not_left_held_after_a_failed_start(tmp_path):
    """The engine hands its report to the lease on every exit path."""
    session = _Session(env=_Env(rgb=None))
    session.env.capabilities = frozenset({"vision.camera"})
    runtime = Runtime(tmp_path, resource_directory=tmp_path / "locks")
    body = registry.get_body("piper")
    owner = MaintenanceOwner(runtime, body.config_path(), tmp_path, adapter=body.adapter)
    engine = ChatEngine("piper", _CONFIG, workspace=str(tmp_path), admission=owner)
    engine._session_factory = lambda: session  # never a real driver in a unit test
    engine.start()
    assert _wait(engine, lambda: not engine.is_running())
    assert not runtime.get_runtime_state()["busy"]
    runtime.close()
    runtime.store.close()


class _AbandonedConnectSession(_Session):
    """``connect`` leaves a helper running on the cancel token and fails, like a stopped connect."""

    def __init__(self):
        super().__init__()
        self.finish_helper = None
        self.disconnects = 0

    def connect(self):
        self.finish_helper = self.cancel_token.register_work("env.connect cleanup")
        raise RuntimeError("connect aborted")

    def disconnect(self):
        self.disconnects += 1
        self.disconnected = True


def test_a_failed_connect_keeps_the_lease_until_its_helper_returns(tmp_path):
    """The session is bound before ``connect``: its helper is waited for, then it is disconnected."""
    session = _AbandonedConnectSession()
    engine, _s, _a, admission = _engine(tmp_path, session=session)
    admission.runtime = SimpleNamespace(cleanup_timeout=0.05)  # the bounded first pass expires
    engine.start()
    assert _wait(engine, lambda: len(admission.finished) == 1)  # blocked while the helper still runs
    assert engine.is_running() and not engine.can_dispose()
    session.finish_helper()  # the abandoned connect returns
    assert _wait(engine, lambda: not engine.is_running())

    first, last = admission.finished[0], admission.finished[-1]
    assert first.pending_work == ("env.connect cleanup",) and not first.released
    assert last.released and len(admission.finished) == 2
    assert session.disconnects == 2  # once per pass, the second after the helper returned
    finished = [data for kind, data in engine.drain() if kind == "chat_finished"]
    assert finished and finished[0]["ok"] is False and not finished[0].get("cleanup_blocked")


def test_stopping_during_a_turn_ends_the_session_and_releases(tmp_path):
    engine, session, agent, admission = _engine(tmp_path)
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask("把机械臂抬高 5 毫米")
    assert _wait(engine, lambda: len(agent.calls) == 1)
    engine.request_stop()
    agent.gate.set()
    assert _wait(engine, lambda: not engine.is_running())

    events = engine.drain()
    assert ("turn_finished", {"ok": True, "stopped": True}) in events
    assert session.disconnected
    assert admission.finished and admission.finished[-1].released
    assert engine.can_dispose()


class _LoopRecordingAgent(_Agent):
    """Records the running event loop of every turn."""

    def __init__(self):
        super().__init__()
        self.gate.set()
        self.loops: list[int] = []

    async def stream(self, inputs):
        import asyncio

        self.loops.append(id(asyncio.get_running_loop()))
        async for chunk in super().stream(inputs):
            yield chunk


def test_turns_share_one_conversation_and_one_event_loop(tmp_path):
    """History keys off the conversation id; the agent's primitives bind to the first loop."""
    agent = _LoopRecordingAgent()
    engine, _session, _agent, _admission = _engine(tmp_path, agent=agent)
    engine.start()
    assert _wait(engine, engine.is_ready)
    for text in ("右臂在哪", "再抬高 5 毫米"):
        assert _wait(engine, lambda: not engine.is_turn_active())
        assert _wait(engine, lambda t=text: engine.ask(t))
    assert _wait(engine, lambda: len(agent.calls) == 2 and not engine.is_turn_active())
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())

    assert {call["conversation_id"] for call in agent.calls} == {engine.conversation_id}
    assert len(set(agent.loops)) == 1


def test_disabled_vision_is_stripped_and_perception_sidecars_are_requested(tmp_path):
    config = {**_CONFIG, "env": {"cfg": {"low_level": {"camera_serial": "123"}}}}
    engine, _session, _agent, admission = _engine(tmp_path, config=config)
    engine._disable_vision = True
    engine.start()
    assert _wait(engine, engine.is_ready)
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())

    assert admission.include_sidecars is True
    assert admission.config_snapshot["detector"] == {"mode": "disabled"}
    assert "camera_serial" not in admission.config_snapshot["env"]["cfg"]["low_level"]


def test_a_reach_cap_rejection_is_reported_as_a_safety_event():
    import asyncio

    from jiuwensymbiosis_gui.workbench.chat_engine import _ChatRail

    facts: list[tuple[str, dict]] = []
    emitter = SimpleNamespace(
        step_started=lambda data: facts.append(("step_started", data)),
        step_finished=lambda data: facts.append(("step_finished", data)),
        safety_event=lambda data: facts.append(("safety_event", data)),
    )
    rail = _ChatRail(emitter, SimpleNamespace(env=_Env()))
    ctx = SimpleNamespace(
        inputs=SimpleNamespace(tool_name="goto_xyzr", tool_args={"x": 900, "y": 0, "z": 300}),
        extra={},
        exception=ValueError("StepReachRail: goto_xyzr 要把末端挪 820mm"),
    )
    asyncio.run(rail.on_tool_exception(ctx))

    safety = [data for kind, data in facts if kind == "safety_event"]
    assert safety == [
        {"rail": "StepReachRail", "kind": "reject", "detail": "StepReachRail: goto_xyzr 要把末端挪 820mm"}
    ]


class _StopAwareConnectSession(_Session):
    """``connect`` blocks until the conversation is stopped, then gives up like a cancelled connect."""

    def connect(self):
        while not self.cancel_token.is_set():
            time.sleep(0.01)
        from jiuwensymbiosis.agent.cancel import RunCancelled

        raise RunCancelled("connect cancelled")


def test_stopping_during_connect_never_goes_ready_and_releases(tmp_path):
    session = _StopAwareConnectSession()
    engine, _s, agent, admission = _engine(tmp_path, session=session)
    engine.start()
    assert _wait(engine, lambda: admission.acquired == 1)
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())

    kinds = [kind for kind, _data in engine.drain()]
    assert "chat_ready" not in kinds and kinds[-1] == "chat_finished"
    assert agent.calls == []
    assert session.disconnected and admission.finished[-1].released


def test_the_engine_offers_the_application_host_stop_hook(tmp_path):
    engine, _session, _agent, _admission = _engine(tmp_path)
    engine.start()
    assert _wait(engine, engine.is_ready)
    engine.stop()  # what AppHost.close calls
    assert _wait(engine, lambda: not engine.is_running())
    assert engine.can_dispose()
