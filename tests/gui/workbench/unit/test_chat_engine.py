# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""ChatEngine: one connected session, many turns, and the hardware always let go.

The behaviours worth pinning are the ones that decide whether a conversation is safe
and usable: the session stays connected across turns (home and memory depend on it),
one conversation id reaches every turn (the context pool keys history off it), a
failed preflight still releases the hardware, and stopping ends the whole session
rather than one turn.
"""

import random
import threading
import time
from types import SimpleNamespace

import pytest

from jiuwensymbiosis.agent.abstractions import AgentRail
from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.runtime.jobs import Runtime
from jiuwensymbiosis_gui.workbench import chat_engine as chat_engine_mod
from jiuwensymbiosis_gui.workbench import registry
from jiuwensymbiosis_gui.workbench.chat_engine import CHAT_PROMPT_TEMPLATE, ChatEngine, chat_agent_config
from jiuwensymbiosis_gui.workbench.config_model import chat_step_limit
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
    """A session double that records connect/disconnect; it reports connected until disconnected."""

    def __init__(self, env=None, *, describe=None):
        self.env = env or _Env()
        self._describe = describe or {"name": "piper", "effective_capabilities": [], "base_motion": {}}
        self.api = SimpleNamespace()
        self.cancel_token = None
        self.motion_log_dir = None
        self.connected = False
        self.disconnected = False

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.disconnected = True

    def describe(self):
        return dict(self._describe)

    def cleanup_report(self):
        return CleanupReport(connected=self.connected and not self.disconnected)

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
    """Maintenance lease double; counts prepare/admit/finish so binding and release are observable."""

    def __init__(self, binding):
        self._binding = binding
        self.prepared = 0
        self.acquired = 0
        self.finished: list[CleanupReport] = []
        self.stop = None
        self.config_snapshot = None
        self.include_sidecars = None

    def prepare(self, config_snapshot, *, include_sidecars=False):
        self.prepared += 1
        self.config_snapshot = dict(config_snapshot)
        self.include_sidecars = include_sidecars
        return self._binding

    def admit(self, binding, operation, *, stop=None):
        assert binding is self._binding, "only a prepared binding is admitted"
        self.acquired += 1
        self.stop = stop
        return SimpleNamespace(released=False)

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
    engine._runs_calls_one_at_a_time = lambda _agent: True  # the agent doubles run no tool calls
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
    # Task skill workflows start with ``home``; a conversation moves from where the arm stands.
    assert config.modules.skills.enabled is False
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
    kinds = [kind for kind, _data in engine.drain()]
    assert "cleanup_wait" in kinds and kinds.index("cleanup_wait") < kinds.index("chat_finished")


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
        self.loops: list[object] = []

    async def stream(self, inputs):
        import asyncio

        self.loops.append(asyncio.get_running_loop())  # the loop itself: a closed loop's id can be reused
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
    assert len(agent.loops) == 2 and agent.loops[1] is agent.loops[0]


def test_core_agent_streams_two_turns_and_closes_with_chat(tmp_path):
    from unittest.mock import AsyncMock

    from jiuwensymbiosis.agent import build_robot_agent
    from jiuwensymbiosis.agent.mock_model import AssistantMessageChunk, build_mock_model
    from tests.helpers import make_mock_session

    requests = []
    agents = []

    async def stream(messages, **kwargs):
        requests.append([message.content for message in messages])
        yield AssistantMessageChunk(content=f"reply-{len(requests)}")

    def build(session, cfg):
        cfg.model = build_mock_model()
        cfg.model._client.stream = stream
        agent = build_robot_agent(session, cfg)
        agent.close = AsyncMock(wraps=agent.close)
        agents.append(agent)
        return agent

    engine, *_ = _engine(tmp_path, session=make_mock_session())
    engine._agent_factory = build
    engine.start()
    try:
        assert _wait(engine, engine.is_ready)
        for question in ("first", "second"):
            assert engine.ask(question)
            assert _wait(engine, lambda: not engine.is_turn_active())
    finally:
        engine.request_stop()
        assert _wait(engine, lambda: not engine.is_running())

    assert [data for kind, data in engine.drain() if kind == "answer_delta"] == ["reply-1", "reply-2"]
    assert "reply-1" in requests[1]
    (agent,) = agents
    agent.close.assert_awaited_once()


def test_a_prepared_conversation_takes_no_lease_and_its_worker_only_admits_that_binding(tmp_path):
    """The page prepares before the 「工具」 page lets go: preparing freezes the binding, sidecars included, and touches
    nothing; the worker then admits that binding instead of preparing another."""
    engine, session, _agent, admission = _engine(tmp_path)

    engine.prepare()
    prepared = (admission.prepared, admission.acquired, admission.include_sidecars, session.connected)
    engine.start()
    try:
        assert _wait(engine, engine.is_ready)
    finally:
        engine.request_stop()
        assert _wait(engine, lambda: not engine.is_running())

    assert prepared == (1, 0, True, False)
    assert admission.prepared == 1 and admission.acquired == 1


def test_disabled_vision_is_stripped_and_perception_sidecars_are_requested(tmp_path, monkeypatch):
    from jiuwensymbiosis.runtime import prepare_binding

    monkeypatch.setenv("CAMERA_SERIAL", "from-env")
    config = {**_CONFIG, "env": {"cfg": {"low_level": {"camera_serial": "123"}}}}
    engine, _session, _agent, admission = _engine(tmp_path, config=config)
    engine._disable_vision = True
    engine.start()
    assert _wait(engine, engine.is_ready)
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())

    assert admission.include_sidecars is True
    assert admission.config_snapshot["detector"] == {"mode": "disabled"}
    source = tmp_path / "chat.yaml"
    source.write_text("adapter: piper\n")
    binding = prepare_binding(source, config_snapshot=admission.config_snapshot, workspace=tmp_path)
    assert not any(key.startswith("camera:") for key in binding.resources)
    assert binding.build_session().env.cfg.camera_serial is None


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


def test_a_fastagent_task_with_explicit_visual_feedback_is_a_valid_conversation(tmp_path):
    """Normalized before parsing: the task's fastagent mode cannot reject what the conversation runs."""
    config = {
        **_CONFIG,
        "agent": {"execution": {"mode": "fastagent"}, "modules": {"visual_feedback": {"enabled": True}}},
    }
    agent_cfg = chat_agent_config(config, body_key="piper", workspace=str(tmp_path), model_spec=None)
    assert agent_cfg.execution.mode == "stepagent" and agent_cfg.modules.visual_feedback.enabled is True


def test_a_stepagent_task_without_a_visual_feedback_key_keeps_it_off(tmp_path):
    """stepagent would default it on; a conversation turns it on only when the YAML says so."""
    config = {**_CONFIG, "agent": {"execution": {"mode": "stepagent"}}}
    agent_cfg = chat_agent_config(config, body_key="piper", workspace=str(tmp_path), model_spec=None)
    assert agent_cfg.modules.visual_feedback.enabled is False and agent_cfg.modules.skills.enabled is False


def test_the_step_limit_comes_from_the_gui_config():
    assert chat_step_limit({}) == 350.0
    assert chat_step_limit({"gui": {"chat_max_step_mm": 120}}) == 120.0
    assert chat_step_limit({"gui": {"chat_max_step_mm": 1}}) == 1.0  # the configuration form's floor
    for bad in (0, 0.5, -5, "far", "120", True, float("inf"), float("nan"), 10**400):
        with pytest.raises(ValueError):
            chat_step_limit({"gui": {"chat_max_step_mm": bad}})


def _ready_engine_capturing_config(tmp_path, *, config=None, session=None):
    captured = {}
    engine, session, agent, admission = _engine(tmp_path, config=config, session=session)
    engine._agent_factory = lambda _session, cfg: (captured.update(cfg=cfg), agent)[1]
    engine.start()
    assert _wait(engine, engine.is_ready)
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())
    return captured["cfg"]


def test_the_reach_rail_uses_the_configured_cap(tmp_path):
    from jiuwensymbiosis.rails.step_reach import StepReachRail

    cfg = _ready_engine_capturing_config(tmp_path, config={**_CONFIG, "gui": {"chat_max_step_mm": 120}})
    rails = [rail for rail in cfg.extra_rails if isinstance(rail, StepReachRail)]
    assert len(rails) == 1 and rails[0].max_step_mm == 120.0


def test_a_mobile_base_keeps_its_motion_constraints_in_the_chat_prompt(tmp_path):
    """The chat prompt replaces the builder's, which is where a base's constraints were stated."""
    describe = {"name": "cruzr", "effective_capabilities": ["motion.base"], "base_motion": {"supports_lateral": False}}
    cfg = _ready_engine_capturing_config(tmp_path, session=_Session(describe=describe))
    prompt = cfg.execution.stepagent.system_prompt
    assert prompt.startswith(CHAT_PROMPT_TEMPLATE.format(robot_name="piper"))
    assert prompt.endswith('Body motion constraints: {"supports_lateral": false}')


class _ModelThatNeverAnswers(_Agent):
    """The model endpoint hangs: the stream awaits forever after its first thought."""

    async def stream(self, inputs):
        import asyncio

        self.calls.append(dict(inputs))
        yield SimpleNamespace(type="llm_reasoning", payload={"content": "想"})
        await asyncio.sleep(3600)


def test_stop_cancels_a_turn_waiting_on_the_model(tmp_path):
    """A stop must not wait for the next chunk: the turn is cancelled and the lease released."""
    agent = _ModelThatNeverAnswers()
    engine, session, _agent, admission = _engine(tmp_path, agent=agent)
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask("右臂在哪")
    assert _wait(engine, lambda: len(agent.calls) == 1)
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running(), timeout=3.0)

    assert ("turn_finished", {"ok": True, "stopped": True}) in engine.drain()
    assert session.disconnected and admission.finished[-1].released


def test_a_restarted_engine_is_not_born_cancelled(tmp_path):
    engine, _session, _agent, _admission = _engine(tmp_path)
    engine.start()
    assert _wait(engine, engine.is_ready)
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())
    engine.start()
    assert _wait(engine, engine.is_ready)  # a reused stopped token would cancel the connect at once
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())


def test_a_thread_that_cannot_start_reports_the_end(tmp_path, monkeypatch):
    class _NoThread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(chat_engine_mod, "Thread", _NoThread)
    engine, _session, _agent, _admission = _engine(tmp_path)
    engine.start()

    assert not engine.is_running()
    finished = [data for kind, data in engine.drain() if kind == "chat_finished"]
    assert finished and finished[0]["ok"] is False


class _ErrorAnswerAgent(_Agent):
    """openjiuwen reports a failed invoke (endpoint down, bad key) as an ``error`` answer."""

    async def stream(self, inputs):
        self.calls.append(dict(inputs))
        yield SimpleNamespace(
            type="answer", payload={"output": "Error code: 401 - invalid key", "result_type": "error"}
        )


def test_an_error_answer_is_a_failed_turn_not_a_reply(tmp_path):
    engine, _session, _agent, _admission = _engine(tmp_path, agent=_ErrorAnswerAgent())
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask("右臂在哪")
    assert _wait(engine, lambda: not engine.is_turn_active())
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())

    finished = [data for kind, data in engine.drain() if kind == "turn_finished"]
    assert len(finished) == 1 and finished[0]["ok"] is False
    assert "401" in finished[0]["error"]


@pytest.mark.parametrize("switch", ["false", 1, "no"])
def test_a_visual_feedback_switch_that_is_not_a_bool_is_rejected(tmp_path, switch):
    """Only an explicit setting enables it, and a malformed one is an error, never "on"."""
    config = {**_CONFIG, "agent": {"modules": {"visual_feedback": {"enabled": switch}}}}
    with pytest.raises((TypeError, ValueError)):
        chat_agent_config(config, body_key="piper", workspace=str(tmp_path), model_spec=None)


def test_a_null_visual_feedback_switch_stays_off(tmp_path):
    config = {
        **_CONFIG,
        "agent": {"execution": {"mode": "stepagent"}, "modules": {"visual_feedback": {"enabled": None}}},
    }
    agent_cfg = chat_agent_config(config, body_key="piper", workspace=str(tmp_path), model_spec=None)
    assert agent_cfg.modules.visual_feedback.enabled is False


@pytest.mark.parametrize(
    ("agent", "error"),
    [
        ({"workspace": "/elsewhere"}, ValueError),  # host-owned, as for a Runtime task
        ({"model": {"model_name": "x"}}, ValueError),
        ([], TypeError),
        ({"execution": "stepagent"}, TypeError),
        ({"modules": {"skills": True}}, TypeError),
    ],
)
def test_an_agent_block_a_runtime_task_would_reject_is_rejected(tmp_path, agent, error):
    with pytest.raises(error):
        chat_agent_config({**_CONFIG, "agent": agent}, body_key="piper", workspace=str(tmp_path), model_spec=None)


class _HeldThread:
    """A worker thread that runs only when the test says so."""

    started: list["_HeldThread"] = []
    ident = 1

    def __init__(self, target, name, daemon):
        self._target = target
        self._alive = False
        _HeldThread.started.append(self)

    def start(self):
        self._alive = True

    def is_alive(self):
        return self._alive

    def join(self, timeout=None):
        return None

    def run_now(self):
        try:
            self._target()
        finally:
            self._alive = False


def test_a_stop_before_the_worker_runs_takes_no_lease_and_opens_nothing(tmp_path, monkeypatch):
    _HeldThread.started.clear()
    monkeypatch.setattr(chat_engine_mod, "Thread", _HeldThread)
    engine, session, agent, admission = _engine(tmp_path)
    engine.start()
    engine.request_stop()
    _HeldThread.started[0].run_now()

    assert admission.acquired == 0 and not session.connected
    assert [kind for kind, _data in engine.drain()][-1] == "chat_finished"


class _StopDuringPreflightEnv(_Env):
    capabilities = frozenset({"motion.cartesian", "vision.camera"})

    def __init__(self):
        super().__init__(rgb=None)
        self.engine = None

    def get_observation(self):
        self.engine.request_stop()  # the operator presses stop while the camera check runs
        import numpy as np

        return SimpleNamespace(rgb=np.zeros((4, 4, 3), dtype=np.uint8), joints=[0.0])


def test_a_stop_during_the_camera_check_builds_no_agent(tmp_path):
    env = _StopDuringPreflightEnv()
    engine, session, _agent, admission = _engine(tmp_path, session=_Session(env))
    env.engine = engine
    built: list[object] = []
    engine._agent_factory = lambda _session, _cfg: built.append(_cfg)
    engine.start()
    assert _wait(engine, lambda: not engine.is_running())

    kinds = [kind for kind, _data in engine.drain()]
    assert built == [] and "chat_ready" not in kinds
    assert session.disconnected and admission.finished[-1].released


def test_a_second_sentence_before_the_first_is_picked_up_is_refused(tmp_path):
    engine, _session, agent, _admission = _engine(tmp_path)
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask("往左 5 毫米")
    assert not engine.ask("再往左 5 毫米")  # one turn at a time, even before the worker wakes
    agent.gate.set()
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())


def test_a_restarted_engine_is_a_new_conversation(tmp_path):
    engine, _session, agent, _admission = _engine(tmp_path)
    agent.gate.set()
    engine.start()
    assert _wait(engine, engine.is_ready)
    first_id = engine.conversation_id
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())
    engine._inbox.put("上一段对话没来得及处理的话")
    engine._lease = None  # the fake admission does not clear it; the previous session was released

    engine.start()
    assert _wait(engine, engine.is_ready)
    assert _wait(engine, lambda: engine.ask("新的一句"))
    assert _wait(engine, lambda: len(agent.calls) >= 1)
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())
    assert engine.conversation_id != first_id
    assert [call["query"] for call in agent.calls] == ["新的一句"]


def test_the_engine_s_own_failure_reaches_the_page_log(tmp_path):
    engine, _session, _agent, _admission = _engine(tmp_path)

    def broken(_session, _cfg):
        raise RuntimeError("agent build failed")

    engine._agent_factory = broken
    engine.start()
    assert _wait(engine, lambda: not engine.is_running())

    events = engine.drain()
    messages = [data["msg"] for kind, data in events if kind == "log"]
    assert any(message.startswith("对话会话失败") for message in messages)
    finished = [data for kind, data in events if kind == "chat_finished"][-1]
    assert "对话会话失败" in finished["log_tail"]


def test_a_finished_turn_is_announced_only_once_the_engine_accepts_text_again(tmp_path):
    """The page reopens its input on ``turn_finished`` by asking ``accepts_text``; it must say yes then."""
    engine, _session, agent, _admission = _engine(tmp_path)
    agent.gate.set()
    seen: list[bool] = []
    put = engine.events.put

    def recording_put(item):
        if item[0] == "turn_finished":
            seen.append(engine.accepts_text())
        put(item)

    engine.events.put = recording_put
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask("右臂在哪")
    assert _wait(engine, lambda: bool(seen))
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())
    assert seen[0] is True


def test_the_engine_names_the_runtime_operation_holding_its_lease(tmp_path):
    """The layout's busy check looks past exactly this operation; without a lease there is none."""
    engine, _session, _agent, _admission = _engine(tmp_path)
    assert engine.operation_id is None
    engine._lease = SimpleNamespace(operation_id="op-chat", released=False)
    assert engine.operation_id == "op-chat"


def _failing_once_on(engine, tag: str, error: str) -> None:
    """Make the page's queue fail the first time the engine puts a ``tag`` event."""
    put, failed = engine.events.put, []

    def put_failing_once(item):
        if item[0] == tag and not failed:
            failed.append(item)
            raise RuntimeError(error)
        put(item)

    engine.events.put = put_failing_once


class _ThoughtOnceTheModelHangs(AgentRail):
    """Writes a thought into the turn's stream once the model call waits on ``HANG``, so the page's reader gets
    something to fail on while that call is in flight, however the loop interleaves the tasks before it."""

    async def before_model_call(self, ctx):
        import asyncio

        from jiuwensymbiosis.agent.abstractions import write_stream_chunk
        from tests.gui.workbench.scripted_agent import ScriptedEndpoint

        hanging = asyncio.Event()
        ScriptedEndpoint.hang_listeners.append(hanging.set)

        async def once_it_hangs():
            await hanging.wait()
            await write_stream_chunk(ctx, "llm_reasoning", {"content": "想"})

        asyncio.get_running_loop().create_task(once_it_hangs())


@pytest.mark.parametrize("ending", ["failure", "stop"])
def test_a_turn_that_fails_or_is_stopped_ends_the_conversation_after_all_its_agent_reported(tmp_path, ending):
    """Turn one's model call still runs when the turn ends; it is abandoned, and says so, before the turn's end.

    A failure ends the conversation as a stop does: the hardware is released, the page is told why, and no
    later sentence runs another turn on that loop. Either ending lands while the model call waits.
    """
    from tests.gui.workbench.scripted_agent import ABANDONED, HANG, ScriptedEndpoint, script, scripted_chat, until
    from tests.helpers import make_mock_session

    session = make_mock_session()
    script([HANG, _chunk(calls=[_goto("c1", 210.0)])], [_chunk("好了")])
    rails = (_ThoughtOnceTheModelHangs(),) if ending == "failure" else ()
    engine = scripted_chat(str(tmp_path), session, rails=rails)
    if ending == "failure":
        _failing_once_on(engine, "thinking_delta", "page queue broke")
    engine.start()
    try:
        assert until(engine.is_ready)
        assert engine.ask("往前挪 10 毫米")
        if ending == "stop":
            assert until(ScriptedEndpoint.hanging.is_set)
            engine.request_stop()
        assert until(lambda: not engine.is_running())
        asked = engine.ask("再说一遍")
    finally:
        engine.request_stop()
        engine.join(10)

    events = engine.drain()
    tags = [tag for tag, _ in events]
    abandoned = next(i for i, (tag, data) in enumerate(events) if tag == "log" and data["msg"] == ABANDONED)
    turn = next(data for tag, data in events if tag == "turn_finished")
    end = next(data for tag, data in events if tag == "chat_finished")
    assert abandoned < tags.index("turn_finished") < tags.index("chat_finished") == len(tags) - 1
    assert ScriptedEndpoint.requests == 1 and "step_started" not in tags  # the move it was answering never ran
    assert not asked and session.cleanup_report().released and engine.can_dispose()
    assert not end.get("cleanup_blocked")
    if ending == "failure":
        assert turn["ok"] is False and "page queue broke" in turn["error"]
        assert end["ok"] is False and end["error"].startswith(chat_engine_mod._TURN_FAILED)
        assert "page queue broke" in end["error"]
    else:
        assert turn == {"ok": True, "stopped": True} and end["ok"] is True


class _AgentFailingCleanup(_Agent):
    async def stream(self, inputs):
        from jiuwensymbiosis.agent.lifecycle import HardwareCleanupError

        self.calls.append(dict(inputs))
        yield SimpleNamespace(type="llm_reasoning", payload={"content": "想"})
        raise HardwareCleanupError("gripper release")


def test_a_turn_failing_on_an_unconfirmed_hardware_cleanup_keeps_the_lease(tmp_path):
    """Like a failed connect's rollback, it is evidence that the hardware may not be let go."""
    engine, _session, _agent, admission = _engine(tmp_path, agent=_AgentFailingCleanup())
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask("松开夹爪")
    assert _wait(engine, lambda: not engine.is_running())

    end = next(data for tag, data in engine.drain() if tag == "chat_finished")
    assert end["ok"] is False and end["cleanup_blocked"] and not admission.finished[-1].released
    assert end["error"].startswith(chat_engine_mod._TURN_FAILED) and "gripper release" in end["error"]


class _SessionLoggingItsRelease(_Session):
    def disconnect(self):
        import logging

        logging.getLogger("jiuwensymbiosis.test").warning("releasing the gripper: still clamped")
        super().disconnect()


def test_an_unconfirmed_cleanup_after_a_failed_turn_keeps_what_the_release_attempt_logged(tmp_path):
    """The failed turn's outcome is written before the release is tried; its log tail is read again after it, so
    what the release attempt logged is part of the evidence the page shows."""
    session = _SessionLoggingItsRelease()
    engine, _session, _agent, _admission = _engine(tmp_path, session=session, agent=_AgentFailingCleanup())
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask("松开夹爪")
    assert _wait(engine, lambda: not engine.is_running())

    end = next(data for tag, data in engine.drain() if tag == "chat_finished")
    assert end["cleanup_blocked"] and session.disconnected
    assert end["error"].startswith(chat_engine_mod._TURN_FAILED)
    assert "releasing the gripper: still clamped" in end["log_tail"]


class _SessionFailingItsRelease(_SessionLoggingItsRelease):
    def disconnect(self):
        super().disconnect()
        raise RuntimeError("bus refused the release")


def test_an_ordinary_failed_turn_and_an_unconfirmed_cleanup_are_both_on_the_page(tmp_path):
    """A turn failing for a reason other than a cleanup error, then a release that is not confirmed: the page is
    told why the conversation ended and, apart from it, why the arm may still be held, with what the release
    attempt logged."""
    session = _SessionFailingItsRelease()
    engine, _session, _agent, _admission = _engine(tmp_path, session=session)
    _failing_once_on(engine, "thinking_delta", "page queue broke")
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask("右臂在哪")
    assert _wait(engine, lambda: not engine.is_running())

    end = next(data for tag, data in engine.drain() if tag == "chat_finished")
    assert end["cleanup_blocked"] and session.disconnected
    assert end["error"].startswith(chat_engine_mod._TURN_FAILED) and "page queue broke" in end["error"]
    assert "session teardown failed" in end["cleanup_reason"] and "bus refused the release" in end["cleanup_reason"]
    assert "bus refused the release" not in end["error"]
    assert "releasing the gripper: still clamped" in end["log_tail"]


@pytest.mark.parametrize("ending", ["stopped while idle", "stopped during a turn"])
def test_an_unconfirmed_release_after_a_stop_carries_the_release_attempt_and_its_reason(tmp_path, ending):
    """No failure wrote an outcome before the release: the ending still carries a log tail, read after the release
    attempt, holding what that attempt logged and why the release is not confirmed, and the reason on its own."""
    session = _SessionFailingItsRelease()
    engine, _session, agent, _admission = _engine(tmp_path, session=session)
    engine.start()
    try:
        assert _wait(engine, engine.is_ready)
        if ending == "stopped during a turn":
            assert engine.ask("右臂在哪")
            assert _wait(engine, lambda: len(agent.calls) == 1)
        engine.request_stop()
        agent.gate.set()
        assert _wait(engine, lambda: not engine.is_running())
    finally:
        agent.gate.set()
        engine.request_stop()
        engine.join(5)

    end = next(data for tag, data in engine.drain() if tag == "chat_finished")
    assert end["ok"] is False and end["cleanup_blocked"] and "bus refused the release" in end["cleanup_reason"]
    assert "error" not in end  # nothing failed but the release
    assert "releasing the gripper: still clamped" in end["log_tail"]
    assert f"机械臂未确认放开：{end['cleanup_reason']}" in end["log_tail"]


def test_a_clear_release_that_cannot_be_recorded_keeps_its_reason_in_the_log_tail(tmp_path):
    """The session let go cleanly, so log capture pauses while the lease is finished; finishing it fails, the lease is
    still held, and capture resumes: the warning saying why the release is not confirmed is in the log tail."""
    engine, session, agent, admission = _engine(tmp_path)

    def finish(_lease, report):
        admission.finished.append(report)
        raise OSError("resource record could not be written")

    admission.finish = finish
    engine.start()
    try:
        assert _wait(engine, engine.is_ready)
        engine.request_stop()
        assert _wait(engine, lambda: not engine.is_running())
    finally:
        agent.gate.set()
        engine.request_stop()
        engine.join(5)

    end = next(data for tag, data in engine.drain() if tag == "chat_finished")
    assert admission.finished[-1].released and session.disconnected
    assert end["cleanup_blocked"] and "resource record could not be written" in end["cleanup_reason"]
    assert f"机械臂未确认放开：{end['cleanup_reason']}" in end["log_tail"]


def test_a_failed_turn_is_announced_with_the_input_closed(tmp_path):
    """The page reopens its input on ``turn_finished`` when the engine still accepts text; a sentence sent then
    would wait in an inbox nobody reads any more."""
    engine, _session, _agent, _admission = _engine(tmp_path)
    _failing_once_on(engine, "thinking_delta", "page queue broke")
    accepting: list[bool] = []
    put = engine.events.put

    def put_noting_the_input(item):
        if item[0] == "turn_finished":
            accepting.append(engine.accepts_text())
        put(item)

    engine.events.put = put_noting_the_input
    engine.start()
    try:
        assert _wait(engine, engine.is_ready)
        assert engine.ask("右臂在哪")
        assert _wait(engine, lambda: bool(accepting))
    finally:
        engine.request_stop()
        engine.join(5)

    assert accepting == [False]


class _AgentFailingWhenCalled(_Agent):
    def stream(self, inputs):  # not a generator: it raises before the turn starts reading
        self.calls.append(dict(inputs))
        raise RuntimeError("stream refused")


class _StreamFailingToClose:
    def __init__(self):
        self._items = [SimpleNamespace(type="answer", payload={"output": "好了", "result_type": "answer"})]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._items:
            raise StopAsyncIteration
        return self._items.pop(0)

    async def aclose(self):
        raise RuntimeError("close failed")


class _AgentFailingOnClose(_Agent):
    def stream(self, inputs):
        self.calls.append(dict(inputs))
        return _StreamFailingToClose()


@pytest.mark.parametrize(
    ("agent_cls", "reason"),
    [(_AgentFailingWhenCalled, "stream refused"), (_AgentFailingOnClose, "close failed")],
    ids=["on call", "on close"],
)
def test_a_turn_failing_outside_its_read_loop_ends_the_conversation_with_the_input_closed(tmp_path, agent_cls, reason):
    """The read loop's own failure handling never sees these two failures; the turn itself must still stop the
    conversation, so ``turn_finished`` goes out with the input closed and no later sentence is taken."""
    engine, _session, _agent, admission = _engine(tmp_path, agent=agent_cls())
    accepting: list[bool] = []
    put = engine.events.put

    def put_noting_the_input(item):
        if item[0] == "turn_finished":
            accepting.append(engine.accepts_text())
        put(item)

    engine.events.put = put_noting_the_input
    engine.start()
    try:
        assert _wait(engine, engine.is_ready)
        assert engine.ask("右臂在哪")
        assert _wait(engine, lambda: not engine.is_running())  # ended by the failure, not by a stop
    finally:
        engine.request_stop()
        engine.join(5)

    end = next(data for tag, data in engine.drain() if tag == "chat_finished")
    assert accepting == [False] and not engine.ask("再说一次")
    assert end["error"].startswith(chat_engine_mod._TURN_FAILED) and reason in end["error"]
    assert admission.finished[-1].released


class _AgentFailingWithItsKey(_Agent):
    async def stream(self, inputs):
        self.calls.append(dict(inputs))
        yield SimpleNamespace(type="llm_reasoning", payload={"content": "想"})
        raise RuntimeError("endpoint rejected key sk-test-only-0123456789")


def test_a_failed_turn_s_reason_shows_no_credential(tmp_path):
    config = {**_CONFIG, "model": {**_CONFIG["model"], "api_key": "sk-test-only-0123456789"}}
    engine, _session, _agent, _admission = _engine(tmp_path, agent=_AgentFailingWithItsKey(), config=config)
    engine.start()
    try:
        assert _wait(engine, engine.is_ready)
        assert engine.ask("在吗")
        assert _wait(engine, lambda: not engine.is_running())
    finally:
        engine.request_stop()
        engine.join(5)

    events = engine.drain()
    turn = next(data for tag, data in events if tag == "turn_finished")
    assert turn["ok"] is False and "endpoint rejected key" in turn["error"]
    assert "sk-test-only-0123456789" not in str(events)


def test_a_turn_failing_in_its_reader_runs_nothing_more(tmp_path):
    """The page queue fails while the reader releases the batch announcing step 1. Closing the agent's stream
    takes several loop iterations, in which the agent would run that step and ask the model again; the failure
    stops it first, as a stop does: one model request, nothing moved, the hardware released. Whether the agent
    is cancelled before its rail closes the step depends on how the loop interleaves the tasks, so this holds
    either way: a step the page shows as started is shown as not run."""
    from tests.gui.workbench.scripted_agent import ScriptedEndpoint, script, scripted_chat, until
    from tests.helpers import make_mock_session

    session = make_mock_session()
    script([_chunk(calls=[_goto("c1", 210.0)])], [_chunk(calls=[_goto("c2", 220.0)])], [_chunk("好了")])
    engine = scripted_chat(str(tmp_path), session)
    deliver, failed = engine._facts._deliver, []

    def failing_on_the_announcement(item):
        if item[0] == "narration" and not failed:
            failed.append(item)
            raise RuntimeError("page queue broke")
        deliver(item)

    engine._facts._deliver = failing_on_the_announcement
    engine.start()
    try:
        assert until(engine.is_ready)
        before = dict(session.env.get_observation().pose)
        assert engine.ask("往前挪 10 毫米")
        assert until(lambda: not engine.is_running())
    finally:
        engine.request_stop()
        engine.join(10)

    events = engine.drain()
    assert failed and ScriptedEndpoint.requests == 1
    assert dict(session.env.get_observation().pose) == before
    assert session.cleanup_report().released and engine.can_dispose()
    started = [data["index"] for tag, data in events if tag == "step_started"]
    finished = {data["index"]: data for tag, data in events if tag == "step_finished"}
    assert set(started) <= set(finished)
    assert all(not step["ok"] and step["error"] == chat_engine_mod._NOT_RUN for step in finished.values())


def test_log_capture_ends_before_the_lease_is_given_back(tmp_path):
    """Once the lease is free another operation may start at once; its records are not this conversation's."""
    from jiuwensymbiosis.utils.logging import get_logger

    engine, _session, _agent, admission = _engine(tmp_path)
    finish = admission.finish

    def release_then_another_operation_logs(lease, report):
        released = finish(lease, report)
        get_logger("jiuwensymbiosis.runtime").warning("a record of the next operation")
        return released

    admission.finish = release_then_another_operation_logs
    engine.start()
    assert _wait(engine, engine.is_ready)
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())

    assert admission.finished[-1].released
    messages = [data["msg"] for kind, data in engine.drain() if kind == "log"]
    assert "a record of the next operation" not in messages


def test_the_chat_config_turns_parallel_tool_calls_off_so_the_builder_accepts_a_moving_body(tmp_path):
    """The task's YAML asks for parallel tool calls, which the builder refuses for a body that moves (and only once
    the hardware is connected): the conversation's agent config turns them off, so the builder accepts it."""
    from jiuwensymbiosis.agent import build_robot_agent
    from jiuwensymbiosis.agent.mock_model import build_mock_model
    from tests.helpers import make_mock_session

    config = {**_CONFIG, "agent": {"execution": {"stepagent": {"parallel_tool_calls": True}}}}
    agent_cfg = chat_agent_config(config, body_key="piper", workspace=str(tmp_path), model_spec=None)
    agent_cfg.model = build_mock_model()

    assert build_robot_agent(make_mock_session(), agent_cfg) is not None


def test_the_page_never_sees_a_configured_credential_and_frames_and_long_output_arrive_whole(tmp_path):
    """Step params, outputs and errors are shown redacted, but not cut short: a frame is a data URI, and
    a long tool output keeps the marker ``summarize_output`` ends it with."""
    import asyncio
    import json

    import numpy as np

    from jiuwensymbiosis.runtime.log_capture import TRUNCATED
    from jiuwensymbiosis_gui.workbench import imaging

    secret = "do-not-show-this-credential"
    config = {**_CONFIG, "model": {**_CONFIG["model"], "api_key": secret}}
    rgb = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    session = _Session(env=_Env(rgb=rgb))
    engine, _session, _agent, _admission = _engine(tmp_path, session=session, config=config)
    holder = SimpleNamespace(extra_rails=None)
    engine._serve_rails(session, holder)
    rail = holder.extra_rails[-1]

    moved = SimpleNamespace(
        inputs=SimpleNamespace(
            tool_name="goto_xyzr",
            tool_args=json.dumps({"x": 1, "y": 2, "z": 3, "note": secret}),
            tool_result={"ok": True, "echo": secret, "log": "y" * 20000},
        ),
        extra={},
        session=None,
        has_force_finish_request=False,
    )
    failed = SimpleNamespace(
        inputs=SimpleNamespace(tool_name="goto_xyzr", tool_args={"x": 1, "y": 2, "z": 3}),
        extra={},
        session=None,
        exception=RuntimeError(f"endpoint refused key {secret}"),
    )

    async def run_steps():
        await rail.before_tool_call(moved)
        await rail.after_tool_call(moved)
        await rail.on_tool_exception(failed)

    asyncio.run(run_steps())
    engine._facts.flush()  # these hooks ran outside a turn: no stream marker, so the turn's end delivers them
    events = engine.drain()

    assert secret not in repr(events)
    finished = [data for kind, data in events if kind == "step_finished"]
    assert (
        len(finished) == 2 and finished[0]["output"].endswith("y" + TRUNCATED) and "y" * 15900 in finished[0]["output"]
    )
    frames = [data for kind, data in events if kind == "frame"]
    assert frames == [imaging.to_data_uri(rgb)] and len(frames[0]) > 16000


# ------------------------------------------------- the real agent and a scripted model endpoint


class _HeldMove:
    """``env.move`` that blocks until released, so a test can look at the page while an action runs."""

    def __init__(self, env):
        self._move = env.move
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        env.move = self

    def __call__(self, *args, **kwargs):
        self.calls += 1
        self.started.set()
        if not self.release.wait(20):
            raise TimeoutError("the test never released the move")
        return self._move(*args, **kwargs)


def _goto(call_id: str, x: float, y: float = 0.0, z: float = 250.0, *, index: int = 0):
    import json

    from jiuwensymbiosis.agent.abstractions import ToolCall

    arguments = json.dumps({"x": x, "y": y, "z": z})
    return ToolCall(id=call_id, type="function", name="goto_xyzr", arguments=arguments, index=index)


def _read_pose():
    from jiuwensymbiosis.agent.abstractions import ToolCall

    return ToolCall(id="r1", type="function", name="get_pose", arguments="{}", index=0)


def _chunk(content: str = "", *, thought: str = "", calls=None):
    from jiuwensymbiosis.agent.abstractions import AssistantMessageChunk

    return AssistantMessageChunk(content=content, reasoning_content=thought or None, tool_calls=calls or [])


def _talk(engine, text: str, *, until_tag: str = "turn_finished") -> list:
    """Say one sentence and collect the page's events until ``until_tag`` arrives."""
    from tests.gui.workbench.scripted_agent import until

    seen: list = []
    assert engine.ask(text)
    assert until(lambda: (seen.extend(engine.drain()), any(tag == until_tag for tag, _ in seen))[1])
    return seen


def _shown(events: list) -> list:
    return [(tag, data) for tag, data in events if tag != "log"]


def _rest_of_turn(engine) -> list:
    """The page's event tags (logs aside) from now until the running turn finishes."""
    from tests.gui.workbench.scripted_agent import until

    seen: list = []
    assert until(lambda: (seen.extend(engine.drain()), any(tag == "turn_finished" for tag, _ in seen))[1])
    return [tag for tag, _ in _shown(seen)]


def test_a_step_is_on_the_page_while_its_action_runs(tmp_path):
    """A synchronous action blocks the agent's loop; its narration and step must already be shown by then."""
    from tests.gui.workbench.scripted_agent import script, scripted_chat, until
    from tests.helpers import make_mock_session

    session = make_mock_session()
    move = _HeldMove(session.env)
    script([_chunk(thought="先挪"), _chunk(calls=[_goto("c1", 210.0)])], [_chunk("好了")])
    engine = scripted_chat(str(tmp_path), session)
    engine.start()
    try:
        assert until(engine.is_ready)
        assert engine.ask("往前挪 10 毫米")
        assert move.started.wait(20)
        during = [tag for tag, _ in _shown(engine.drain())]
        move.release.set()
        after = _rest_of_turn(engine)
    finally:
        move.release.set()
        engine.request_stop()
        engine.join(10)

    assert [tag for tag in during if tag in ("thinking", "narration", "step_started", "step_finished")] == [
        "thinking",
        "narration",
        "step_started",
    ]
    assert [tag for tag in after if tag in ("step_finished", "assistant", "turn_finished")] == [
        "step_finished",
        "assistant",
        "turn_finished",
    ]


class _RailAwaitingAfterAnAction(AgentRail):
    """A rail that awaits after each action, as one doing I/O there would; it runs before the chat's own."""

    priority = 30

    async def after_tool_call(self, ctx):
        import asyncio

        await asyncio.sleep(0.05)


@pytest.mark.parametrize("awaiting_rail", [False, True])
def test_stopping_during_an_action_reports_that_step_once_and_asks_the_model_nothing_more(tmp_path, awaiting_rail):
    """The stop lands while the arm moves: the step finishes on the page at once, in order, exactly once, saying the
    stop did not wait for its result; the model is asked nothing more, and the hardware is let go only once the
    action returns.

    The turn is not cancelled under the action: a cancel landing while another rail awaits after it
    would skip the hooks still to run, the chat's own report of the step among them.
    """
    from tests.gui.workbench.scripted_agent import ScriptedEndpoint, script, scripted_chat, until
    from tests.helpers import make_mock_session

    rails = (_RailAwaitingAfterAnAction(),) if awaiting_rail else ()

    session = make_mock_session()
    move = _HeldMove(session.env)
    script(
        [_chunk(thought="先挪"), _chunk(calls=[_goto("c1", 210.0)])],
        [_chunk(thought="再挪"), _chunk(calls=[_goto("c2", 220.0)])],
        [_chunk("好了")],
    )
    engine = scripted_chat(str(tmp_path), session, rails=rails)
    engine.start()
    try:
        assert until(engine.is_ready)
        assert engine.ask("往前挪两次")
        assert move.started.wait(20)
        engine.request_stop()
        seen: list = []  # the move is still held: the turn ends without its result
        assert until(lambda: (seen.extend(engine.drain()), any(tag == "turn_finished" for tag, _ in seen))[1])
        still_held = engine.is_running() and not session.cleanup_report().released
        move.release.set()
        assert until(lambda: not engine.is_running())
    finally:
        move.release.set()
        engine.request_stop()
        engine.join(10)

    while_moving = _shown(seen)
    tags = [tag for tag, _ in while_moving + _shown(engine.drain())]
    steps = [(tag, data["index"]) for tag, data in while_moving if tag in ("step_started", "step_finished")]
    assert steps == [("step_started", 1), ("step_finished", 1)] and still_held
    finished = next(data for tag, data in while_moving if tag == "step_finished")
    assert finished["ok"] is False and finished["error"] == chat_engine_mod._NOT_WAITED
    assert tags.count("narration") == 1 and tags.count("step_finished") == 1 and move.calls == 1
    assert tags.index("step_finished") < tags.index("turn_finished") < tags.index("chat_finished")
    after_step = tags.index("step_finished")
    assert "frame" not in tags[after_step:]
    assert ScriptedEndpoint.requests == 1
    assert session.cleanup_report().released and engine.outcome == {"ok": True}


def test_a_stop_during_the_first_of_two_calls_in_one_reply_leaves_the_second_unannounced(tmp_path):
    """One reply asks for two moves; the stop lands while the first is still held. The turn ends without waiting for
    it: that step is reported as not waited for, the second call is neither announced nor opened, and the model is
    asked nothing more. The hardware is let go only once the first move returns."""
    from tests.gui.workbench.scripted_agent import ScriptedEndpoint, script, scripted_chat, until
    from tests.helpers import make_mock_session

    session = make_mock_session()
    move = _HeldMove(session.env)
    script([_chunk(calls=[_goto("c1", 210.0), _goto("c2", 220.0, index=1)])], [_chunk("好了")])
    engine = scripted_chat(str(tmp_path), session)
    engine.start()
    try:
        assert until(engine.is_ready)
        assert engine.ask("往前挪两次")
        assert move.started.wait(20)
        engine.request_stop()
        seen: list = []  # the move is still held: the turn ends without its result
        assert until(lambda: (seen.extend(engine.drain()), any(tag == "turn_finished" for tag, _ in seen))[1])
        still_held = engine.is_running() and not session.cleanup_report().released
        move.release.set()
        assert until(lambda: not engine.is_running())
    finally:
        move.release.set()
        engine.request_stop()
        engine.join(10)

    events = _shown(seen) + _shown(engine.drain())
    steps = [(tag, data["index"], data.get("ok")) for tag, data in events if tag in ("step_started", "step_finished")]
    assert steps == [("step_started", 1, None), ("step_finished", 1, False)] and still_held
    finished = next(data for tag, data in events if tag == "step_finished")
    assert finished["error"] == chat_engine_mod._NOT_WAITED
    assert [tag for tag, _ in events].count("narration") == 1 and move.calls == 1
    assert ScriptedEndpoint.requests == 1
    assert session.cleanup_report().released and engine.outcome == {"ok": True}


@pytest.mark.parametrize("closing", ["not run", "not waited for"])
def test_a_step_a_stop_closes_reads_like_one_the_runtime_rail_closes(closing):
    """A stop's own report of a step carries the plain-language label the step opened with, and the keys of a step
    the runtime rail closes after a cancellation, so the page's header keeps the step's words."""
    import asyncio

    from jiuwensymbiosis.agent.session import RunCancelled

    delivered: list = []
    emitter = chat_engine_mod._ChatEmitter(lambda value: value)
    facts = chat_engine_mod._FactQueue(delivered.append)
    rail = chat_engine_mod._ChatRail(emitter, None, should_stop=lambda: True, facts=facts)

    def call():
        args = '{"x": 210, "y": 0, "z": 250}'
        inputs = SimpleNamespace(tool_name="goto_xyzr", tool_args=args, tool_result=None, tool_msg=None)
        return SimpleNamespace(
            inputs=inputs, extra={}, exception=RunCancelled("stopped"), request_force_finish=lambda _request: None
        )

    cancelled, stopped = call(), call()
    rail._start(cancelled)
    rail._finish(cancelled, interrupted=True)  # the runtime rail's report of a call cancelled under it
    rail._start(stopped)
    if closing == "not run":
        rail._skip(stopped)
    else:
        rail.acting = True
        asyncio.run(rail.on_tool_exception(stopped))

    shown = delivered + emitter.take()
    started = [data for tag, data in shown if tag == "step_started"]
    reference, finished = [data for tag, data in shown if tag == "step_finished"]
    assert finished["label"] == started[1]["label"] == reference["label"] == "移动机械臂"
    assert set(finished) == set(reference) and finished["output"] == "" and finished["ok"] is False
    assert finished["error"] == (chat_engine_mod._NOT_RUN if closing == "not run" else chat_engine_mod._NOT_WAITED)


def test_the_second_move_of_one_reply_is_judged_from_where_the_first_left_the_arm(tmp_path):
    """One reply asks for 200 mm forward and then 200 mm back past the start: 400 mm from where the first move
    leaves the arm, beyond the 350 mm cap. The reply's calls run one at a time, so the cap judges the second from
    the pose the first left, and refuses it."""
    from jiuwensymbiosis.rails.step_reach import RAIL_NAME
    from tests.gui.workbench.scripted_agent import script, scripted_chat, until
    from tests.helpers import make_mock_session

    session = make_mock_session()
    start = session.api.get_pose()
    x, y, z = (float(start[axis]) for axis in ("x", "y", "z"))
    moves: list[tuple] = []
    move = session.env.move
    session.env.move = lambda *args, **kwargs: (moves.append(args), move(*args, **kwargs))[1]
    script([_chunk(calls=[_goto("a", x + 200.0, y, z), _goto("b", x - 200.0, y, z, index=1)])], [_chunk("好了")])
    engine = scripted_chat(str(tmp_path), session)
    engine.start()
    try:
        assert until(engine.is_ready)
        events = _shown(_talk(engine, "先往前再往后"))
    finally:
        engine.request_stop()
        engine.join(10)

    finished = [data for tag, data in events if tag == "step_finished"]
    assert len(moves) == 1 and float(session.api.get_pose()["x"]) == x + 200.0
    assert [step["ok"] for step in finished] == [True, False] and RAIL_NAME in finished[1]["error"]


def _ended_unstarted(engine, session) -> dict:
    """Start ``engine``, let it end on its own and return its ``chat_finished``; it never opened its input."""
    from tests.gui.workbench.scripted_agent import ScriptedEndpoint, until

    before = dict(session.env.get_observation().pose)
    engine.start()
    try:
        assert until(lambda: not engine.is_running())
    finally:
        engine.request_stop()
        engine.join(10)
    tags = [tag for tag, _ in _shown(engine.drain())]
    assert "chat_ready" not in tags and "turn_started" not in tags and tags[-1] == "chat_finished"
    assert ScriptedEndpoint.requests == 0 and dict(session.env.get_observation().pose) == before
    assert session.cleanup_report().released and engine.can_dispose()  # nothing left connected or leased
    assert not engine.ask("往前挪 10 毫米")
    return engine.outcome


def test_an_agent_running_one_reply_s_calls_together_holds_no_conversation(tmp_path):
    """Built with parallel calls, the agent runs the calls of one reply together, and the stop and the reach cap
    could not hold the reply's later moves back: the conversation ends before its input opens, says why, and lets
    go of the hardware it took."""
    from jiuwensymbiosis.agent.harness import create_agent
    from tests.gui.workbench.scripted_agent import script, scripted_chat, scripted_model
    from tests.helpers import make_mock_session

    session = make_mock_session()
    script([_chunk(calls=[_goto("c1", 210.0), _goto("c2", 220.0, index=1)])], [_chunk("好了")])
    engine = scripted_chat(str(tmp_path), session)
    engine._agent_factory = lambda sess, cfg: create_agent(
        scripted_model(), rails=cfg.extra_rails, workspace=str(tmp_path), robot_session=sess, parallel_tool_calls=True
    )

    end = _ended_unstarted(engine, session)

    assert end["ok"] is False and chat_engine_mod._CALLS_RUN_TOGETHER in end["error"]


def test_the_conversation_s_agent_runs_one_reply_s_calls_one_at_a_time(tmp_path):
    """The agent the builder makes for the conversation runs one reply's calls one at a time, so it opens its input;
    how such an agent orders the calls is the contract test of ``tool_calls_run_one_at_a_time``."""
    from jiuwensymbiosis.agent.abstractions import tool_calls_run_one_at_a_time
    from tests.gui.workbench.scripted_agent import script, scripted_chat, until
    from tests.helpers import make_mock_session

    session = make_mock_session()
    script()
    engine = scripted_chat(str(tmp_path), session)

    engine.start()
    try:
        assert until(engine.is_ready)
    finally:
        engine.request_stop()
        engine.join(10)

    assert engine.outcome == {"ok": True} and session.cleanup_report().released
    [agent] = engine.built_agents
    assert tool_calls_run_one_at_a_time(agent) is True


def test_a_credential_split_across_fragments_never_reaches_the_page(tmp_path):
    from tests.gui.workbench.scripted_agent import MODEL, script, scripted_chat, until
    from tests.helpers import make_mock_session

    secret = "do-not-show-this-credential"
    script(
        [
            _chunk(thought="密钥是 do-not-"),
            _chunk(thought="show-this-credential 对吧"),
            _chunk("答：do-not-show-"),
            _chunk("this-credential 完"),
        ]
    )
    config = {"adapter": "piper", "model": {**MODEL, "api_key": secret}}
    engine = scripted_chat(str(tmp_path), make_mock_session(), config=config)
    engine.start()
    try:
        assert until(engine.is_ready)
        events = _talk(engine, "密钥是什么")
    finally:
        engine.request_stop()
        engine.join(10)

    thought = [data for tag, data in events if tag == "thinking_delta"]
    answer = [data for tag, data in events if tag == "answer_delta"]
    assert secret not in repr(events)
    assert not any("do-not" in piece for piece in thought + answer)
    assert "".join(thought) == "密钥是 [redacted] 对吧"
    assert "".join(answer) == "答：[redacted] 完"


def test_a_credential_cut_off_by_a_stop_shows_none_of_its_beginning(tmp_path):
    """The model stops mid-credential: the safe text before it is shown, the beginning of the credential never."""
    from tests.gui.workbench.scripted_agent import HANG, MODEL, script, scripted_chat, until
    from tests.helpers import make_mock_session

    secret = "do-not-show-this-credential"
    script([_chunk(thought="先想一想" * 10 + " do-not-"), HANG])
    config = {"adapter": "piper", "model": {**MODEL, "api_key": secret}}
    engine = scripted_chat(str(tmp_path), make_mock_session(), config=config)
    engine.start()
    try:
        assert until(engine.is_ready)
        events = _talk(engine, "密钥是什么", until_tag="thinking_delta")
        engine.request_stop()
        assert until(lambda: not engine.is_running())
    finally:
        engine.request_stop()
        engine.join(10)

    thought = [data for tag, data in events + engine.drain() if tag == "thinking_delta"]
    assert "".join(thought).startswith("先想一想先想一想")
    assert not any("do-not" in piece for piece in thought)


def test_long_model_text_reaches_the_page_whole(tmp_path):
    """Redaction must not cut a long thought or reply short, nor replace a streamed one with a shorter one."""
    from tests.gui.workbench.scripted_agent import script, scripted_chat, until
    from tests.helpers import make_mock_session

    words = random.Random(0).choices("机械臂末端位置夹爪相机读数目标桌面左右前后上下", k=40000)
    thought, reply = "".join(words[:20000]), "".join(words[20000:])  # a repeating text would trip retry rails
    script([_chunk(thought=thought[:10000]), _chunk(thought=thought[10000:]), _chunk(reply)])
    engine = scripted_chat(str(tmp_path), make_mock_session())
    engine.start()
    try:
        assert until(engine.is_ready)
        events = _talk(engine, "说长一点")
    finally:
        engine.request_stop()
        engine.join(10)

    assert [data for tag, data in events if tag == "thinking"] == [thought]
    assert [data for tag, data in events if tag == "assistant"] == [reply]
    assert "".join(data for tag, data in events if tag == "thinking_delta") == thought


def test_a_refused_move_split_into_shorter_moves_is_refused_until_the_next_sentence(tmp_path):
    """After the reach cap refuses a move, no move runs in that turn; the operator's next sentence resets it."""
    from tests.gui.workbench.scripted_agent import script, scripted_chat, until
    from tests.helpers import make_mock_session

    session = make_mock_session()
    moves: list[tuple] = []
    move = session.env.move
    session.env.move = lambda *args, **kwargs: (moves.append(args), move(*args, **kwargs))[1]
    script(
        [_chunk(calls=[_goto("c1", 1000.0)])],  # 800 mm from home: over the 350 mm cap
        [_chunk(calls=[_goto("c2", 400.0)])],  # the same target in a shorter first leg
        [_chunk(calls=[_read_pose()])],  # reading stays allowed
        [_chunk("请确认目标")],
        [_chunk(calls=[_goto("c3", 400.0)])],  # next sentence: the shorter move runs
        [_chunk("好了")],
    )
    engine = scripted_chat(str(tmp_path), session)
    engine.start()
    try:
        assert until(engine.is_ready)
        first = _shown(_talk(engine, "去 x=1000"))
        assert moves == []
        second = _shown(_talk(engine, "确认，先去 x=400"))
    finally:
        engine.request_stop()
        engine.join(10)

    refused = [data for tag, data in first if tag == "step_finished" and data["tool"] == "goto_xyzr"]
    assert [data["ok"] for data in refused] == [False, False]
    assert all("StepReachRail" in data["error"] for data in refused)
    assert [data["ok"] for tag, data in first if tag == "step_finished" and data["tool"] == "get_pose"] == [True]
    assert len([data for tag, data in first if tag == "safety_event"]) == 2
    assert [data["ok"] for tag, data in second if tag == "step_finished"] == [True]
    assert len(moves) == 1 and moves[0][0] == 400.0


class _DrivenByInvoke:
    """An agent whose turn runs through ``invoke``, which writes into a session stream nobody reads."""

    def __init__(self, agent):
        self._agent = agent

    def __getattr__(self, name):  # the same agent in every other respect, its configuration included
        return getattr(self._agent, name)

    async def stream(self, inputs):
        result = await self._agent.invoke(inputs)
        yield SimpleNamespace(type="answer", payload=dict(result))


def test_an_agent_driven_by_invoke_still_shows_its_steps_before_the_turn_ends(tmp_path):
    from tests.gui.workbench.scripted_agent import script, scripted_chat, until
    from tests.helpers import make_mock_session

    script([_chunk(calls=[_read_pose()])], [_chunk("在原位")])
    engine = scripted_chat(str(tmp_path), make_mock_session())
    build = engine._agent_factory
    engine._agent_factory = lambda session, cfg: _DrivenByInvoke(build(session, cfg))
    engine.start()
    try:
        assert until(engine.is_ready)
        tags = [tag for tag, _ in _shown(_talk(engine, "右臂在哪"))]
    finally:
        engine.request_stop()
        engine.join(10)

    assert tags.index("narration") < tags.index("step_started") < tags.index("step_finished")
    assert tags.index("step_finished") < tags.index("assistant") < tags.index("turn_finished")


class _TeardownQuotingASecret(_Session):
    def __init__(self, secret):
        super().__init__()
        self._secret = secret

    def disconnect(self):
        raise RuntimeError(f"bus refused key {self._secret}")


def test_what_the_page_is_told_about_a_turn_and_the_release_is_redacted(tmp_path):
    """The operator's sentence and a cleanup error can both quote a configured credential."""
    secret = "do-not-show-this-credential"
    config = {**_CONFIG, "model": {**_CONFIG["model"], "api_key": secret}}
    engine, _session, _agent, _admission = _engine(tmp_path, session=_TeardownQuotingASecret(secret), config=config)
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask(f"密钥是 {secret} 吗")
    assert _wait(engine, lambda: engine.accepts_text())
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())

    events = engine.drain()
    finished = [data for kind, data in events if kind == "chat_finished"]
    assert finished and finished[0]["cleanup_blocked"] and "bus refused key" in finished[0]["cleanup_reason"]
    assert [data["text"] for kind, data in events if kind == "turn_started"] == ["密钥是 [redacted] 吗"]
    assert secret not in repr(events) and secret not in repr(engine.outcome)


# ------------------------------------------------- stop criteria, ending and the hooks around one action


class _ToolCtx:
    """One tool call's callback context: its inputs, scratch ``extra``, an optional stream, and force finish."""

    def __init__(self, tool_name, tool_args, *, stream=None):
        self.inputs = SimpleNamespace(tool_name=tool_name, tool_args=tool_args, tool_result=None)
        self.extra = {}
        self.session = None if stream is None else SimpleNamespace(write_stream=stream)
        self.finish_request = None

    def request_force_finish(self, result):
        self.finish_request = result

    @property
    def has_force_finish_request(self):
        return self.finish_request is not None


def _chat_rail(engine, session):
    holder = SimpleNamespace(extra_rails=None)
    engine._serve_rails(session, holder)
    return holder.extra_rails[-1]


class _SlowTeardownSession(_Session):
    """``disconnect`` waits until the test lets it finish, so the conversation is seen while it lets go."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def disconnect(self):
        self.entered.set()
        self.release.wait(10)
        super().disconnect()


def test_a_conversation_that_failed_counts_as_ending_while_it_lets_go(tmp_path):
    """A gate that saw it as idle would end it again and wait on the page thread for a release under way."""
    session = _SlowTeardownSession()
    engine, _session, _agent, _admission = _engine(tmp_path, session=session)

    def broken(_session, _cfg):
        raise RuntimeError("agent build failed")

    engine._agent_factory = broken
    engine.start()
    try:
        assert session.entered.wait(5)
        assert engine.is_running() and engine.is_stopping() and not engine.accepts_text()
    finally:
        session.release.set()
        engine.join(5)


def test_a_sentence_after_the_conversation_ended_is_refused_as_ended(tmp_path):
    engine, _session, _agent, _admission = _engine(tmp_path)
    engine.start()
    assert _wait(engine, engine.is_ready)
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())

    asked = engine.ask("还在吗")

    assert not asked and asked.reason == chat_engine_mod._REFUSED_ENDED


def test_a_stop_landing_while_the_step_is_opened_keeps_its_action_from_running(tmp_path):
    """The runtime rail checked the stop before it landed; the step must still not run, and say so."""
    import asyncio

    engine, session, _agent, _admission = _engine(tmp_path)
    rail = _chat_rail(engine, session)
    step_started = rail.emitter.step_started

    def opened_as_the_stop_lands(data):
        step_started(data)
        engine.request_stop()

    rail.emitter.step_started = opened_as_the_stop_lands
    ctx = _ToolCtx("goto_xyzr", {"x": 1, "y": 2, "z": 3})

    asyncio.run(rail.before_tool_call(ctx))

    finished = [data for kind, data in engine.drain() if kind == "step_finished"]
    assert ctx.has_force_finish_request and not rail.acting
    assert [(data["index"], data["ok"], data["tool"]) for data in finished] == [(1, False, "goto_xyzr")]


async def test_step_dispatch_waits_for_the_reader_to_deliver_its_marker(tmp_path):
    import asyncio

    engine, session, _agent, _admission = _engine(tmp_path)
    rail = _chat_rail(engine, session)
    written = asyncio.Queue()
    ctx = _ToolCtx("get_pose", {}, stream=written.put)
    ctx.extra["_streaming"] = True
    hook = asyncio.create_task(rail.before_tool_call(ctx))
    marker = await asyncio.wait_for(written.get(), 1)
    await asyncio.sleep(0)
    assert not hook.done()
    engine._facts.release(marker.payload["batch"])
    await asyncio.wait_for(hook, 1)
    assert [tag for tag, _ in engine.drain()] == ["narration", "step_started"]


@pytest.mark.parametrize("failure", ["lost", "write error"])
def test_a_lost_announcement_stops_the_conversation_before_motion(tmp_path, monkeypatch, failure):
    from tests.gui.workbench.scripted_agent import ScriptedEndpoint, script, scripted_chat, until
    from tests.helpers import make_mock_session

    async def lose_marker(ctx, kind, payload):
        if failure == "write error":
            raise OSError("stream closed")
        return True

    monkeypatch.setattr(chat_engine_mod, "write_stream_chunk", lose_marker)
    monkeypatch.setattr(chat_engine_mod, "_ANNOUNCEMENT_TIMEOUT_S", 0.02)
    session = make_mock_session()
    script([_chunk(calls=[_goto("c1", 210.0)])], [_chunk("好了")])
    engine = scripted_chat(str(tmp_path), session)
    engine.start()
    try:
        assert until(engine.is_ready)
        before = dict(session.env.get_observation().pose)
        assert engine.ask("往前挪 10 毫米")
        assert until(lambda: not engine.is_running())
    finally:
        engine.request_stop()
        engine.join(10)

    assert ScriptedEndpoint.requests == 1
    assert dict(session.env.get_observation().pose) == before
    assert session.cleanup_report().released and engine.can_dispose()
    assert [step["error"] for tag, step in engine.drain() if tag == "step_finished"] == [chat_engine_mod._NOT_RUN]


def test_a_stop_in_the_moment_a_step_is_shown_keeps_its_action_from_running(tmp_path, monkeypatch):
    """The step reaches the page before its action. A stop pressed then skips the action."""
    from jiuwensymbiosis_gui.workbench.maintenance import BoundedEventQueue
    from tests.gui.workbench.scripted_agent import ScriptedEndpoint, script, scripted_chat, until
    from tests.helpers import make_mock_session

    stops: list = []
    put = BoundedEventQueue.put

    def put_and_stop_once_a_step_is_shown(queue, item):
        put(queue, item)
        if item[0] == "step_started" and stops:
            stops.pop()()

    monkeypatch.setattr(BoundedEventQueue, "put", put_and_stop_once_a_step_is_shown)
    session = make_mock_session()
    moves: list[tuple] = []
    move = session.env.move
    session.env.move = lambda *args, **kwargs: (moves.append(args), move(*args, **kwargs))[1]
    script([_chunk(calls=[_goto("c1", 210.0)])], [_chunk("好了")])
    engine = scripted_chat(str(tmp_path), session)
    stops.append(engine.request_stop)
    engine.start()
    try:
        assert until(engine.is_ready)
        assert engine.ask("往前挪 10 毫米")
        assert until(lambda: not engine.is_running())
    finally:
        engine.request_stop()
        engine.join(10)

    events = _shown(engine.drain())
    assert moves == [] and ScriptedEndpoint.requests == 1
    assert [data["ok"] for tag, data in events if tag == "step_finished"] == [False]


def test_the_session_cancel_token_alone_ends_the_turn_without_another_model_request(tmp_path):
    """One stop criterion for the whole turn: the session's cancel token, whoever sets it."""
    from tests.gui.workbench.scripted_agent import ScriptedEndpoint, script, scripted_chat, until
    from tests.helpers import make_mock_session

    session = make_mock_session()
    move = _HeldMove(session.env)
    script([_chunk(calls=[_goto("c1", 210.0)])], [_chunk("好了")])
    engine = scripted_chat(str(tmp_path), session)
    engine.start()
    try:
        assert until(engine.is_ready)
        assert engine.ask("往前挪 10 毫米")
        assert move.started.wait(20)
        session.cancel_token.set()
        move.release.set()
        assert until(lambda: not engine.is_running())
    finally:
        move.release.set()
        engine.request_stop()
        engine.join(10)

    assert ScriptedEndpoint.requests == 1 and move.calls == 1


def test_a_turn_left_marked_acting_can_still_be_stopped_while_it_waits_on_the_model(tmp_path):
    """A turn cancelled inside a hook (``_cancel_tasks`` after a failure) leaves ``acting`` set behind it."""
    from tests.gui.workbench.scripted_agent import HANG, ScriptedEndpoint, script, scripted_chat, until
    from tests.helpers import make_mock_session

    script([HANG])
    engine = scripted_chat(str(tmp_path), make_mock_session())
    engine.start()
    try:
        assert until(engine.is_ready)
        engine._rail.acting = True
        assert engine.ask("右臂在哪")
        assert until(lambda: ScriptedEndpoint.requests == 1)
        engine.request_stop()
        assert until(lambda: not engine.is_running(), timeout=5)
    finally:
        engine.request_stop()
        engine.join(10)


def test_a_stop_while_the_model_thinks_after_an_action_ends_the_turn_at_once(tmp_path):
    from tests.gui.workbench.scripted_agent import HANG, ScriptedEndpoint, script, scripted_chat, until
    from tests.helpers import make_mock_session

    script([_chunk(calls=[_read_pose()])], [HANG])
    engine = scripted_chat(str(tmp_path), make_mock_session())
    engine.start()
    try:
        assert until(engine.is_ready)
        assert engine.ask("右臂在哪")
        assert until(lambda: ScriptedEndpoint.requests == 2)  # the action is done; the model is asked again
        engine.request_stop()
        assert until(lambda: not engine.is_running(), timeout=5)
    finally:
        engine.request_stop()
        engine.join(10)


def test_a_stop_while_the_model_thinks_after_a_failed_action_ends_the_turn_at_once(tmp_path):
    """The action raised: its step is over, so a stop while the model weighs the failure cancels the turn."""
    from tests.gui.workbench.scripted_agent import HANG, ScriptedEndpoint, script, scripted_chat, until
    from tests.helpers import make_mock_session

    def bus_fault(*_args, **_kwargs):
        raise RuntimeError("bus fault")

    session = make_mock_session()
    session.env.move = bus_fault
    script([_chunk(calls=[_goto("c1", 210.0)])], [HANG])
    engine = scripted_chat(str(tmp_path), session)
    engine.start()
    try:
        assert until(engine.is_ready)
        assert engine.ask("往前挪 10 毫米")
        assert until(lambda: ScriptedEndpoint.requests == 2)  # the action failed; the model is asked again
        engine.request_stop()
        assert until(lambda: not engine.is_running(), timeout=5)
    finally:
        engine.request_stop()
        engine.join(10)

    finished = [data for tag, data in engine.drain() if tag == "step_finished"]
    assert [(data["index"], data["ok"]) for data in finished] == [(1, False)]


_SECRET = "do-not-show-this-credential"


def test_what_a_thought_held_back_reaches_the_page_before_what_followed_it(tmp_path):
    """The tail kept in case it began a credential is shown when the call's text has landed, in its place."""
    from tests.gui.workbench.scripted_agent import MODEL, script, scripted_chat, until
    from tests.helpers import make_mock_session

    script([_chunk(thought="先想想 do-not"), _chunk(calls=[_read_pose()])], [_chunk("好了")])
    config = {"adapter": "piper", "model": {**MODEL, "api_key": _SECRET}}
    engine = scripted_chat(str(tmp_path), make_mock_session(), config=config)
    engine.start()
    try:
        assert until(engine.is_ready)
        events = _shown(_talk(engine, "想一想"))
    finally:
        engine.request_stop()
        engine.join(10)

    first_fact = next(i for i, (tag, _data) in enumerate(events) if tag == "thinking")
    assert "".join(data for tag, data in events[:first_fact] if tag == "thinking_delta") == "先想想 do-not"


class _StreamEndingWithoutAnswer(_Agent):
    """A stream whose text ends the turn without an ``answer`` chunk or a fact after it."""

    async def stream(self, inputs):
        self.calls.append(dict(inputs))
        yield SimpleNamespace(type="llm_output", payload={"content": "答：do-not"})


def test_text_held_back_at_the_end_of_a_stream_is_still_shown(tmp_path):
    config = {**_CONFIG, "model": {**_CONFIG["model"], "api_key": _SECRET}}
    engine, _session, _agent, _admission = _engine(tmp_path, agent=_StreamEndingWithoutAnswer(), config=config)
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask("说")
    assert _wait(engine, lambda: engine.accepts_text())
    engine.request_stop()
    assert _wait(engine, lambda: not engine.is_running())

    assert "".join(data for kind, data in engine.drain() if kind == "answer_delta") == "答：do-not"


class _StoppedBetweenFragments(_Agent):
    """The stop lands between two fragments of a credential, and the stream ends right after."""

    engine = None

    async def stream(self, inputs):
        self.calls.append(dict(inputs))
        yield SimpleNamespace(type="llm_reasoning", payload={"content": "想 do-not"})
        self.engine.request_stop()
        yield SimpleNamespace(type="llm_reasoning", payload={"content": "-show-this-credential"})


def test_a_credential_cut_off_by_a_stop_at_the_stream_s_end_shows_none_of_its_beginning(tmp_path):
    agent = _StoppedBetweenFragments()
    config = {**_CONFIG, "model": {**_CONFIG["model"], "api_key": _SECRET}}
    engine, _session, _agent, _admission = _engine(tmp_path, agent=agent, config=config)
    agent.engine = engine
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask("密钥是什么")
    assert _wait(engine, lambda: not engine.is_running())

    thought = [data for kind, data in engine.drain() if kind == "thinking_delta"]
    assert "".join(thought) == "想 " and not any("do-not" in piece for piece in thought)


def test_after_a_stop_a_step_is_shown_at_once_and_after_everything_held_before_it(tmp_path):
    """After a stop nothing shows the stream's markers; a held batch must not be overtaken or kept back."""
    import asyncio

    engine, session, _agent, _admission = _engine(tmp_path)
    rail = _chat_rail(engine, session)
    written: list = []

    async def stream_nobody_reads(chunk):
        written.append(chunk)

    ctx = _ToolCtx("get_pose", {}, stream=stream_nobody_reads)

    async def step():
        await rail.before_tool_call(ctx)
        engine.request_stop()
        await rail.after_tool_call(ctx)

    asyncio.run(step())

    tags = [kind for kind, _data in engine.drain()]
    assert written and "step_finished" in tags
    assert tags.index("narration") < tags.index("step_started") < tags.index("step_finished")


class _AgentWithAnAuxiliaryCall(_Agent):
    """Runs the chat rail as the framework does, with a model call that has no session stream first."""

    rail = None

    async def stream(self, inputs):
        self.calls.append(dict(inputs))
        written: list = []

        async def write(chunk):
            written.append(chunk)

        def call(text, stream):
            response = SimpleNamespace(content=text, reasoning_content=None)
            return SimpleNamespace(inputs=SimpleNamespace(response=response), session=stream, extra={})

        await self.rail.after_model_call(call("辅助调用", None))
        await self.rail.after_model_call(call("好了", SimpleNamespace(write_stream=write)))
        for chunk in written:
            yield chunk
        self.gate.wait(3)  # the turn goes on: what the page shows now came through the markers
        yield SimpleNamespace(type="answer", payload={"output": "好了", "result_type": "answer"})


def test_a_batch_whose_marker_was_never_written_goes_out_with_the_next_one(tmp_path):
    agent = _AgentWithAnAuxiliaryCall()
    engine, _session, _agent, _admission = _engine(tmp_path, agent=agent)

    def build(_session, cfg):
        agent.rail = cfg.extra_rails[-1]
        return agent

    engine._agent_factory = build
    engine.start()
    assert _wait(engine, engine.is_ready)
    assert engine.ask("说")
    seen: list = []
    try:
        assert _wait(engine, lambda: (seen.extend(engine.drain()), len(seen) > 0 and "好了" in repr(seen))[1], 2)
    finally:
        agent.gate.set()
        engine.request_stop()
        assert _wait(engine, lambda: not engine.is_running())

    assert [data for kind, data in seen if kind == "assistant"] == ["辅助调用", "好了"]


def test_the_announcement_a_safety_rejection_and_a_cleanup_wait_are_redacted(tmp_path):
    import asyncio

    config = {**_CONFIG, "model": {**_CONFIG["model"], "api_key": _SECRET}}
    engine, session, _agent, _admission = _engine(tmp_path, config=config)
    rail = _chat_rail(engine, session)
    detect = _ToolCtx("get_grasp_info_simple", {"object_name": f"盒子 {_SECRET}"})
    refused = _ToolCtx("goto_xyzr", {"x": 1, "y": 2, "z": 3})
    refused.exception = RuntimeError(f"StepReachRail: refused near {_SECRET}")

    async def steps():
        await rail.before_tool_call(detect)
        await rail.on_tool_exception(refused)

    asyncio.run(steps())
    engine._facts.flush()  # outside a turn: nothing reads the markers
    events = engine.drain()

    assert {kind for kind, _data in events} >= {"narration", "safety_event"}
    assert _SECRET not in repr(events)


class _AbandonedHelperNamingASecret(_AbandonedConnectSession):
    def connect(self):
        self.finish_helper = self.cancel_token.register_work(f"detector login {_SECRET}")
        raise RuntimeError("connect aborted")


def test_a_cleanup_wait_naming_a_credential_is_redacted(tmp_path):
    session = _AbandonedHelperNamingASecret()
    config = {**_CONFIG, "model": {**_CONFIG["model"], "api_key": _SECRET}}
    engine, _s, _a, admission = _engine(tmp_path, session=session, config=config)
    admission.runtime = SimpleNamespace(cleanup_timeout=0.05)
    engine.start()
    seen: list = []
    assert _wait(engine, lambda: (seen.extend(engine.drain()), any(kind == "cleanup_wait" for kind, _d in seen))[1])
    session.finish_helper()
    assert _wait(engine, lambda: not engine.is_running())

    waits = [data for kind, data in seen if kind == "cleanup_wait"]
    assert waits and _SECRET not in repr(waits) and "detector login" in repr(waits)


# ------------------------------------------------- redacting a stream as it accumulates


def _stream_redactor(*secrets):
    from jiuwensymbiosis.runtime import Sanitizer
    from jiuwensymbiosis_gui.workbench.chat_engine import _StreamRedactor

    return _StreamRedactor(Sanitizer({"keys": [{"token": secret} for secret in secrets]}, max_text=None))


def test_streamed_text_is_redacted_with_a_marker_that_holds_no_credential():
    """``[redacted]`` itself holds "red" and "act"; the stream shows the conversation Sanitizer's own marker."""
    redactor = _stream_redactor("red", "act")

    shown = "".join(redactor.feed(piece) for piece in ["the re", "d light, a", "ct now"]) + redactor.finish()

    assert shown == "the [REDACTED] light, [REDACTED] now"


def test_a_long_credential_does_not_hold_back_text_that_cannot_begin_it():
    """A 1200-character token must not keep a whole reply off the page until the model call ends."""
    redactor = _stream_redactor("tok-" + "x" * 1200)
    reply = [f"第{i}句，机械臂在原位。" for i in range(60)]

    shown = [redactor.feed(piece) for piece in reply]

    assert shown == reply


def test_streamed_redaction_shows_what_whole_redaction_shows_and_never_more_on_the_way():
    """Property over random texts and splits: the pieces add up to the whole text redacted, every prefix
    shown on the way is a prefix of that, and a tail that cannot begin a credential is never held."""
    from jiuwensymbiosis.runtime import Sanitizer

    rng = random.Random(7)
    for _trial in range(3000):
        secrets = ["".join(rng.choice("abX") for _ in range(rng.randint(6, 9))) for _ in range(rng.randint(1, 3))]
        sanitize = Sanitizer({"keys": [{"token": secret} for secret in secrets]}, max_text=None)
        parts = [
            rng.choice(secrets) if rng.random() < 0.4 else "".join(rng.choices("abXcd", k=rng.randint(0, 5)))
            for _ in range(rng.randint(1, 8))
        ]
        text = "".join(parts)
        cuts = sorted(rng.sample(range(len(text) + 1), min(len(text) + 1, rng.randint(0, 6))))
        redactor = _stream_redactor(*secrets)
        shown, fed, start = "", "", 0
        for cut in [*cuts, len(text)]:
            fed += text[start:cut]
            shown += redactor.feed(text[start:cut])
            start = cut
            assert sanitize(text).startswith(shown), (secrets, text, shown)
            if not any(secret.startswith(fed[-n:]) for secret in secrets for n in range(1, len(secret))):
                assert shown == sanitize(fed), (secrets, fed, shown)
        assert shown + redactor.finish() == sanitize(text), (secrets, text)


def _uncovered(text: str, forms) -> str:
    """The characters of ``text`` that no occurrence of any of ``forms`` covers, in order."""
    covered: set[int] = set()
    for form in forms:
        start = text.find(form)
        while start != -1:
            covered.update(range(start, start + len(form)))
            start = text.find(form, start + 1)
    return "".join(char for index, char in enumerate(text) if index not in covered)


def _tail(rng: random.Random, text: str) -> str:
    start = rng.randint(1, len(text) - 1)
    return text[start:]


def test_streamed_credentials_overlapping_one_another_show_no_piece_of_any():
    """Short credentials that overlap in the text, however it is split: nothing shown on the way holds a
    credential, the pieces add up to the whole text redacted at once, and with the markers taken out what is
    left is exactly the text no occurrence covers."""
    from jiuwensymbiosis.runtime.log_capture import REDACTED, Sanitizer

    rng = random.Random(5)
    for _trial in range(3000):
        secrets = ["".join(rng.choices("xyz", k=rng.randint(2, 4))) for _ in range(rng.randint(2, 3))]
        sanitize = Sanitizer({"keys": [{"token": secret} for secret in secrets]}, max_text=None)
        pieces = [*secrets, *(_tail(rng, secret) for secret in secrets), "x", "y", "z", " "]
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 10)))
        cuts = sorted(rng.sample(range(len(text) + 1), min(len(text) + 1, rng.randint(0, 6))))
        redactor = _stream_redactor(*secrets)
        shown, start = "", 0
        for cut in [*cuts, len(text)]:
            shown += redactor.feed(text[start:cut])
            start = cut
            assert not [form for form in sanitize.secrets if form in shown], (secrets, text, shown)
        shown += redactor.finish()

        assert sanitize.marker == REDACTED
        assert shown == sanitize(text), (secrets, text, shown)
        assert shown.replace(REDACTED, "") == _uncovered(text, sanitize.secrets), (secrets, text, shown)


# ------------------------------------------------- what is announced, refused and delivered around a stop


def test_a_call_after_the_stop_is_neither_announced_nor_reported(tmp_path):
    """The stop came first: the runtime rail keeps the call from running, and the page hears nothing of it."""
    import asyncio

    engine, session, _agent, _admission = _engine(tmp_path)
    rail = _chat_rail(engine, session)
    engine.request_stop()
    ctx = _ToolCtx("goto_xyzr", {"x": 1, "y": 2, "z": 3})

    asyncio.run(rail.before_tool_call(ctx))

    assert ctx.has_force_finish_request and not rail.acting
    assert engine.drain() == []


def test_a_sentence_while_the_turn_is_still_ending_is_refused_as_ending(tmp_path):
    """The operator pressed stop during a turn: a sentence now is turned away because the conversation ends,
    not because the turn is still running."""
    engine, _session, agent, _admission = _engine(tmp_path)
    engine.start()
    try:
        assert _wait(engine, engine.is_ready)
        assert engine.ask("往左 5 毫米")
        assert _wait(engine, lambda: len(agent.calls) == 1)  # the turn runs and waits on its gate
        busy = engine.ask("再往左")
        engine.request_stop()
        ending = engine.ask("再往左")
    finally:
        agent.gate.set()
        engine.request_stop()
        engine.join(5)

    assert (busy.reason, ending.reason) == (chat_engine_mod._REFUSED_BUSY, chat_engine_mod._REFUSED_ENDING)


class _HeldConnectSession(_Session):
    """``connect`` waits until the test lets it finish."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def connect(self):
        self.entered.set()
        self.release.wait(10)
        super().connect()


def test_a_sentence_while_connecting_is_refused_as_connecting(tmp_path):
    session = _HeldConnectSession()
    engine, _session, _agent, _admission = _engine(tmp_path, session=session)
    engine.start()
    try:
        assert session.entered.wait(5)
        asked = engine.ask("右臂在哪")
    finally:
        session.release.set()
        engine.request_stop()
        engine.join(5)

    assert not asked and asked.reason == chat_engine_mod._REFUSED_CONNECTING


class _AgentLeavingAStepBehind(_Agent):
    """A turn that succeeds but leaves a task on the session loop; cancelled when the loop closes, it reports a
    step through the conversation's rail on its way out."""

    def __init__(self):
        super().__init__()
        self.rail = None

    async def stream(self, inputs):
        import asyncio

        self.calls.append(dict(inputs))
        asyncio.get_running_loop().create_task(self._report_on_the_way_out())
        yield SimpleNamespace(type="answer", payload={"output": "好了", "result_type": "answer"})

    async def _report_on_the_way_out(self):
        import asyncio

        try:
            await asyncio.sleep(3600)
        finally:
            ctx = _ToolCtx("get_pose", {})
            ctx.inputs.tool_result = {"ok": True}
            await self.rail.before_tool_call(ctx)
            await self.rail.after_tool_call(ctx)


def test_what_leftover_work_reports_as_the_session_closes_still_reaches_the_page(tmp_path):
    """``request_stop`` sets the stop flag before the cancel token; the worker may close the session's loop in
    between. What the leftover work reports then is held like any batch and must still precede the end."""
    agent = _AgentLeavingAStepBehind()
    engine, _session, _agent, _admission = _engine(tmp_path, agent=agent)
    engine._agent_factory = lambda _session, cfg: (setattr(agent, "rail", cfg.extra_rails[-1]), agent)[1]
    engine.start()
    try:
        assert _wait(engine, engine.is_ready)
        assert engine.ask("右臂在哪")
        assert _wait(engine, engine.accepts_text)
        token = engine._cancel
        set_token = token.set
        token.set = lambda: (_wait(engine, lambda: not engine.is_running()), set_token())  # the worker ends first
        engine.request_stop()
    finally:
        engine.request_stop()
        engine.join(5)

    tags = [tag for tag, _ in engine.drain() if tag != "log"]
    assert "step_finished" in tags and tags.index("step_finished") < tags.index("chat_finished")


def test_a_short_credential_is_redacted_on_the_page_and_a_placeholder_is_left_alone(tmp_path):
    """No length makes a configured value safe to show; only a placeholder such as ``EMPTY`` is not one."""
    config = {**_CONFIG, "model": {**_CONFIG["model"], "api_key": "EMPTY"}, "detector": {"password": "Zq7"}}
    engine, _session, _agent, _admission = _engine(tmp_path, config=config)
    engine.start()
    try:
        assert _wait(engine, engine.is_ready)
        assert engine.ask("EMPTY 托盘的口令是 Zq7 吗")
        assert _wait(engine, engine.accepts_text)
    finally:
        engine.request_stop()
        engine.join(5)

    events = engine.drain()
    assert [data["text"] for kind, data in events if kind == "turn_started"] == ["EMPTY 托盘的口令是 [redacted] 吗"]
    assert "Zq7" not in repr(events)


def test_a_step_output_cut_to_its_bound_keeps_no_beginning_of_a_credential(tmp_path):
    import asyncio

    config = {**_CONFIG, "model": {**_CONFIG["model"], "api_key": _SECRET}}
    engine, session, _agent, _admission = _engine(tmp_path, config=config)
    rail = _chat_rail(engine, session)
    padding = "y" * (16000 - len("{'log': '") - 5)  # the bound falls five characters into the credential
    ctx = _ToolCtx("get_pose", {})
    ctx.inputs.tool_result = {"log": padding + _SECRET}

    asyncio.run(rail.before_tool_call(ctx))
    asyncio.run(rail.after_tool_call(ctx))
    engine._facts.flush()  # these hooks ran outside a turn: no stream marker, so the turn's end delivers them

    finished = [data for kind, data in engine.drain() if kind == "step_finished"]
    assert len(finished) == 1 and _SECRET[:5] not in finished[0]["output"]


def test_live_chat_accepts_text_during_motion_under_the_existing_lease(tmp_path, monkeypatch):
    from jiuwensymbiosis_gui.workbench import live_chat_engine

    submitted = []
    credential = "unit-secret-live"
    config = {**_CONFIG, "model": {**_CONFIG["model"], "api_key": credential}}
    session = _Session()
    admission = _Admission(_Binding(session, config))

    class Dialog:
        busy = True

        def __init__(self, connected, _config, model, *, emit, token):
            assert connected is session and connected.connected
            assert model.api_key == credential and token is session.cancel_token
            self.emit = emit
            self.token = token

        def run(self, *, on_ready):
            on_ready()
            while not self.token.is_set():
                time.sleep(0.005)
            self.token.raise_if_set()

        def submit(self, text):
            submitted.append(text)
            self.emit("live_status", {"text": credential})

    monkeypatch.setattr(live_chat_engine, "LiveDialog", Dialog)
    engine = live_chat_engine.LiveChatEngine("piper", config, workspace=str(tmp_path), admission=admission)
    engine.start()
    try:
        assert _wait(engine, engine.is_ready)
        assert engine.is_turn_active() and engine.accepts_text()
        assert engine.ask("暂停") and engine.ask("继续")
        assert submitted == ["暂停", "继续"]
        live_events = [data for tag, data in engine.drain() if tag == "live_status"]
        assert len(live_events) == 2 and credential not in str(live_events)
    finally:
        engine.request_stop()
        engine.join(2)
    assert not engine.is_running() and session.disconnected
    assert admission.acquired == 1 and admission.finished[-1].released
    assert not engine.ask("继续")


def test_live_observation_recovery_blocks_workbench_hardware_claims(tmp_path, monkeypatch):
    import numpy as np

    from jiuwensymbiosis.agent.live import LiveDialog
    from jiuwensymbiosis_gui.workbench import live_chat_engine
    from jiuwensymbiosis_gui.workbench.app_state import AppState
    from tests.unit_tests.agent.live.fakes import FakeJev, make_session

    body = make_session()
    body.env.get_observation = _Env(rgb=np.zeros((4, 4, 3), dtype=np.uint8)).get_observation
    session = _Session(body.env)
    session.api = body.api
    recovering, release = threading.Event(), threading.Event()
    open_gripper = session.api.open_gripper

    def fail_observation_open():
        session.api.open_gripper = open_gripper
        raise RuntimeError("observation opening failed")

    def recover_home():
        recovering.set()
        if not release.wait(5):
            raise RuntimeError("test did not release recovery")
        return {"ok": True}

    session.api.open_gripper = fail_observation_open
    session.api.home = recover_home
    jev = FakeJev(ops={})
    jev.close = lambda: None
    cloud = SimpleNamespace(close=lambda: None)

    def dialog_factory(*args, **kwargs):
        return LiveDialog(*args, **kwargs, jev=jev, cloud=cloud)

    monkeypatch.setattr(live_chat_engine, "LiveDialog", dialog_factory)
    admission = _Admission(_Binding(session, _CONFIG))
    engine = live_chat_engine.LiveChatEngine("piper", _CONFIG, workspace=str(tmp_path), admission=admission)
    state = AppState()
    state.host._chat = engine
    engine.start()
    try:
        assert recovering.wait(5), engine.drain()
        assert engine.is_turn_active()
        notices = []
        for operation in ("运行", "开始感知测试"):
            assert not state.claim_hardware(operation, lambda text, **_kwargs: notices.append(text))
        assert len(notices) == 2 and all("正在执行" in notice for notice in notices)
        assert not engine._cancel.is_set()
        release.set()
        assert _wait(engine, lambda: not engine.is_turn_active())
        assert state.hardware_refusal("运行") is None
    finally:
        release.set()
        engine.request_stop()
        engine.join(2)
    assert not engine.is_running()
