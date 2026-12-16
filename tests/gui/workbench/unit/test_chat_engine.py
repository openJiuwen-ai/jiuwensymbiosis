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
