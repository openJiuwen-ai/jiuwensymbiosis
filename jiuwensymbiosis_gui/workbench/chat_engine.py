# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""ChatEngine — one conversation session: connect once, run many turns, disconnect.

The only difference from a task run, and it determines the whole shape: a run is
"connect → do one thing → disconnect", a conversation is "connect → do many things
→ disconnect". The robot therefore stays connected for the whole session and one
agent instance stays alive.

Why it must stay connected instead of reconnecting per turn:

- A body whose ``home_use_init_pose`` is set (both live bodies on site) treats the
  pose at the *moment of connection* as home. Reconnecting every turn would re-pin
  home to wherever the arm stopped last turn, while ``home()`` is the fallback for
  many actions. Connect once and home stays the position the operator set up.
- Multi-turn memory lives on the agent instance: one ``conversation_id`` hits the
  same ``ModelContext`` in openjiuwen's context pool, which is what makes "it" or
  "raise it another 5mm" mean something. Destroy the agent and it is all gone.

Threading follows the other workbench engines: one background thread runs the whole
session, the UI pushes text through ``ask`` and pulls events through ``drain``, and
only those two queues cross threads. The session holds a Runtime maintenance lease
for its entire duration, so it owns the hardware from start to stop — the same door
the task runner uses.

**One way out, and it always gets out.** ``request_stop`` ends the whole
conversation, not just the current turn: stopping goes through the session-level
``CancelToken``. A per-turn token would let a cancelled turn's thread keep driving
the arm while ``disconnect`` — holding a newer token — fails to find it and tears
the transport down underneath it, two threads on one piece of hardware. One token
per session means stop = end conversation = release hardware, the same act as
"停止" on the run page.

Each turn's agent loop runs on **one** event loop for the whole session, not one
``asyncio.run`` per turn: the agent's internal asyncio primitives bind to the loop
of their first await, and a fresh loop blows up on turn two with "bound to a
different event loop".

Event tags: ``chat_started`` / ``check`` / ``chat_ready`` / ``turn_started`` /
``thinking_delta`` / ``thinking`` / ``answer_delta`` / ``assistant`` /
``step_started`` / ``step_finished`` / ``frame`` / ``step_frame`` / ``narration`` /
``safety_event`` / ``log`` / ``turn_finished`` / ``chat_finished``. The ``*_delta``
events are fragments the model is emitting right now; ``thinking`` / ``assistant``
are the same passage landed whole — process vs. final text.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import queue
import traceback
import uuid
from collections import deque
from dataclasses import asdict
from threading import Thread
from typing import Any

from jiuwensymbiosis.agent import CHAT_PROMPT_TEMPLATE, ModelSpec, RobotAgentConfig, build_robot_agent
from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.lifecycle import CleanupReport, HardwareCleanupError
from jiuwensymbiosis.errors import error_code
from jiuwensymbiosis.rails.step_reach import StepReachRail
from jiuwensymbiosis.runtime.events import TaskEventRail
from jiuwensymbiosis.runtime.session_cleanup import settle_deferred, settle_session, with_cleanup_errors
from jiuwensymbiosis.runtime.worker import Sanitizer
from jiuwensymbiosis.utils.logging import get_logger
from jiuwensymbiosis_gui.workbench import imaging
from jiuwensymbiosis_gui.workbench.diagnostics import Diagnosis, diagnose
from jiuwensymbiosis_gui.workbench.humanize import friendly_label, narration
from jiuwensymbiosis_gui.workbench.maintenance import (
    BoundedEventQueue,
    MaintenanceOwner,
    cleanup_report_message,
    finish_admission,
)
from jiuwensymbiosis_gui.workbench.run_engine import execution_config

logger = get_logger(__name__)

__all__ = ["ChatEngine"]

# Inbox poll period. Far below human reaction, so a sent sentence is picked up at once.
_INBOX_POLL_S = 0.05
# How long to wait for the worker to wind down when ending the conversation. The caller
# is the UI thread, so a long wait freezes the whole page; keep it in the same range as
# the tools page. An idle conversation sits in a 50ms poll, so after the stop request
# only one disconnect remains. Timing out returns False honestly rather than parking
# the event loop on it.
_SHUTDOWN_JOIN_S = 6.0
# Text-log capture shared with the runtime worker: same bound, same redaction habit.
_LOG_TAIL_LINES = 400


class _ChatEmitter:
    """Persist-free event sink shaped like the runtime's ``EventEmitter``.

    ``TaskEventRail`` expects ``step_started`` / ``step_finished`` / ``frame`` /
    ``step_frame`` / ``safety_event``; a conversation adds the per-call prose
    (``assistant_text`` and the ``*_delta`` fragments) that a task run folds into a
    step instead of showing as its own message.
    """

    def __init__(self, engine: ChatEngine) -> None:
        self._engine = engine

    # ------------------------------------------------- TaskEventRail emitter interface
    def step_started(self, data: dict) -> None:
        info = dict(data)
        info["label"] = friendly_label(info.get("tool", ""), info.get("params", {}))
        self._engine.events.put(("step_started", info))

    def step_finished(self, data: dict) -> None:
        info = dict(data)
        info["label"] = friendly_label(info.get("tool", ""), info.get("params", {}))
        self._engine.events.put(("step_finished", info))

    def frame(self, rgb: Any) -> None:
        try:
            uri = imaging.to_data_uri(rgb)
        except Exception as exc:  # a bad frame must not interrupt the conversation
            logger.debug("chat frame encode failed: %s", exc)
            return
        self._engine.events.put(("frame", uri))

    def step_frame(self, index: int, rgb: Any) -> None:
        """Pin a step's own picture (the detection overlay) to that step, not the live view."""
        try:
            uri = imaging.to_data_uri(rgb)
        except Exception as exc:  # a bad frame must not interrupt the conversation
            logger.debug("chat step frame encode failed: %s", exc)
            return
        self._engine.events.put(("step_frame", {"index": int(index), "uri": uri}))

    def safety_event(self, data: dict) -> None:
        self._engine.events.put(("safety_event", dict(data)))

    # ---------------------------------------------------------------- chat-only
    def assistant_text(self, text: str, reasoning: str) -> None:
        """One LLM reply's prose and thought; either may be empty (tool-only turns)."""
        if reasoning:
            self._engine.events.put(("thinking", reasoning))
        if text:
            self._engine.events.put(("assistant", text))

    def narration(self, text: str) -> None:
        self._engine.events.put(("narration", text))


class _ChatRail(TaskEventRail):
    """``TaskEventRail`` plus the per-call prose a conversation shows as a message.

    The step/frame/safety behaviour is inherited unchanged — including the
    ActionSpec-driven decision of which actions deserve a frame, which is why this
    subclasses the runtime rail instead of re-implementing the workbench bridge.
    """

    async def after_model_call(self, ctx: Any) -> None:
        """Capture this call's prose and thought, then forward both to the view."""
        await super().after_model_call(ctx)
        response = getattr(getattr(ctx, "inputs", None), "response", None)
        reasoning = getattr(response, "reasoning_content", None)
        sink = getattr(self.emitter, "assistant_text", None)
        if callable(sink):
            sink(self._turn_text, reasoning.strip() if isinstance(reasoning, str) else "")

    async def before_tool_call(self, ctx: Any) -> None:
        """Announce the step in plain language, then let the runtime rail emit the fact.

        The narration is emitted only when the step will actually run: a higher-priority
        rail (``SafetyRail`` at 50, ``StepReachRail`` at 40) may reject the call first, and
        announcing "正在移动机械臂…" for a step that was refused would be a lie on the
        operator's main status line.
        """
        if self.should_stop is not None and self.should_stop():
            await super().before_tool_call(ctx)
            return
        inputs = getattr(ctx, "inputs", None)
        name = getattr(inputs, "tool_name", "") or ""
        sink = getattr(self.emitter, "narration", None)
        if callable(sink):
            sink(narration(name, getattr(inputs, "tool_args", None)))
        await super().before_tool_call(ctx)

    async def on_tool_exception(self, ctx: Any) -> None:
        """Report the failed step, and surface the conversation's reach-cap rejections as safety facts."""
        await super().on_tool_exception(ctx)
        error = str(getattr(ctx, "exception", "") or "")
        if "StepReachRail" in error:
            self.emitter.safety_event({"rail": "StepReachRail", "kind": "reject", "detail": error})


class _EventLogHandler(logging.Handler):
    """Queue ``jiuwensymbiosis`` records for the view and keep a tail for diagnosis."""

    def __init__(self, events: BoundedEventQueue, sanitize: Sanitizer, level: int = logging.INFO) -> None:
        super().__init__(level)
        self._events = events
        self._sanitize = sanitize
        self._buffer: deque[str] = deque(maxlen=_LOG_TAIL_LINES)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            if record.exc_info:
                # Carry the traceback: without it a diagnosis only ever sees the message
                # and failures collapse into bare "KeyError('object')" noise.
                msg = f"{msg}\n{''.join(traceback.format_exception(*record.exc_info)).rstrip()}"
            msg = str(self._sanitize(msg))  # configured credentials never reach the page
            self._buffer.append(f"{record.levelname} {record.name}: {msg}")
            self._events.put(("log", {"level": record.levelname, "name": record.name, "msg": msg}))
        except Exception:  # a handler must never re-enter logging (it would recurse)
            self.handleError(record)

    def log_tail(self) -> str:
        """Recent records as text, for ``diagnose`` to read precisely."""
        return "\n".join(self._buffer)


class ChatEngine:
    """One conversation session's background thread, event queue and rail emitter."""

    def __init__(
        self,
        body_key: str,
        config_data: dict[str, Any],
        *,
        workspace: str,
        config_source: Any = None,
        model_spec: ModelSpec | None = None,
        admission: MaintenanceOwner | None = None,
        disable_vision: bool = False,
    ) -> None:
        """Record this conversation's body, config and workspace; the thread starts in :meth:`start`."""
        self._body_key = body_key
        self._config_data = copy.deepcopy(config_data)
        self._disable_vision = disable_vision
        self._workspace = workspace
        self._config_source = config_source
        self._model_spec = copy.deepcopy(model_spec)
        self._admission = admission
        self._sanitize = self._sanitizer()  # configured credentials never reach the page
        self.events: BoundedEventQueue = BoundedEventQueue()
        self._inbox: queue.Queue[str] = queue.Queue()
        self._thread: Thread | None = None
        self._stop = False
        self._turn_active = False
        self._ready = False
        # Session-scoped (not per-turn) — see "One way out" in the module docstring.
        self._cancel = CancelToken()
        # One id for the whole conversation: the context pool keys history off it.
        self._conversation_id = f"chat-{uuid.uuid4().hex[:8]}"
        self._current_check: tuple[str, str] | None = None
        self._binding: Any = None
        self._lease: Any = None
        # Seams for tests: production resolves these from the modules above.
        self._session_factory: Any = None
        self._agent_factory: Any = None
        # How the session ended. Preflight failures write it on the spot; ``_run``'s
        # finally is the only place that emits ``chat_finished``, so the view switches
        # back to "not running" exactly once.
        self._outcome: dict[str, Any] | None = None

    @property
    def body_key(self) -> str:
        """The body this conversation drives."""
        return self._body_key

    @property
    def conversation_id(self) -> str:
        """This conversation's id (trace filenames and the context pool both key off it)."""
        return self._conversation_id

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        """Start the worker: admit hardware → connect → build the agent → wait for text."""
        if self.is_running():
            return
        if self._lease is not None:
            self.events.put(("chat_finished", {"ok": False, "error": "上次对话的硬件释放未确认，资源仍被保留。"}))
            return
        self._stop = False
        self._outcome = None
        self._thread = Thread(target=self._run, name="jiuwen-gui-chat", daemon=True)
        self._thread.start()

    def ask(self, text: str) -> bool:
        """Send one sentence; refuse when the session is not ready or a turn is still running."""
        if not text.strip() or not self._ready or self._turn_active or self._stop:
            return False
        self._inbox.put(text)
        return True

    def stop(self) -> None:
        """Application-host shutdown hook (``AppHost.close``): the same as :meth:`request_stop`."""
        self.request_stop()

    def request_stop(self) -> None:
        """End the whole conversation and release the hardware; the live turn aborts at its next checkpoint."""
        self._stop = True
        self._cancel.set()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def is_ready(self) -> bool:
        """Connected and accepting text."""
        return self._ready and not self._stop

    def is_turn_active(self) -> bool:
        """Whether a turn is in flight (the arm may be moving)."""
        return self._turn_active

    def can_dispose(self) -> bool:
        """Host ownership ends only after worker exit and confirmed release."""
        return not self.is_running() and (self._lease is None or self._lease.released)

    def join(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None and getattr(thread, "ident", None) is not None:
            thread.join(timeout)

    def shutdown(self, *, wait: bool = True) -> bool:
        """End the conversation and release the hardware; returns whether it actually let go.

        ``wait=False`` only requests the stop, so the worker has not finished winding down
        and this normally answers ``False`` — the same contract as the tools page.
        """
        if not self.is_running():
            return self._lease is None or self._lease.released
        self.request_stop()
        if not wait:
            return False
        self.join(timeout=_SHUTDOWN_JOIN_S)
        return self.can_dispose()

    def drain(self) -> list[tuple[str, Any]]:
        """Non-blocking drain of every queued event, for the view's ``ui.timer``."""
        events: list[tuple[str, Any]] = []
        while True:
            try:
                events.append(self.events.get_nowait())
            except queue.Empty:
                return events

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        """The whole session: admit → connect → build agent → serve turns → disconnect."""
        log = get_logger("jiuwensymbiosis")
        handler = _EventLogHandler(self.events, self._sanitize)
        log.addHandler(handler)
        session = None
        hardware_error: HardwareCleanupError | None = None
        try:
            self.events.put(("chat_started", {"body": self._body_key, "conversation_id": self._conversation_id}))
            agent_cfg = self._build_agent_config()
            # Apply logging before connecting: connect itself logs (sidecar startup, device
            # opens) and those lines are exactly what a failed connection needs.
            handler.setLevel(agent_cfg.logging.level.upper())
            agent_cfg.logging.configure()
            self._check_begin("connect", "连接本体")
            # Bound before connect: a failed or cancelled connect still leaves the session's own
            # cleanup evidence (and its abandoned connect helper) to the release decision below.
            session = self._open_session(agent_cfg)
            session.connect()
            self._cancel.raise_if_set()  # a stop during connect must not build the agent and go ready
            self._check_ok()
            sensor_failure = self._check_sensors(session, handler)
            if sensor_failure is not None:
                self._fail_preflight(sensor_failure, handler)
                return
            self._serve(session, agent_cfg)
        except RunCancelled:
            logger.info("对话已由用户停止")
        except HardwareCleanupError as exc:
            # Session construction/connect can fail before a usable session exists, so the
            # rollback failure becomes lease evidence rather than a lost traceback.
            logger.exception("对话会话硬件清理未确认")
            hardware_error = exc
            self._check_fail_current()
            self._outcome = {
                "ok": False,
                "error": self._sanitize(str(exc)),
                "error_code": error_code(exc),
                "log_tail": handler.log_tail(),
            }
        except Exception as exc:
            logger.exception("对话会话失败")
            self._check_fail_current()
            self._outcome = {
                "ok": False,
                "error": self._sanitize(f"{type(exc).__name__}: {exc}"),
                "error_code": error_code(exc),
                "log_tail": handler.log_tail(),
            }
        finally:
            self._ready = False
            self._turn_active = False
            errors = (f"hardware cleanup unconfirmed: {hardware_error}",) if hardware_error is not None else ()
            try:
                report = self._settle(session, errors)
                released, report = self._finish_admission(report)
                if not released and report.pending_work:
                    # A helper (an abandoned connect, an inference call) is still running: keep the
                    # lease, wait for it to return, then disconnect and account again.
                    logger.warning("等待进行中的硬件调用结束后再断开: %s", ", ".join(report.pending_work))
                    report = self._settle(session, errors, deferred=True)
                    released, report = self._finish_admission(report)
            finally:
                log.removeHandler(handler)
            if hardware_error is not None:
                self._outcome = {
                    "ok": False,
                    "error": self._sanitize(str(hardware_error)),
                    "error_code": error_code(hardware_error),
                    "log_tail": handler.log_tail(),
                }
            self._events_finished(released, report)

    def _events_finished(self, released: bool, report: CleanupReport) -> None:
        """Publish the single terminal event, carrying cleanup uncertainty when there is any."""
        outcome = dict(self._outcome or {"ok": True})
        if not released:
            outcome["ok"] = False
            outcome.setdefault("error", cleanup_report_message(report))
            outcome["cleanup_blocked"] = True
        self.events.put(("chat_finished", outcome))

    def _serve(self, session: Any, agent_cfg: RobotAgentConfig) -> None:
        """While connected: build the agent, then take one sentence at a time.

        One event loop for the whole session — the agent's asyncio primitives bind to
        the loop of their first await, and a new loop each turn fails on turn two.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            self._serve_rails(session, agent_cfg)
            agent = self._build_agent(session, agent_cfg)
            self._ready = True
            self.events.put(("chat_ready", {"body": self._body_key}))
            while not self._stop:
                try:
                    text = self._inbox.get(timeout=_INBOX_POLL_S)
                except queue.Empty:
                    continue
                self._turn(loop, agent, text)
        finally:
            self._ready = False
            asyncio.set_event_loop(None)
            loop.close()

    def _turn(self, loop: asyncio.AbstractEventLoop, agent: Any, text: str) -> None:
        """Run one turn; tool calls, thoughts and prose stream out through the rail."""
        self._turn_active = True
        self.events.put(("turn_started", {"text": text}))
        try:
            result = loop.run_until_complete(self._drive(agent, text))
        except RunCancelled:
            self.events.put(("turn_finished", {"ok": True, "stopped": True}))
            raise
        except Exception as exc:
            logger.exception("对话轮次失败")
            self.events.put(
                (
                    "turn_finished",
                    {
                        "ok": False,
                        "error": self._sanitize(f"{type(exc).__name__}: {exc}"),
                        "error_code": error_code(exc),
                    },
                )
            )
        else:
            self.events.put(("turn_finished", {"ok": True, "result": result}))
        finally:
            self._turn_active = False

    async def _drive(self, agent: Any, text: str) -> dict[str, Any]:
        """Drive one turn, streaming thought fragments out; return that turn's result.

        Uses ``stream`` rather than ``invoke``: thoughts only arrive chunk by chunk on
        the streaming branch (``react_agent`` forks on ``ctx.extra["_streaming"]``,
        which ``invoke`` always leaves false). Iterating this generator also consumes
        the agent session's stream — the two are one thing, not two.

        The result is reassembled the way openjiuwen does it: prefer ``answer``, else
        join the ``llm_output`` fragments.
        """
        result: dict[str, Any] | None = None
        parts: list[str] = []
        inputs = {"query": text, "conversation_id": self._conversation_id}
        stream = agent.stream(inputs)
        try:
            async for chunk in stream:
                self._cancel.raise_if_set()
                kind = getattr(chunk, "type", None)
                payload = getattr(chunk, "payload", None)
                if not isinstance(payload, dict):
                    continue
                content = payload.get("content")
                if kind == "llm_reasoning" and isinstance(content, str) and content:
                    self.events.put(("thinking_delta", content))
                elif kind == "llm_output" and isinstance(content, str):
                    parts.append(content)
                    if content:
                        self.events.put(("answer_delta", content))
                elif kind == "answer":
                    result = dict(payload)
        finally:
            # A cancelled turn leaves the loop early; close the stream on this loop so the agent's
            # own cleanup runs before the next turn (or before the session's loop is closed).
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                await aclose()
        if result is None:
            return {"output": "".join(parts), "result_type": "answer"}
        result.setdefault("output", "".join(parts))
        return result

    # ------------------------------------------------------------------ preflight
    def _check_sensors(self, session: Any, handler: _EventLogHandler) -> Diagnosis | None:
        """A body declaring ``vision.camera`` must produce a frame; push the first one when it does."""
        env = session.env
        caps = getattr(env, "effective_capabilities", None) or getattr(env, "capabilities", None) or frozenset()
        if "vision.camera" not in caps:
            return None
        self._check_begin("camera", "相机画面")
        try:
            rgb = env.get_observation().rgb
        except Exception as exc:  # an unreadable frame is reported as "no picture",
            logger.debug("chat preflight rgb grab failed: %s", exc)
            rgb = None
        if rgb is None:
            self._check_fail_current()
            return diagnose("", handler.log_tail(), code="no_camera")
        self._check_ok()
        try:
            self.events.put(("frame", imaging.to_data_uri(rgb)))
        except Exception as exc:  # a bad first frame must not fail the session
            logger.debug("chat preflight frame encode failed: %s", exc)
        return None

    def _check_begin(self, key: str, label: str) -> None:
        self._current_check = (key, label)
        self.events.put(("check", {"key": key, "label": label, "status": "running"}))

    def _check_ok(self) -> None:
        if self._current_check is not None:
            key, label = self._current_check
            self.events.put(("check", {"key": key, "label": label, "status": "ok"}))
            self._current_check = None

    def _check_fail_current(self) -> None:
        if self._current_check is not None:
            key, label = self._current_check
            self.events.put(("check", {"key": key, "label": label, "status": "fail"}))
            self._current_check = None

    def _fail_preflight(self, diagnosis: Diagnosis | None, handler: _EventLogHandler) -> None:
        """Prepare the "preflight failed" outcome; ``_run``'s finally emits it."""
        diag = diagnosis or Diagnosis(title="运行前检查未通过", cause="")
        self._outcome = {
            "ok": False,
            "error": f"{diag.title}:{diag.cause}" if diag.cause else diag.title,
            "preflight": diag,
            "log_tail": handler.log_tail(),
        }
        self._stop = True

    # ------------------------------------------------------------------ internals
    def _build_agent_config(self) -> RobotAgentConfig:
        """Turn the UI selection into an agent config; construction connects nothing.

        Conversation mode overrides four settings, all local to this session — the card
        task path is untouched:

        - ``system_prompt`` becomes ``CHAT_PROMPT_TEMPLATE``. The task prompt's
          "home before any motion" is wrong in a conversation: when the operator says
          "raise 10mm" the arm should not first drive back to the origin.
        - ``mode="tool"``. ``hybrid`` hands the model an in-process Python tool, and one
          call to it bypasses every action-name-based rail (``StepReachRail`` included).
          Conversation input is free text; that surface stays closed.
        - ``execution.mode="stepagent"``: a conversation is per-step LLM orchestration by
          definition — there is no task to compile into a cached sequence.
        - ``visual_feedback`` off unless the config enables it explicitly. Not a
          preference: that rail pushes a camera frame into context after every motion
          (its own docs say "Requires a VLM"), and a text-only model answers 400. Worse,
          the frame stays in the session history, so every later turn fails too.
        """
        agent_block = dict(self._config_data.get("agent") or {})
        agent_cfg = RobotAgentConfig.from_dict(agent_block)
        agent_cfg.model_spec = self._model_spec or ModelSpec(**(self._config_data.get("model") or {}))
        agent_cfg.workspace = self._workspace
        agent_cfg.execution.mode = "stepagent"
        agent_cfg.execution.stepagent.mode = "tool"
        agent_cfg.execution.stepagent.system_prompt = CHAT_PROMPT_TEMPLATE.format(robot_name=self._body_key)
        if not _enabled(agent_block, "visual_feedback"):
            agent_cfg.modules.visual_feedback.enabled = False
        agent_cfg.validate()
        return agent_cfg

    def _open_session(self, agent_cfg: RobotAgentConfig) -> Any:
        """Admit the hardware with its perception sidecars and build the (unconnected) session.

        The session runs the agent, so it takes the detector services a task run would
        (``include_sidecars``) and the connection-time settings the runtime worker applies.
        """
        if self._admission is None:
            raise ValueError("对话需要 Runtime 维护租约")
        self._binding, self._lease = self._admission.acquire(
            self._real_session_config(), "chat_session", stop=self.request_stop, include_sidecars=True
        )
        session = (self._session_factory or self._binding.build_session)()
        session.cancel_token = self._cancel
        agent_cfg.prepare_session(session)
        return session

    def _settle(self, session: Any, errors: tuple[str, ...], *, deferred: bool = False) -> CleanupReport:
        """Release evidence by the Runtime protocol; a failing teardown is recorded, never a crash."""
        try:
            if deferred:
                return settle_deferred(session, self._cancel, errors=errors)
            return settle_session(session, self._cancel, self._cleanup_timeout(), errors=errors)
        except Exception as exc:  # the lease decision below must still happen
            logger.exception("对话会话断开失败")
            failed = CleanupReport(pending_work=self._cancel.pending_work, connected=True)
            return with_cleanup_errors(failed, [*errors, f"session teardown failed: {type(exc).__name__}: {exc}"])

    def _cleanup_timeout(self) -> float:
        """The Runtime's bounded wait for in-flight helpers before the first release attempt."""
        return float(getattr(getattr(self._admission, "runtime", None), "cleanup_timeout", 2.0))

    def _sanitizer(self) -> Sanitizer:
        """Redact the configured credentials (task config and the applied model) from shown logs."""
        model = asdict(self._model_spec) if self._model_spec is not None else {}
        return Sanitizer({"config": self._config_data, "model": model})

    def _build_agent(self, session: Any, agent_cfg: RobotAgentConfig) -> Any:
        """Build the agent; a test seam, otherwise the framework builder."""
        return (self._agent_factory or build_robot_agent)(session, agent_cfg)

    def _serve_rails(self, session: Any, agent_cfg: RobotAgentConfig) -> None:
        """Install the conversation's rails: step facts/prose plus the reach cap."""
        emitter = _ChatEmitter(self)
        agent_cfg.extra_rails = list(agent_cfg.extra_rails or []) + [
            StepReachRail(session),
            _ChatRail(emitter, session, should_stop=lambda: self._stop),
        ]

    def _real_session_config(self) -> dict[str, Any]:
        """The config the live session runs with — the same snapshot a task run would execute."""
        return execution_config(
            self._config_data,
            body_key=self._body_key,
            model_spec=self._model_spec,
            disable_vision=self._disable_vision,
        )

    def _finish_admission(self, report: CleanupReport) -> tuple[bool, CleanupReport]:
        """Persist cleanup evidence; retain an uncertain lease for host shutdown/review.

        Returns the report as recorded, including any failure to record it, so the page shows why.
        """
        released, report = finish_admission(self._admission, self._lease, report)
        if released:
            self._lease = None
            self._binding = None
        return released, report


def _enabled(agent_block: dict[str, Any], name: str) -> bool:
    """Whether ``agent.modules.<name>.enabled`` is explicitly true in the raw config block."""
    modules = agent_block.get("modules")
    if not isinstance(modules, dict):
        return False
    switch = modules.get(name)
    return isinstance(switch, dict) and bool(switch.get("enabled"))
