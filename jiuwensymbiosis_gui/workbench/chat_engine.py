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
session, the UI pushes text through ``ask`` and pulls events through ``drain``. Besides
those two queues the page thread only reads the status flags, sets ``viewer``, and stops
the session through its cancel token and ``loop.call_soon_threadsafe``. The session
holds a Runtime maintenance lease for its entire duration, so it owns the hardware from
start to stop — the same door the task runner uses.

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
different event loop". A turn runs as a task on that loop, so a stop cancels it even
while it waits on a slow model response, instead of waiting for the next chunk.

Ownership: this is the workbench's one controlled exception to "browser clients submit
Runtime single tasks" (see the GUI plugin guide). The trusted built-in workbench starts
it under a Runtime maintenance lease, and the application host (``AppHost``), not a
page, owns it: a dropped browser connection does not end it; a reopened page attaches
to it again, and only the page that attached last (``viewer``) shows it. Logs are captured and redacted with the runtime's ``LogCapture``, and the
release follows the runtime's teardown protocol (``runtime/session_cleanup.py``).

Event tags: ``chat_started`` / ``check`` / ``chat_ready`` / ``turn_started`` /
``thinking_delta`` / ``thinking`` / ``answer_delta`` / ``assistant`` /
``step_started`` / ``step_finished`` / ``frame`` / ``step_frame`` / ``narration`` /
``safety_event`` / ``log`` / ``turn_finished`` / ``cleanup_wait`` / ``chat_finished``. The ``*_delta``
events are fragments the model is emitting right now; ``thinking`` / ``assistant``
are the same passage landed whole — process vs. final text.
"""

from __future__ import annotations

import asyncio
import copy
import math
import queue
import uuid
from dataclasses import asdict
from threading import Lock, Thread
from typing import Any

from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig, build_robot_agent
from jiuwensymbiosis.agent.builder import body_motion_constraints
from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.lifecycle import CleanupReport, HardwareCleanupError
from jiuwensymbiosis.errors import error_code
from jiuwensymbiosis.rails.step_reach import DEFAULT_MAX_STEP_MM, RAIL_NAME, StepReachRail
from jiuwensymbiosis.runtime.events import TaskEventRail
from jiuwensymbiosis.runtime.log_capture import LogCapture, Sanitizer
from jiuwensymbiosis.runtime.session_cleanup import settle_deferred, settle_session, with_cleanup_errors
from jiuwensymbiosis.runtime.worker import runtime_agent_block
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

__all__ = ["CHAT_PROMPT_TEMPLATE", "ChatEngine", "chat_agent_config", "chat_step_limit"]

# The same robot, addressed by an operator in conversation rather than handed one task.
# Two things must differ from the task prompt, and both follow from what a turn is: a turn
# is often a question, not a job — "where is the arm" must not move anything — and a turn
# that does move is a nudge from where the arm already stands, so the task prompt's
# unconditional "home first" would undo the operator's own setup on every turn. This is
# prompt guidance; the enforced limits are the rails (SafetyRail, StepReachRail).
CHAT_PROMPT_TEMPLATE = (
    "你是 {robot_name} 的操作助手，通过对话接受现场操作员的指令。"
    "请使用提供的工具完成查询、感知、运动、抓取和释放，从工具描述中读取每个工具的参数和返回值。"
    "**只问不做的就不要动机械臂**：问位置、问状态、问能不能，用读取类工具查了如实回答即可。"
    "**要动就从当前位置动**：除非操作员明确要求回初始位、或这一步本身要求，否则不要擅自先回 home。"
    "要操作的目标由操作员的话决定：自己从话里识别出要检测/操作的目标，作为检测工具的 object_name 参数。"
    "回答用中文，先说做了什么、读到什么，再给结论；数值带单位。"
    "做不到、缺条件、或工具报错时直接说明缺什么，不要假装完成。"
)

# Inbox poll period. Far below human reaction, so a sent sentence is picked up at once.
_INBOX_POLL_S = 0.05
# How long to wait for the worker to wind down when ending the conversation. The caller
# is the UI thread, so a long wait freezes the whole page; keep it in the same range as
# the tools page. An idle conversation sits in a 50ms poll, so after the stop request
# only one disconnect remains. Timing out returns False honestly rather than parking
# the event loop on it.
_SHUTDOWN_JOIN_S = 6.0
# Smallest per-step cap ``gui.chat_max_step_mm`` accepts; the configuration form uses the same floor.
_MIN_STEP_MM = 1.0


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
        if RAIL_NAME in error:
            self.emitter.safety_event({"rail": RAIL_NAME, "kind": "reject", "detail": error})


class ChatEngine:
    """One conversation session's background thread, event queue and rail emitter."""

    def __init__(
        self,
        body_key: str,
        config_data: dict[str, Any],
        *,
        workspace: str,
        model_spec: ModelSpec | None = None,
        admission: MaintenanceOwner | None = None,
        disable_vision: bool = False,
    ) -> None:
        """Record this conversation's body, config and workspace; the thread starts in :meth:`start`."""
        self._body_key = body_key
        self._config_data = copy.deepcopy(config_data)
        self._disable_vision = disable_vision
        self._workspace = workspace
        self._model_spec = copy.deepcopy(model_spec)
        self._admission = admission
        self._sanitize = self._sanitizer()  # configured credentials are redacted from logs and errors
        self.events: BoundedEventQueue = BoundedEventQueue()
        self._inbox: queue.Queue[str] = queue.Queue()
        self._thread: Thread | None = None
        self._stop = False
        self._turn_active = False  # set when a sentence is accepted, cleared when its turn ends
        self._ready = False
        self._accept_lock = Lock()  # makes "accepts text" and "a turn is now pending" one step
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
        # How the session ended. Preflight failures write it on the spot. Once a worker runs,
        # ``_run``'s finally is the only place that emits ``chat_finished`` (``start`` emits it
        # only when no worker starts), so the view switches back to "not running" exactly once.
        self._outcome: dict[str, Any] | None = None
        # The session's event loop and the running turn, so a stop from another thread can
        # cancel the turn even while it waits on the model.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._turn_task: asyncio.Task[dict[str, Any]] | None = None
        self._max_step_mm = DEFAULT_MAX_STEP_MM
        # The page currently showing this conversation; only it drains the event queue.
        self.viewer: Any = None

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
        # A restart is a new conversation: its own token (a stopped one stays set), its own
        # history key, and nothing left over from the last one's inbox.
        self._cancel = CancelToken()
        self._conversation_id = f"chat-{uuid.uuid4().hex[:8]}"
        self._inbox = queue.Queue()
        thread = Thread(target=self._run, name="jiuwen-gui-chat", daemon=True)
        try:
            thread.start()
        except RuntimeError as exc:  # no thread, no session: report the end instead of hanging "running"
            self.events.put(("chat_finished", {"ok": False, "error": f"对话线程无法启动: {exc}"}))
            return
        self._thread = thread

    def ask(self, text: str) -> bool:
        """Send one sentence; refuse when the session is not ready or a turn is still running."""
        if not text.strip():
            return False
        with self._accept_lock:
            if not self.accepts_text():
                return False
            self._turn_active = True  # a second sentence before the worker picks this one up waits
            self._inbox.put(text)
        return True

    def accepts_text(self) -> bool:
        """Connected, between turns, and not stopping."""
        return self._ready and not self._turn_active and not self._stop

    def stop(self) -> None:
        """Application-host shutdown hook (``AppHost.close``): the same as :meth:`request_stop`."""
        self.request_stop()

    def request_stop(self) -> None:
        """End the whole conversation and release the hardware.

        A turn waiting on the model is cancelled at once. A tool call already running finishes
        its current command; no further tool or model call starts after it.
        """
        self._stop = True
        self._cancel.set()
        self._cancel_turn()

    def _cancel_turn(self) -> None:
        """Cancel the running turn's task from any thread, so a stop never waits for the next model chunk."""
        loop, task = self._loop, self._turn_task
        if loop is None or task is None:
            return
        try:
            loop.call_soon_threadsafe(task.cancel)
        except RuntimeError:  # the loop closed in between: that turn is already over
            logger.debug("conversation loop already closed; nothing to cancel")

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
        # The framework's records plus this engine's own (its failures log under the GUI namespace).
        loggers = (get_logger("jiuwensymbiosis"), logger)
        handler = LogCapture(lambda data: self.events.put(("log", data)), self._sanitize)
        for log in loggers:
            log.addHandler(handler)
        session = None
        hardware_error: HardwareCleanupError | None = None
        try:
            self.events.put(("chat_started", {"body": self._body_key, "conversation_id": self._conversation_id}))
            self._max_step_mm = chat_step_limit(self._config_data)
            agent_cfg = self._build_agent_config()
            # Apply logging before connecting: connect itself logs (sidecar startup, device
            # opens) and those lines are exactly what a failed connection needs.
            handler.setLevel(agent_cfg.logging.level.upper())
            agent_cfg.logging.configure()
            self._cancel.raise_if_set()  # stopped before the worker ran: take no lease, open nothing
            self._check_begin("connect", "连接本体")
            # Bound before connect: a failed or cancelled connect still leaves the session's own
            # cleanup evidence (and its abandoned connect helper) to the release decision below.
            session = self._open_session()
            agent_cfg.prepare_session(session)
            session.connect()
            self._cancel.raise_if_set()  # a stop during connect must not build the agent and go ready
            self._check_ok()
            sensor_failure = self._check_sensors(session, handler)
            if sensor_failure is not None:
                self._fail_preflight(sensor_failure, handler)
                return
            self._cancel.raise_if_set()
            self._serve(session, agent_cfg)
        except RunCancelled:
            logger.info("对话已由用户停止")
            self._check_end_current("stopped")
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
                    # lease, say so on the page, wait for it to return, then disconnect and account again.
                    self.events.put(("cleanup_wait", {"pending_work": list(report.pending_work)}))
                    logger.warning("等待进行中的硬件调用结束后再断开: %s", ", ".join(report.pending_work))
                    report = self._settle(session, errors, deferred=True)
                    released, report = self._finish_admission(report)
            finally:
                for log in loggers:
                    log.removeHandler(handler)
                handler.close()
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
        self._loop = loop
        try:
            self._serve_rails(session, agent_cfg)
            # The chat prompt replaces the builder's, so carry the body's motion constraints over.
            agent_cfg.execution.stepagent.system_prompt = (agent_cfg.execution.stepagent.system_prompt or "") + (
                body_motion_constraints(session.describe())
            )
            agent = self._build_agent(session, agent_cfg)
            self._cancel.raise_if_set()  # a stop while the agent was built must not open the input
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
            self._loop = None
            _close_loop(loop)
            asyncio.set_event_loop(None)

    def _turn(self, loop: asyncio.AbstractEventLoop, agent: Any, text: str) -> None:
        """Run one turn; tool calls, thoughts and prose stream out through the rail."""
        self._turn_active = True  # already set by ``ask``; kept for callers that queue directly
        self.events.put(("turn_started", {"text": text}))
        task = loop.create_task(self._drive(agent, text))
        self._turn_task = task
        if self._stop:  # a stop that landed before the task existed
            task.cancel()
        try:
            result = loop.run_until_complete(task)
        except (RunCancelled, asyncio.CancelledError):
            self.events.put(("turn_finished", {"ok": True, "stopped": True}))
            raise RunCancelled("conversation stopped") from None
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
            self.events.put(("turn_finished", self._turn_outcome(result)))
        finally:
            self._turn_task = None
            with self._accept_lock:
                self._turn_active = False

    def _turn_outcome(self, result: dict[str, Any]) -> dict[str, Any]:
        """A finished turn's event. openjiuwen reports a failed turn (endpoint down, rejected key,
        iteration limit) as an answer with ``result_type == "error"``, so that is a failure here too."""
        if result.get("result_type") == "error":
            error = str(result.get("output") or "对话轮次失败")
            logger.warning("对话轮次失败: %s", error)
            return {"ok": False, "error": self._sanitize(error), "error_code": result.get("error_code")}
        return {"ok": True, "result": self._sanitize(result)}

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
    def _check_sensors(self, session: Any, handler: LogCapture) -> Diagnosis | None:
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
        self._check_end_current("fail")

    def _check_end_current(self, status: str) -> None:
        if self._current_check is not None:
            key, label = self._current_check
            self.events.put(("check", {"key": key, "label": label, "status": status}))
            self._current_check = None

    def _fail_preflight(self, diagnosis: Diagnosis | None, handler: LogCapture) -> None:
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
        """The conversation's agent config (see :func:`chat_agent_config`); construction connects nothing."""
        return chat_agent_config(
            self._config_data, body_key=self._body_key, workspace=self._workspace, model_spec=self._model_spec
        )

    def _open_session(self) -> Any:
        """Admit the hardware with its perception sidecars and build the (unconnected) session.

        The session runs the agent, so it takes the detector services a task run would
        (``include_sidecars``); the caller applies the connection-time settings the runtime
        worker applies once the session is bound for cleanup.
        """
        if self._admission is None:
            raise ValueError("对话需要 Runtime 维护租约")
        self._binding, self._lease = self._admission.acquire(
            self._real_session_config(), "chat_session", stop=self.request_stop, include_sidecars=True
        )
        session = (self._session_factory or self._binding.build_session)()
        session.cancel_token = self._cancel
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
            StepReachRail(session, max_step_mm=self._max_step_mm),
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


def chat_agent_config(
    config_data: dict[str, Any], *, body_key: str, workspace: str, model_spec: ModelSpec | None
) -> RobotAgentConfig:
    """The agent configuration a conversation runs with; the page's preflight and the engine share it.

    The task YAML is normalized before it is parsed, so every default resolves for what actually
    runs, never for the task's own execution mode:

    - ``execution.mode`` stepagent in ``tool`` mode with :data:`CHAT_PROMPT_TEMPLATE`. A
      conversation is per-step LLM work, and ``hybrid``'s in-process code tool would bypass every
      action-name rail (StepReachRail included).
    - skills off. Task skill workflows start with ``home``, which a turn must not do unasked.
    - visual feedback only when the YAML sets it: an absent or null switch is off rather than
      the stepagent default, because it pushes a frame after every motion and needs a vision
      model (a text-only endpoint rejects it and every later turn). Any value the YAML does set
      is validated as usual.

    The agent block is checked like a Runtime task's (``runtime_agent_block``): a mapping without
    host-owned keys such as ``workspace`` or ``model``.
    """
    agent = copy.deepcopy(runtime_agent_block(config_data))
    execution = _section(agent, "execution", "agent")
    stepagent = _section(execution, "stepagent", "agent.execution")
    stepagent.update(mode="tool", system_prompt=CHAT_PROMPT_TEMPLATE.format(robot_name=body_key))
    execution.update(mode="stepagent", stepagent=stepagent)
    modules = _section(agent, "modules", "agent")
    modules["skills"] = {**_section(modules, "skills", "agent.modules"), "enabled": False}
    feedback = _section(modules, "visual_feedback", "agent.modules")
    if feedback.get("enabled") is None:
        feedback["enabled"] = False
    modules["visual_feedback"] = feedback
    agent.update(execution=execution, modules=modules)
    config = RobotAgentConfig.from_dict(agent)
    config.model_spec = model_spec or ModelSpec(**(config_data.get("model") or {}))
    config.workspace = workspace
    config.validate(for_execution=True)
    return config


def chat_step_limit(config_data: dict[str, Any]) -> float:
    """StepReachRail's cap from ``gui.chat_max_step_mm`` (mm), or its default; a bad value is an error.

    The value is a number of at least 1 mm, the same range the configuration form offers.
    """
    gui = config_data.get("gui")
    value = gui.get("chat_max_step_mm") if isinstance(gui, dict) else None
    if value is None:
        return DEFAULT_MAX_STEP_MM
    message = f"gui.chat_max_step_mm 必须是不小于 {_MIN_STEP_MM:.0f} 的毫米数，当前为 {value!r}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(message)
    try:
        cap = float(value)
    except OverflowError:
        raise ValueError(message) from None
    if not math.isfinite(cap) or cap < _MIN_STEP_MM:
        raise ValueError(message)
    return cap


def _close_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Cancel what the agent left on the session's loop, let it unwind, then close the loop."""
    pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
    for task in pending:
        task.cancel()
    if pending:
        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
    loop.run_until_complete(loop.shutdown_asyncgens())
    loop.close()


def _section(parent: dict[str, Any], key: str, path: str) -> dict[str, Any]:
    """A copy of one nested config block; absent or null is empty, anything but a mapping is an error."""
    value = parent.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"{path}.{key} must be a mapping")
    return dict(value)
