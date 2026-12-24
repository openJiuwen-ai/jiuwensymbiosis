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
"停止" on the run page. A turn that fails unexpectedly (anything but the agent's own error
answer) ends the conversation the same way: the agent may still be running part of that
turn on the session's loop, and no public interface tells which part, so nothing is left
to run beside a next turn — the loop's tasks are cancelled, the hardware is released, and
the page is told why.

Each turn's agent loop runs on **one** event loop for the whole session, not one
``asyncio.run`` per turn: the agent's internal asyncio primitives bind to the loop
of their first await, and a fresh loop blows up on turn two with "bound to a
different event loop". A turn runs as a task on that loop, so a stop cancels it even
while it waits on a slow model response, instead of waiting for the next chunk. A stop
that lands while a robot action executes does not cancel the turn: the session's cancel
token ends the agent's wait for the action (the action runs on in its helper thread), its
step is reported as not waited for, and the conversation's rail then ends the turn without
another model request or action; the hardware is released once the action has returned.

Ownership: this is the workbench's one controlled exception to "browser clients submit
Runtime single tasks" (see the GUI plugin guide). The trusted built-in workbench starts
it under a Runtime maintenance lease, and the application host (``AppHost``), not a
page, owns it: a dropped browser connection does not end it; a reopened page attaches
to it again, and only the page that attached last (``viewer``) shows it. Logs are
captured and redacted with the runtime's ``LogCapture``, and the release follows the
runtime's teardown protocol (``runtime/session_cleanup.py``).

Event tags: ``chat_started`` / ``check`` / ``chat_ready`` / ``turn_started`` /
``thinking_delta`` / ``thinking`` / ``answer_delta`` / ``assistant`` /
``step_started`` / ``step_finished`` / ``frame`` / ``step_frame`` / ``narration`` /
``safety_event`` / ``log`` / ``turn_finished`` / ``cleanup_wait`` / ``chat_finished``. The ``*_delta``
events are fragments the model is emitting right now; ``thinking`` / ``assistant``
are the same passage landed whole — process vs. final text.

**One ordered channel per turn.** The agent produces a turn in its own task: the model's
fragments go into the agent session's stream, and the rails run in that same task. ``_drive``
consumes the stream in another task, so a rail fact put straight on the page queue could overtake
fragments still in the stream (a whole answer shown before its own fragments, a late thought
landing after the step it preceded). So the conversation's rail keeps each hook's facts as one
batch in an engine-owned queue (``_FactQueue``) and writes only a marker naming that batch into
the stream (``_FACT_CHUNK``); ``_drive`` releases the batches as it reaches their markers, in
stream order. Before a streamed tool call the rail waits for the reader to deliver the step
announcement to the page queue. A stop while waiting skips the action and reports the step as
not run. Batches whose markers are never read — the turn stopped or failed first, or a hook ran without a session stream,
or the agent was driven by ``invoke``, whose own session stream nobody reads — are delivered when
the turn ends, before ``turn_finished``. A stop that lets the turn run on (an action was executing)
leaves ``_drive`` reading the stream to its end, so the agent can wind down, but it shows nothing
from it; the rail then delivers its facts directly, behind whatever is still held. One flag decides
"stopped" for all of this: the session's cancel token.

**One call at a time.** The stop and the reach cap judge each call of a model reply in its ``before``
hooks, and that holds only while the reply's next call waits for this one's action: run concurrently,
any suspension between a call's ``before`` hooks and its action (the rail's yield included) lets the next
call pass both checks first. The conversation's agent runs with ``parallel_tool_calls`` off, which the
builder also requires of every body that moves; the engine checks the agent it built
(``tool_calls_run_one_at_a_time``) before it opens the input, and otherwise ends the conversation and
releases the hardware.

Everything the page shows passes the conversation's ``Sanitizer`` (configured credentials
redacted) except camera frames, which are data URIs. Model text and the operator's sentence are not
cut short; a log record keeps the Runtime's bound on one text, and a step's output is the Runtime's
summary of it (``summarize_output``), redacted before it is cut. Streamed fragments are redacted as
they accumulate per model call (``_StreamRedactor``), so a credential split across two fragments never
shows, not even its beginning.
"""

from __future__ import annotations

import asyncio
import copy
import queue
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from threading import Lock, Thread
from typing import Any

from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig, build_robot_agent
from jiuwensymbiosis.agent.abstractions import (
    force_finish_requested,
    is_streaming_invocation,
    tool_calls_run_one_at_a_time,
    write_stream_chunk,
)
from jiuwensymbiosis.agent.config import body_motion_constraints
from jiuwensymbiosis.agent.lifecycle import CleanupReport, HardwareCleanupError
from jiuwensymbiosis.agent.session import CancelToken, RunCancelled
from jiuwensymbiosis.errors import error_code
from jiuwensymbiosis.rails.step_reach import DEFAULT_MAX_STEP_MM, RAIL_NAME, StepReachRail
from jiuwensymbiosis.runtime import (
    LogCapture,
    Sanitizer,
    TaskEventRail,
    runtime_agent_block,
    settle_deferred,
    settle_session,
    with_cleanup_errors,
)
from jiuwensymbiosis.utils.logging import get_logger
from jiuwensymbiosis_gui.workbench import imaging, operations
from jiuwensymbiosis_gui.workbench.config_model import chat_step_limit
from jiuwensymbiosis_gui.workbench.diagnostics import Diagnosis, diagnose
from jiuwensymbiosis_gui.workbench.humanize import friendly_label, narration
from jiuwensymbiosis_gui.workbench.maintenance import (
    BoundedEventQueue,
    MaintenanceOwner,
    cleanup_report_message,
    failure_reason,
    finish_admission,
)
from jiuwensymbiosis_gui.workbench.run_engine import execution_config

logger = get_logger(__name__)

__all__ = ["CHAT_PROMPT_TEMPLATE", "Asked", "ChatEngine", "chat_agent_config"]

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
    "**运动被拒绝就停下来问**：单次运动（goto_xyzr/goto_pose/move_direction）的末端位移有上限，"
    "超出会被拒绝，之后本轮的运动也都会被拒绝；不要拆成几步绕过上限，"
    "说明你想去的目标位置，请操作员确认后再动。"
)

# Stream marker naming one batch of the conversation's rail facts (see "One ordered channel per turn").
_FACT_CHUNK = "jiuwensymbiosis.chat_fact"
# A streaming agent that loses the marker must never leave a motion waiting indefinitely.
_ANNOUNCEMENT_TIMEOUT_S = 5.0
# What an announced step that a stop kept from running reports instead of a result.
_NOT_RUN = "对话已结束，这一步没有执行。"
# What a step whose action was running when the stop landed reports: the stop does not wait for its result.
_NOT_WAITED = "对话已结束，没有等这一步的结果；机械臂在这一步的动作结束后才放开。"

# Why ``ask`` did not take a sentence, in the operator's terms.
_REFUSED_ENDING = "对话正在结束，不再接受新的指令。"
_REFUSED_ENDED = "对话已结束，不再接受新的指令。"
_REFUSED_BUSY = "上一轮还没跑完。"
_REFUSED_CONNECTING = "还在连接机械臂，连上后再发。"

# Why a conversation ended after one of its turns failed unexpectedly (the turn's reason follows).
_TURN_FAILED = "这一轮执行出错，对话已结束："

# Why a conversation cannot start without a Runtime maintenance lease.
_NO_ADMISSION = "对话需要 Runtime 维护租约"

# Why a conversation whose agent runs one reply's tool calls concurrently ends before its input opens (see "One call
# at a time").
_CALLS_RUN_TOGETHER = (
    "对话的 agent 会同时执行模型一次回复里的多个工具调用，停止和单次运动上限拦不住同一回复中后面的运动。"
)

# Inbox poll period. Far below human reaction, so a sent sentence is picked up at once.
_INBOX_POLL_S = 0.05
# How long to wait for the worker to wind down when ending the conversation. The caller
# is the UI thread, so a long wait freezes the whole page; keep it in the same range as
# the tools page. An idle conversation sits in a 50ms poll, so after the stop request
# only one disconnect remains. Timing out returns False honestly rather than parking
# the event loop on it.
_SHUTDOWN_JOIN_S = 6.0


@dataclass(frozen=True)
class Asked:
    """What :meth:`ChatEngine.ask` did with a sentence: true when it was taken, else ``reason`` says why."""

    accepted: bool
    reason: str = ""

    def __bool__(self) -> bool:
        return self.accepted


class _TurnFailed(Exception):
    """A turn failed unexpectedly: the conversation ends with it (see :meth:`ChatEngine._turn`)."""

    def __init__(self, reason: str, code: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code


class _FactQueue:
    """The conversation's rail facts, held in numbered batches until the page may show them.

    Only the session's loop thread uses it: the rail hooks and ``_drive`` run on that loop, and the
    worker flushes it on the same thread once the loop is idle.
    """

    def __init__(self, deliver: Callable[[tuple[str, Any]], None]) -> None:
        self._deliver = deliver
        self._batches: deque[tuple[int, list[tuple[str, Any]], asyncio.Event | None]] = deque()
        self._next = 0

    def hold(self, facts: list[tuple[str, Any]], delivered: asyncio.Event | None = None) -> int:
        """Keep one hook's facts; returns the batch number its stream marker names."""
        number = self._next
        self._next += 1
        self._batches.append((number, facts, delivered))
        return number

    def release(self, number: int) -> None:
        """Deliver every batch up to and including ``number``; a batch that got no marker goes with it."""
        while self._batches and self._batches[0][0] <= number:
            _, facts, delivered = self._batches.popleft()
            try:
                self.deliver(facts)
            finally:
                # On failure the reader sets the stop token before the waiting hook resumes.
                if delivered is not None:
                    delivered.set()

    def flush(self) -> None:
        """Deliver everything still held, oldest first."""
        self.release(self._next)

    def deliver(self, facts: list[tuple[str, Any]]) -> None:
        """Put ``facts`` on the page queue now."""
        for fact in facts:
            self._deliver(fact)


class _StreamRedactor:
    """One model call's streamed text, released only as far as no configured credential can still be forming.

    Redacting each fragment alone misses a credential split across two fragments. The text is
    accumulated instead: a tail that could still grow into a credential (the longest one that is a
    proper prefix of one) stays held until more text decides it or the call's whole text has landed
    (:meth:`finish`), and a cut never falls inside a complete credential, so neither a credential nor
    its beginning reaches the page. Text that cannot begin a credential is released at once. A cut that
    falls inside no occurrence falls inside no stretch of overlapping ones either, so the pieces together
    read exactly as the whole text redacted at once.
    """

    def __init__(self, sanitize: Sanitizer) -> None:
        self._sanitize = sanitize
        self._secrets = tuple(secret for secret in sanitize.secrets if secret)
        self._text = ""
        self._released = 0

    def feed(self, fragment: str) -> str:
        """Add one fragment; returns the redacted text that is now safe to show (possibly empty)."""
        self._text += fragment
        return self._release(self._safe_end())

    def finish(self) -> str:
        """The call's whole text has arrived: return the rest, redacted, and start over."""
        rest = self._release(len(self._text))
        self._text, self._released = "", 0
        return rest

    def _safe_end(self) -> int:
        """Where the releasable text ends: before a tail that may begin a credential, never inside a whole one."""
        end = self._forming()
        settled = False
        while not settled:
            settled = True
            for secret in self._secrets:
                start = self._text.find(secret, max(self._released, end - len(secret) + 1))
                if start != -1 and start < end:  # this occurrence runs across ``end``: keep it whole
                    end, settled = start, False
        return end

    def _forming(self) -> int:
        """Start of the longest unreleased tail that is a proper prefix of a credential; the text's end if none."""
        text, start = self._text, len(self._text)
        for secret in self._secrets:
            at = text.find(secret[0], max(self._released, len(text) - len(secret) + 1))
            while -1 < at < start:
                if secret.startswith(text[at:]):
                    start = at
                    break
                at = text.find(secret[0], at + 1)
        return start

    def _release(self, end: int) -> str:
        start = self._released
        piece = self._text[start:end]
        self._released = max(start, end)
        return str(self._sanitize(piece)) if piece else ""


class _ChatEmitter:
    """Event sink shaped like the runtime's ``EventEmitter``; it holds facts until the rail publishes them.

    ``TaskEventRail`` expects ``step_started`` / ``step_finished`` / ``frame`` /
    ``step_frame`` / ``safety_event``; a conversation adds the per-call prose
    (``assistant_text``) and ``narration`` that a task run folds into a step instead of
    showing as its own message. Every fact but a frame passes ``sanitize``.
    """

    def __init__(self, sanitize: Callable[[Any], Any]) -> None:
        self._sanitize = sanitize
        self._held: list[tuple[str, Any]] = []
        # The last step opened, as announced; a step a stop keeps from running is closed with it.
        self.opened: dict[str, Any] = {}

    def take(self) -> list[tuple[str, Any]]:
        """The facts produced since the last call, oldest first."""
        held, self._held = self._held, []
        return held

    # ------------------------------------------------- TaskEventRail emitter interface
    def step_started(self, data: dict) -> None:
        self.opened = dict(data)
        self._held.append(("step_started", self._step(data)))

    def step_finished(self, data: dict) -> None:
        self._held.append(("step_finished", self._step(data)))

    def frame(self, rgb: Any) -> None:
        try:
            uri = imaging.to_data_uri(rgb)
        except Exception as exc:  # a bad frame must not interrupt the conversation
            logger.debug("chat frame encode failed: %s", exc)
            return
        self._held.append(("frame", uri))

    def step_frame(self, index: int, rgb: Any) -> None:
        """Pin a step's own picture (the detection overlay) to that step, not the live view."""
        try:
            uri = imaging.to_data_uri(rgb)
        except Exception as exc:  # a bad frame must not interrupt the conversation
            logger.debug("chat step frame encode failed: %s", exc)
            return
        self._held.append(("step_frame", {"index": int(index), "uri": uri}))

    def safety_event(self, data: dict) -> None:
        self._held.append(("safety_event", self._sanitize(dict(data))))

    # ---------------------------------------------------------------- chat-only
    def assistant_text(self, text: str, reasoning: str) -> None:
        """One LLM reply's prose and thought; either may be empty (tool-only turns)."""
        if reasoning:
            self._held.append(("thinking", self._sanitize(reasoning)))
        if text:
            self._held.append(("assistant", self._sanitize(text)))

    def narration(self, text: str) -> None:
        """Announce the step just opened, ahead of it."""
        self._held.insert(0, ("narration", self._sanitize(text)))

    def _step(self, data: dict) -> Any:
        """A step fact with its plain-language label; params, output and error are shown, so redacted."""
        info = dict(data)
        info["label"] = friendly_label(info.get("tool", ""), info.get("params", {}))
        return self._sanitize(info)


class _ChatRail(TaskEventRail):
    """``TaskEventRail`` plus the per-call prose a conversation shows as a message.

    The step/frame/safety behaviour is inherited unchanged — including the
    ActionSpec-driven decision of which actions deserve a frame, which is why this
    subclasses the runtime rail instead of re-implementing the workbench bridge. Each
    hook ends by publishing what it produced (:meth:`_publish`). After a stop it also
    keeps the turn from starting another model request (:meth:`before_model_call`), as
    the runtime rail does for tool calls.
    """

    def __init__(
        self,
        emitter: _ChatEmitter,
        session: Any,
        *,
        should_stop: Callable[[], bool],
        facts: _FactQueue,
        redact: Callable[[str], Any] | None = None,
    ) -> None:
        """``facts`` is the engine's queue the published batches wait in; ``redact`` is the runtime rail's."""
        super().__init__(emitter, session, should_stop=should_stop, redact=redact)
        self._facts = facts
        # A robot action is executing: from this rail letting it run until the action's end.
        self.acting = False

    def _stopped(self) -> bool:
        return self.should_stop is not None and bool(self.should_stop())

    async def before_model_call(self, ctx: Any) -> None:
        """After a stop, end the turn instead of making another model request."""
        if self._stopped():
            ctx.request_force_finish({"output": "stopped", "result_type": "stopped"})

    async def after_model_call(self, ctx: Any) -> None:
        """Capture this call's prose and thought, then forward both to the view."""
        try:
            await super().after_model_call(ctx)
            self.emitter.assistant_text(self._turn_text, self._response_text(ctx, "reasoning_content"))
        finally:
            await self._publish(ctx)

    async def before_tool_call(self, ctx: Any) -> None:
        """Open the step through the runtime rail and announce it ahead of the step, unless the call will not run.

        The runtime rail asks the agent to finish instead of running the call when the stop came first;
        that request, not a second read of the stop flag, decides whether the step was opened, so then
        nothing is announced. A higher-priority rail (``SafetyRail`` at 50, ``StepReachRail`` at 40) that
        rejects the call stops it before this hook, so a refused step is never announced either. From the
        opening on, ``acting`` keeps a stop from cancelling the turn under this hook. A stop that lands
        after the opening (while publishing yields, or from the page's thread) is read once the step is out:
        the action is skipped and the step reported as not run.
        """
        try:
            await super().before_tool_call(ctx)
            self.acting = not force_finish_requested(ctx)
            if self.acting:
                inputs = getattr(ctx, "inputs", None)
                name = getattr(inputs, "tool_name", "") or ""
                self.emitter.narration(narration(name, getattr(inputs, "tool_args", None)))
        finally:
            try:
                await self._publish(ctx, announce=self.acting)
            finally:
                # Closing a failed reader can cancel this hook during the write. At this
                # point dispatch has not started, so an interrupted outcome would mislead.
                if self.acting and self._stopped():
                    self._skip(ctx)
                    self.acting = False
                    await self._publish(ctx)

    def _skip(self, ctx: Any) -> None:
        """Keep the opened step's action from running and close the step as not run."""
        ctx.request_force_finish({"output": "stopped", "result_type": "stopped"})
        self._close_opened(ctx, _NOT_RUN)

    def _close_opened(self, ctx: Any, error: str) -> None:
        """Close the opened step as failed with ``error`` and no result.

        The fact has the keys the runtime rail gives a finished step (``output`` empty, ``error`` set) and passes the
        emitter's ``step_finished``, so it carries the same plain-language label as the step it closes.
        """
        index, duration = self._close(ctx)
        fact = {**self.emitter.opened, "index": index, "ok": False, "duration_s": duration, "output": ""}
        self.emitter.step_finished({**fact, "error": error})

    async def after_tool_call(self, ctx: Any) -> None:
        """Report the finished step and its frame."""
        self.acting = False
        try:
            await super().after_tool_call(ctx)
        finally:
            await self._publish(ctx)

    async def on_tool_exception(self, ctx: Any) -> None:
        """Report the failed step, and surface the conversation's reach-cap rejections as safety facts.

        A stop that lands while the step's action runs ends the wait for it (the action itself runs on, and
        the session is released only once it returns): that step reports so, instead of the agent's error.
        """
        acting, self.acting = self.acting, False
        try:
            if acting and self._stopped() and _stopped_waiting(getattr(ctx, "exception", None)):
                self._close_opened(ctx, _NOT_WAITED)
                return
            await super().on_tool_exception(ctx)
            error = str(getattr(ctx, "exception", "") or "")
            if RAIL_NAME in error:
                self.emitter.safety_event({"rail": RAIL_NAME, "kind": "reject", "detail": error})
        finally:
            await self._publish(ctx)

    async def after_invoke(self, ctx: Any) -> None:
        """Report the steps the runtime rail closes as interrupted (a cancelled call gets no ``after`` hook)."""
        self.acting = False
        try:
            await super().after_invoke(ctx)
        finally:
            await self._publish(ctx)

    async def _publish(self, ctx: Any, *, announce: bool = False) -> None:
        """Queue this hook's facts as one batch and mark its place in the agent session's stream.

        See "One ordered channel per turn" in the module docstring for what happens to a batch whose
        marker nobody reads, and for the stopped turn.
        """
        facts = self.emitter.take()
        if not facts:
            return
        if self._stopped():
            self._facts.flush()
            self._facts.deliver(facts)
            return
        # The reader may run several event-loop turns after a cross-thread write. A plain
        # invoke has no reader even when the session accepts writes.
        delivered = asyncio.Event() if announce and is_streaming_invocation(ctx) else None
        number = self._facts.hold(facts, delivered)
        if delivered is None:
            await write_stream_chunk(ctx, _FACT_CHUNK, {"batch": number})
            return
        try:
            async with asyncio.timeout(_ANNOUNCEMENT_TIMEOUT_S):
                if not await write_stream_chunk(ctx, _FACT_CHUNK, {"batch": number}):
                    raise RuntimeError("Missing session stream")
                if not self._stopped():
                    await delivered.wait()
        except Exception as exc:
            # An ordinary hook error need not stop Core. The shared token and the force-finish
            # request in before_tool_call keep a broken stream from authorizing dispatch.
            self.session.cancel_token.set()
            logger.error("对话步骤通知未送达，已停止执行 (%s)", type(exc).__name__)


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
        # Configured credentials are redacted from everything the page shows; shown text is not cut short.
        self._sanitize = self._sanitizer(bounded=False)
        self.events: BoundedEventQueue = BoundedEventQueue()
        self._facts = _FactQueue(self.events.put)
        self._rail: _ChatRail | None = None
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
        # Whether the agent built runs one reply's tool calls one at a time; agent doubles that run none say so.
        self._runs_calls_one_at_a_time: Callable[[Any], bool] = tool_calls_run_one_at_a_time
        # How the session ended. Preflight failures write it on the spot. Once a worker runs,
        # ``_run``'s finally is the only place that emits ``chat_finished`` (``start`` emits it
        # only when no worker starts), so the view switches back to "not running" exactly once.
        self._outcome: dict[str, Any] | None = None
        self._finished: dict[str, Any] | None = None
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
    def operation_id(self) -> str | None:
        """The Runtime operation holding this conversation's lease, while it is held."""
        return getattr(self._lease, "operation_id", None)

    @property
    def conversation_id(self) -> str:
        """This conversation's id (trace filenames and the context pool both key off it)."""
        return self._conversation_id

    @property
    def outcome(self) -> dict[str, Any] | None:
        """The ``chat_finished`` payload once this conversation has ended; ``None`` before."""
        return self._finished

    # ------------------------------------------------------------------ control
    def prepare(self) -> None:
        """Freeze the binding the conversation connects with, sidecars included; once, touching no hardware.

        Takes no lease, and raises why the configuration cannot be bound. The page prepares before the 「工具」 page
        lets go and before the gate, as for a run, so a configuration that cannot run ends nothing; the worker then
        only admits this binding (it prepares only when the page did not).
        """
        if self._binding is not None:
            return
        if self._admission is None:
            raise ValueError(_NO_ADMISSION)
        self._binding = self._admission.prepare(self._real_session_config(), include_sidecars=True)

    def start(self) -> None:
        """Start the worker: admit hardware → connect → build the agent → wait for text."""
        if self.is_running():
            return
        if self._lease is not None:
            self._publish_finished({"ok": False, "error": "上次对话的硬件释放未确认，资源仍被保留。"})
            return
        self._stop = False
        self._outcome = None
        self._finished = None
        # A restart is a new conversation: its own token (a stopped one stays set), its own
        # history key, and nothing left over from the last one's inbox.
        self._cancel = CancelToken()
        self._conversation_id = f"chat-{uuid.uuid4().hex[:8]}"
        self._inbox = queue.Queue()
        thread = Thread(target=self._run, name="jiuwen-gui-chat", daemon=True)
        try:
            thread.start()
        except RuntimeError as exc:  # no thread, no session: report the end instead of hanging "running"
            self._publish_finished({"ok": False, "error": f"对话线程无法启动: {exc}"})
            return
        self._thread = thread

    def ask(self, text: str) -> Asked:
        """Send one sentence; refuse when the session is not ready or a turn is still running.

        A refusal carries its reason, read under the same lock that decides it.
        """
        if not text.strip():
            return Asked(False)
        with self._accept_lock:
            reason = self._refusal()
            if reason is not None:
                return Asked(False, reason)
            self._turn_active = True  # a second sentence before the worker picks this one up waits
            self._inbox.put(text)
        return Asked(True)

    def accepts_text(self) -> bool:
        """Connected, between turns, and not stopping."""
        return self._refusal() is None

    def _refusal(self) -> str | None:
        """Why a sentence would not be taken right now; ``None`` when it would."""
        if not self.is_running():
            return _REFUSED_ENDED
        if self._stop:
            return _REFUSED_ENDING
        if self._turn_active:
            return _REFUSED_BUSY
        if not self._ready:
            return _REFUSED_CONNECTING
        return None

    def is_stopping(self) -> bool:
        """The conversation is ending: it was asked to, failed, or is winding down for any reason; once ended, too."""
        return self._stop

    def stop(self) -> None:
        """Application-host shutdown hook (``AppHost.close``): the same as :meth:`request_stop`."""
        self.request_stop()

    def request_stop(self) -> None:
        """End the whole conversation and release the hardware.

        A turn waiting on the model is cancelled at once; the request in flight is abandoned (the
        endpoint may still be computing it). For a robot action already executing the wait ends at once:
        its step is reported as not waited for, the turn ends, and the hardware is released once the
        action has returned. An announced step whose action had not started is reported as not run.
        Either way the conversation starts no model request or action after the stop.
        """
        self._stop = True
        self._cancel.set()
        self._cancel_turn()

    def _cancel_turn(self) -> None:
        """Ask the session's loop, from any thread, to end the running turn (see :meth:`_end_turn`)."""
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._end_turn)
        except RuntimeError:  # the loop closed in between: that turn is already over
            logger.debug("conversation loop already closed; nothing to cancel")

    def _end_turn(self) -> None:
        """On the loop: cancel the running turn, unless a robot action is executing.

        Cancelling then would skip the hooks still to run after the action, the chat's own report of the
        step among them, while the hardware command runs on regardless; the stop ends the wait for the
        action instead, and the rail then ends the turn.
        """
        task, rail = self._turn_task, self._rail
        acting = rail is not None and rail.acting
        if task is None or task.done() or acting:
            return
        task.cancel()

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
        # A log record keeps the Runtime's bound on one text (with its truncation marker).
        handler = LogCapture(lambda data: self.events.put(("log", data)), self._sanitizer(bounded=True))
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
        except _TurnFailed as exc:  # the turn logged it and told the page; the conversation ends with it
            if isinstance(exc.__cause__, HardwareCleanupError):  # cleanup evidence, as for a failed connect
                hardware_error = exc.__cause__
            self._outcome = {
                "ok": False,
                "error": f"{_TURN_FAILED}{exc.reason}",
                "error_code": exc.code,
                "log_tail": handler.log_tail(),
            }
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
                "error": self._sanitize(failure_reason(exc)),
                "error_code": error_code(exc),
                "log_tail": handler.log_tail(),
            }
        finally:
            # From here the conversation is ending, whatever ended it: a gate must wait for it, not end it.
            self._stop = True
            self._ready = False
            self._turn_active = False
            errors = (f"hardware cleanup unconfirmed: {hardware_error}",) if hardware_error is not None else ()
            try:
                report = self._settle(session, errors)
                released, report = self._finish_admission_captured(report, handler, loggers)
                if not released and report.pending_work:
                    # A helper (an abandoned connect, an inference call) is still running: keep the
                    # lease, say so on the page, wait for it to return, then disconnect and account again.
                    self.events.put(("cleanup_wait", {"pending_work": self._sanitize(list(report.pending_work))}))
                    logger.warning("等待进行中的硬件调用结束后再断开: %s", ", ".join(report.pending_work))
                    report = self._settle(session, errors, deferred=True)
                    released, report = self._finish_admission_captured(report, handler, loggers)
                if not released:  # part of the log tail the page shows, after what the release attempt logged
                    logger.warning("机械臂未确认放开：%s", self._sanitize(cleanup_report_message(report)))
            finally:
                _detach_log(handler, loggers)
            self._events_finished(released, report, handler.log_tail())

    def _events_finished(self, released: bool, report: CleanupReport, log_tail: str) -> None:
        """Publish the single terminal event, carrying cleanup uncertainty when there is any.

        An unconfirmed release is reported on its own, as ``cleanup_blocked`` and ``cleanup_reason``; ``error`` stays
        the failure the conversation ended with, if any (a stop or a normal end has none), so the page diagnoses that
        failure from its own text and adds the release once. ``log_tail`` is read once the release was tried, so it
        holds what that attempt logged and, when it is not confirmed, why: an outcome written before the release (a
        failure) carries it, and so does every ending whose release is not confirmed, a stop or a normal end included.
        """
        outcome = dict(self._outcome or {"ok": True})
        if self._outcome is not None or not released:
            outcome["log_tail"] = log_tail
        if not released:
            outcome["ok"] = False
            outcome["cleanup_blocked"] = True
            outcome["cleanup_reason"] = cleanup_report_message(report)
        self._publish_finished(outcome)

    def _publish_finished(self, outcome: dict[str, Any]) -> None:
        """Record and publish ``chat_finished``; its texts are redacted (a cleanup error may quote config)."""
        for key in ("error", "cleanup_reason", "log_tail"):
            if key in outcome:
                outcome[key] = self._sanitize(outcome[key])
        self._finished = outcome
        self.events.put(("chat_finished", outcome))

    def _serve(self, session: Any, agent_cfg: RobotAgentConfig) -> None:
        """While connected: build the agent, then take one sentence at a time.

        One event loop for the whole session — the agent's asyncio primitives bind to
        the loop of their first await, and a new loop each turn fails on turn two.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        agent = None
        try:
            self._serve_rails(session, agent_cfg)
            # The chat prompt replaces the builder's, so carry the body's motion constraints over.
            agent_cfg.execution.stepagent.system_prompt = (agent_cfg.execution.stepagent.system_prompt or "") + (
                body_motion_constraints(session.describe())
            )
            agent = self._build_agent(session, agent_cfg)
            if not self._runs_calls_one_at_a_time(agent):  # see "One call at a time"; nothing ran yet
                raise RuntimeError(_CALLS_RUN_TOGETHER)
            self._cancel.raise_if_set()  # a stop while the agent was built must not open the input
            self._ready = True
            self.events.put(("chat_ready", {"body": self._body_key}))
            while not self._stop:
                text = self._next_sentence()
                if text is not None:
                    self._turn(loop, agent, text)
        finally:
            self._ready = False
            self._loop = None
            try:
                _close_loop(loop, agent)
            finally:
                self._facts.flush()  # what the agent reported while its leftover tasks unwound
                asyncio.set_event_loop(None)

    def _next_sentence(self) -> str | None:
        """The next sentence from the page, or ``None`` after one poll period without one."""
        try:
            return self._inbox.get(timeout=_INBOX_POLL_S)
        except queue.Empty:
            return None

    def _turn(self, loop: asyncio.AbstractEventLoop, agent: Any, text: str) -> None:
        """Run one turn; tool calls, thoughts and prose stream out through the rail.

        A stop ends the conversation (``RunCancelled``), and so does a turn that fails unexpectedly
        (``_TurnFailed``, after the turn's failure is published); either way every task on the loop is
        cancelled first, so everything the agent reported precedes ``turn_finished``. An error answer of
        the agent's own is a failed turn the conversation survives. ``turn_finished`` is published only
        after the turn stops counting as active, so a page that reacts to it by asking ``accepts_text``
        sees the input open again — or closed, when the conversation is ending.
        """
        self._turn_active = True  # already set by ``ask``; kept for callers that queue directly
        if self._rail is not None:  # an earlier turn cancelled inside a hook may have left it set
            self._rail.acting = False
        self.events.put(("turn_started", {"text": self._sanitize(text)}))
        task = loop.create_task(self._drive(agent, text))
        self._turn_task = task
        if self._cancel.is_set():  # a stop that landed before the task existed
            task.cancel()
        finished: dict[str, Any] | None = None
        try:
            result = loop.run_until_complete(task)
            self._cancel.raise_if_set()  # a turn that wound down after a stop still ends the conversation
        except (RunCancelled, asyncio.CancelledError):
            # The conversation ends: whatever the agent still runs on this loop stops here, so all it
            # reported precedes the end.
            _cancel_tasks(loop, asyncio.all_tasks(loop))
            finished = {"ok": True, "stopped": True}
            raise RunCancelled("conversation stopped") from None
        except Exception as exc:
            logger.exception("对话轮次失败")
            # A turn that failed unexpectedly ends the conversation, as a stop does: the agent may still be
            # running part of it on this loop (and would drive the arm), and nothing tells which part.
            self._stop = True
            self._cancel.set()
            _cancel_tasks(loop, asyncio.all_tasks(loop))
            reason = str(self._sanitize(f"{type(exc).__name__}: {exc}"))
            finished = {"ok": False, "error": reason, "error_code": error_code(exc)}
            raise _TurnFailed(reason, error_code(exc)) from exc
        else:
            finished = self._turn_outcome(result)
        finally:
            self._turn_task = None
            self._facts.flush()  # batches whose markers were never read still precede the turn's end
            with self._accept_lock:
                self._turn_active = False
            if finished is not None:
                self.events.put(("turn_finished", finished))

    def _turn_outcome(self, result: dict[str, Any]) -> dict[str, Any]:
        """A finished turn's event. openjiuwen reports a failed turn (endpoint down, rejected key,
        iteration limit) as an answer with ``result_type == "error"``, so that is a failure here too."""
        if result.get("result_type") == "error":
            error = str(result.get("output") or "对话轮次失败")
            logger.warning("对话轮次失败: %s", error)
            return {"ok": False, "error": self._sanitize(error), "error_code": result.get("error_code")}
        return {"ok": True, "result": self._sanitize(result)}

    async def _drive(self, agent: Any, text: str) -> dict[str, Any]:
        """Drive one turn, publishing its fragments and the rail's facts in stream order; return its result.

        Uses ``stream`` rather than ``invoke``: thoughts only arrive chunk by chunk on
        the streaming branch (``react_agent`` forks on ``ctx.extra["_streaming"]``,
        which ``invoke`` always leaves false). Iterating this generator also consumes
        the agent session's stream — the two are one thing, not two.

        A stop that lets the turn run on (an action was executing, see :meth:`_end_turn`) leaves the
        stream to be read to its end, so the agent winds down on its own; nothing more from it is
        shown, because the rail delivers what is left directly.

        The result is reassembled the way openjiuwen does it: prefer ``answer``, else
        join the ``llm_output`` fragments.
        """
        result: dict[str, Any] | None = None
        parts: list[str] = []
        thought, answer = _StreamRedactor(self._sanitize), _StreamRedactor(self._sanitize)
        inputs = {"query": text, "conversation_id": self._conversation_id}
        stream = agent.stream(inputs)
        try:
            async for chunk in stream:
                kind = getattr(chunk, "type", None)
                payload = getattr(chunk, "payload", None)
                if self._cancel.is_set():
                    self._facts.flush()
                    continue
                if not isinstance(payload, dict):
                    continue
                content = payload.get("content")
                if kind == _FACT_CHUNK:
                    # Rail facts come after a model call has returned: all it streamed is here.
                    self._land(thought, answer)
                    batch = payload.get("batch")
                    if isinstance(batch, int):
                        self._facts.release(batch)
                elif kind == "llm_reasoning" and isinstance(content, str) and content:
                    self._put_text("thinking_delta", thought.feed(content))
                elif kind == "llm_output" and isinstance(content, str):
                    parts.append(content)
                    self._put_text("answer_delta", answer.feed(content))
                elif kind == "answer":
                    self._land(thought, answer)
                    result = dict(payload)
            if not self._cancel.is_set():
                self._land(thought, answer)
        except Exception:
            # The turn fails and ends the conversation (:meth:`_turn`). Stop the agent before closing its
            # stream below: the close takes several loop iterations, in which it would otherwise go on
            # running tools and asking the model. With the token set its rail skips both, as after a stop.
            self._stop = True
            self._cancel.set()
            raise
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

    def _land(self, thought: _StreamRedactor, answer: _StreamRedactor) -> None:
        """The model call's whole text has arrived: show what its fragments still held back."""
        self._put_text("thinking_delta", thought.finish())
        self._put_text("answer_delta", answer.finish())

    def _put_text(self, tag: str, text: str) -> None:
        if text:
            self.events.put((tag, text))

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

    # ------------------------------------------------------------------ internals
    def _build_agent_config(self) -> RobotAgentConfig:
        """The conversation's agent config (see :func:`chat_agent_config`); construction connects nothing."""
        return chat_agent_config(
            self._config_data, body_key=self._body_key, workspace=self._workspace, model_spec=self._model_spec
        )

    def _open_session(self) -> Any:
        """Admit the prepared binding (:meth:`prepare`) and build the (unconnected) session.

        The session runs the agent, so its binding takes the detector services a task run would
        (``include_sidecars``); the caller applies the connection-time settings the runtime
        worker applies once the session is bound for cleanup.
        """
        admission = self._admission
        if admission is None:
            raise ValueError(_NO_ADMISSION)
        self.prepare()  # done by the page before it took the hardware; only a host that did not leaves it to here
        self._lease = admission.admit(self._binding, operations.CHAT_SESSION, stop=self.request_stop)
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

    def _sanitizer(self, *, bounded: bool) -> Sanitizer:
        """Redact the configured credentials (task config and the applied model); ``bounded`` keeps the default
        text bound (with its truncation marker), otherwise no text is cut short."""
        model = asdict(self._model_spec) if self._model_spec is not None else {}
        config = {"config": self._config_data, "model": model}
        return Sanitizer(config) if bounded else Sanitizer(config, max_text=None)

    def _build_agent(self, session: Any, agent_cfg: RobotAgentConfig) -> Any:
        """Build the agent; a test seam, otherwise the framework builder."""
        return (self._agent_factory or build_robot_agent)(session, agent_cfg)

    def _serve_rails(self, session: Any, agent_cfg: RobotAgentConfig) -> None:
        """Install the conversation's rails: step facts/prose plus the reach cap."""
        emitter = _ChatEmitter(self._sanitize)
        self._rail = _ChatRail(
            emitter, session, should_stop=self._cancel.is_set, facts=self._facts, redact=self._sanitize
        )
        agent_cfg.extra_rails = list(agent_cfg.extra_rails or []) + [
            StepReachRail(session, max_step_mm=self._max_step_mm),
            self._rail,
        ]

    def _real_session_config(self) -> dict[str, Any]:
        """The config the live session runs with — the same snapshot a task run would execute."""
        return execution_config(
            self._config_data,
            body_key=self._body_key,
            model_spec=self._model_spec,
            disable_vision=self._disable_vision,
        )

    def _finish_admission_captured(
        self, report: CleanupReport, handler: LogCapture, loggers: tuple[Any, ...]
    ) -> tuple[bool, CleanupReport]:
        """:meth:`_finish_admission`, capturing this conversation's records whenever its lease is still held.

        Capture pauses before a clear report is recorded, as in the runtime worker: once the lease is free another
        operation may start, and its records are not this conversation's. A finish that does not confirm the release
        keeps the lease, so capture resumes: why the release is not confirmed is logged next and belongs in the tail.
        """
        if report.released:
            for log in loggers:
                log.removeHandler(handler)
        released, report = self._finish_admission(report)
        if not released:
            for log in loggers:
                log.addHandler(handler)
        return released, report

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
    - ``parallel_tool_calls`` off. The builder refuses it for any body that moves, and only after
      the hardware is connected; the conversation needs it honoured (see "One call at a time" in the
      module docstring).
    - skills off. Task skill workflows start with ``home``, which a turn must not do unasked.
    - visual feedback only when the YAML sets it: an absent or null switch is off rather than
      the stepagent default, because it pushes a frame after every motion and needs a vision
      model (a text-only endpoint rejects it and every later turn). Any value the YAML does set
      is validated as usual.

    The agent block is checked like a Runtime task's (``runtime_agent_block``): a mapping without
    host-owned keys such as ``workspace`` or ``model``. With parallel calls forced off, the checks the
    builder repeats after connecting (diagnosis needs tracing; tracing excludes parallel calls) hold here.
    """
    agent = copy.deepcopy(runtime_agent_block(config_data))
    execution = _section(agent, "execution", "agent")
    stepagent = _section(execution, "stepagent", "agent.execution")
    stepagent.update(
        mode="tool", system_prompt=CHAT_PROMPT_TEMPLATE.format(robot_name=body_key), parallel_tool_calls=False
    )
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


def _close_loop(loop: asyncio.AbstractEventLoop, agent: Any) -> None:
    """Cancel what the agent left on the session's loop and let it unwind, then release the agent and close the loop.

    The agent's tools and rails are released only after its leftover tasks have unwound, on the same loop.
    """
    try:
        _cancel_tasks(loop, asyncio.all_tasks(loop))
        loop.run_until_complete(loop.shutdown_asyncgens())
    finally:
        try:
            close = getattr(agent, "close", None)
            if callable(close):
                loop.run_until_complete(close())
        finally:
            loop.close()


def _stopped_waiting(exc: BaseException | None) -> bool:
    """Whether ``exc`` is, or was caused by, the session's stop ending the wait for an action (``RunCancelled``)."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, RunCancelled):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def _cancel_tasks(loop: asyncio.AbstractEventLoop, tasks: set[asyncio.Task[Any]]) -> None:
    """Cancel those of ``tasks`` still pending on the idle ``loop`` and let each unwind."""
    pending = [task for task in tasks if not task.done()]
    for task in pending:
        task.cancel()
    if pending:
        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))


def _detach_log(handler: LogCapture, loggers: tuple[Any, ...]) -> None:
    """Stop capturing for this conversation (idempotent)."""
    for log in loggers:
        log.removeHandler(handler)
    handler.close()


def _section(parent: dict[str, Any], key: str, path: str) -> dict[str, Any]:
    """A copy of one nested config block; absent or null is empty, anything but a mapping is an error."""
    value = parent.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"{path}.{key} must be a mapping")
    return dict(value)
