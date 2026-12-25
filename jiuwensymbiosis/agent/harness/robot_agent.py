"""Own one Core agent's tool and callback registrations, never its hardware."""

from __future__ import annotations

import asyncio
import json
from copy import copy
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from jiuwensymbiosis.agent.abstractions import (
    AbilityManager,
    AbortError,
    AgentCard,
    AgentRail,
    ReActAgent,
    ReActAgentConfig,
    Tool,
    create_turn_session,
    release_agent_session,
)
from jiuwensymbiosis.agent.cancel import RunCancelled, cancellable_call
from jiuwensymbiosis.agent.observation import tool_call_outcome
from jiuwensymbiosis.agent.trace import TraceRail
from jiuwensymbiosis.api.actions import ACTIONS
from jiuwensymbiosis.api.receipt_log import complete_call, current_log, is_recorded, record_call
from jiuwensymbiosis.api.receipts import CallStatus
from jiuwensymbiosis.rails.tool_args import coerce_tool_args, dispatched_action
from jiuwensymbiosis.tools.dispatch import (
    ActionDispatch,
    begin_dispatch,
    dispatch_for,
    dispatch_scope,
    end_dispatch,
    prepare_call,
    reject_call,
    take_pending,
)


@dataclass(frozen=True)
class _Workspace:
    root_path: str


class _OwnedTool(Tool):
    """Give caller-supplied tools a private card. Core rewrites its ID in place."""

    def __init__(self, tool, owner_id):
        card = copy(tool.card)
        card.stateless = False
        card.id = AbilityManager.qualify_tool_id(card, owner_id)
        super().__init__(card)
        self._tool = tool

    def is_parallel_safe(self) -> bool:
        return bool(self._tool.is_parallel_safe())

    async def invoke(self, inputs, **kwargs):
        # Core decorates each Tool instance on construction. Enter the class
        # implementation once, using the outer registration for lifecycle events.
        return await type(self._tool).invoke(self._tool, inputs, **kwargs)

    async def stream(self, inputs, **kwargs):
        async for item in type(self._tool).stream(self._tool, inputs, **kwargs):
            yield item


class _Conversations:
    """Scope Core storage to this agent, keeping business IDs visible to rails."""

    def __init__(self) -> None:
        self.owned: dict[str | None, str] = {}

    def session_id(self, conversation_id: str | None) -> str:
        # InMemoryCheckpointer.release removes prefix matches. Never release
        # user-provided IDs, or concatenate them onto a shared session prefix.
        if conversation_id not in self.owned:
            self.owned[conversation_id] = f"sym-{uuid4().hex}"
        return self.owned[conversation_id]

    def new_turn(self, card, inputs):
        public_id = inputs.get("conversation_id") if isinstance(inputs, dict) else None
        return create_turn_session(card, self.session_id(public_id), inputs)


def _call_details(ctx: Any) -> tuple[str, dict[str, Any]]:
    name = ctx.inputs.tool_name
    return dispatched_action(name if isinstance(name, str) else "", coerce_tool_args(ctx.inputs.tool_args))


class _ReceiptRail(AgentRail):
    """Allocate before any other rail can veto the call. Admission stays with the guard."""

    async def before_tool_call(self, ctx):
        prepare_call(ctx, _call_details(ctx)[0])


class _ToolGuard(AgentRail):
    """Reject global resource IDs and malformed JSON before Core's fallback/repair."""

    def __init__(self, robot_session: Any) -> None:
        super().__init__()
        self.robot_session = robot_session
        self.names: frozenset[str] = frozenset()

    def _cancelled(self):
        token = getattr(self.robot_session, "cancel_token", None)
        return token is not None and token.is_set()

    async def before_model_call(self, ctx):
        if self._cancelled():
            ctx.request_force_finish({"result_type": "stopped", "output": "cancelled"})

    async def on_tool_exception(self, ctx):
        # A callback can request a retry even after the adapter already ran.
        ctx.consume_retry_request()
        self._observe(ctx, interrupted=True)

    async def after_tool_call(self, ctx):
        try:
            self._observe(ctx)
        finally:
            end_dispatch(ctx)
        if self._cancelled():
            ctx.request_force_finish({"result_type": "stopped", "output": "cancelled"})

    def _observe(self, ctx, *, interrupted=False):
        """Fill only gaps at Core's boundary, never replace the adapter's own facts."""
        if current_log() is None:
            return
        state = dispatch_for(ctx)
        if state is None:
            # A foreign rail may have interrupted the preflight for an unknown reason.
            take_pending(ctx)
            return
        call_id = state.call_id
        if call_id is None or state.started or is_recorded(call_id):
            # An adapter's actual result cannot be reconstructed from a tool envelope.
            return
        raw, ok, _ = tool_call_outcome(ctx, self.robot_session, interrupted=interrupted)
        action, params = _call_details(ctx)
        error = getattr(ctx, "exception", None)
        tool_failed = error is not None or (raw is not None and not ok)
        if self._cancelled() or isinstance(error, (RunCancelled, asyncio.CancelledError)):
            record_call(call_id, action, params, None, status="cancelled", reason="cancelled")
        elif tool_failed and (action in ACTIONS or ctx.inputs.tool_name == "robot_control"):
            # A Core schema rejection can precede even LocalFunction's signature.bind.
            record_call(call_id, action, params, None, status="rejected", reason="tool_rejected_before_adapter")
        elif raw is not None or getattr(ctx.inputs, "tool_msg", None) is not None:
            record_call(call_id, action, params, {"ok": ok}, reason=None if ok else "tool_failure")
        else:
            return  # No proof of dispatch, refusal or completion. Freeze as interrupted.
        complete_call(call_id)

    @staticmethod
    def _refuse(ctx, reason: str, status: CallStatus = "rejected") -> None:
        if current_log() is not None:
            reject_call(*_call_details(ctx), reason, ctx=ctx, status=status)

    async def before_tool_call(self, ctx):
        if ctx.has_force_finish_request:
            self._refuse(ctx, "stopped", "interrupted")
            return
        if self._cancelled():
            self._refuse(ctx, "cancelled", "cancelled")
            ctx.request_force_finish({"result_type": "stopped", "output": "cancelled"})
            return
        name = ctx.inputs.tool_name
        if getattr(ctx, "retry_attempt", 0):
            self._refuse(ctx, "implicit_retry")
            raise AbortError("Implicit robot tool retries are disabled")
        if (
            not isinstance(name, str)
            or name not in self.names
            or not any(card.name == name for card in ctx.agent.ability_manager.list())
        ):
            self._refuse(ctx, "unregistered_tool")
            raise AbortError(f"Unregistered tool: {name}")
        args = ctx.inputs.tool_args
        try:
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise ValueError("expected a JSON object")
        except (ValueError, RecursionError) as exc:
            self._refuse(ctx, "invalid_tool_arguments")
            raise AbortError(f"Invalid tool arguments: {exc}") from exc
        run_sync = self._run_sync if self.robot_session is not None else None
        begin_dispatch(ctx, ActionDispatch(run_sync, call_id=take_pending(ctx)), cancel_error=RunCancelled)

    async def _run_sync(self, call):
        # The helper owns the work registration until the adapter actually exits.
        # Core may abandon the wait earlier. Propagate the safety target context.
        token = self.robot_session.cancel_token
        if token is None:
            # Synchronous hosts own this thread (e.g. Cruzr HighGUI). Only
            # a host with a cancellation lease can safely abandon a helper.
            return call()

        def invoke():
            token.raise_if_set()
            return call()

        try:
            return await asyncio.to_thread(cancellable_call, invoke, token)
        except asyncio.CancelledError:
            token.set()
            raise


class RobotReActAgent:
    """Initialize on first use. A closed or partially initialized agent cannot run."""

    def __init__(
        self,
        *,
        model,
        system_prompt=None,
        tools=None,
        rails=None,
        max_iterations=15,
        workspace=None,
        parallel_tool_calls=False,
        robot_session=None,
        extra_tools=None,
        _builder_tools=False,
    ) -> None:
        self.owner_id = uuid4().hex
        self.react_agent = ReActAgent(AgentCard(id=self.owner_id, name="robot", description="Robot control"))
        config = ReActAgentConfig(
            prompt_template=[{"role": "system", "content": system_prompt or ""}],
            max_iterations=max_iterations,
            parallel_tool_calls=parallel_tool_calls,
            workspace=_Workspace(str(workspace)) if workspace is not None else None,
            model_client_config=getattr(model, "model_client_config", None),
            model_config_obj=getattr(model, "model_config", None),
        )
        self.react_agent.configure(config)
        self.react_agent.set_llm(model)
        self.ability_manager = self.react_agent.ability_manager
        self._guard = _ToolGuard(robot_session)
        # Direct factory callers own their tools. The builder creates fresh
        # instances except for explicitly supplied extra_tools.
        borrowed = {id(tool) for tool in extra_tools or ()}
        self._tools = []
        for tool in tools or ():
            if not _builder_tools or id(tool) in borrowed or tool.card.stateless:
                tool = _OwnedTool(tool, self.owner_id)
            self._tools.append(tool)
        # Check the final name after all other before_tool_call hooks and
        # release per-call state only after recovery observers have run.
        self._rails = sorted(rails or (), key=lambda rail: rail.priority, reverse=True)
        self._guard.priority = min((rail.priority for rail in self._rails), default=0) - 1
        self._rails.append(self._guard)
        if current_log() is not None:
            receipts = _ReceiptRail()
            receipts.priority = self._rails[0].priority + 1
            self._rails.insert(0, receipts)
        self.conversations = _Conversations()
        self._traces = [rail for rail in self._rails if isinstance(rail, TraceRail)]
        self._tools_released = False
        self._registered: list[AgentRail] = []
        self._initialized = False
        self._closed = False
        self._lock = asyncio.Lock()

    async def ensure_initialized(self) -> None:
        async with self._lock:
            if self._closed:
                raise RuntimeError("Robot agent is closed")
            if self._initialized:
                return
            try:
                names = set()
                for tool in self._tools:
                    if tool.card.name in names:
                        raise ValueError(f"Duplicate tool: {tool.card.name}")
                    names.add(tool.card.name)
                    self.ability_manager.add_ability(tool.card, tool)
                for rail in self._rails:
                    # Register for rollback before init, which itself can add tools.
                    self._registered.append(rail)
                    await self.react_agent.register_rail(rail)
                self._guard.names = frozenset(card.name for card in self.ability_manager.list())
                self._initialized = True
            except BaseException as exc:
                try:
                    await self._teardown()
                except BaseException as cleanup:
                    exc.add_note(f"Agent rollback failed: {cleanup}")
                raise

    async def invoke(self, inputs, session=None, **kwargs):
        await self.ensure_initialized()
        # Core skips AFTER_TOOL_CALL on CancelledError. Own the binding for
        # the whole invoke call without subclassing or replacing Core's AbilityManager.
        with dispatch_scope():
            if session is not None:
                return await self.react_agent.invoke(inputs, session=session, **kwargs)
            session = self.conversations.new_turn(self.react_agent.card, inputs)
            await session.pre_run(inputs=inputs if isinstance(inputs, dict) else None)
            try:
                result = await self.react_agent.invoke(inputs, session=session, **kwargs)
                await self.react_agent.context_engine.save_contexts(session)
            except BaseException as primary:
                # Core persists aborted turns itself. Only close the stream here.
                try:
                    await session.close_stream()
                except BaseException as cleanup:
                    primary.add_note(f"Closing turn stream failed: {cleanup!r}")
                raise
            await session.post_run()
            return result

    async def stream(self, inputs, session=None, **kwargs):
        """Keep tools and rails registered across the conversation's streamed turns."""
        await self.ensure_initialized()
        if session is None:
            # Core.stream owns pre_run, stream closure and commit for AgentSession.
            session = self.conversations.new_turn(self.react_agent.card, inputs)
        stream = self.react_agent.stream(inputs, session=session, **kwargs)
        try:
            while True:
                # Never carry a ContextVar token across yield. Consumers can
                # resume or close an async generator from another task.
                try:
                    with dispatch_scope():
                        chunk = await anext(stream)
                except StopAsyncIteration:
                    break
                yield chunk
        finally:
            with dispatch_scope():
                await stream.aclose()

    async def close(self) -> None:
        async with self._lock:
            await self._teardown()

    async def _teardown(self) -> None:
        # Closing forbids new work immediately. Retain failed cleanup steps so
        # a subsequent close can finish them without repeating successful ones.
        self._closed = True
        self._guard.names = frozenset()
        errors = []
        for rail in reversed(self._registered.copy()):
            try:
                await self.react_agent.unregister_rail(rail)
                self._registered.remove(rail)
            except Exception as exc:
                errors.append(exc)
        if not self._tools_released:
            try:
                self.ability_manager.teardown_tools()
                self._tools_released = True
            except Exception as exc:
                errors.append(exc)
        # The session retains its own reference for a final save on disconnect.
        for trace in self._traces.copy():
            try:
                trace.close()
                self._traces.remove(trace)
            except Exception as exc:
                errors.append(exc)
        for key, session_id in list(self.conversations.owned.items()):
            try:
                await release_agent_session(self.react_agent, session_id)
                del self.conversations.owned[key]
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("Robot agent cleanup failed", errors)


def create_agent(model: Any, **kwargs: Any) -> RobotReActAgent:
    """Single-robot factory, also exposed under the legacy create_deep_agent name."""
    return RobotReActAgent(model=model, **kwargs)
