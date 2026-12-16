"""Exercise the real rail chain on cancellation, rejection and early termination."""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

from jiuwensymbiosis.agent.abstractions import (
    AbortError,
    AgentCallbackContext,
    AgentRail,
    LocalFunction,
    ToolCard,
    create_agent_session,
)
from jiuwensymbiosis.agent.harness.robot_agent import _ToolGuard, create_agent
from jiuwensymbiosis.agent.mock_model import build_mock_model
from jiuwensymbiosis.tools.dispatch import (
    ActionDispatch,
    begin_dispatch,
    current_dispatch,
    dispatch_for,
    dispatch_scope,
)


@pytest.mark.parametrize("case", ["unknown", "invalid", "stopped", "cancelled"])
async def test_guard_does_not_begin_rejected_dispatch(case):
    from jiuwensymbiosis.agent.cancel import CancelToken

    session = SimpleNamespace(cancel_token=CancelToken())
    guard = _ToolGuard(session)
    guard.names = frozenset({"tool"})
    ctx = AgentCallbackContext(
        agent=SimpleNamespace(ability_manager=SimpleNamespace(list=lambda: [SimpleNamespace(name="tool")])),
        inputs=SimpleNamespace(tool_name="unknown" if case in {"unknown", "stopped"} else "tool", tool_args="{"),
    )
    if case == "stopped":
        ctx.request_force_finish({"output": "original"})
        await guard.before_tool_call(ctx)
        assert ctx.consume_force_finish().result == {"output": "original"}
    elif case == "cancelled":
        session.cancel_token.set()
        await guard.before_tool_call(ctx)
        assert ctx.consume_force_finish().result["result_type"] == "stopped"
    else:
        with pytest.raises(AbortError):
            await guard.before_tool_call(ctx)
    assert not ctx.extra
    assert dispatch_for(ctx) is None


async def test_cancelled_tool_leaves_no_dispatch_in_catching_task(tmp_path):
    from tests.mocks.scripted_agent import Script

    seen = []
    observed_extras = []

    async def interrupted():
        seen.append(current_dispatch())
        raise asyncio.CancelledError

    class ExtraSpy(AgentRail):
        async def before_tool_call(self, ctx):
            observed_extras.append(ctx.extra)

    script = Script(tmp_path, ("interrupted", {}))
    tool = LocalFunction(card=ToolCard(name="interrupted", description="test"), func=interrupted)
    agent = create_agent(
        model=script.config.model,
        system_prompt="test",
        tools=[tool],
        rails=[ExtraSpy()],
        workspace=tmp_path,
        max_iterations=2,
    )
    assert agent.ability_manager is agent.react_agent.ability_manager
    ctx = AgentCallbackContext(agent=agent.react_agent)
    try:
        # A nested invoke must restore its caller, including when the
        # caller catches cancellation and continues in the same task.
        with dispatch_scope():
            outer = ActionDispatch()
            begin_dispatch(ctx, outer)
            with pytest.raises(asyncio.CancelledError):
                await agent.invoke({"query": "cancel", "conversation_id": uuid4().hex})
            assert len(seen) == 1 and seen[0] is not outer
            assert current_dispatch() is outer
            assert observed_extras and all(
                not any(key.startswith("jiuwensymbiosis.dispatch") for key in extra) for extra in observed_extras
            )
        assert dispatch_for(ctx) is None
    finally:
        await agent.close()


async def test_ability_executor_scopes_dispatch_on_cancellation(tmp_path, monkeypatch):
    from jiuwensymbiosis.agent.fast import ability_exec

    seen = []

    async def interrupted(action: str, params: dict):
        seen.append(current_dispatch())
        raise asyncio.CancelledError

    schema = {
        "type": "object",
        "properties": {"action": {"type": "string"}, "params": {"type": "object"}},
        "required": ["action", "params"],
    }
    tool = LocalFunction(card=ToolCard(name="robot_control", description="test", input_params=schema), func=interrupted)
    agent = create_agent(
        model=build_mock_model(), system_prompt="test", tools=[tool], rails=[], workspace=tmp_path, max_iterations=1
    )
    session = create_agent_session(session_id=uuid4().hex, card=agent.react_agent.card)
    ctx = AgentCallbackContext(agent=agent.react_agent, session=session)

    # Execute in this task so a child task cannot mask a leaked ContextVar.
    raw_execute = agent.ability_manager.execute

    async def sequential_execute(exec_ctx, tool_calls, exec_session):
        return await raw_execute(exec_ctx, tool_calls, exec_session, parallel_tool_calls=False)

    monkeypatch.setattr(agent.ability_manager, "execute", sequential_execute)
    try:
        await agent.ensure_initialized()
        await session.pre_run()
        try:
            executor = ability_exec.build_ability_executor(agent, session=session)
            with dispatch_scope():
                outer = ActionDispatch()
                begin_dispatch(ctx, outer)
                with pytest.raises(asyncio.CancelledError):
                    await executor.execute("goto_xyzr", {})
                assert len(seen) == 1 and seen[0] is not outer
                assert current_dispatch() is outer
            assert dispatch_for(ctx) is None
        finally:
            await session.post_run()
    finally:
        await agent.close()


@pytest.mark.parametrize("cancel", [True, False])
async def test_stream_restores_outer_dispatch_on_yield_cancel_and_close(monkeypatch, cancel):
    agent = create_agent(build_mock_model())
    ctx = AgentCallbackContext(agent=agent.react_agent)
    finished = []

    async def stream(*args, **kwargs):
        try:
            begin_dispatch(ctx, ActionDispatch())
            yield "first"
            begin_dispatch(ctx, ActionDispatch())
            raise asyncio.CancelledError
        finally:
            finished.append(True)

    monkeypatch.setattr(agent.react_agent, "stream", stream)
    try:
        with dispatch_scope():
            outer = ActionDispatch()
            begin_dispatch(ctx, outer)
            chunks = agent.stream({"query": "question"})
            assert await anext(chunks) == "first"
            assert current_dispatch() is outer
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await anext(chunks)
            await chunks.aclose()
            assert current_dispatch() is outer
            assert finished == [True]
    finally:
        await agent.close()
