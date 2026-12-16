"""Python Core stores tool objects globally. Verify the actual owner registrations."""

import asyncio
from uuid import uuid4

import pytest

from jiuwensymbiosis.agent import abstractions, build_robot_agent, create_deep_agent
from jiuwensymbiosis.agent.abstractions import AgentRail, LocalFunction, ToolCard
from jiuwensymbiosis.agent.mock_model import build_mock_model
from tests.mocks.scripted_agent import Script, robot

if abstractions.CORE_BACKEND != "python":
    pytest.skip("Runner.resource_mgr is specific to Python Core", allow_module_level=True)

Runner = abstractions.Runner


@pytest.mark.parametrize(
    "source,stateless,reverse_close",
    [
        ("builder", True, False),
        ("builder", True, True),
        ("builder", False, False),
        ("builder", False, True),
        ("direct", True, False),
        ("direct", False, True),
        ("empty-list", False, False),
        ("empty-tuple", True, True),
    ],
)
def test_shared_tool_has_independent_registrations(tmp_path, stateless, source, reverse_close):
    name = "echo_" + uuid4().hex
    calls = []
    shared = LocalFunction(
        card=ToolCard(name=name, description="echo", stateless=stateless), func=lambda: calls.append(name)
    )
    original_id = shared.card.id

    def build(session, path):
        config = Script(path, (name, {})).config
        if source != "builder":
            kwargs = {"empty-list": {"extra_tools": []}, "empty-tuple": {"extra_tools": ()}}
            return create_deep_agent(config.model, tools=[shared], workspace=path, **kwargs.get(source, {}))
        config.extra_tools = [shared]
        return build_robot_agent(session, config)

    with robot() as a, robot() as b:
        first, second = build(a, tmp_path / "a"), build(b, tmp_path / "b")
        try:
            for agent in (first, second):
                asyncio.run(agent.ensure_initialized())
            if reverse_close:
                first, second = second, first
            first_id = next(card.id for card in first.ability_manager.list() if card.name == name)
            second_id = next(card.id for card in second.ability_manager.list() if card.name == name)
            assert first_id != second_id
            assert shared.card.id == original_id
            assert Runner.resource_mgr.get_tool(first_id) is not None
            asyncio.run(first.close())
            assert not Runner.resource_mgr.get_tool(first_id)
            assert Runner.resource_mgr.get_tool(second_id) is not None
            asyncio.run(second.invoke({"query": "echo", "conversation_id": uuid4().hex}))
            assert calls == [name]
        finally:
            asyncio.run(first.close())
            asyncio.run(second.close())
        assert not Runner.resource_mgr.get_tool(second_id)


async def test_unregister_skill_rail_removes_only_its_tools_and_hint():
    from jiuwensymbiosis.agent import SkillUseRail

    rail = SkillUseRail(capabilities=["motion.base"])
    extra = LocalFunction(card=ToolCard(name="hello", description="hello"), func=lambda: "hi")
    agent = create_deep_agent(build_mock_model(), tools=[extra], rails=[rail])
    try:
        await agent.ensure_initialized()
        core = agent.react_agent
        ids = {card.name: card.id for card in agent.ability_manager.list()}
        assert set(ids) == {"hello", "list_skill", "skill_tool"}
        assert "list_skill" in core.system_prompt_builder.build()
        await core.unregister_rail(rail)
        assert "list_skill" not in core.system_prompt_builder.build()
        assert [card.name for card in core.ability_manager.list()] == ["hello"]
        assert Runner.resource_mgr.get_tool(ids["hello"])
        for name in ("list_skill", "skill_tool"):
            assert not Runner.resource_mgr.get_tool(ids[name])
    finally:
        await agent.close()


async def test_legacy_factory_defaults():

    agent = create_deep_agent(build_mock_model())
    try:
        assert agent.react_agent.config.workspace is None
        assert agent.react_agent.config.max_iterations == 15
        assert not agent.react_agent.config.parallel_tool_calls
        result = await agent.invoke({"query": "hi", "conversation_id": uuid4().hex})
        assert result["result_type"] == "answer"
    finally:
        await agent.close()


async def test_tool_lifecycle_emitted_once(tmp_path, monkeypatch):
    framework = Runner.callback_framework
    trigger = framework.trigger
    events = []

    async def capture(event, *args, **kwargs):
        if kwargs.get("tool_name") == "probe" and event.endswith(("tool_call_started", "tool_call_finished")):
            events.append((event, kwargs["tool_id"]))
        return await trigger(event, *args, **kwargs)

    monkeypatch.setattr(framework, "trigger", capture)
    tool = LocalFunction(card=ToolCard(name="probe", description="probe"), func=lambda: "ok")
    agent = create_deep_agent(Script(tmp_path, ("probe", {})).config.model, tools=[tool])
    try:
        await agent.invoke({"query": "probe"})
        (card,) = agent.ability_manager.list()
        assert [key for _, key in events] == [card.id, card.id]
        assert events[0][0].endswith("tool_call_started")
        assert events[1][0].endswith("tool_call_finished")
    finally:
        await agent.close()


async def test_close_releases_private_sessions_only(tmp_path):
    store = abstractions.CheckpointerFactory.get_checkpointer()
    script = Script(tmp_path)
    agent = create_deep_agent(script.config.model)
    public = uuid4().hex
    other = public + "0"
    external = abstractions.create_agent_session(session_id=other, card=agent.react_agent.card)
    await external.pre_run()
    try:
        await agent.invoke({"query": "caller", "conversation_id": other}, session=external)
        await external.post_run()
        await agent.invoke({"query": "first turn", "conversation_id": public})
        await agent.invoke({"query": "second turn", "conversation_id": public})
        assert "first turn" in script.requests[-1]
        await agent.invoke({"query": "separate", "conversation_id": other})
        assert "first turn" not in script.requests[-1]
        assert "caller" not in script.requests[-1]
        ids = tuple(agent.conversations.owned.values())
        assert len(set(ids)) == 2
        for sid in ids:
            assert await store.session_exists(sid)
        await agent.close()
        for sid in ids:
            assert not await store.session_exists(sid)
        assert await store.session_exists(other)
    finally:
        await agent.close()
        await store.release(other)


async def test_failed_close_can_retry_only_unfinished_cleanup(monkeypatch):
    from unittest.mock import Mock

    class Flaky(AgentRail):
        attempts = 0

        def uninit(self, agent):
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("unregister failed")

    rail = Flaky()
    agent = create_deep_agent(build_mock_model(), rails=[rail])
    await agent.ensure_initialized()
    teardown = Mock(wraps=agent.ability_manager.teardown_tools)
    monkeypatch.setattr(agent.ability_manager, "teardown_tools", teardown)
    with pytest.raises(ExceptionGroup) as caught:
        await agent.close()
    assert "unregister failed" in str(caught.value.exceptions[0])
    with pytest.raises(RuntimeError, match="closed"):
        await agent.ensure_initialized()
    await agent.close()
    await agent.close()
    assert rail.attempts == 2
    teardown.assert_called_once()


@pytest.mark.parametrize("stream", [False, True])
async def test_private_storage_id_is_not_a_prompt_field(tmp_path, monkeypatch, stream):
    from jiuwensymbiosis.agent.mock_model import AssistantMessageChunk

    script = Script(tmp_path)
    requests = []
    inputs = {"query": "test", "conversation_id": "public-id", "parent_session_id": "parent-id"}
    expected = inputs.copy()
    store = abstractions.CheckpointerFactory.get_checkpointer()
    pre_run = store.pre_agent_execute

    async def capture(session, inputs):
        requests.append((inputs.copy(), session.config().get_env(abstractions.KV_CACHE_AFFINITY_PARENT_SESSION_ID_ENV)))
        await pre_run(session, inputs)

    async def chunks(messages, **kwargs):
        script.requests.append([m.content for m in messages])
        yield AssistantMessageChunk(content="done")

    monkeypatch.setattr(store, "pre_agent_execute", capture)
    monkeypatch.setattr(script.config.model._client, "stream", chunks)
    agent = create_deep_agent(script.config.model, system_prompt="Session {{conversation_id}}")
    try:
        if stream:
            async for _ in agent.stream(inputs):
                pass
        else:
            await agent.invoke(inputs)
        assert requests == [(expected, "parent-id")]
        assert inputs == expected
        assert "Session public-id" in script.requests[0][0]
        private = agent.conversations.owned["public-id"]
        assert private not in str(script.requests)
        assert agent.react_agent.context_engine.get_context(session_id=private) is not None
    finally:
        await agent.close()
    assert agent.react_agent.context_engine.get_context(session_id=private) is None


@pytest.mark.parametrize("stream", [False, True])
async def test_string_and_omitted_conversation_id_share_default_turns(tmp_path, stream):
    from jiuwensymbiosis.agent.mock_model import AssistantMessageChunk

    script = Script(tmp_path)

    async def chunks(messages, **kwargs):
        yield AssistantMessageChunk(content="done")

    script.config.model._client.stream = chunks
    agent = create_deep_agent(script.config.model)
    try:
        if stream:
            async for _ in agent.stream("first turn"):
                pass
        else:
            await agent.invoke("first turn")
        await agent.invoke({"query": "second turn"})
        assert "first turn" in script.requests[-1]
        assert list(agent.conversations.owned) == [None]
    finally:
        await agent.close()
