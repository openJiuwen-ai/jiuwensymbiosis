# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for jiuwensymbiosis.agent.abstractions: the re-exports, the rail-context accessors and the tool-call order."""

from __future__ import annotations

import functools

import pytest


class TestAbstractionsImportable:
    def test_symbol_types(self):
        import inspect

        from jiuwensymbiosis.agent.abstractions import (
            AgentRail,
            LocalFunction,
            Model,
            ReActAgent,
            Tool,
            ToolCard,
            ToolOutput,
        )

        assert inspect.isclass(AgentRail)
        assert inspect.isclass(Tool)
        assert inspect.isclass(ToolCard)
        assert inspect.isclass(LocalFunction)
        assert inspect.isclass(ToolOutput)
        assert inspect.isclass(Model)
        assert callable(ReActAgent)


class TestRailContextContract:
    """The rail-context details a host reads beyond the hook API, checked against the installed openjiuwen."""

    def test_a_finish_request_reads_as_requested_until_openjiuwen_consumes_it(self):
        from openjiuwen.core.single_agent.rail.base import AgentCallbackContext

        from jiuwensymbiosis.agent.abstractions import force_finish_requested

        ctx = AgentCallbackContext(agent=None)
        assert force_finish_requested(ctx) is False
        ctx.request_force_finish({"output": "stopped", "result_type": "stopped"})
        assert force_finish_requested(ctx) is True
        assert ctx.consume_force_finish().result == {"output": "stopped", "result_type": "stopped"}
        assert force_finish_requested(ctx) is False

    async def test_a_finish_requested_before_a_guarded_call_keeps_the_call_from_running(self):
        """What a stop between announcing a step and running its action relies on."""
        from types import SimpleNamespace

        from openjiuwen.core.single_agent.rail.base import AgentCallbackContext, AgentCallbackEvent, rail

        from jiuwensymbiosis.agent.abstractions import force_finish_requested

        seen = []

        async def hooks(event, ctx):
            if event == AgentCallbackEvent.BEFORE_TOOL_CALL:
                ctx.request_force_finish({"output": "stopped", "result_type": "stopped"})
                seen.append(force_finish_requested(ctx))

        class Agent:
            agent_callback_manager = SimpleNamespace(execute=hooks)
            ran = False

            @rail(before=AgentCallbackEvent.BEFORE_TOOL_CALL, after=AgentCallbackEvent.AFTER_TOOL_CALL)
            async def call_tool(self, ctx):
                self.ran = True
                return "ran"

        agent = Agent()
        await agent.call_tool(AgentCallbackContext(agent=agent))

        # What happens to the request afterwards (returned, consumed or left for the loop) differs by version.
        assert seen == [True] and not agent.ran

    async def test_a_chunk_a_rail_writes_reaches_the_agent_s_stream_reader_in_order(self, tmp_path):
        from jiuwensymbiosis.agent import RobotAgentConfig, build_robot_agent
        from jiuwensymbiosis.agent.abstractions import AgentRail, write_stream_chunk
        from jiuwensymbiosis.agent.mock_model import build_mock_model
        from tests.helpers import make_mock_session

        written = []

        class Marking(AgentRail):
            async def before_model_call(self, ctx):
                written.append(await write_stream_chunk(ctx, "test.marker", {"batch": len(written)}))

        config = RobotAgentConfig.from_dict({"execution": {"mode": "stepagent"}})
        config.model = build_mock_model()
        config.workspace = str(tmp_path)
        config.extra_rails = [Marking()]
        agent = build_robot_agent(make_mock_session(), config)
        try:
            chunks = [
                (chunk.type, chunk.payload) async for chunk in agent.stream({"query": "在吗", "conversation_id": "c"})
            ]
        finally:
            await agent.close()

        assert written == [True]
        assert chunks[0] == ("test.marker", {"batch": 0}) and chunks[-1][0] == "answer"

    @pytest.mark.parametrize("session", [None, object()], ids=["no session", "a session without a stream"])
    async def test_a_hook_without_a_session_stream_writes_nothing(self, session):
        from openjiuwen.core.single_agent.rail.base import AgentCallbackContext

        from jiuwensymbiosis.agent.abstractions import write_stream_chunk

        ctx = AgentCallbackContext(agent=None, session=session)
        assert await write_stream_chunk(ctx, "test.marker", {}) is False


@functools.cache
def _two_reads_then_done():
    """A model endpoint whose first answer asks for two reads in one reply and whose next answer ends the turn.

    One class for the whole run: openjiuwen keeps the first client registered under a name.
    """
    from openjiuwen.core.foundation.llm.model_clients.base_model_client import BaseModelClient
    from openjiuwen.core.foundation.llm.schema.message_chunk import AssistantMessageChunk
    from openjiuwen.core.foundation.llm.schema.tool_call import ToolCall

    class TwoReadsThenDone(BaseModelClient):
        __client_name__ = "abstractions_two_reads_then_done"
        __client_type__ = "llm"
        answered = 0

        def _validate_config(self):
            return None

        async def invoke(self, messages, **kwargs):
            return [chunk async for chunk in self.stream(messages, **kwargs)][0]

        async def stream(self, messages, **kwargs):
            if not kwargs.get("tools"):  # the framework probing the endpoint, not the agent's own call
                yield AssistantMessageChunk(content="")
                return
            TwoReadsThenDone.answered += 1
            if TwoReadsThenDone.answered > 1:
                yield AssistantMessageChunk(content="done")
                return
            calls = [
                ToolCall(id=f"c{index}", type="function", name=name, arguments="{}", index=index)
                for index, name in enumerate(("get_pose", "get_home_pose"))
            ]
            yield AssistantMessageChunk(content="", tool_calls=calls)

        async def generate_image(self, *args, **kwargs):
            raise NotImplementedError

        async def generate_speech(self, *args, **kwargs):
            raise NotImplementedError

        async def generate_video(self, *args, **kwargs):
            raise NotImplementedError

    return TwoReadsThenDone


class TestToolCallOrderContract:
    """``tool_calls_run_one_at_a_time`` against what the installed openjiuwen does with two calls of one reply.

    A ``before`` hook that yields the loop shows the order: run one at a time, each call is through its ``after``
    hooks before the next one's ``before`` hooks start; run concurrently, both ``before`` hooks come first. The
    builder's agent (what the workbench conversation runs) and one built without parallel calls run them one at a
    time; one built with parallel calls runs them together until its Core agent is reconfigured.
    """

    @pytest.mark.parametrize("built_by", ["robot builder", "sequential", "parallel", "reconfigured after build"])
    async def test_the_answer_is_how_the_calls_of_one_reply_run(self, tmp_path, built_by):
        import asyncio

        from jiuwensymbiosis.agent import RobotAgentConfig, build_robot_agent
        from jiuwensymbiosis.agent.abstractions import (
            AgentRail,
            Model,
            ModelClientConfig,
            ModelRequestConfig,
            tool_calls_run_one_at_a_time,
        )
        from jiuwensymbiosis.agent.harness import create_agent
        from jiuwensymbiosis.tools.builder import build_robot_tools
        from tests.helpers import make_mock_session

        endpoint = _two_reads_then_done()
        endpoint.answered = 0
        seen = []

        class Yielding(AgentRail):
            async def before_tool_call(self, ctx):
                seen.append(("before", ctx.inputs.tool_name))
                await asyncio.sleep(0)

            async def after_tool_call(self, ctx):
                seen.append(("after", ctx.inputs.tool_name))

        model = Model(
            model_client_config=ModelClientConfig(client_provider=endpoint.__client_name__, api_key="x", api_base="x"),
            model_config=ModelRequestConfig(model_name="x", temperature=0.0, max_tokens=64),
        )
        session = make_mock_session()
        if built_by == "robot builder":  # what the workbench conversation builds (stepagent, no parallel calls)
            config = RobotAgentConfig.from_dict({"execution": {"mode": "stepagent"}})
            config.model, config.workspace, config.extra_rails = model, str(tmp_path), [Yielding()]
            agent = build_robot_agent(session, config)
        else:
            agent = create_agent(
                model,
                system_prompt="read twice",
                tools=build_robot_tools(session.api, env=session.env, allow={"get_pose", "get_home_pose"}),
                rails=[Yielding()],
                workspace=str(tmp_path),
                parallel_tool_calls=built_by != "sequential",
            )
            if built_by == "reconfigured after build":
                core = agent.react_agent
                core.configure(core.config.model_copy(update={"parallel_tool_calls": False}))

        try:
            async for _chunk in agent.stream({"query": "读两次", "conversation_id": "c"}):
                pass
        finally:
            await agent.close()

        one_at_a_time = seen[:3] == [("before", "get_pose"), ("after", "get_pose"), ("before", "get_home_pose")]
        assert sorted(seen) == sorted(
            [(event, name) for event in ("before", "after") for name in ("get_pose", "get_home_pose")]
        )
        assert one_at_a_time is (built_by != "parallel")
        assert tool_calls_run_one_at_a_time(agent) is one_at_a_time
        assert tool_calls_run_one_at_a_time(agent.react_agent) is one_at_a_time

    def test_anything_but_a_core_react_agent_answers_no(self):
        from types import SimpleNamespace

        from jiuwensymbiosis.agent.abstractions import tool_calls_run_one_at_a_time

        assert tool_calls_run_one_at_a_time(None) is False
        lookalike = SimpleNamespace(react_agent=SimpleNamespace(config=SimpleNamespace(parallel_tool_calls=False)))
        assert tool_calls_run_one_at_a_time(lookalike) is False
