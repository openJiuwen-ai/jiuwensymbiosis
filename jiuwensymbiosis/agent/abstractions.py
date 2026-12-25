# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Core selection is process-wide. Only the extension types and host helpers in __all__ are public.

The host helpers cover what a host reads beyond the hook API: whether a hook asked the agent to finish
(:func:`force_finish_requested`), model response text (:func:`model_response_text`),
stream mode and output (:func:`is_streaming_invocation`, :func:`write_stream_chunk`),
and whether an agent runs a reply's tool calls one at a time (:func:`tool_calls_run_one_at_a_time`). They serve
trusted in-process hosts such as the workbench conversation and are not plugin API (see the GUI plugin guide).
"""

# ruff: noqa: F401 - Internal Core bindings are intentionally excluded from __all__.
import os
from typing import Any

from jiuwensymbiosis.agent.harness.types import ToolOutput
from jiuwensymbiosis.utils.proxy import clear_proxy_env

clear_proxy_env()
CORE_BACKEND = os.environ.get("SYMBIOSIS_CORE_BACKEND", "python").strip().lower()

if CORE_BACKEND == "python":
    from openjiuwen.core.common.clients import get_client_registry
    from openjiuwen.core.common.logging import LogManager, llm_logger
    from openjiuwen.core.common.logging.log_config import configure_log_config, get_log_config_snapshot
    from openjiuwen.core.foundation.kv_cache import KV_CACHE_AFFINITY_PARENT_SESSION_ID_ENV
    from openjiuwen.core.foundation.llm import ToolCall, ToolMessage
    from openjiuwen.core.foundation.llm.model import Model
    from openjiuwen.core.foundation.llm.model_clients.base_model_client import BaseModelClient
    from openjiuwen.core.foundation.llm.schema.config import ModelClientConfig, ModelRequestConfig
    from openjiuwen.core.foundation.llm.schema.message import AssistantMessage, UserMessage
    from openjiuwen.core.foundation.llm.schema.message_chunk import AssistantMessageChunk
    from openjiuwen.core.foundation.tool import LocalFunction, ToolCard
    from openjiuwen.core.foundation.tool.base import Tool
    from openjiuwen.core.runner import Runner
    from openjiuwen.core.runner.callback.errors import AbortError
    from openjiuwen.core.session.agent import Session, create_agent_session
    from openjiuwen.core.session.checkpointer import CheckpointerFactory
    from openjiuwen.core.session.stream import OutputSchema
    from openjiuwen.core.single_agent.ability_manager import AbilityManager
    from openjiuwen.core.single_agent.agent_callback_manager import AgentCallbackManager
    from openjiuwen.core.single_agent.agents.react_agent import ReActAgent, ReActAgentConfig
    from openjiuwen.core.single_agent.rail.base import (
        AgentCallbackContext,
        AgentCallbackEvent,
        AgentRail,
        InvokeInputs,
        ToolCallInputs,
        rail,
    )
    from openjiuwen.core.single_agent.schema.agent_card import AgentCard
elif CORE_BACKEND == "rust":
    try:
        from openjiuwen_py.common import (
            LogManager,
            configure_log_config,
            get_client_registry,
            get_log_config_snapshot,
            llm_logger,
        )
        from openjiuwen_py.model import (
            KV_CACHE_AFFINITY_PARENT_SESSION_ID_ENV,
            AssistantMessage,
            AssistantMessageChunk,
            BaseModelClient,
            Model,
            ModelClientConfig,
            ModelRequestConfig,
            ToolCall,
            ToolMessage,
            UserMessage,
        )
        from openjiuwen_py.runner import Runner
        from openjiuwen_py.session import CheckpointerFactory, OutputSchema, Session, create_agent_session
        from openjiuwen_py.single_agent import (
            AbilityManager,
            AbortError,
            AgentCallbackContext,
            AgentCallbackEvent,
            AgentCallbackManager,
            AgentCard,
            AgentRail,
            InvokeInputs,
            ReActAgent,
            ReActAgentConfig,
            ToolCallInputs,
            rail,
        )
        from openjiuwen_py.tool import LocalFunction, Tool, ToolCard
    except ImportError as exc:
        raise ImportError(
            "SYMBIOSIS_CORE_BACKEND='rust' requires compatible openjiuwen-py bindings. "
            "Install the wheel built from agent-core-rust/crates/ffi/py for this Python and platform."
        ) from exc
else:
    raise ValueError(f"Unsupported SYMBIOSIS_CORE_BACKEND={CORE_BACKEND!r}. Use python or rust.")


def create_turn_session(card, session_id: str, inputs):
    """Use a private storage key without changing the public prompt or checkpoint inputs."""
    parent = inputs.get("parent_session_id") if isinstance(inputs, dict) else None
    if parent:
        envs = {KV_CACHE_AFFINITY_PARENT_SESSION_ID_ENV: parent}
        return create_agent_session(session_id=session_id, card=card, envs=envs)
    return create_agent_session(session_id=session_id, card=card)


async def release_agent_session(agent, session_id: str) -> None:
    """Release only private, single-agent state owned by this host."""
    # Runner.release in 0.1.17 probes agent teams, which imports Harness.
    # We never create a team. Use the same public Core stores directly.
    await CheckpointerFactory.get_checkpointer().release(session_id)
    # Fast tasks have a checkpointer but never create a ReAct model context.
    if agent.context_engine.get_context(session_id=session_id) is not None:
        await agent.context_engine.clear_context(session_id=session_id)


__all__ = [
    "AgentCard",
    "AgentRail",
    "AbortError",
    "AssistantMessage",
    "UserMessage",
    "Tool",
    "ToolCard",
    "LocalFunction",
    "ToolOutput",
    "Model",
    "ModelClientConfig",
    "ModelRequestConfig",
    "force_finish_requested",
    "is_streaming_invocation",
    "model_response_text",
    "tool_calls_run_one_at_a_time",
    "write_stream_chunk",
]


def force_finish_requested(ctx: AgentCallbackContext) -> bool:
    """Whether a rail hook asked the agent to finish (``request_force_finish``) instead of running on.

    openjiuwen reads the same request once the ``before`` hooks of a guarded call have run, and then skips
    the call (a tool call does not execute) and ends the invocation with the requested result.
    """
    return bool(ctx.has_force_finish_request)


def is_streaming_invocation(ctx: AgentCallbackContext) -> bool:
    """Both Core agents flag streaming turns. Even a plain invoke can have a writable session."""
    return getattr(ctx, "extra", {}).get("_streaming") is True


def model_response_text(ctx: AgentCallbackContext, field: str) -> str:
    """Python Core passes a message object and Rust Core passes its wire dictionary."""
    response = getattr(getattr(ctx, "inputs", None), "response", None)
    value = response.get(field) if isinstance(response, dict) else getattr(response, field, None)
    return value.strip() if isinstance(value, str) else ""


async def write_stream_chunk(ctx: AgentCallbackContext, kind: str, payload: dict[str, Any]) -> bool:
    """Write one chunk of type ``kind`` into the invocation's session stream; ``False`` when it has none.

    The agent's ``stream`` yields it to its reader in the order it was written among the model's own chunks. A
    context without a session, or with a session that has no ``write_stream``, has no stream.
    """
    write = getattr(ctx.session, "write_stream", None)
    if not callable(write):
        return False
    await write(OutputSchema(type=kind, index=0, payload=payload))
    return True


def tool_calls_run_one_at_a_time(agent: Any) -> bool:
    """Whether ``agent`` runs the tool calls of one model reply one after another, each through its ``after`` hooks.

    Then the next call's ``before`` hooks start only once the previous call has finished, so a hook may yield the
    event loop without letting the next call pass its checks early. Run concurrently, any suspension between a
    call's ``before`` hooks and its tool lets the next call pass its checks first.

    ``agent`` is what ``build_robot_agent`` builds (its Core agent is ``agent.react_agent``) or a Core
    ``ReActAgent``. The answer is read from the setting the agent's execution reads, the Core agent's public
    ``config.parallel_tool_calls``, so it holds for the agent as configured when asked: reconfiguring it later
    changes how the calls run, and the answer with it. Anything else answers ``False``.
    """
    core = agent if isinstance(agent, ReActAgent) else getattr(agent, "react_agent", None)
    if not isinstance(core, ReActAgent):
        return False
    return core.config.parallel_tool_calls is False
