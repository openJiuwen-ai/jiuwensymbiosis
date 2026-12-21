# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""A conversation engine running the real agent over a mock session, fed by a scripted model endpoint."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from openjiuwen.core.foundation.llm.model_clients.base_model_client import BaseModelClient
from openjiuwen.core.foundation.llm.schema.message_chunk import AssistantMessageChunk

# A script item that keeps the model call waiting, as on a slow endpoint, until the turn is cancelled.
HANG = object()
# What the endpoint logs (under the framework's namespace, so the conversation captures it) when a call left
# waiting on HANG is cancelled: the agent's work stopped there, and the page can show when.
ABANDONED = "scripted model call abandoned"

MODEL = {"provider": "mock", "api_base": "mock", "api_key": "mock", "model_name": "mock"}


class ScriptedEndpoint(BaseModelClient):
    """A streaming model endpoint that plays back one scripted list of chunks per model call.

    Only the agent's own calls, which offer it tools, take their answer from the script (and count as
    requests); a call offering none is the framework probing the endpoint (openjiuwen 0.1.17 asks it
    about an image when a run goes through ``invoke``) and gets an empty answer.
    """

    __client_name__ = "workbench_chat_script"
    __client_type__ = "llm"
    calls: list[list[Any]] = []
    requests = 0
    hanging = threading.Event()  # set once a call waits on HANG
    hang_listeners: list[Callable[[], None]] = []  # called on the agent's loop once a call waits on HANG

    def _validate_config(self) -> None:
        return None

    async def invoke(self, messages, **kwargs):
        """The same script answered whole, for an agent driven by ``invoke``."""
        chunks = [chunk for chunk in self._next(kwargs) if chunk is not HANG]
        whole = chunks[0]
        for chunk in chunks[1:]:
            whole = whole + chunk
        return whole

    async def stream(self, messages, **kwargs):
        for chunk in self._next(kwargs):
            await asyncio.sleep(0)  # the producer suspends between chunks, as on a network stream
            if chunk is HANG:
                ScriptedEndpoint.hanging.set()
                for listener in ScriptedEndpoint.hang_listeners:
                    listener()
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    logging.getLogger("jiuwensymbiosis.tests.scripted_endpoint").warning(ABANDONED)
                    raise
                continue
            yield chunk

    @staticmethod
    def _next(kwargs: dict[str, Any]) -> list[Any]:
        if not kwargs.get("tools"):
            return [AssistantMessageChunk(content="")]
        ScriptedEndpoint.requests += 1
        return ScriptedEndpoint.calls.pop(0)

    async def generate_image(self, *args, **kwargs):
        raise NotImplementedError

    async def generate_speech(self, *args, **kwargs):
        raise NotImplementedError

    async def generate_video(self, *args, **kwargs):
        raise NotImplementedError


def script(*calls: list[Any]) -> None:
    """What the endpoint answers, one list of chunks per model call, and a fresh request count."""
    ScriptedEndpoint.calls = [list(call) for call in calls]
    ScriptedEndpoint.requests = 0
    ScriptedEndpoint.hanging.clear()
    ScriptedEndpoint.hang_listeners = []


class SessionAdmission:
    """Maintenance lease double handing out one prepared session; a clear report releases it."""

    def __init__(self, session: Any) -> None:
        self._session = session

    def prepare(self, _snapshot, *, include_sidecars=False):
        return SimpleNamespace(build_session=lambda: self._session)

    @staticmethod
    def admit(_binding, _operation, *, stop=None):
        return SimpleNamespace(released=False, operation_id="op-chat")

    @staticmethod
    def finish(_lease, report):
        return report.released


def scripted_model() -> Any:
    """A model whose calls :class:`ScriptedEndpoint` answers."""
    from jiuwensymbiosis.agent.abstractions import Model, ModelClientConfig, ModelRequestConfig

    client = ModelClientConfig(client_provider=ScriptedEndpoint.__client_name__, api_key="x", api_base="x")
    return Model(
        model_client_config=client, model_config=ModelRequestConfig(model_name="x", temperature=0.0, max_tokens=64)
    )


def scripted_chat(workspace: str, session: Any, *, config: dict[str, Any] | None = None, rails: tuple = ()) -> Any:
    """A ``ChatEngine`` whose agent is the real ``build_robot_agent`` talking to :class:`ScriptedEndpoint`.

    ``rails`` are added to the conversation's own rails; the agents built are kept in ``engine.built_agents``.
    """
    from jiuwensymbiosis.agent import build_robot_agent
    from jiuwensymbiosis_gui.workbench.chat_engine import ChatEngine

    engine = ChatEngine(
        "piper",
        config or {"adapter": "piper", "model": MODEL},
        workspace=workspace,
        admission=SessionAdmission(session),
    )

    def real_agent(sess, cfg):
        cfg.model = scripted_model()
        cfg.extra_rails = list(cfg.extra_rails or []) + list(rails)
        agent = build_robot_agent(sess, cfg)
        engine.built_agents.append(agent)
        return agent

    engine.built_agents = []
    engine._agent_factory = real_agent
    return engine


def until(predicate: Callable[[], bool], timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False
