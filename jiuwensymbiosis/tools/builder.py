# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Walk a `BaseRobotApi` instance, find its actions, build openjiuwen Tools.

Capability gating: a tool is emitted only if its capability is in the gate set.
That capability comes from the action's own contract (``ToolMeta.capability``,
which an ``ActionSpec`` supplies), never from whichever class happens to declare
the method — resolving it by MRO used to gate every tool an adapter declared
alongside its vision tools. The gate set is ``api.capabilities & env.effective_capabilities``
when ``env`` is given, else ``api.capabilities``.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any

from jiuwensymbiosis.agent.abstractions import LocalFunction, ToolCard
from jiuwensymbiosis.tools.dispatch import current_dispatch
from jiuwensymbiosis.tools.robot_control_tool import _effective_capabilities, invoke_action


def _recording(api: Any, bound: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a bound action so its outcome reaches the api's ``ExecutionMemory``.

    ``RobotControlTool`` records at its own dispatch point; this covers the
    separate-tool strategy, so world state is tracked identically whichever
    strategy an agent was built with. The wrapper preserves ``__tool_meta__``
    (via ``functools.wraps``) because the tool builder and rails read it back off
    the callable.

    Only keyword params reach the recording (``params`` feeds referent resolution):
    tools are invoked by name per the action contract, and a positional call —
    pre-existing behaviour — records under the action's default referent.
    """

    signature = inspect.signature(bound)

    @functools.wraps(bound)
    async def run(*args: Any, **kwargs: Any) -> Any:
        signature.bind(*args, **kwargs)
        return await invoke_action(api, bound, args, kwargs, current_dispatch())

    return run


def build_robot_tools(
    api: Any,
    *,
    env: Any = None,
    allow: set[str] | None = None,
    deny: set[str] | None = None,
    planner_only: bool = False,
) -> list[Any]:
    """Return a list of `openjiuwen.LocalFunction` Tools bound to the api.

    Args:
        api: An instance of a class that mixes ``BaseRobotApi`` with capability
            mixins. Must have ``capabilities`` (frozenset[str]).
        env: Optional ``BaseRobotEnv``. When given, tools are gated by
            ``api.capabilities & env.effective_capabilities`` so the hardware's actual
            capabilities are respected. When None, only ``api.capabilities``.
        allow: If given, only tool *names* in this set are emitted.
        deny: If given, tool names in this set are skipped (applied after ``allow``).
        planner_only: Emit only the shared-vocabulary actions a planner may use
            (``ActionSpec`` + ``planner_visible``). Default False keeps every
            dispatchable tool; the agent builder passes True for the LLM's tool list.

    Returns:
        A list of openjiuwen ``Tool`` instances (specifically ``LocalFunction``).

    Raises:
        ImportError: if openjiuwen is not installed.
    """
    effective_caps = _effective_capabilities(api, env)
    api_type = type(api)

    tools: list[Any] = []
    seen: set[str] = set()
    # Walk MRO so subclass overrides are preferred but base-class decorators are still picked up.
    for cls in api_type.__mro__:
        for attr_name, attr_value in cls.__dict__.items():
            if attr_name in seen:
                continue
            if not callable(attr_value):
                continue
            meta = getattr(attr_value, "__tool_meta__", None)
            if meta is None:
                continue
            seen.add(attr_name)

            if allow is not None and meta.name not in allow:
                continue
            if deny is not None and meta.name in deny:
                continue
            if planner_only and not meta.planner_visible:
                continue
            if meta.capability and meta.capability not in effective_caps:
                continue

            bound = getattr(api, attr_name)  # bound method on the api instance
            card = ToolCard(
                name=meta.name,
                description=meta.full_description(),
                input_params=meta.input_params,
            )
            tools.append(LocalFunction(card=card, func=_recording(api, bound)))

    return tools


def list_tool_meta(api: Any, *, env: Any = None) -> list[dict]:
    """Diagnostics: enumerate the tools `build_robot_tools` would emit, without
    actually instantiating openjiuwen objects. Useful in tests and for logging.
    """
    effective_caps = _effective_capabilities(api, env)
    api_type = type(api)
    out: list[dict] = []
    seen: set[str] = set()
    for cls in api_type.__mro__:
        for attr_name, attr_value in cls.__dict__.items():
            if attr_name in seen or not callable(attr_value):
                continue
            meta = getattr(attr_value, "__tool_meta__", None)
            if meta is None:
                continue
            seen.add(attr_name)
            if meta.capability and meta.capability not in effective_caps:
                continue
            out.append(
                {
                    "name": meta.name,
                    "description": meta.full_description(),
                    "capability": meta.capability,
                    "tags": list(meta.tags),
                    "input_params": meta.input_params,
                }
            )
    return out
