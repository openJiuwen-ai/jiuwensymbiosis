# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""``RobotControlTool`` —— openjiuwen ``Tool`` 抽象的子类，作为单一入口派发到 api。

与 ``build_robot_tools``（把每个 ``@robot_tool`` 方法各包成一个 ``LocalFunction``）
的关系是**互补**：

- ``build_robot_tools``：多个 tool 展开到 OpenAI ``tools`` 字段，让 LLM 直接看到每
  个动作的 schema。适合 mode="tool" / 工具数量较少 / prompt 容量充裕的场景。
- ``RobotControlTool``：单一入口 + ``action`` 字段派发。适合配 SKILL.md 走 workflow
  式控制 / 多机器人共享一个 prompt 入口 / 想缩短 tool list。

两者并存：给 ``build_robot_agent`` 传入 ``execution.mode="stepagent"`` 且
``modules.skills.enabled=True`` 的配置，会同时挂上两边。

实现要点（避免 openjiuwen 元类 ``_ToolMeta`` 的坑）：

- ``__init__`` 必须先把 ``self._api`` / ``self._action_index`` 赋好 → 再 ``super
  ().__init__(card)`` → 不能在元类包装完成之后才补字段（元类 ``__call__`` 会
  立刻访问 ``instance.card``）。
- ``stream`` 必须是 async-generator（保留 ``if False: yield None``），让元类的
  ``inspect.isasyncgenfunction`` 检测命中正确分支。
"""

from __future__ import annotations

import inspect
import logging
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from typing import Any

from jiuwensymbiosis._cancel_context import current_cancel_token
from jiuwensymbiosis.agent.abstractions import Tool, ToolCard, ToolOutput
from jiuwensymbiosis.api.decorators import ToolMeta, implemented_actions
from jiuwensymbiosis.api.memory import ExecutionMemory, action_succeeded, payload_confirmation
from jiuwensymbiosis.api.receipt_log import complete_call, confirm_call, record_call, reserve_call, save_result
from jiuwensymbiosis.api.receipts import CallStatus, interpret_action
from jiuwensymbiosis.env.base import env_capabilities
from jiuwensymbiosis.errors import error_code, find_skip_recovery_exception
from jiuwensymbiosis.tools.dispatch import (
    ActionDispatch,
    current_dispatch,
    invalidate_action,
    is_cancelled_error,
    reject_call,
)

logger = logging.getLogger(__name__)


def begin_action(api: Any, method: Callable[..., Any], params: dict[str, Any] | None = None) -> None:
    """Invalidate before calling a physical action; failure cannot restore old geometry.

    Actions that ``produces_location`` are exempt from the api-cache clear: they
    consume the cached detection as their input (the approach loops skip a full
    search when one is fresh) and refresh it themselves while they run; a failed
    one is still cleared after the fact by ``_stale_sensing_cache``.
    """
    meta = getattr(method, "__tool_meta__", None)
    memory = getattr(api, "memory", None)
    if isinstance(memory, ExecutionMemory):
        memory.begin(meta, params)
    if meta is not None and meta.invalidates_locations and not meta.produces_location:
        clear = getattr(api, "invalidate_sensing_cache", None)
        if callable(clear):
            clear()


@contextmanager
def action_scope(api: Any, method: Callable[..., Any], params: dict[str, Any]) -> Iterator[None]:
    """Invalidate around dispatch without absorbing cancellation or process interrupts.

    An incomplete call (exception or cancellation) is recorded as a failed action
    so the memory invalidates — the runner's step list deliberately records
    nothing for a cancelled step; the two records serve different consumers.
    """
    begin_action(api, method, params)
    completed = False
    try:
        yield
        completed = True
    finally:
        if not completed:
            # The synthetic failure invalidates memory only. No result was returned.
            _record_memory(api, method, params, {"ok": False})


async def invoke_action(api, method, args, params, state: ActionDispatch, *, action: str | None = None):
    """Call a bound adapter exactly once. Only the adapter body proves a failure."""
    name = action if action is not None else getattr(method, "__name__", "unknown")
    if action is None and (meta := getattr(method, "__tool_meta__", None)) is not None:
        name = meta.name
    if state.call_id is None:
        state.call_id = reserve_call(name)
    call_id = state.call_id

    def call():
        state.started = True
        awaiting = False
        try:
            invalidate_action(call_id, name, params)
            result = method(*args, **params)
            awaiting = inspect.isawaitable(result)
            return result
        except Exception:
            state.failed = True
            raise
        finally:
            state.finished = True
            # Only the helper knows when abandoned synchronous work actually ended.
            if not awaiting:
                complete_call(call_id)

    try:
        with action_scope(api, method, params):
            if state.run_sync is not None and not inspect.iscoroutinefunction(method):
                result = await state.run_sync(call)
            else:
                result = call()
            if inspect.isawaitable(result):
                state.finished = False
                try:
                    result = await result
                except Exception:
                    state.failed = True
                    raise
                finally:
                    state.finished = True
                    complete_call(call_id)
    except BaseException as exc:
        if call_id is not None:
            token = current_cancel_token()
            status: CallStatus = "raised" if isinstance(exc, Exception) else "interrupted"
            if is_cancelled_error(exc) or (token is not None and token.is_set()):
                status = "cancelled"
            record_call(
                call_id,
                name,
                params,
                None,
                status=status,
                reason=type(exc).__name__,
                dispatched=False if not state.started else None,
            )
            if not state.started:
                complete_call(call_id)
        raise
    record_action(api, method, params, result, action=name, call_id=call_id)
    return result


def read_grasp_confirmation(api: Any, result: Any, *, action: str | None = None) -> bool | None:
    """Combine explicit evidence and the body's hook; contradiction wins over belief.

    ``env.holding_payload`` is deliberately NOT evidence here: it is the coarse
    RecoveryRail flag (adapters may leave it stale between grasps), while this
    decision needs per-action evidence — the result fields or ``is_grasp_confirmed``.
    A body with no measured channel may declare ``trust_command_grasp``; then a
    successful command itself counts. The warning names that action so the
    acceptance stays auditable.
    """
    if isinstance(result, dict) and "holding_payload" in result and result["holding_payload"] is None:
        return None
    evidence = [payload_confirmation(result)]
    confirm = getattr(api, "is_grasp_confirmed", None)
    if callable(confirm):
        evidence.append(confirm(result))
    if any(value is False for value in evidence):
        return False
    if any(value is True for value in evidence):
        return True
    if getattr(api, "trust_command_grasp", False) and action_succeeded(result):
        logger.warning(
            "[grasp] %s declares trust_command_grasp: unmeasured %s accepted as held",
            type(api).__name__,
            action or "close",
        )
        return True
    return None


def record_action(
    api: Any,
    method: Callable[..., Any],
    params: dict[str, Any],
    result: Any,
    *,
    action: str | None = None,
    call_id: int | None = None,
) -> None:
    """Interpret a completed call once, reusing any confirmation obtained for memory."""
    confirmed = _record_memory(api, method, params, result, call_id=call_id)
    try:
        meta = getattr(method, "__tool_meta__", None)
        action = action or (meta.name if meta is not None else getattr(method, "__name__", None))
        if action is not None:
            save_result(call_id, interpret_action(action, params, result, grasp_confirmed=confirmed))
    except Exception as exc:  # noqa: BLE001 - receipt failure cannot invalidate memory or replay a call
        logger.warning("[receipt] failed to interpret %s: %s", getattr(method, "__name__", method), exc)


def _record_memory(
    api: Any,
    method: Callable[..., Any],
    params: dict[str, Any],
    result: Any,
    *,
    call_id: int | None = None,
) -> bool | None:
    """Apply the original memory and sensing-cache rules, even for interrupted calls."""
    memory = getattr(api, "memory", None)
    if not isinstance(memory, ExecutionMemory):
        return None
    meta = getattr(method, "__tool_meta__", None)
    confirmed = None
    try:
        if meta is not None and "payload.held" in meta.provides and action_succeeded(result):
            try:
                confirmed = read_grasp_confirmation(api, result, action=meta.name)
            finally:
                confirm_call(call_id, "immediate", confirmed)
        memory.observe(meta, params, result, grasp_confirmed=confirmed)
        _stale_sensing_cache(api, meta, result)
    except Exception as exc:  # noqa: BLE001 - state bookkeeping must not break dispatch
        try:
            memory.observe(meta, params, {"ok": False})
        except Exception:  # noqa: BLE001 - neither may the fallback break dispatch
            logger.exception("[memory] fallback record also failed for %s", getattr(method, "__name__", method))
        logger.warning("[memory] failed to record %s: %s", getattr(method, "__name__", method), exc)
    return confirmed


def _stale_sensing_cache(api: Any, meta: ToolMeta | None, result: Any) -> None:
    """Drop the api's sensing cache whenever the memory's locations went stale.

    ``ExecutionMemory`` owns whether a reading is still *valid*; the api cache only
    holds the payload a later grasp/place consumes. The two must go at once, or the
    planner sees "no location" while the acting step still reads base-frame
    coordinates measured from a standpoint the body has left.

    An action that also ``produces_location`` refreshed the cache itself while it
    ran (the approach loops write it mid-flight), so clearing it afterwards would
    throw away the fresh reading — this mirrors the net effect ``observe`` gets by
    invalidating before it records.
    """
    if meta is None or not meta.invalidates_locations:
        return
    if meta.produces_location and action_succeeded(result):
        return
    clear = getattr(api, "invalidate_sensing_cache", None)
    if callable(clear):
        clear()


def _effective_capabilities(api: Any, env: Any) -> frozenset[str]:
    """Capabilities a tool may be gated against: api ∩ env (or api alone)."""
    api_caps = getattr(api, "capabilities", None) or frozenset()
    if env is None:
        return frozenset(api_caps)
    return frozenset(api_caps).intersection(env_capabilities(env))


def _build_action_index(api: Any, env: Any = None, *, planner_only: bool = False) -> dict[str, Callable[..., Any]]:
    """按 ``meta.name`` 索引 ``implemented_actions(api)`` 给出的动作（绑定的是 ``getattr(api, attr_name)``）。

    与 ``builder.py`` 的扫描策略一致：

    - 同一个 ``implemented_actions``：按 ``attr_name`` 去重（子类 override 优先）。
    - capability gate 与 ``build_robot_tools`` 一致：传入 ``env`` 时使用
      ``api.capabilities & env.effective_capabilities``，否则仅使用 API 能力。

    Args:
        planner_only: 只返回规划器词表里的动作（共享 ``ActionSpec`` 且 ``planner_visible``）。
            默认 ``False`` —— 派发路径必须能调到调试/标定类动作，只有面向 LLM 的
            调用点才收窄（见 ``agent/run.py`` 与 ``agent/builder.py``）。

    返回 ``{action_name: bound_method}``。
    """
    effective_caps = _effective_capabilities(api, env)
    index: dict[str, Callable[..., Any]] = {}
    for attr_name, meta in implemented_actions(api):
        if planner_only and not meta.planner_visible:
            continue
        if meta.capability and meta.capability not in effective_caps:
            continue
        index[meta.name] = getattr(api, attr_name)
    return index


def _default_description() -> str:
    """Return the default tool description for RobotControlTool."""
    return (
        "统一机器人控制入口：通过 ``action`` 字段派发到具体能力方法（运动 / 视觉 / 抓取）。"
        "调用前请先阅读 visual_pick 等 SKILL.md 文档，了解可用的 action 名与 params 规约；"
        "未知 action 或 params 不匹配会返回 success=False 而非抛异常。"
    )


def _default_input_params() -> dict[str, Any]:
    """Return the default JSON-Schema input params for RobotControlTool."""
    return {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "description": (
                    "要执行的动作名。可用值因 robot 能力而异；常见：home / get_pose / "
                    "goto_xyzr / analyze_scene / pixel_to_base_xyz / activate_suction / "
                    "deactivate_suction / open_gripper / close_gripper。完整列表见 SKILL.md。"
                ),
            },
            "params": {
                "type": "object",
                "description": "传给该 action 的关键字参数 dict；为空可省略。",
            },
        },
        "required": ["action"],
    }


class RobotControlTool(Tool):
    """openjiuwen ``Tool`` 派发器（线上路径）。"""

    def __init__(
        self,
        api: Any,
        *,
        env: Any = None,
        name: str = "robot_control",
        description: str | None = None,
        agent_id: str | None = None,
    ) -> None:
        self._api = api
        self._action_index: dict[str, Callable[..., Any]] = _build_action_index(api, env=env)
        tool_id = f"{name}_{agent_id}" if agent_id else f"{name}_{uuid.uuid4().hex}"
        card = ToolCard(
            id=tool_id,
            name=name,
            description=description or _default_description(),
            input_params=_default_input_params(),
        )
        super().__init__(card)

    @property
    def available_actions(self) -> list[str]:
        """Return sorted list of available action names."""
        return sorted(self._action_index.keys())

    async def invoke(self, inputs: dict[str, Any], **kwargs: Any) -> ToolOutput:
        """Dispatch an action to the corresponding api method.

        Failures are returned as ``ToolOutput(success=False)`` rather than raised,
        so the caller (the agent loop) always gets a tool message. ``data`` says
        whether the adapter action actually ran (``"dispatched": True``): a
        rejection that never reached the driver cannot have left the robot
        mid-motion, and the fast runner uses that flag to decide whether a safe
        retreat is owed. Adapter refusals marked ``skip_recovery`` (pre-dispatch
        envelope/IK rejections) report ``dispatched: False`` even though they are
        raised inside the action body.
        """
        payload = inputs or {}
        action = payload.get("action")
        params = payload.get("params") or {}

        def reject(reason: str, error: str) -> ToolOutput:
            name = action if isinstance(action, str) and action else self.card.name
            reject_call(name, params if isinstance(params, dict) else {}, reason)
            return ToolOutput(success=False, error=error)

        if not isinstance(action, str) or not action:
            return reject("invalid_action", "action is required and must be a non-empty string")
        if not isinstance(params, dict):
            return reject("invalid_params", f"params must be an object, got {type(params).__name__}")
        method = self._action_index.get(action)
        if method is None:
            return reject("unknown_action", f"unknown action '{action}'; available={self.available_actions}")
        # Validate the call shape BEFORE dispatch so a TypeError can only mean
        # "bad params" (nothing ran) and is not confused with a TypeError raised
        # by the adapter body after the motion started. ``inspect.signature``
        # itself raises TypeError for callables it cannot introspect (C
        # extensions, proxies); those must be trusted, not rejected — same
        # convention as ``api/actions.py``.
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):  # un-introspectable: trust the callable
            signature = None
        if signature is not None:
            try:
                signature.bind(**params)
            except TypeError as exc:
                return reject("invalid_action_parameters", f"bad params for '{action}': {exc}")
        state = current_dispatch()
        try:
            result = await invoke_action(self._api, method, (), params, state, action=action)
            return ToolOutput(
                success=True,
                data={"action": action, "result": result},
            )
        except Exception as exc:  # noqa: BLE001 - convert to ToolOutput
            # ``ToolOutput.error`` is a plain string, so a coded failure would lose its
            # code here; park it in ``data`` (kept on failures too) for callers that
            # dispatch this tool directly, e.g. the fast path's ability executor.
            code = error_code(exc)
            # ``skip_recovery`` says the raiser judged a release/home
            # unnecessary (typically a pre-dispatch refusal), not that nothing
            # provably moved; adapters that detect trouble after sending clear
            # it. The marker may sit on a wrapped cause, so search the chain.
            skip_exception = find_skip_recovery_exception(exc)
            failure_data: dict[str, Any] = {
                "action": action,
                "dispatched": state.needs_recovery and skip_exception is None,
                "skip_recovery": skip_exception is not None,
            }
            if code:
                failure_data["error_code"] = code
            return ToolOutput(
                success=False,
                error=f"{type(exc).__name__}: {exc}",
                data=failure_data,
            )

    async def stream(self, inputs: dict[str, Any], **kwargs: Any) -> AsyncIterator[Any]:
        """Stream stub — kept as async-generator for openjiuwen meta-class compat."""
        if False:
            yield None
