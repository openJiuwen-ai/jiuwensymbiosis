"""Evidence for one adapter call, independent of Core tool lifecycle events."""

import asyncio
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from jiuwensymbiosis.api.actions import ACTIONS, MOVING_TAGS
from jiuwensymbiosis.api.receipt_log import complete_call, invalidate_call, record_call, reserve_call
from jiuwensymbiosis.api.receipts import CallStatus


def recovery_vetoed(*layers: Mapping[str, Any]) -> bool:
    """An action or its wrapper can opt out of automatic recovery."""
    return any(layer.get("skip_recovery") or layer.get("recovery_managed") for layer in layers)


def recovery_allowed(failure: Mapping[str, Any], envelope: Mapping[str, Any] | None = None) -> bool:
    """A returned failure must explicitly attest dispatch; either layer may veto recovery."""
    if failure.get("dispatched") is not True:
        return False
    if envelope is None:
        return not recovery_vetoed(failure)
    return envelope.get("dispatched", True) is True and not recovery_vetoed(failure, envelope)


@dataclass
class ActionDispatch:
    run_sync: Callable[[Callable[[], Any]], Awaitable[Any]] | None = None
    started: bool = False
    failed: bool = False
    finished: bool = False
    recovered: bool = False
    call_id: int | None = None

    @property
    def needs_recovery(self) -> bool:
        return self.started and self.finished and self.failed and not self.recovered


# Sibling calls share ctx.extra but run with distinct callback contexts.
# Keep the evidence task-local so cancelling a call never leaves a shared key.
_current: ContextVar[tuple[Any, ActionDispatch, type[BaseException]] | None] = ContextVar(
    "robot_dispatch", default=None
)
# A FastAgent reservation has no callback owner until the first before-hook.
_pending: ContextVar[tuple[Any, int] | None] = ContextVar("robot_pending_call", default=None)


@contextmanager
def dispatch_scope(*, action: str | None = None) -> Iterator[int | None]:
    """Reserve before a FastAgent task fork. Restore both slots even on cancellation."""
    call_id = reserve_call(action) if action is not None else None
    token = _current.set(None)
    pending = _pending.set((None, call_id) if call_id is not None else None)
    try:
        yield call_id
    finally:
        _pending.reset(pending)
        _current.reset(token)


def prepare_call(ctx: Any, action: str) -> None:
    """Reserve only an identity. No dispatch evidence exists until the guard admits the call."""
    binding = _pending.get()
    call_id = binding[1] if binding is not None and binding[0] is None else reserve_call(action)
    _pending.set((ctx, call_id) if call_id is not None else None)


def take_pending(ctx: Any) -> int | None:
    binding = _pending.get()
    if binding is None or (binding[0] is not None and binding[0] is not ctx):
        return None
    _pending.set(None)
    return binding[1]


def current_call_id() -> int | None:
    binding = _current.get()
    return binding[1].call_id if binding is not None else None


def reject_call(
    action: str, params: Mapping[str, Any], reason: str, *, ctx: Any = None, status: CallStatus = "rejected"
) -> None:
    """Close a refusal at its source, before Core can wrap or swallow the error."""
    call_id = take_pending(ctx) if ctx is not None else current_call_id()
    if call_id is None:
        call_id = reserve_call(action)
    record_call(call_id, action, params, None, status=status, dispatched=False, reason=reason)
    complete_call(call_id)


def invalidate_action(call_id: int | None, action: str, params: Mapping[str, Any]) -> None:
    """A missing movement contract or an unscoped motion invalidates every effector."""
    if call_id is None:
        return
    spec = ACTIONS.get(action)
    if spec is not None and MOVING_TAGS.isdisjoint(spec.tags):
        return
    effector = params.get("effector")
    scoped = spec is not None and spec.capability not in ("motion.base", "motion.base_servo", "motion.goal")
    invalidate_call(call_id, effector=effector if scoped and isinstance(effector, str) and effector else None)


def begin_dispatch(
    ctx: Any, state: ActionDispatch, *, cancel_error: type[BaseException] = asyncio.CancelledError
) -> None:
    # Inject the host's cooperative cancellation type without importing agent.cancel.
    _current.set((ctx, state, cancel_error))


def is_cancelled_error(exc: BaseException) -> bool:
    binding = _current.get()
    return isinstance(exc, asyncio.CancelledError) or (binding is not None and isinstance(exc, binding[2]))


def dispatch_for(ctx: Any) -> ActionDispatch | None:
    binding = _current.get()
    return binding[1] if binding is not None and binding[0] is ctx else None


def end_dispatch(ctx: Any) -> None:
    if dispatch_for(ctx) is not None:
        _current.set(None)


def current_dispatch() -> ActionDispatch:
    binding = _current.get()
    return binding[1] if binding is not None else ActionDispatch()
