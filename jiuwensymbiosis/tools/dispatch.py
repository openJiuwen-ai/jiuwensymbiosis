"""Evidence for one adapter call, independent of Core tool lifecycle events."""

from collections.abc import Awaitable, Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any


def recovery_vetoed(*layers: Mapping[str, Any]) -> bool:
    """An action or its wrapper can opt out of automatic recovery."""
    return any(
        layer.get("skip_recovery") or layer.get("recovery_managed") or layer.get("stop_confirmation") == "unknown"
        for layer in layers
    )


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

    @property
    def needs_recovery(self) -> bool:
        return self.started and self.finished and self.failed and not self.recovered


# Sibling calls share ctx.extra but run with distinct callback contexts.
# Keep the evidence task-local so cancelling a call never leaves a shared key.
_current: ContextVar[tuple[Any, ActionDispatch] | None] = ContextVar("robot_dispatch", default=None)


@contextmanager
def dispatch_scope():
    """Restore the caller's binding on return, error or cancellation."""
    token = _current.set(None)
    try:
        yield
    finally:
        _current.reset(token)


def begin_dispatch(ctx: Any, state: ActionDispatch) -> None:
    _current.set((ctx, state))


def dispatch_for(ctx: Any) -> ActionDispatch | None:
    binding = _current.get()
    return binding[1] if binding is not None and binding[0] is ctx else None


def end_dispatch(ctx: Any) -> None:
    if dispatch_for(ctx) is not None:
        _current.set(None)


def current_dispatch() -> ActionDispatch:
    binding = _current.get()
    return binding[1] if binding is not None else ActionDispatch()
