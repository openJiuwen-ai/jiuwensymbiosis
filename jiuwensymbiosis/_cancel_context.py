# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Shared cancellation binding for task execution, recovery and device polling."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol


class RunCancelled(Exception):
    """Signal task cancellation across the agent, action and device layers.

    Ordinary vendor-error handlers must propagate this exception. A stop
    must never trigger recovery actions, even if the caller has no token.
    """

    skip_recovery = True


class CancellationSignal(Protocol):
    """Read-only view of the run token available to cooperative operations."""

    def is_set(self) -> bool:
        """Return whether cancellation has been requested."""
        ...

    def raise_if_set(self) -> None:
        """Interrupt the current operation if cancellation was requested."""
        ...


_current_token: ContextVar[CancellationSignal | None] = ContextVar("robot_run_cancel_token", default=None)


def current_cancel_token() -> CancellationSignal | None:
    """Return the token bound to this execution context."""
    return _current_token.get()


@contextmanager
def bind_cancel_token(token: CancellationSignal | None) -> Iterator[None]:
    """Bind a run's token to its execution context for the duration of its work."""
    binding = _current_token.set(token)
    try:
        yield
    finally:
        _current_token.reset(binding)
