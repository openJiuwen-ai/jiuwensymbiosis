# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Run cancellation primitives for synchronous and asynchronous tasks.

Framework-only, stdlib-only (no ``jiuwensymbiosis`` / ``openjiuwen`` imports, so
it is a leaf module safe to import from ``agent`` / ``gui`` without a cycle). A
host or task can bind a ``CancelToken`` to the session. Framework enforcement points
poll it with ``raise_if_set``, wrap blocking calls with ``cancellable_call``, or
use ``cancellable_await`` to cancel an asyncio task on its owning loop.
Cooperative operations can read their own run's token with ``current_cancel_token``.

Without a token, the helpers call, await or sleep directly.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from typing import Any, TypeVar

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

__all__ = [
    "RunCancelled",
    "CancelToken",
    "bind_cancel_token",
    "current_cancel_token",
    "cancellable_call",
    "cancellable_await",
    "sleep_cancellable",
]
_current_token: ContextVar[CancelToken | None] = ContextVar("robot_run_cancel_token", default=None)


def current_cancel_token() -> CancelToken | None:
    """Return the token bound to this execution context."""
    return _current_token.get()


@contextmanager
def bind_cancel_token(token: CancelToken | None) -> Iterator[None]:
    """Bind a run's token to its execution context for the duration of its work."""
    binding = _current_token.set(token)
    try:
        yield
    finally:
        _current_token.reset(binding)


class RunCancelled(Exception):
    """Raised on the worker thread when the user cancels the active run.

    Subclasses ``Exception`` (NOT ``RuntimeError`` / ``BaseException``) on
    purpose: ``except RuntimeError`` sites pass it through untouched, while the
    few ``except Exception`` sites that must not swallow it guard with an
    explicit ``except RunCancelled: raise``. Modelling it on ``BaseException``
    would slip past those teardown/emit sites and leak resources.

    ``skip_recovery`` is the same opt-out marker adapter errors use: a user
    stop must not be followed by RecoveryRail's release/home. The fast runner
    also refuses to retreat once its token is set, but the rail sees the
    failure first and must not act on its own.
    """

    skip_recovery = True


class CancelToken:
    """A cancel flag, best-effort closers, and observable in-flight work.

    ``set()`` flips the flag and fires every registered closer (e.g. an httpx
    ``client.close`` or a subprocess ``terminate``) so a call blocked in a C
    read can be interrupted at its source, not merely noticed at the next poll.
    Reading (``is_set`` / ``raise_if_set``) is what framework poll-loops use.
    Work registrations remain until their owners finish, including when the
    caller has already abandoned a cancellable helper.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._closers: list[Callable[[], None]] = []
        self._next_work_id = 0
        self._work: dict[int, str] = {}

    def set(self) -> None:
        """Flip the flag and fire all registered closers (idempotent)."""
        self._event.set()
        with self._lock:
            closers = list(self._closers)
            self._closers.clear()
        for closer in closers:
            self._fire(closer)

    def is_set(self) -> bool:
        return self._event.is_set()

    def raise_if_set(self) -> None:
        """Raise ``RunCancelled`` if cancellation has been requested."""
        if self._event.is_set():
            raise RunCancelled

    @property
    def pending_work(self) -> tuple[str, ...]:
        """Labels of work that has registered but not yet completed."""
        with self._condition:
            return tuple(self._work.values())

    def register_work(self, label: str = "operation") -> Callable[[], None]:
        """Register in-flight work and return an idempotent completion callback."""
        if not isinstance(label, str):
            raise TypeError("work label must be a string")
        with self._condition:
            self._next_work_id += 1
            work_id = self._next_work_id
            self._work[work_id] = label
            self._condition.notify_all()

        finished = False

        def _finish() -> None:
            nonlocal finished
            with self._condition:
                if finished:
                    return
                finished = True
                self._work.pop(work_id, None)
                if not self._work:
                    self._condition.notify_all()

        return _finish

    def wait_for_idle(self, timeout: float | None = None) -> bool:
        """Wait until every registered operation has completed."""
        with self._condition:
            return self._condition.wait_for(lambda: not self._work, timeout=timeout)

    def on_cancel(self, closer: Callable[[], None]) -> Callable[[], None]:
        """Register a best-effort closer to interrupt an in-flight blocking call.

        Fires immediately if the token is already set. Returns an unregister
        callable so a caller can drop the closer once its resource is closed
        (e.g. after a normal LLM response), keeping the registry from holding
        stale handles.
        """
        with self._lock:
            already = self._event.is_set()
            if not already:
                self._closers.append(closer)
        if already:
            self._fire(closer)
            return lambda: None

        def _unregister() -> None:
            with self._lock:
                try:
                    self._closers.remove(closer)
                except ValueError:
                    pass

        return _unregister

    @staticmethod
    def _fire(closer: Callable[[], None]) -> None:
        """Run one closer; a failing closer must never break cancellation."""
        try:
            closer()
        except Exception as exc:
            logger.debug("cancel closer %r failed: %s", getattr(closer, "__name__", closer), exc)


async def cancellable_await(fn: Callable[[], Awaitable[_T]], token: CancelToken | None) -> _T:
    """Run one Runner task to completion, including its cancellation handlers.

    A stop may come from another thread. Only the loop owner may cancel the
    task. Never register the separate teardown tasks with the stop token.
    """
    if token is None:
        return await fn()
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("Cancellable operations require an asyncio task")

    def cancel_task() -> None:
        loop.call_soon_threadsafe(task.cancel)

    unregister = token.on_cancel(cancel_task)
    try:
        token.raise_if_set()
        with bind_cancel_token(token):
            result = await fn()
        # Core can turn a cancelled tool into a result, including on the last op.
        token.raise_if_set()
        return result
    except RunCancelled:
        raise
    except (Exception, asyncio.CancelledError) as exc:
        if token.is_set():
            raise RunCancelled from exc
        raise
    finally:
        unregister()


def cancellable_call(fn: Callable[[], Any], token: CancelToken | None, *, poll: float = 0.05) -> Any:
    """Run ``fn`` but abandon the wait if ``token`` trips, so the worker yields
    within ``poll`` seconds regardless of whether ``fn`` cooperates.

    ``token is None`` → call ``fn`` directly on the current thread (strict
    pass-through, no helper thread). Otherwise ``fn`` runs in a daemon helper
    thread; on cancel we raise ``RunCancelled`` immediately and leave the helper
    to finish (or error out via a registered closer) in the background.
    """
    if token is None:
        return fn()

    box: dict[str, Any] = {}
    context = copy_context()

    def _worker() -> None:
        try:
            with bind_cancel_token(token):
                box["out"] = fn()
        except Exception as exc:  # surfaced on the caller thread below
            box["err"] = exc

    finish_work = token.register_work()

    def _tracked_worker() -> None:
        try:
            context.run(_worker)
        finally:
            finish_work()

    try:
        thread = threading.Thread(target=_tracked_worker, name="jiuwen-cancellable", daemon=True)
        thread.start()
    except BaseException:
        # A helper that never started cannot own the registration. Preserve
        # cleanup even for thread-start interrupts, then propagate the failure.
        finish_work()
        raise
    while True:
        thread.join(poll)
        if not thread.is_alive():
            break
        if token.is_set():
            raise RunCancelled
    if "err" in box:
        raise box["err"]
    return box.get("out")


def sleep_cancellable(seconds: float, token: CancelToken | None, *, poll: float = 0.05) -> None:
    """Sleep ``seconds``, raising ``RunCancelled`` if ``token`` trips; ``None`` → plain ``time.sleep``."""
    if token is None:
        time.sleep(seconds)
        return
    end = time.monotonic() + seconds
    while True:
        token.raise_if_set()
        remaining = end - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(poll, remaining))
