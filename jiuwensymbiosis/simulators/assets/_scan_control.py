"""Cooperative cancellation for synchronous scans, scoped to the calling asset job."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_check: ContextVar[Callable[[], None] | None] = ContextVar("asset_scan_check", default=None)


@contextmanager
def scan_control(check: Callable[[], None]) -> Iterator[None]:
    """Keep standalone scanners independent of the job manager and its threading model."""
    token = _check.set(check)
    try:
        yield
    finally:
        _check.reset(token)


def scan_checkpoint() -> None:
    check = _check.get()
    if check is not None:
        check()
