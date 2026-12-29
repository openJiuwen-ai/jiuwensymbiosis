"""Bounded shutdown for instrument workers."""

from math import isfinite
from time import monotonic


def stop_workers(controls, timeout):
    if not isfinite(timeout) or timeout < 0:
        raise ValueError("shutdown timeout must be finite and nonnegative")
    deadline = monotonic() + timeout
    for _, token, _ in controls:
        token.set()
    for thread, _, _ in controls:
        thread.join(max(0, deadline - monotonic()))
    if any(thread.is_alive() for thread, _, _ in controls):
        raise TimeoutError("instrument worker still running; lease and evidence store retained")
