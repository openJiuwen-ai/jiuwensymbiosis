# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Teardown evidence for a connected hardware session, shared by Runtime hosts.

A host may declare a device released only when nothing can still drive it. A
cancelled ``connect`` or an in-flight helper call (an HTTP inference request, a
driver command) keeps running on its own thread after the session's owner gave
up on it, so disconnecting first would tear the transport down under that helper
and report a release that is not true. Both functions therefore wait for the
cancel token's in-flight work before they disconnect.

``settle_session`` is the bounded first pass: it waits at most ``timeout`` for that
work, then disconnects whatever is idle (the disconnect itself takes as long as the
teardown does). A session handed to it must skip teardown for resources whose work is
still pending, as ``RobotSession`` does; when the wait expired the report carries the
pending work and the host must keep its reservation. ``settle_deferred`` is the second
pass a host runs after recording such a blocked report: it waits without bound for the
helpers, then disconnects again. ``runtime/worker.py`` (single tasks) and the workbench
conversation engine (one session, many turns) both follow this protocol.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from jiuwensymbiosis.agent.cancel import CancelToken
from jiuwensymbiosis.agent.lifecycle import CleanupReport

__all__ = ["redacted_report", "settle_deferred", "settle_session", "with_cleanup_errors"]


def with_cleanup_errors(report: CleanupReport, errors: tuple[str, ...] | list[str]) -> CleanupReport:
    """Return ``report`` with extra uncertainty evidence (for example an unconfirmed rollback).

    The session and its host can both report the same rollback failure. Append
    only new messages in first-seen order and return the original report if
    nothing changed.
    """
    extra = tuple(error for error in dict.fromkeys(errors) if error not in report.errors)
    if not extra:
        return report
    return CleanupReport(
        pending_work=report.pending_work,
        connected=report.connected,
        errors=(*report.errors, *extra),
    )


def redacted_report(report: CleanupReport, redact: Callable[[Any], Any]) -> CleanupReport:
    """A copy of ``report`` whose texts passed ``redact`` (a ``Sanitizer``), for recording it.

    A cleanup error may quote the configuration (a device URL with its credential), and a blocked
    report is persisted in the resource records. Only the texts change: ``released`` is the same.
    """
    return CleanupReport(
        pending_work=tuple(str(redact(item)) for item in report.pending_work),
        errors=tuple(str(redact(item)) for item in report.errors),
        connected=report.connected,
    )


def settle_session(
    session: Any, token: CancelToken, timeout: float | None, *, errors: tuple[str, ...] = ()
) -> CleanupReport:
    """Wait up to ``timeout`` for in-flight work, disconnect, and return the release evidence.

    ``session`` may be ``None`` when it was never built. When the wait expires the
    report lists the work still in flight, so it is not ``released`` and the host runs
    :func:`settle_deferred`. A helper that returns just after the wait expired leaves
    nothing to list; the disconnect above may have skipped teardown for it, so the
    session is disconnected once more instead of reporting an unreleased session with
    no pending work, which no host would ever retry.
    """
    idle = token.wait_for_idle(timeout)
    report = CleanupReport()
    if session is not None:
        session.disconnect()
        report = session.cleanup_report()
    if not idle:
        pending = token.pending_work
        if pending:
            report = CleanupReport(pending_work=pending, connected=report.connected, errors=report.errors)
        elif session is not None:
            session.disconnect()
            report = session.cleanup_report()
    return with_cleanup_errors(report, errors)


def settle_deferred(session: Any, token: CancelToken, *, errors: tuple[str, ...] = ()) -> CleanupReport:
    """After a blocked report: wait without bound for in-flight work, then disconnect again."""
    token.wait_for_idle(None)
    if session is None:
        return with_cleanup_errors(CleanupReport(), errors)
    session.disconnect()
    return with_cleanup_errors(session.cleanup_report(), errors)
