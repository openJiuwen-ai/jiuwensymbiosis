# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Resource admission for official local hardware entry points."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, NoReturn

from jiuwensymbiosis.agent.lifecycle import CleanupReport, HardwareCleanupError
from jiuwensymbiosis.runtime.log_capture import Sanitizer
from jiuwensymbiosis.runtime.resources import ResourceBlockedError, ResourceManager
from jiuwensymbiosis.runtime.session_cleanup import redacted_report
from jiuwensymbiosis.utils.logging import get_logger

__all__ = ["admitted_session"]

logger = get_logger(__name__)

# What a recorded text says when it could not be redacted: it is withheld, never recorded as it is.
_WITHHELD = "[withheld: this text could not be redacted]"


class _RedactedCause(Exception):
    """What ended the session before its release was found unconfirmed, as text redacted like the report's.

    It stands in for that exception as the cause of the ``ResourceBlockedError``: the exception itself may quote the
    configuration unredacted, and a traceback prints the cause chain.
    """


def _disconnect_report(session: Any) -> tuple[CleanupReport, BaseException | None]:
    """Disconnect and collect conservative evidence, retaining unknown state."""
    failures: list[BaseException] = []
    disconnect = getattr(session, "disconnect", None)
    if not callable(disconnect):
        failures.append(TypeError("session does not expose disconnect()"))
    else:
        try:
            disconnect()
        except BaseException as exc:
            failures.append(exc)

    report_fn = getattr(session, "cleanup_report", None)
    if not callable(report_fn):
        report = CleanupReport(errors=("session does not expose cleanup_report()",), connected=True)
    else:
        try:
            report = report_fn()
        except BaseException as exc:
            failures.append(exc)
            report = CleanupReport(connected=True)

    if not isinstance(report, CleanupReport):
        failures.append(TypeError("session.cleanup_report() did not return CleanupReport"))
        report = CleanupReport(connected=True)

    if failures:
        failure_messages = tuple(f"{type(exc).__name__}: {exc}" for exc in failures)
        report = CleanupReport(
            pending_work=report.pending_work,
            errors=(*report.errors, *failure_messages),
            connected=True,
        )
    return report, failures[0] if failures else None


class _Redaction:
    """Redacts text of the credentials in a binding's configuration and further settings; fails closed, never raises.

    The ``Sanitizer`` is built on first use, from ``binding.config_data()`` as the Runtime's are (every official CLI's
    binding has it; a binding without it contributes no credential), plus ``redact_config``, settings an entry point
    resolved beyond the binding (a model key from its command line or environment). A text that cannot be redacted,
    because that configuration cannot be read or the text cannot be redacted, is withheld (:data:`_WITHHELD`), so
    nothing unredacted is recorded or raised and the lease is still finished. Only the failure's type is logged.
    """

    def __init__(self, binding: Any, redact_config: dict[str, Any] | None) -> None:
        self._binding = binding
        self._redact_config = redact_config or {}
        self._sanitizer: Sanitizer | None = None

    def __call__(self, value: Any) -> str:
        """``value``'s text, redacted; :data:`_WITHHELD` if it cannot be."""
        try:
            if self._sanitizer is None:
                config_data = getattr(self._binding, "config_data", None)
                self._sanitizer = Sanitizer([config_data() if callable(config_data) else {}, self._redact_config])
            return str(self._sanitizer(str(value)))
        except Exception as exc:  # this text cannot be shown safely: it is withheld
            logger.warning("cleanup evidence withheld: redacting it failed (%s)", type(exc).__name__)
            return _WITHHELD


def _raise_blocked(error: ResourceBlockedError, cause: BaseException | None, redact: _Redaction) -> NoReturn:
    """Raise ``error`` with ``cause`` only as a redacted stand-in, and without the exception being handled.

    Raised while the session's own exception propagates, ``error`` would carry it as its implicit context, and a
    traceback or a reader of ``__context__`` would get its unredacted text; that context is dropped.
    """
    stand_in = None if cause is None else _RedactedCause(f"{type(cause).__name__}: {redact(cause)}")
    try:
        raise error from stand_in
    finally:
        error.__context__ = None


@contextmanager
def admitted_session(
    binding: Any,
    *,
    session: Any | None = None,
    resource_manager: ResourceManager | None = None,
    operation: str = "cli-task",
    configure_session: Callable[[Any], None] | None = None,
    unsafe_cleanup_errors: tuple[type[BaseException], ...] = (),
    redact_config: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Acquire a binding's resources before connecting and release only if clean.

    ``session`` can supply an existing, unconnected adapter session when an
    official workflow must preserve its own session factory (calibration does
    this). With no supplied session, ``binding.build_session()`` runs after
    admission. Offline callers should build from a binding directly and skip
    this context manager.

    Disconnect and cleanup evidence are always checked before finishing the
    lease. Missing, invalid, or failed cleanup evidence is recorded as blocked;
    it is never treated as a successful release. Entry points may pass
    ``unsafe_cleanup_errors`` for domain exceptions that prove recovery failed
    even when the session itself cannot observe that failure. The report's texts
    are redacted with the binding's configuration before they are recorded, and
    with ``redact_config``, settings the entry point resolved beyond the binding
    (the model settings it took from its command line or environment). A text that
    cannot be redacted is withheld; the lease is finished either way. When the
    release is not confirmed, the ``ResourceBlockedError`` raised carries the
    session's own exception only as a redacted stand-in.
    """
    manager = resource_manager or ResourceManager()
    lease = manager.acquire(binding.resources, operation=operation)
    active_session = session
    operation_error: BaseException | None = None
    unsafe_cleanup_error: BaseException | None = None
    try:
        if active_session is None:
            active_session = binding.build_session()
        if configure_session is not None:
            configure_session(active_session)
        active_session.connect()
        yield active_session
    except BaseException as exc:
        operation_error = exc
        if isinstance(exc, (HardwareCleanupError, *unsafe_cleanup_errors)):
            unsafe_cleanup_error = exc
        raise
    finally:
        report = CleanupReport()
        cleanup_error: BaseException | None = None
        if active_session is not None:
            report, cleanup_error = _disconnect_report(active_session)
        if unsafe_cleanup_error is not None:
            report = CleanupReport(
                pending_work=report.pending_work,
                errors=(
                    *report.errors,
                    f"unsafe recovery failed: {type(unsafe_cleanup_error).__name__}: {unsafe_cleanup_error}",
                ),
                connected=True,
            )
        redact = _Redaction(binding, redact_config)
        if not report.released:  # a blocked report is persisted, and a cleanup error may quote the configuration
            report = redacted_report(report, redact)
        released = manager.finish(lease, report)
        if not released:
            error = ResourceBlockedError(
                f"resource cleanup is not confirmed; resources remain blocked: {lease.resources}; "
                + "; ".join(report.errors or report.pending_work or ("session is still connected",))
            )
            _raise_blocked(error, cleanup_error or operation_error, redact)
