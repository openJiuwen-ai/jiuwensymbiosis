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


def _described(exc: BaseException) -> str:
    """``exc`` as "<type>: <text>", never raising: a text that cannot be read is replaced by a fixed note."""
    try:
        text = str(exc)
    except Exception:  # an exception whose text cannot be read is described by its type
        text = "[its text could not be read]"
    return f"{type(exc).__name__}: {text}"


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
        failure_messages = tuple(_described(exc) for exc in failures)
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
    nothing unredacted is recorded or raised and the lease is still finished. Only the failure's type is logged. A
    ``Sanitizer`` that cannot be built is not tried again: every later text is withheld, and that failure is logged
    once.
    """

    def __init__(self, binding: Any, redact_config: dict[str, Any] | None) -> None:
        self._binding = binding
        self._redact_config = redact_config or {}
        self._sanitizer: Sanitizer | None = None
        self._unbuildable = False  # building the Sanitizer failed; only that it did is kept, never its text

    def __call__(self, value: Any) -> str:
        """``value``'s text, redacted; :data:`_WITHHELD` if it cannot be."""
        sanitizer = self._sanitizer
        if sanitizer is None and not self._unbuildable:
            try:
                config_data = getattr(self._binding, "config_data", None)
                sanitizer = Sanitizer([config_data() if callable(config_data) else {}, self._redact_config])
            except Exception as exc:  # no text can be redacted: each is withheld, and this is said once
                self._unbuildable = True
                logger.warning(
                    "cleanup evidence withheld: no redaction could be built from the configuration (%s)",
                    type(exc).__name__,
                )
            self._sanitizer = sanitizer
        if sanitizer is None:
            return _WITHHELD
        try:
            text = str(sanitizer(str(value)))
        except Exception as exc:  # this text cannot be shown safely: it is withheld
            logger.warning("cleanup evidence withheld: redacting it failed (%s)", type(exc).__name__)
            text = _WITHHELD
        return text


def _finish_lease(
    manager: ResourceManager, lease: Any, report: CleanupReport, redact: _Redaction
) -> tuple[CleanupReport, bool, Exception | None]:
    """Redact ``report`` unless it is clean and finish ``lease`` with it, on one protected path.

    Returns the report as recorded, whether the release is confirmed, and what failed, if anything. A failure (the
    lease's records no longer its own, a lock that cannot be released) leaves the release unconfirmed and is returned,
    not raised: raised here, while the session's own exception propagates, it would carry that exception as its
    implicit context, and its own text and notes, all unredacted. Redacting cannot fail (``redact`` never raises); if
    it did, the lease would stay held and the report would say only that its text is withheld.
    """
    recorded = CleanupReport(errors=(_WITHHELD,), connected=True)  # what is reported if redacting it fails
    released = False
    failure: Exception | None = None
    try:
        # A blocked report is persisted, and a cleanup error may quote the configuration.
        recorded = report if report.released else redacted_report(report, redact)
        released = manager.finish(lease, recorded)
    except Exception as exc:  # reported as an unconfirmed release, with a redacted stand-in
        failure = exc
    return recorded, released, failure


def _raise_blocked(error: ResourceBlockedError, cause: BaseException | None, redact: _Redaction) -> NoReturn:
    """Raise ``error`` with ``cause`` only as a redacted stand-in, and without the exception being handled.

    The stand-in carries ``cause``'s notes, each redacted. Raised while the session's own exception propagates,
    ``error`` would carry it as its implicit context, and a traceback or a reader of ``__context__`` would get its
    unredacted text; that context is dropped.
    """
    stand_in = None
    if cause is not None:
        stand_in = _RedactedCause(f"{type(cause).__name__}: {redact(cause)}")
        notes = getattr(cause, "__notes__", None)
        for note in notes if isinstance(notes, list) else ():
            stand_in.add_note(redact(note))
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
    release is not confirmed, a failure to finish the lease included, the
    ``ResourceBlockedError`` raised carries what failed (that failure, the failed
    disconnect, or else the session's own exception) only as a redacted stand-in,
    its notes redacted, and no implicit context.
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
                    f"unsafe recovery failed: {_described(unsafe_cleanup_error)}",
                ),
                connected=True,
            )
        redact = _Redaction(binding, redact_config)
        report, released, finish_error = _finish_lease(manager, lease, report, redact)
        if not released:
            reasons = report.errors or report.pending_work
            if finish_error is not None:
                reasons = (
                    f"finishing the lease failed: {type(finish_error).__name__}: {redact(finish_error)}",
                    *reasons,
                )
            error = ResourceBlockedError(
                f"resource cleanup is not confirmed; resources remain blocked: {lease.resources}; "
                + "; ".join(reasons or ("session is still connected",))
            )
            _raise_blocked(error, finish_error or cleanup_error or operation_error, redact)
