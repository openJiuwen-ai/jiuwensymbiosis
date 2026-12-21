# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Resource admission for official local hardware entry points."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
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
    except BaseException:  # an exception whose text cannot be read is described by its type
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
    nothing unredacted is recorded or raised and the lease is still finished. Nothing here raises, an interrupt-class
    ``BaseException`` included: the cleanup path must reach the lease's finish, and evidence is withheld when it
    cannot be redacted. Only the failure's type is logged. A ``Sanitizer`` that cannot be built is not tried again:
    every later text is withheld, and that failure is logged once.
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
            except BaseException as exc:  # no text can be redacted: each is withheld, and this is said once
                self._unbuildable = True
                _warn_withheld(
                    "cleanup evidence withheld: no redaction could be built from the configuration (%s)", exc
                )
            self._sanitizer = sanitizer
        if sanitizer is None:
            return _WITHHELD
        try:
            text = str(sanitizer(str(value)))
        except BaseException as exc:  # this text cannot be shown safely: it is withheld
            _warn_withheld("cleanup evidence withheld: redacting it failed (%s)", exc)
            text = _WITHHELD
        return text


def _quietly(action: Callable[[], Any]) -> bool:
    """Run ``action``; whether it finished without raising. Nothing on the cleanup path may escape it."""
    try:
        action()
    except BaseException:  # the lease must still be finished, whatever a report or a log handler raises
        return False
    return True


def _warn_withheld(message: str, exc: BaseException) -> None:
    """Log why a text was withheld, by exception type only; a log handler that fails cannot break the cleanup."""
    _quietly(partial(logger.warning, message, type(exc).__name__))


def _redacted_value(value: Any, redact: _Redaction) -> Any:
    """``value`` as redacted text; a number or None keeps its value (an explicit exit code stays numeric).

    Any other value — a string, a dict, a tuple, bytes, another exception — is replaced by its text redacted
    (or withheld if it cannot be redacted), so no text representation of it can quote a credential.
    """
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact(value)


def _redact_exception(exc: BaseException, redact: _Redaction) -> None:
    """Replace the text ``exc`` carries — its arguments, its ``code`` attribute and its notes — with the redacted
    form; never raises.

    The exception stays the same object, so an interrupt keeps its type and a numeric argument keeps its value. An
    exception that also keeps its code apart from its arguments (an explicit exit) has that attribute redacted too,
    so neither ``str(exc)`` nor the uncaught exit text shows a credential.
    """
    notes = getattr(exc, "__notes__", None)
    if isinstance(notes, list):
        exc.__notes__ = [redact(note) for note in notes]
    exc.args = tuple(_redacted_value(arg, redact) for arg in exc.args)
    code = getattr(exc, "code", None)
    if code is not None:
        _quietly(partial(setattr, exc, "code", _redacted_value(code, redact)))


def _record_blocked(manager: ResourceManager, lease: Any) -> None:
    """Record ``lease`` blocked on disk with a text-free report after an interrupt cut its finish short; never raises.

    ``ResourceManager.finish`` sets the blocked state in this process before raising; finishing the lease again
    with a withheld report writes the durable blocked records for the resources not yet confirmed released. If
    that fails too, the records this lease holds are still on disk as they were (not released) and admission
    stays blocked.
    """
    _quietly(partial(manager.finish, lease, CleanupReport(errors=(_WITHHELD,), connected=True)))


def _finish_lease(
    manager: ResourceManager, lease: Any, report: CleanupReport, redact: _Redaction
) -> tuple[CleanupReport, bool, Exception | None]:
    """Redact ``report`` unless it is clean and finish ``lease`` with it, on one protected path.

    Returns the report as recorded, whether the release is confirmed, and what failed, if anything. A failure (the
    lease's records no longer its own, a lock that cannot be released) leaves the release unconfirmed and is returned,
    not raised: raised here, while the session's own exception propagates, it would carry that exception as its
    implicit context, and its own text and notes, all unredacted. Redacting never raises (``_Redaction``).

    An interrupt-class ``BaseException`` (``KeyboardInterrupt``, an explicit exit, a custom ``BaseException``) is not
    turned into a returned failure: the blocked state is recorded first, the text the exception carries — its
    arguments and its notes — is redacted, the implicit context is dropped, and the interrupt itself propagates.
    """
    recorded = CleanupReport(errors=(_WITHHELD,), connected=True)  # what is recorded if an interrupt cuts this short
    released = False
    failure: Exception | None = None
    try:
        # A blocked report is persisted, and a cleanup error may quote the configuration.
        recorded = report if report.released else redacted_report(report, redact)
        released = manager.finish(lease, recorded)
    except Exception as exc:  # reported as an unconfirmed release, with a redacted stand-in
        failure = exc
    except BaseException as exc:  # an interrupt: record the blocked state, redact what it carries, propagate it
        _record_blocked(manager, lease)
        _redact_exception(exc, redact)
        try:
            raise exc
        finally:
            exc.__context__ = None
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
    its notes redacted, and no implicit context. An interrupt-class
    ``BaseException`` raised while the lease is finished (redacting the report,
    ``ResourceManager.finish``) is not turned into that error: the lease is
    recorded blocked, the text the interrupt carries (arguments, a ``code``
    attribute, notes) is redacted and the implicit context dropped, and the
    interrupt propagates. Elsewhere in the cleanup (``disconnect``, reading a
    description, redacting, logging) an interrupt is absorbed: the lease is still
    finished and evidence redacted or withheld.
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
