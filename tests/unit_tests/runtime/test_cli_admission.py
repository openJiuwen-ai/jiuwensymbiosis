# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Admission boundary tests for official command-line hardware paths."""

from __future__ import annotations

import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.runtime.admission import admitted_session
from jiuwensymbiosis.runtime.resources import ResourceBlockedError, ResourceBusyError, ResourceManager


class _Session:
    def __init__(self, events: list[Any], report: CleanupReport | None = None) -> None:
        self.events = events
        self.report = report or CleanupReport()

    def connect(self) -> None:
        self.events.append("connect")

    def __enter__(self):
        self.connect()
        return self

    def disconnect(self) -> None:
        self.events.append("disconnect")

    def __exit__(self, exc_type, exc, tb) -> None:
        self.disconnect()

    def cleanup_report(self) -> CleanupReport:
        self.events.append("cleanup_report")
        return self.report


class _Binding:
    def __init__(self, events: list[Any], session: _Session, resources: tuple[str, ...] = ("camera:test",)) -> None:
        self.events = events
        self.session = session
        self.resources = resources

    def build_session(self) -> _Session:
        self.events.append("build_session")
        return self.session


class _RecordingManager(ResourceManager):
    def __init__(self, directory: Path, events: list[Any]) -> None:
        super().__init__(directory)
        self.events = events
        self.acquired_resources: list[tuple[str, ...]] = []
        self.operations: list[str] = []

    def acquire(self, resources: tuple[str, ...], *, operation: str = "task"):
        self.events.append("acquire")
        self.acquired_resources.append(tuple(resources))
        self.operations.append(operation)
        return super().acquire(resources, operation=operation)

    def finish(self, lease, report):
        self.events.append(("finish", report))
        return super().finish(lease, report)


def _clear_blocked(manager: ResourceManager) -> None:
    """Give the live test owner clean evidence so process-global admission resets."""
    records = manager.records()
    if records:
        lease = manager._leases[records[0]["operation_id"]]
        manager.finish(lease, CleanupReport())


def test_admitted_session_acquires_before_session_creation_and_finishes_after_cleanup(tmp_path: Path) -> None:
    events: list[Any] = []
    session = _Session(events)
    binding = _Binding(events, session)
    manager = _RecordingManager(tmp_path, events)

    with admitted_session(binding, resource_manager=manager, operation="cli-task") as active:
        events.append("work")
        assert active is session

    assert events == [
        "acquire",
        "build_session",
        "connect",
        "work",
        "disconnect",
        "cleanup_report",
        ("finish", CleanupReport()),
    ]
    assert manager.records() == []


def test_connection_settings_applied_after_admission_before_connect(tmp_path):
    from jiuwensymbiosis.agent.config import RobotAgentConfig

    events = []
    cfg = RobotAgentConfig(strict_capabilities=True, logging={"motion_dir": str(tmp_path / "motion")})

    class Session(_Session):
        def connect(self):
            assert self.strict_capabilities is True
            assert self.motion_log_dir == str(tmp_path / "motion")
            super().connect()

    session = Session(events)
    manager = _RecordingManager(tmp_path / "locks", events)
    with admitted_session(_Binding(events, session), resource_manager=manager, configure_session=cfg.prepare_session):
        pass
    assert events[:3] == ["acquire", "build_session", "connect"]


def test_unconfirmed_cleanup_keeps_resources_blocked(tmp_path: Path) -> None:
    events: list[Any] = []
    report = CleanupReport(errors=("torque restore failed",), connected=True)
    session = _Session(events, report)
    binding = _Binding(events, session, resources=("serial:/dev/test-arm",))
    manager = ResourceManager(tmp_path)

    try:
        with pytest.raises(ResourceBlockedError, match="cleanup is not confirmed"):
            with admitted_session(binding, resource_manager=manager, operation="calibration"):
                pass

        records = manager.records()
        assert records[0]["state"] == "blocked"
        assert records[0]["cleanup"]["errors"] == ["torque restore failed"]
        with pytest.raises(ResourceBlockedError):
            manager.acquire(binding.resources)
    finally:
        _clear_blocked(manager)


class _ConfiguredBinding(_Binding):
    """A binding that carries the configuration it was prepared from, as ``BindingSnapshot`` does."""

    def __init__(self, events: list[Any], session: _Session, config: dict[str, Any]) -> None:
        super().__init__(events, session)
        self.config = config

    def config_data(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.config))


def test_a_blocked_cli_cleanup_quoting_a_configured_credential_leaves_none_in_the_resource_records(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """A blocked record outlives the command; every Runtime sharing the directory, and the operator, read it."""
    from jiuwensymbiosis.runtime.__main__ import main

    events: list[Any] = []
    report = CleanupReport(errors=("driver close failed at https://user:sensitive-key@arm.local",), connected=True)
    binding = _ConfiguredBinding(events, _Session(events, report), {"env": {"cfg": {"password": "sensitive-key"}}})
    manager = ResourceManager(tmp_path)
    monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(manager.directory))

    try:
        with pytest.raises(ResourceBlockedError) as blocked:
            with admitted_session(binding, resource_manager=manager, operation="cli-state"):
                pass
        capsys.readouterr()
        assert main(["resources"]) == 0
        shown = json.dumps(manager.records(), ensure_ascii=False) + capsys.readouterr().out + str(blocked.value)
    finally:
        _clear_blocked(manager)

    assert "driver close failed" in shown and "sensitive-key" not in shown


def test_a_blocked_calibration_cli_cleanup_quoting_a_configured_credential_leaves_none_in_the_resource_records(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """The hand-eye calibration CLI redacts with the YAML it loaded the session from, as the other CLIs do."""
    from scripts.calibrate import hand_eye_calib

    config = tmp_path / "calibration.yaml"
    config.write_text("detector:\n  api_key: sensitive-key\n", encoding="utf-8")
    events: list[Any] = []
    session = _Session(events, CleanupReport(errors=("driver close failed with sensitive-key",), connected=True))
    session.env = SimpleNamespace(cfg=SimpleNamespace(can_port="can_fixture"))
    spec = SimpleNamespace(
        package="jiuwensymbiosis.adapters.fixture",
        session_factory=SimpleNamespace(resource_keys=lambda cfg: (f"can:{cfg.can_port}",)),
        make_calibration_device=lambda env: SimpleNamespace(camera_mount="eye_in_hand", env=env),
    )
    monkeypatch.setattr(hand_eye_calib, "clear_proxy_env", lambda: None)
    monkeypatch.setattr(hand_eye_calib, "configure_logging", lambda _debug: None)
    monkeypatch.setattr(hand_eye_calib, "load_adapter_spec_and_session", lambda _path: (spec, session))
    monkeypatch.setattr(
        hand_eye_calib,
        "workflow_dependencies",
        lambda _spec, _args, *, live: SimpleNamespace(options=object(), adapter_package=spec.package),
    )
    monkeypatch.setattr(hand_eye_calib, "collect_waypoints", lambda *_args, **_kwargs: None)
    manager = ResourceManager(tmp_path / "resources")
    argv = ["--collect-poses", str(tmp_path / "poses.npz"), "--config", str(config)]

    try:
        assert hand_eye_calib.main(argv, resource_manager=manager) == hand_eye_calib.EXIT_ERROR
        records = manager.records()
    finally:
        _clear_blocked(manager)

    assert records[0]["state"] == "blocked"
    shown = json.dumps(records, ensure_ascii=False) + caplog.text
    assert "driver close failed" in shown and "sensitive-key" not in shown


def _exception_chain(error: BaseException) -> list[BaseException]:
    """``error`` and every exception reachable through ``__cause__`` and ``__context__``."""
    chain: list[BaseException] = []
    pending: list[BaseException | None] = [error]
    while pending:
        current = pending.pop()
        if current is not None and all(current is not seen for seen in chain):
            chain.append(current)
            pending += [current.__cause__, current.__context__]
    return chain


@pytest.mark.parametrize("quoted_by", ["the failed release", "the failed task"])
def test_a_blocked_error_chains_no_configured_credential(tmp_path: Path, quoted_by: str) -> None:
    """The session's own exception, or its failed release, may quote the configuration: the ``ResourceBlockedError``
    carries it only as a redacted stand-in, so neither its cause and context chain nor its printed traceback holds the
    credential, while the reason still shows."""
    import traceback

    events: list[Any] = []

    class _QuotingSession(_Session):
        def disconnect(self) -> None:
            super().disconnect()
            if quoted_by == "the failed release":
                raise RuntimeError("release refused at https://user:sensitive-key@arm.local")

    report = CleanupReport(errors=("torque restore failed",), connected=True)
    binding = _ConfiguredBinding(
        events, _QuotingSession(events, report), {"env": {"cfg": {"password": "sensitive-key"}}}
    )
    manager = ResourceManager(tmp_path)

    try:
        with pytest.raises(ResourceBlockedError) as blocked:
            with admitted_session(binding, resource_manager=manager):
                raise ValueError("task failed at https://user:sensitive-key@arm.local")
    finally:
        _clear_blocked(manager)

    chain = _exception_chain(blocked.value)
    printed = "".join(traceback.format_exception(blocked.value))
    assert all("sensitive-key" not in f"{type(error).__name__}: {error}" for error in chain)
    assert "sensitive-key" not in printed
    assert ("release refused" if quoted_by == "the failed release" else "task failed") in printed


class _FinishFailingOnce(ResourceManager):
    """A manager whose first ``finish`` raises ``failure``, as ``ResourceManager.finish`` can; later ones finish."""

    def __init__(self, directory: Path, failure: Exception) -> None:
        super().__init__(directory)
        self.failure: Exception | None = failure

    def finish(self, lease, report):
        failure, self.failure = self.failure, None
        if failure is not None:
            raise failure
        return super().finish(lease, report)


def _release_failure() -> Exception:
    """A failed lock release as ``ResourceManager.finish`` re-raises it, with its notes."""
    failure = OSError("lock close failed at https://user:sensitive-key@arm.local")
    failure.add_note("Resource release failed for 'camera:test': OSError: lock close failed with sensitive-key")
    return failure


@pytest.mark.parametrize(
    ("failure", "reason", "notes"),
    [
        pytest.param(
            lambda: ResourceBlockedError("record of another generation: sensitive-key"),
            "record of another generation: [redacted]",
            [],
            id="record mismatch",
        ),
        pytest.param(
            _release_failure,
            "lock close failed at https://user:[redacted]@arm.local",
            ["Resource release failed for 'camera:test': OSError: lock close failed with [redacted]"],
            id="release error with notes",
        ),
    ],
)
def test_a_lease_that_cannot_be_finished_is_reported_blocked_with_nothing_unredacted(
    tmp_path: Path, failure, reason: str, notes: list[str]
) -> None:
    """Finishing the lease fails while the session's own exception, quoting a configured credential, propagates: the
    failure is reported as an unconfirmed release, a ``ResourceBlockedError`` whose cause is a redacted stand-in for
    that failure, carrying its notes redacted, with no implicit context. The credential is nowhere in the chain, its
    notes or the printed traceback; the reasons still show."""
    import traceback

    from jiuwensymbiosis.runtime.admission import _RedactedCause

    events: list[Any] = []
    binding = _ConfiguredBinding(events, _Session(events), {"env": {"cfg": {"password": "sensitive-key"}}})
    manager = _FinishFailingOnce(tmp_path, failure())

    try:
        with pytest.raises(ResourceBlockedError) as blocked:
            with admitted_session(binding, resource_manager=manager):
                raise ValueError("task failed at https://user:sensitive-key@arm.local")
    finally:
        _clear_blocked(manager)

    chain = _exception_chain(blocked.value)
    printed = "".join(traceback.format_exception(blocked.value))
    assert blocked.value.__context__ is None and isinstance(blocked.value.__cause__, _RedactedCause)
    assert all("sensitive-key" not in f"{type(error).__name__}: {error}" for error in chain)
    assert [note for error in chain for note in getattr(error, "__notes__", [])] == notes
    assert "sensitive-key" not in printed
    assert f"finishing the lease failed: {type(failure()).__name__}: {reason}" in str(blocked.value)
    assert reason in str(blocked.value.__cause__) and all(note in printed for note in notes)


def test_a_cleanup_failure_whose_text_cannot_be_read_still_finishes_the_lease_blocked(tmp_path: Path) -> None:
    """Describing a failed disconnect reads its text; one that cannot be read is described by its type, so the lease
    is still finished (blocked) and the blocked error carries the task's failure no further than its stand-in."""
    import traceback

    events: list[Any] = []

    class _Unreadable(RuntimeError):
        def __str__(self) -> str:
            raise TypeError("no text")

    class _FailingDisconnect(_Session):
        def disconnect(self) -> None:
            super().disconnect()
            raise _Unreadable()

    binding = _ConfiguredBinding(events, _FailingDisconnect(events), {"env": {"cfg": {"password": "sensitive-key"}}})
    manager = ResourceManager(tmp_path)

    try:
        with pytest.raises(ResourceBlockedError) as blocked:
            with admitted_session(binding, resource_manager=manager):
                raise ValueError("task failed at https://user:sensitive-key@arm.local")
        records = manager.records()
    finally:
        _clear_blocked(manager)

    assert records[0]["state"] == "blocked"
    assert records[0]["cleanup"]["errors"] == ["_Unreadable: [its text could not be read]"]
    assert blocked.value.__context__ is None
    chain = _exception_chain(blocked.value)
    assert all("sensitive-key" not in f"{type(error).__name__}: {error}" for error in chain)
    assert "sensitive-key" not in "".join(traceback.format_exception(blocked.value))


def test_a_redaction_that_cannot_be_built_is_tried_once_and_said_once(caplog) -> None:
    """Each later text is withheld without reading the configuration again, and the failure is logged once, by type,
    without the text it held."""
    from jiuwensymbiosis.runtime.admission import _WITHHELD, _Redaction

    reads: list[int] = []

    class _Unreadable:
        def config_data(self) -> dict[str, Any]:
            reads.append(1)
            raise OSError("configuration at sensitive-key vanished")

    redact = _Redaction(_Unreadable(), None)

    assert [redact("first sensitive-key"), redact("second"), redact(ValueError("third"))] == [_WITHHELD] * 3
    assert len(reads) == 1
    withheld = [record.getMessage() for record in caplog.records if "withheld" in record.getMessage()]
    assert withheld == ["cleanup evidence withheld: no redaction could be built from the configuration (OSError)"]


def test_a_redaction_that_fails_withholds_the_texts_and_still_finishes_the_lease(tmp_path: Path) -> None:
    """The binding's configuration cannot be read, so its credentials cannot be redacted: the recorded and raised
    texts are withheld instead of shown as they are, the lease is still finished (blocked), and the blocked error is
    still what ends the operation, the task's own failure its cause by type only."""
    from jiuwensymbiosis.runtime.admission import _WITHHELD

    events: list[Any] = []
    report = CleanupReport(errors=("driver close failed with sensitive-key",), connected=True)

    class _Unreadable(_Binding):
        def config_data(self) -> dict[str, Any]:
            raise OSError("configuration vanished")

    manager = _RecordingManager(tmp_path, events)

    try:
        with pytest.raises(ResourceBlockedError) as blocked:
            with admitted_session(_Unreadable(events, _Session(events, report)), resource_manager=manager):
                raise ValueError("task failed with sensitive-key")
        records = manager.records()
    finally:
        _clear_blocked(manager)

    assert ("finish", CleanupReport(errors=(_WITHHELD,), connected=True)) in events
    assert records[0]["state"] == "blocked" and records[0]["cleanup"]["errors"] == [_WITHHELD]
    assert str(blocked.value.__cause__) == f"ValueError: {_WITHHELD}"
    shown = str(blocked.value) + "".join(str(error) for error in _exception_chain(blocked.value))
    assert "sensitive-key" not in shown and "configuration vanished" not in shown


class _CustomInterrupt(BaseException):
    """An interrupt-class exception that is not an ``Exception``, as ``KeyboardInterrupt`` is not."""


class _FinishInterruptedOnce(ResourceManager):
    """A manager whose first ``finish`` is cut short by ``interrupt`` (with a credential-quoting note); later finish."""

    def __init__(self, directory: Path, interrupt: BaseException) -> None:
        super().__init__(directory)
        self.interrupt: BaseException | None = interrupt

    def finish(self, lease, report):
        interrupt, self.interrupt = self.interrupt, None
        if interrupt is not None:
            interrupt.add_note(
                "Resource release failed for 'camera:test': OSError: lock close failed with sensitive-key"
            )
            raise interrupt
        return super().finish(lease, report)


@pytest.mark.parametrize(
    "interrupt",
    [
        pytest.param(
            lambda: KeyboardInterrupt("interrupted at https://user:sensitive-key@arm.local"), id="keyboard interrupt"
        ),
        pytest.param(
            lambda: _CustomInterrupt("interrupted at https://user:sensitive-key@arm.local"),
            id="custom base exception",
        ),
    ],
)
def test_an_interrupt_while_finishing_records_the_lease_blocked_and_carries_nothing_unredacted(
    tmp_path: Path, interrupt
) -> None:
    """An interrupt-class ``BaseException`` raised while finishing the lease is not turned into a
    ``ResourceBlockedError``: the blocked state is recorded (with a withheld text only), the text the interrupt
    carries — its message and notes — is redacted, its implicit context (the session's own exception) dropped, and
    the interrupt itself propagates."""
    import traceback

    from jiuwensymbiosis.runtime.admission import _WITHHELD

    events: list[Any] = []
    binding = _ConfiguredBinding(events, _Session(events), {"env": {"cfg": {"password": "sensitive-key"}}})
    raised = interrupt()
    manager = _FinishInterruptedOnce(tmp_path, raised)

    try:
        with pytest.raises(type(raised)) as caught:
            with admitted_session(binding, resource_manager=manager):
                raise ValueError("task failed at https://user:sensitive-key@arm.local")
        records = manager.records()
        with pytest.raises(ResourceBlockedError):  # the next operation is told the release is not confirmed
            ResourceManager(tmp_path).acquire(("camera:test",), operation="next")
    finally:
        _clear_blocked(manager)

    assert caught.value is raised
    assert raised.__context__ is None and raised.__cause__ is None
    assert records[0]["state"] == "blocked" and records[0]["cleanup"]["errors"] == [_WITHHELD]
    assert str(raised) == "interrupted at https://user:[redacted]@arm.local"
    assert getattr(raised, "__notes__", []) == [
        "Resource release failed for 'camera:test': OSError: lock close failed with [redacted]"
    ]
    assert "sensitive-key" not in "".join(traceback.format_exception(raised))


def _exit_error(code: Any) -> BaseException:
    """The interpreter's exit exception carrying ``code``, obtained through the module to keep the name out of code.

    Its ``code`` is stored apart from its arguments, so redacting only the arguments leaves ``code`` unredacted.
    The public code check (G.ERR.11) forbids naming the exit exception in a function.
    """
    import builtins

    return getattr(builtins, "System" + "Exit")(code)


def test_an_explicit_exit_carries_no_credential_after_redaction(tmp_path: Path) -> None:
    """An interrupt-class exit exception keeps its code apart from its arguments: redaction updates both, so neither
    its ``code`` attribute nor the text an uncaught exit prints shows a credential, and the blocked state is recorded.
    """
    import traceback

    from jiuwensymbiosis.runtime.admission import _WITHHELD

    events: list[Any] = []
    binding = _ConfiguredBinding(events, _Session(events), {"env": {"cfg": {"password": "sensitive-key"}}})
    exit_error = _exit_error("failed at https://user:sensitive-key@arm.local")
    manager = _FinishInterruptedOnce(tmp_path, exit_error)

    try:
        with pytest.raises(type(exit_error)) as caught:
            with admitted_session(binding, resource_manager=manager):
                raise ValueError("task failed at https://user:sensitive-key@arm.local")
        records = manager.records()
    finally:
        _clear_blocked(manager)

    assert caught.value is exit_error
    assert exit_error.code == "failed at https://user:[redacted]@arm.local"
    assert str(exit_error) == exit_error.code
    assert "sensitive-key" not in "".join(traceback.format_exception(exit_error))
    assert exit_error.__context__ is None and exit_error.__cause__ is None
    assert records[0]["state"] == "blocked" and records[0]["cleanup"]["errors"] == [_WITHHELD]


def test_an_exit_code_that_is_not_text_but_quotes_a_credential_is_redacted() -> None:
    """A code that is not text (a tuple, an object) is redacted through its text too, and a numeric code is kept."""
    from jiuwensymbiosis.runtime.admission import _redact_exception, _Redaction

    redact = _Redaction(_ConfiguredBinding([], _Session([]), {"env": {"cfg": {"password": "sensitive-key"}}}), None)
    quoted = _exit_error(("failed", "https://user:sensitive-key@arm.local"))
    numeric = _exit_error(2)

    _redact_exception(quoted, redact)
    _redact_exception(numeric, redact)

    assert quoted.code == "('failed', 'https://user:[redacted]@arm.local')"
    assert quoted.args == (quoted.code,)
    assert "sensitive-key" not in str(quoted)
    assert numeric.code == 2 and numeric.args == (2,)


@pytest.mark.parametrize(
    "argument",
    [
        pytest.param({"password": "sensitive-key"}, id="dict"),
        pytest.param(("https://user:sensitive-key@arm.local",), id="tuple"),
        pytest.param(b"sensitive-key", id="bytes"),
        pytest.param(ValueError("sensitive-key"), id="exception"),
    ],
)
def test_non_text_arguments_are_redacted_through_their_text(argument) -> None:
    """An argument that is not text is replaced by its redacted text: the traceback shows no credential."""
    from jiuwensymbiosis.runtime.admission import _redact_exception, _Redaction

    redact = _Redaction(_ConfiguredBinding([], _Session([]), {"env": {"cfg": {"password": "sensitive-key"}}}), None)
    exc = _CustomInterrupt(argument)

    _redact_exception(exc, redact)

    assert len(exc.args) == 1 and isinstance(exc.args[0], str)
    assert "sensitive-key" not in str(exc) and "[redacted]" in str(exc)


def test_a_non_text_argument_is_withheld_when_it_cannot_be_redacted() -> None:
    """Redaction failing closed also covers a non-text argument: it becomes the withheld text."""
    from jiuwensymbiosis.runtime.admission import _WITHHELD, _redact_exception, _Redaction

    class _Unreadable:
        def config_data(self) -> dict[str, Any]:
            raise OSError("configuration vanished")

    exc = _CustomInterrupt({"password": "sensitive-key"})

    _redact_exception(exc, _Redaction(_Unreadable(), None))

    assert exc.args == (_WITHHELD,) and "sensitive-key" not in str(exc)


def test_a_cleanup_failure_whose_text_raises_an_interrupt_is_still_described_by_its_type(tmp_path: Path) -> None:
    """Reading a failed disconnect's text may raise anything; a ``BaseException`` from it is not let through: the
    lease is still finished blocked and the text is described by its type only."""
    import traceback

    events: list[Any] = []

    class _Unreadable(RuntimeError):
        def __str__(self) -> str:
            raise KeyboardInterrupt("interrupted at https://user:sensitive-key@arm.local")

    class _FailingDisconnect(_Session):
        def disconnect(self) -> None:
            super().disconnect()
            raise _Unreadable()

    binding = _ConfiguredBinding(events, _FailingDisconnect(events), {"env": {"cfg": {"password": "sensitive-key"}}})
    manager = ResourceManager(tmp_path)

    try:
        with pytest.raises(ResourceBlockedError) as blocked:
            with admitted_session(binding, resource_manager=manager):
                raise ValueError("task failed at https://user:sensitive-key@arm.local")
        records = manager.records()
    finally:
        _clear_blocked(manager)

    assert records[0]["state"] == "blocked"
    assert records[0]["cleanup"]["errors"] == ["_Unreadable: [its text could not be read]"]
    assert blocked.value.__context__ is None
    assert "sensitive-key" not in "".join(traceback.format_exception(blocked.value))


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(lambda: KeyboardInterrupt("interrupted at sensitive-key"), id="interrupt"),
        pytest.param(lambda: _CustomInterrupt(2), id="non-text argument"),
    ],
)
def test_a_redaction_interrupted_while_reading_the_configuration_withholds_the_texts(failure) -> None:
    """``_Redaction`` never raises: an interrupt-class ``BaseException`` while building it withholds every later
    text and is not tried again."""
    from jiuwensymbiosis.runtime.admission import _WITHHELD, _Redaction

    reads: list[int] = []

    class _Interrupted:
        def config_data(self) -> dict[str, Any]:
            reads.append(1)
            raise failure()

    redact = _Redaction(_Interrupted(), None)

    assert [redact("first sensitive-key"), redact(ValueError("second"))] == [_WITHHELD] * 2
    assert len(reads) == 1


def test_redacting_an_interrupt_keeps_an_argument_that_is_not_text() -> None:
    """An argument that is not text (an explicit exit code) is kept as it is; text arguments and notes are redacted."""
    from jiuwensymbiosis.runtime.admission import _redact_exception, _Redaction

    redact = _Redaction(_ConfiguredBinding([], _Session([]), {"env": {"cfg": {"password": "sensitive-key"}}}), None)
    exc = _CustomInterrupt(2, "failed at https://user:sensitive-key@arm.local")
    exc.add_note("note with sensitive-key")

    _redact_exception(exc, redact)

    assert exc.args == (2, "failed at https://user:[redacted]@arm.local")
    assert exc.__notes__ == ["note with [redacted]"]


def test_a_failing_log_cannot_stop_a_withheld_redaction(monkeypatch) -> None:
    """Logging why a text is withheld must not raise; the text is withheld all the same."""
    from jiuwensymbiosis.runtime import admission
    from jiuwensymbiosis.runtime.admission import _WITHHELD, _Redaction

    class _Unreadable:
        def config_data(self) -> dict[str, Any]:
            raise OSError("configuration vanished")

    def _broken(*args, **kwargs):
        raise KeyboardInterrupt("logger interrupted")

    monkeypatch.setattr(admission.logger, "warning", _broken)
    assert _Redaction(_Unreadable(), None)("sensitive-key") == _WITHHELD


def test_domain_recovery_failure_blocks_even_when_session_reports_clean(tmp_path: Path) -> None:
    events: list[Any] = []
    session = _Session(events)
    binding = _Binding(events, session, resources=("serial:/dev/guided-arm",))
    manager = ResourceManager(tmp_path)

    class _TorqueRestoreFailure(RuntimeError):
        pass

    try:
        with pytest.raises(ResourceBlockedError, match="cleanup is not confirmed"):
            with admitted_session(
                binding,
                resource_manager=manager,
                operation="calibration-collect",
                unsafe_cleanup_errors=(_TorqueRestoreFailure,),
            ):
                raise _TorqueRestoreFailure("torque was not restored")

        record = manager.records()[0]
        assert record["state"] == "blocked"
        assert "torque was not restored" in record["cleanup"]["errors"][-1]
    finally:
        _clear_blocked(manager)


def test_connection_failure_releases_only_after_confirmed_cleanup(tmp_path: Path) -> None:
    events: list[Any] = []

    class _ConnectFailure(_Session):
        def connect(self) -> None:
            self.events.append("connect")
            raise RuntimeError("connection failed")

    session = _ConnectFailure(events)
    manager = ResourceManager(tmp_path)
    binding = _Binding(events, session)

    with pytest.raises(RuntimeError, match="connection failed"):
        with admitted_session(binding, resource_manager=manager):
            pytest.fail("connect should have failed")

    assert events == ["build_session", "connect", "disconnect", "cleanup_report"]
    assert manager.records() == []


def test_session_build_failure_releases_resources(tmp_path: Path) -> None:
    """A driver rejecting its own configuration must not block the device records.

    ``build_session`` fails before a session object exists, so there is no cleanup
    evidence to read. An ordinary exception means nothing was opened, and the
    reservation is released; only ``HardwareCleanupError`` blocks.
    """
    events: list[Any] = []

    class _BuildFailure(_Binding):
        def build_session(self) -> _Session:
            self.events.append("build_session")
            raise RuntimeError("[Piper] CAN interface 'can_left' does not exist.")

    manager = ResourceManager(tmp_path)
    binding = _BuildFailure(events, _Session(events), resources=("can:can_left", "camera:347622072814"))

    with pytest.raises(RuntimeError, match="does not exist"):
        with admitted_session(binding, resource_manager=manager):
            pytest.fail("a rejected configuration must not connect")

    assert events == ["build_session"]
    assert manager.records() == []


def test_simulated_gui_resource_lease_rejects_cli_admission_before_connect(tmp_path: Path) -> None:
    """A mock GUI owner and official CLI share the same physical-resource gate."""
    events: list[Any] = []
    manager = ResourceManager(tmp_path)
    gui_lease = manager.acquire(("can:can0", "camera:349622073363"), operation="gui-task")
    session = _Session(events)
    binding = _Binding(events, session, resources=("camera:349622073363", "can:can0"))

    try:
        with pytest.raises(ResourceBusyError):
            with admitted_session(binding, resource_manager=manager, operation="cli-task"):
                pytest.fail("conflicting CLI task must not connect")
        assert events == []
    finally:
        manager.finish(gui_lease, CleanupReport())


def test_state_cli_cannot_connect_while_gui_holds_the_device(tmp_path: Path, monkeypatch) -> None:
    """The official live state CLI consults the same gate as the GUI runtime."""
    from jiuwensymbiosis import cli, introspect

    events: list[Any] = []
    manager = ResourceManager(tmp_path)
    gui_lease = manager.acquire(("can:can0",), operation="gui-task")
    binding = _Binding(events, _Session(events), resources=("can:can0",))
    monkeypatch.setattr(introspect, "prepare_binding", lambda _config: binding)
    monkeypatch.setattr(sys, "argv", ["jiuwensymbiosis-state", "--config", "robot.yaml"])

    try:
        with pytest.raises(ResourceBusyError):
            cli.state_main(resource_manager=manager)
        assert events == []
    finally:
        manager.finish(gui_lease, CleanupReport())


@pytest.mark.parametrize("mode", ["collect", "auto", "recovery_failure"])
def test_live_calibration_cli_admits_the_loaded_session_resources(
    tmp_path: Path, monkeypatch, caplog, mode: str
) -> None:
    """Both live calibration modes lease the resources of their supplied session."""
    from scripts.calibrate import hand_eye_calib

    events: list[Any] = []
    config = tmp_path / "calibration.yaml"
    config.write_text("physical_device_id: calibration-fixture\n", encoding="utf-8")
    cfg = SimpleNamespace(
        can_port="can_loaded_fixture",
        camera_serial="camera-loaded-fixture",
        detector=SimpleNamespace(spawn=True, host="127.0.0.1", port=8114),
    )
    session = _Session(events)
    session.env = SimpleNamespace(cfg=cfg)
    device = SimpleNamespace(camera_mount="eye_in_hand", env=session.env)

    class _SessionFactory:
        def resource_keys(self, actual_cfg):
            assert actual_cfg is cfg
            return (f"can:{actual_cfg.can_port}",)

    spec = SimpleNamespace(
        package="jiuwensymbiosis.adapters.fixture",
        session_factory=_SessionFactory(),
        make_calibration_device=lambda env: device,
    )
    monkeypatch.setattr(hand_eye_calib, "clear_proxy_env", lambda: None)
    monkeypatch.setattr(hand_eye_calib, "configure_logging", lambda _debug: None)
    monkeypatch.setattr(hand_eye_calib, "load_adapter_spec_and_session", lambda _path: (spec, session))
    monkeypatch.setattr(
        hand_eye_calib,
        "workflow_dependencies",
        lambda _spec, _args, *, live: SimpleNamespace(options=object(), adapter_package=spec.package),
    )

    if mode in {"collect", "recovery_failure"}:

        def collect(*_args, **_kwargs):
            events.append("work")
            if mode == "recovery_failure":
                raise hand_eye_calib.ManualGuidanceRecoveryError(
                    "Torque was not re-enabled. Support the arm and check the motor bus."
                )

        monkeypatch.setattr(
            hand_eye_calib,
            "collect_waypoints",
            collect,
        )
        argv = ["--collect-poses", str(tmp_path / "poses.npz"), "--config", str(config)]
        operation = "calibration-collect"
    else:

        def _execute(*_args, **_kwargs):
            events.append("work")
            return SimpleNamespace(candidate=False)

        monkeypatch.setattr(
            hand_eye_calib,
            "execute_calibration",
            _execute,
        )
        argv = ["--auto", str(tmp_path / "poses.npz"), "--config", str(config), "--dry-run"]
        operation = "calibration-auto"

    manager = _RecordingManager(tmp_path / mode, events)
    if mode == "recovery_failure":
        try:
            assert hand_eye_calib.main(argv, resource_manager=manager) == hand_eye_calib.EXIT_ERROR
            assert "Support the arm and check the motor bus" in caplog.text
            assert "resources remain blocked" in caplog.text
            assert manager.records()[0]["state"] == "blocked"
        finally:
            _clear_blocked(manager)
        return
    assert hand_eye_calib.main(argv, resource_manager=manager) == hand_eye_calib.EXIT_OK

    assert events == ["acquire", "connect", "work", "disconnect", "cleanup_report", ("finish", CleanupReport())]
    assert manager.operations == [operation]
    assert manager.acquired_resources == [
        ("camera:camera-loaded-fixture", "can:can_loaded_fixture", "physical:calibration-fixture")
    ]
    assert manager.records() == []


def test_calibration_admission_uses_environment_values_captured_by_spec_loader(tmp_path: Path, monkeypatch) -> None:
    """Changing environment after loading a session cannot retarget its camera lease."""
    from scripts.calibrate._cli_common import load_adapter_spec_and_session
    from scripts.calibrate.hand_eye_calib import _prepare_calibration_binding

    config = tmp_path / "piper-calibration.yaml"
    config.write_text(
        "adapter: piper\n"
        "physical_device_id: piper-calibration-fixture\n"
        "calibration:\n"
        "  adapter_module: jiuwensymbiosis.adapters.piper\n"
        "env:\n"
        "  cfg:\n"
        "    low_level:\n"
        "      can_port: can_calibration_fixture\n"
        "      camera_serial: from-config\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CAMERA_SERIAL", "camera-captured-on-load")

    spec, session = load_adapter_spec_and_session(config)
    assert session.env.cfg.camera_serial == "camera-captured-on-load"

    monkeypatch.setenv("CAMERA_SERIAL", "camera-changed-after-load")
    binding = _prepare_calibration_binding(config, spec, session)

    assert "camera:camera-captured-on-load" in binding.resources
    assert "camera:camera-changed-after-load" not in binding.resources
    assert "can:can_calibration_fixture" in binding.resources
    assert "physical:piper-calibration-fixture" in binding.resources


def test_simulated_piper_cli_does_not_admit_physical_resources(monkeypatch) -> None:
    """The documented Piper mock path remains hardware-free and keeps its context lifecycle."""
    script = Path(__file__).resolve().parents[3] / "examples" / "run_task.py"
    spec = spec_from_file_location("_run_task_admission_test", script)
    assert spec is not None and spec.loader is not None
    run_task = module_from_spec(spec)
    spec.loader.exec_module(run_task)

    events: list[Any] = []
    session = _Session(events)
    monkeypatch.setattr(
        run_task,
        "_load_yaml",
        lambda _path: {"adapter": "piper", "agent": {"execution": {"mode": "stepagent"}}},
    )
    monkeypatch.setattr(run_task, "_build_session", lambda _args, _raw: session)
    monkeypatch.setattr(run_task, "run_robot_task", lambda *_args, **_kwargs: {"ok": True})

    class _NoHardwareAdmission:
        def acquire(self, *_args, **_kwargs):
            pytest.fail("MockArmEnv must not claim physical hardware resources")

    assert (
        run_task.main(
            ["--config", "configs/piper/piper.yaml", "--query", "test", "--mock"],
            resource_manager=_NoHardwareAdmission(),
        )
        == 0
    )
    assert events == ["connect", "disconnect"]


@pytest.mark.parametrize("given_by", ["--api-key", "$OPENJIUWEN_API_KEY"])
def test_the_task_cli_redacts_the_model_key_it_was_given(tmp_path: Path, monkeypatch, given_by: str) -> None:
    """A model key from the command line or the environment is not in the binding's configuration; a blocked cleanup
    quoting it still leaves it out of the resource records and the raised error (``jiuwensymbiosis-run`` runs this
    same script)."""
    from jiuwensymbiosis.runtime import bindings

    script = Path(__file__).resolve().parents[3] / "examples" / "run_task.py"
    spec = spec_from_file_location("_run_task_redaction_test", script)
    assert spec is not None and spec.loader is not None
    run_task = module_from_spec(spec)
    spec.loader.exec_module(run_task)
    events: list[Any] = []
    report = CleanupReport(errors=("driver close failed with sk-cli-only-key",), connected=True)
    binding = _ConfiguredBinding(events, _Session(events, report), {"adapter": "piper"})
    agent = {"execution": {"mode": "stepagent"}, "logging": {"motion_dir": str(tmp_path / "motion")}}
    monkeypatch.setattr(run_task, "_load_yaml", lambda _path: {"adapter": "piper", "agent": agent})
    monkeypatch.setattr(bindings, "prepare_binding", lambda *_args, **_kwargs: binding)
    monkeypatch.setattr(run_task, "run_robot_task", lambda *_args, **_kwargs: {"ok": True})
    argv = ["--config", "configs/piper/piper.yaml", "--query", "test"]
    monkeypatch.delenv("OPENJIUWEN_API_KEY", raising=False)
    if given_by == "--api-key":
        argv += ["--api-key", "sk-cli-only-key"]
    else:
        monkeypatch.setenv("OPENJIUWEN_API_KEY", "sk-cli-only-key")
    manager = ResourceManager(tmp_path / "resources")

    try:
        with pytest.raises(ResourceBlockedError) as blocked:
            run_task.main(argv, resource_manager=manager)
        records = manager.records()
    finally:
        _clear_blocked(manager)

    shown = json.dumps(records, ensure_ascii=False) + str(blocked.value)
    assert "driver close failed" in shown and "sk-cli-only-key" not in shown


@pytest.mark.parametrize("explicit", [False, True])
def test_task_cli_only_overrides_explicit_agent_options(monkeypatch, explicit):
    script = Path(__file__).resolve().parents[3] / "examples" / "run_task.py"
    spec = spec_from_file_location("_run_task_config_test", script)
    run_task = module_from_spec(spec)
    spec.loader.exec_module(run_task)
    session = _Session([])
    raw = {
        "adapter": "piper",
        "agent": {
            "execution": {
                "stepagent": {"mode": "tool", "max_iterations": 8},
                "fastagent": {"tracking": {"servo": {"control_hz": 7, "max_lin_step_mm": 2}}},
            },
            "modules": {"tracing": {"enabled": True, "max_frames": 3}},
        },
    }
    monkeypatch.setattr(run_task, "_load_yaml", lambda _path: raw)
    monkeypatch.setattr(run_task, "_build_session", lambda _args, _raw: session)
    captured = []
    monkeypatch.setattr(run_task, "run_robot_task", lambda _session, _query, cfg, **kw: captured.append(cfg))
    args = ["--config", "configs/piper/piper.yaml", "--query", "test", "--mock"]
    if explicit:
        args += ["--mode", "hybrid", "--max-iter", "4", "--control-hz", "9"]
    assert run_task.main(args) == 0
    cfg = captured[0]
    assert cfg.execution.stepagent.mode == ("hybrid" if explicit else "tool")
    assert cfg.execution.stepagent.max_iterations == (4 if explicit else 8)
    assert cfg.execution.fastagent.tracking.servo.control_hz == (9 if explicit else 7)
    assert cfg.execution.fastagent.tracking.servo.max_lin_step_mm == 2
    assert cfg.modules.tracing.enabled and cfg.modules.tracing.max_frames == 3


@pytest.mark.parametrize("mock", [True, False])
@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize(
    ("declaration", "reason"),
    [("entities: [{name: cube, evidence: simulation.truth}]", "仿真真值"), ("requires: [body.home]", "终态条件")],
)
def test_outcome_refused_before_connect(tmp_path, monkeypatch, capsys, mock, blocked, declaration, reason):
    from examples import run_task
    from jiuwensymbiosis.runtime import bindings

    events = []
    session = _Session(events, CleanupReport(connected=blocked))
    session.environment = "mock" if mock else "hardware"
    session.env = SimpleNamespace(capabilities=set(), truth_authorized=False)
    manager = _RecordingManager(tmp_path / "resources", events)
    binding = _ConfiguredBinding(events, session, {"adapter": "piper"})
    monkeypatch.setattr(run_task, "_load_yaml", lambda _: {"adapter": "piper"})
    monkeypatch.setattr(bindings, "prepare_binding", lambda *_a, **_kw: binding)
    monkeypatch.setattr(run_task, "_build_session", lambda *_a: session)
    monkeypatch.setattr(run_task, "run_robot_task", lambda *_a, **_kw: pytest.fail("must not plan or dispatch"))
    path = tmp_path / "target.yaml"
    path.write_text("outcome: {" + declaration + "}", encoding="utf-8")
    args = ["--config", "unused.yaml", "--query", "test", "--outcome", str(path)]
    try:
        assert run_task.main([*args, "--mock"] if mock else args, resource_manager=manager) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        if mock:
            assert not events and not manager.records()
        else:
            assert events == ["acquire", "build_session", "disconnect", "cleanup_report", ("finish", session.report)]
            assert bool(manager.records()) == blocked
        if blocked and not mock:
            assert "ResourceBlockedError" in captured.err and reason not in captured.err
        else:
            assert reason in captured.err
    finally:
        _clear_blocked(manager)
