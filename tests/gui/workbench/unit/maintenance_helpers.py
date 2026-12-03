"""Common admission doubles and assertions for maintenance engine tests."""

from dataclasses import dataclass

from jiuwensymbiosis.agent.lifecycle import CleanupReport, HardwareCleanupError


@dataclass
class Binding:
    session: object

    def build_session(self):
        return self.session


@dataclass
class BrokenBinding:
    operation: str
    error: str

    def build_session(self):
        raise HardwareCleanupError(self.operation, cleanup_errors=(RuntimeError(self.error),))


class Admission:
    def __init__(self, *, binding=None, error: Exception | None = None):
        self.binding = binding
        self.error = error
        self.lease: object | None = None
        self.calls: list[tuple[dict, str, object]] = []
        self.reports: list[CleanupReport] = []

    def acquire(self, config_snapshot, operation, *, stop=None):
        self.calls.append((config_snapshot, operation, stop))
        if self.error is not None:
            raise self.error
        self.lease = object()
        return self.binding, self.lease

    def finish(self, lease, report: CleanupReport) -> bool:
        assert lease is self.lease
        self.reports.append(report)
        return report.released


class FailedThread:
    def __init__(self, **_kwargs) -> None:
        pass

    def start(self) -> None:
        raise RuntimeError("thread start failed")

    def is_alive(self) -> bool:
        return False
