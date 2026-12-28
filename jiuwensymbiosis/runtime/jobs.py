"""Application-owned task coordination, independent of any GUI framework."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jiuwensymbiosis.agent.cancel import CancelToken
from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.runtime.artifacts import ArtifactStore
from jiuwensymbiosis.runtime.bindings import default_workspace
from jiuwensymbiosis.runtime.log_capture import Sanitizer
from jiuwensymbiosis.runtime.resources import ResourceLease, ResourceManager
from jiuwensymbiosis.runtime.session_cleanup import redacted_report
from jiuwensymbiosis.runtime.store import JobStore

if TYPE_CHECKING:
    from jiuwensymbiosis.runtime.bindings import BindingSnapshot


class RuntimeClosedError(RuntimeError):
    """The application has started closing and cannot accept new work."""


class Runtime:
    """One workspace's jobs, with shared local-machine resource admission.

    Returned snapshots and event batches are JSON values. A browser disconnect
    never owns or cancels a task. Applications call close() on host shutdown.
    """

    def __init__(
        self,
        workspace: str | Path | None = None,
        *,
        resource_directory: str | Path | None = None,
        cleanup_timeout: float = 2.0,
    ) -> None:
        self.workspace = Path(workspace or default_workspace()).expanduser().resolve()
        self.directory = self.workspace / "runtime"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.resources = ResourceManager(resource_directory)
        self.store = JobStore(self.directory / "jobs.sqlite3")
        self.artifacts = ArtifactStore(self.directory / "frames")
        self.cleanup_timeout = float(cleanup_timeout)
        self._bindings: dict[str, BindingSnapshot] = {}
        self._operations: dict[str, tuple[threading.Thread, CancelToken, ResourceLease]] = {}
        # A maintenance lease with its stop hook and the binding it was admitted with (its config redacts the
        # cleanup evidence recorded for it).
        self._maintenance: dict[str, tuple[ResourceLease, Callable[[], Any] | None, BindingSnapshot]] = {}
        self._lock = threading.RLock()
        self._closing = False
        self._storage_error: str | None = None
        self._recover_orphans()

    def _recover_orphans(self):
        for job in self.store.unfinished():
            try:
                owner_pid = int(job.get("owner_pid", 0))
                if owner_pid <= 0:
                    raise ProcessLookupError("missing owner")
                os.kill(owner_pid, 0)
            except ProcessLookupError:
                self.store.update(
                    job["job_id"],
                    {
                        "phase": "blocked",
                        "cleanup": {
                            "released": False,
                            "errors": ["previous process exited without cleanup confirmation"],
                        },
                    },
                    event_kind="blocked",
                    event_data={"reason": "owner_exited"},
                )

    def prepare_binding(
        self,
        config_source: str | Path,
        *,
        config_snapshot: Mapping[str, Any] | None = None,
        workspace: str | Path | None = None,
    ) -> BindingSnapshot:
        from jiuwensymbiosis.runtime.bindings import prepare_binding

        chosen = Path(workspace).expanduser().resolve() if workspace is not None else self.workspace
        if chosen != self.workspace:
            raise ValueError("create a Runtime for the requested workspace")
        binding = prepare_binding(config_source, config_snapshot=config_snapshot, workspace=chosen)
        with self._lock:
            self._bindings[binding.binding_id] = binding
        return binding

    def check_new_task(self) -> None:
        """Reject a new task before a host gives up another session.

        This check reserves nothing. Submission checks again after resolving
        request retries, which may still read an existing job.
        """
        with self._lock:
            if self._closing:
                raise RuntimeClosedError("runtime is closing")
            if self._storage_error:
                raise RuntimeError(f"runtime persistence failed: {self._storage_error}")

    def submit_task(
        self,
        binding_id: str,
        request_id: str,
        query: str,
        *,
        agent_options: dict[str, Any] | None = None,
        outcome: Mapping[str, object] | None = None,
    ) -> dict[str, Any]:
        from jiuwensymbiosis.runtime.worker import JobRequest, build_agent_config, run_job

        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be non-empty")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty")
        # Strict JSON excludes callable rails, driver objects and non-finite data.
        options = json.loads(json.dumps(agent_options or {}, allow_nan=False))
        conditions = None
        if outcome is not None:
            from jiuwensymbiosis.api.outcome_spec import outcome_data, parse_outcome

            # Rebuild every container from the immutable spec before admission.
            conditions = outcome_data(parse_outcome(outcome))
        with self._lock, (self.directory / "submit.lock").open("a+") as submission:
            fcntl.flock(submission, fcntl.LOCK_EX)
            self._prune_finished_operations()
            binding = self._bindings[binding_id]
            build_agent_config(binding, options)  # validate before admission/acceptance
            identity = [binding.fingerprint, query, options]
            if conditions is not None:
                identity.append(conditions)
            fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
            existing = self.store.find_request(request_id, fingerprint)
            if existing is not None:
                return existing
            self.check_new_task()
            lease = self.resources.acquire(binding.resources)
            job_id = uuid.uuid4().hex
            token = CancelToken()
            initial = {
                "job_id": job_id,
                "binding_id": binding_id,
                "phase": "reserved",
                "result": None,
                "cancel_requested": False,
                "owner_pid": os.getpid(),
                "operation_id": lease.operation_id,
                "cleanup": {"released": False},
                "workspace": str(self.workspace),
            }
            try:
                if conditions is not None:
                    initial["outcome_spec"] = Sanitizer(binding.config_data())(conditions)
                snapshot, created = self.store.create(request_id, fingerprint, initial)
            except BaseException:
                self.resources.finish(lease, CleanupReport())
                raise
            if not created:
                self.resources.finish(lease, CleanupReport())
                return snapshot
            thread = threading.Thread(
                target=run_job,
                args=(JobRequest(self, job_id, binding, query, options, lease, token, conditions),),
                name=f"jiuwen-task-{job_id[:8]}",
                daemon=True,
            )
            self._operations[job_id] = (thread, token, lease)
            try:
                thread.start()
            except BaseException as exc:
                self._operations.pop(job_id)
                self.resources.finish(lease, CleanupReport())
                self.store.update(
                    job_id,
                    {"phase": "failed", "error": str(exc), "cleanup": {"released": True}},
                    event_kind="failed",
                    event_data={"reason": "thread_start_failed"},
                )
                raise
            return snapshot

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self.store.get(job_id)

    def _prune_finished_operations(self) -> None:
        """Drop controls after both thread exit and confirmed resource release.

        Sweep on host activity instead of adding a reaper thread. Durable job
        history stays in JobStore; blocked or still-finishing owners stay here.
        """
        with self._lock:
            for job_id, (thread, _token, lease) in tuple(self._operations.items()):
                if not thread.is_alive() and lease.released:
                    self._operations.pop(job_id)

    def wait_for_job(self, job_id: str, timeout: float | None = None) -> dict[str, Any]:
        """Trusted host/testing wait; timeout never implies resource release."""
        with self._lock:
            operation = self._operations.get(job_id)
        if operation is not None:
            operation[0].join(timeout)
        self._prune_finished_operations()
        return self.get_job(job_id)

    def read_events(self, job_id: str, after_seq: int = 0, limit: int = 100) -> dict[str, Any]:
        return self.store.read_events(job_id, after_seq, limit)

    def latest_frame(self, job_id: str) -> dict[str, Any] | None:
        self.store.get(job_id)
        return self.artifacts.latest(job_id)

    def read_artifact(self, reference: dict[str, Any]) -> bytes:
        self.store.get(reference.get("job_id", ""))
        return self.artifacts.read(reference)

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            operation = self._operations.get(job_id)
            if operation is None or not operation[0].is_alive():
                return {"accepted": False, "phase": self.store.get(job_id)["phase"]}
            # Signal the owner before *any* storage access, including the snapshot read.
            operation[1].set()
            job = self.store.get(job_id)
            if not job.get("cancel_requested"):
                self.store.update(job_id, {"cancel_requested": True}, event_kind="cancel_requested", event_data={})
            return {"accepted": True, "phase": job["phase"]}

    def get_runtime_state(self) -> dict[str, Any]:
        self._prune_finished_operations()
        records = self.resources.records()
        for record in records:
            if record.get("state") == "reserved":
                try:
                    pid = int(record.get("pid", 0))
                    if pid <= 0:
                        raise ProcessLookupError("missing owner")
                    os.kill(pid, 0)
                except ProcessLookupError:
                    record["state"] = "blocked"
                    record["reason"] = "owner exited without cleanup confirmation"
        return {
            "closing": self._closing,
            "busy": bool(records),
            "blocked": bool(self._storage_error)
            or any(item.get("state") in {"blocked", "invalid"} for item in records),
            "operations": records,
            "storage_error": self._storage_error,
        }

    def storage_failed(self, error: BaseException) -> None:
        """Execution-side failure signal; reject further submissions."""
        self._storage_error = f"{type(error).__name__}: {error}"

    def acquire_maintenance(
        self,
        binding: BindingSnapshot,
        operation: str,
        *,
        stop: Callable[[], Any] | None = None,
    ) -> ResourceLease:
        """Trusted Python workflow admission; never expose callbacks to a browser."""
        with self._lock:
            if self._closing:
                raise RuntimeClosedError("runtime is closing")
            lease = self.resources.acquire(binding.resources, operation=operation)
            self._maintenance[lease.operation_id] = (lease, stop, binding)
            return lease

    def finish_maintenance(self, lease: ResourceLease, report: CleanupReport) -> bool:
        """Release what ``report`` confirms; an unconfirmed release is recorded with its texts redacted.

        The redaction is a ``Sanitizer`` of the config the lease was admitted with, as a task's facts are
        redacted with its binding's: a cleanup error may quote that config.
        """
        with self._lock:
            entry = self._maintenance.get(lease.operation_id)
            if entry is not None and (report.errors or report.pending_work):
                report = redacted_report(report, Sanitizer(entry[2].config_data()))
            released = self.resources.finish(lease, report)
            if released:
                self._maintenance.pop(lease.operation_id, None)
            return released

    def close(self, timeout: float = 2.0) -> dict[str, Any]:
        with self._lock:
            self._closing = True
            operations = list(self._operations.values())
            maintenance = list(self._maintenance.values())
        for _thread, token, _lease in operations:
            token.set()
        errors = []
        for _lease, stop, _binding in maintenance:
            if stop is not None:
                try:
                    stop()
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
        import time

        deadline = time.monotonic() + max(0, timeout)
        for thread, _token, _lease in operations:
            if thread.ident is not None:
                thread.join(max(0, deadline - time.monotonic()))
        state = self.get_runtime_state()
        state["stop_errors"] = errors
        state["closed"] = (
            not errors
            and all(lease.released for _, _, lease in operations)
            and all(lease.released for lease, _, _ in maintenance)
            and not any(thread.is_alive() for thread, _, _ in operations)
        )
        # Keep the read side available for final snapshots / repeated close().
        # SQLite owns no hardware; callers may dispose the Runtime after closure.
        return state

    def record_cleanup(
        self,
        job_id: str,
        lease: ResourceLease,
        report: CleanupReport,
        *,
        sanitize: Callable[[Any], Any] | None = None,
    ) -> bool:
        """Release what ``report`` confirms and record the outcome on the job and in the resource records.

        ``sanitize`` redacts the report's texts as it does the job's other events, before either record is
        written: a cleanup error may quote config, and an unconfirmed release persists it in the resource records.
        """
        if sanitize is not None:
            report = redacted_report(report, sanitize)
        released = self.resources.finish(lease, report)
        cleanup = {**asdict(report), "released": released}
        try:
            self.store.update(job_id, {"cleanup": cleanup}, event_kind="cleanup", event_data=cleanup)
        except Exception as exc:
            # Resource ownership has already been settled for this pass. A pending
            # operation still needs its worker to wait and disconnect on completion.
            self.storage_failed(exc)
        return released
