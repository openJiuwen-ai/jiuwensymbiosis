"""Explicit instrument jobs. No robot agent, planner or worker is started."""

import os
import re
import threading
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

from jiuwensymbiosis.runtime import CleanupReport, ResourceBlockedError, ResourceBusyError

from ..common.bindings import select_bindings
from ..common.invocations import InvocationContext, _fingerprint
from ..session import prepare_binding
from .evidence import EvidenceStore
from .lifecycle import stop_workers
from .recovery import owner_exited
from .resources import InstrumentResources


class _ExistingRequest(Exception):
    """A competing process committed this request during admission."""


def _resolve(value, outputs):
    if isinstance(value, dict):
        return {k: _resolve(v, outputs) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, outputs) for v in value]
    if isinstance(value, str):
        path, sep, offset = value.partition(" + ")
        name, *fields = path.split(".")
        if name in outputs:
            value = outputs[name]
            for field in fields:
                value = value[field]
            if sep:
                if type(value) not in (int, float) or not re.fullmatch(r"-?[0-9]+", offset):
                    raise ValueError("expected a numeric reading and integer offset")
                value += int(offset)
    return value


class InstrumentExecutor:
    def __init__(self, workspace, *, resource_directory=None):
        self.store = EvidenceStore(Path(workspace) / "instruments" / "jobs.sqlite3")
        self.resources = InstrumentResources(resource_directory)
        self._lock = threading.RLock()
        self._bindings = {}
        self._operations = {}
        self.closing = False
        self.persistence_failed = False
        self.store.recover_orphans(self.resources)

    def prepare_binding(self, path):
        binding = prepare_binding(path)
        self._bindings[binding.binding_id] = deepcopy(binding)
        return binding

    def get_binding(self, binding_id):
        return deepcopy(self._bindings[binding_id])

    def submit_actions(self, binding_id, request_id, steps, *, principal="local"):
        binding = self.get_binding(binding_id)
        steps = deepcopy(steps)
        if not isinstance(steps, list) or not steps:
            raise ValueError("nonempty steps required")
        if not isinstance(principal, str) or not principal.strip():
            raise ValueError("nonempty principal required")
        names = set()
        for step in steps:
            if (
                not isinstance(step, dict)
                or not isinstance(step.get("op"), str)
                or set(step) - {"op", "bind", "params", "request_key"}
            ):
                raise ValueError("invalid instrument step")
            if not isinstance(step.get("params", {}), dict):
                raise ValueError("params must be an object")
            key = step.get("request_key", "default")
            if not isinstance(key, str) or not key.strip():
                raise ValueError("request_key must be nonempty")
            if "bind" in step:
                name = step["bind"]
                if not isinstance(name, str) or not name.isidentifier() or name in names:
                    raise ValueError("invalid result binding")
                names.add(name)
        fingerprint = _fingerprint([binding_id, principal, steps])
        with self._lock:
            if self.closing or self.persistence_failed:
                raise RuntimeError("executor unavailable")
            prior = self.store.find_request(request_id, fingerprint)
            if prior is not None:
                return prior
            job_id = uuid4().hex
            initial = {
                "job_id": job_id,
                "owner_pid": os.getpid(),
                "binding_id": binding_id,
                "principal": principal,
                "cancel_requested": False,
            }
            try:
                binding = binding.for_steps(steps, principal)
            except PermissionError:
                return self.store.create(
                    request_id,
                    fingerprint,
                    {
                        **initial,
                        "phase": "incomplete",
                        "cleanup": {"released": True},
                        "result": {"ok": False, "error_type": "PermissionError"},
                    },
                )[0]

            token = threading.Event()
            lease = None
            created = False
            operation_id = None

            def register(reservation):
                nonlocal created, operation_id
                operation_id = reservation.operation_id
                snapshot, created = self.store.create(
                    request_id,
                    fingerprint,
                    {
                        **initial,
                        "phase": "reserving",
                        "cleanup": {"released": False},
                        "lease_operation_id": operation_id,
                        "resource_directory": str(self.resources.directory),
                        "lease_generation": reservation.generation,
                        "lease_keys": reservation.resources,
                    },
                )
                if not created:
                    raise _ExistingRequest(snapshot)

            try:
                lease = self.resources.acquire(binding.resources, before_write=register)
                # Once this commit succeeds recovery must assume hardware I/O was possible.
                job = self.store.update(job_id, {"phase": "running"}, event_kind="admitted")
                ctx = InvocationContext(self, job_id, binding_id, lease, token, principal)
                thread = threading.Thread(target=self._start_worker, args=(binding, steps, ctx), daemon=True)
                self._operations[job_id] = (thread, token, lease)
                thread.start()
            except _ExistingRequest as duplicate:
                return duplicate.args[0]
            except BaseException:
                # The worker must take this same lock before connecting. Revoking
                # its registration also covers interrupts after the OS started it.
                self._operations.pop(job_id, None)
                if lease is not None:
                    self.resources.finish(lease, CleanupReport())
                if created and not any(r.get("operation_id") == operation_id for r in self.resources.records()):
                    self.store.update(
                        job_id, {"phase": "failed", "cleanup": {"released": True}}, event_kind="startup_failed"
                    )
                raise
            return job

    def _start_worker(self, binding, steps, ctx):
        with self._lock:
            control = self._operations.get(ctx.job_id)
            if control is None or control[0] is not threading.current_thread():
                return
        self._run(binding, steps, ctx)

    def _run(self, binding, steps, ctx):
        session = None
        phase = "failed"
        result = {"ok": False}
        try:
            session = binding.build_session()
            session.bind_execution(ctx)
            ctx.check_running()
            session.connect()
            phase = "incomplete"
            catalog = select_bindings(session.action_bindings(), session.capabilities, principal=ctx.principal)
            if any(step["op"] not in catalog for step in steps):
                raise PermissionError("unknown or unauthorized instrument action")
            outputs = {}
            for i, step in enumerate(steps):
                ctx.check_running()
                action = catalog[step["op"]]
                value = action.invoke(
                    _resolve(step.get("params", {}), outputs),
                    request_key=step.get("request_key", f"{ctx.job_id}:{i}"),
                    principal=ctx.principal,
                )
                if "bind" in step:
                    outputs[step["bind"]] = value
            ctx.check_running()
            phase = "succeeded"
            result = {"ok": True, "result": value}
        except Exception as exc:
            result["error_type"] = type(exc).__name__
        finally:
            report = CleanupReport()
            if session is not None:
                try:
                    session.disconnect()
                    report = session.cleanup_report()
                except Exception as exc:
                    report = CleanupReport(errors=(type(exc).__name__,), connected=True)
            report = CleanupReport(
                tuple(sorted(set(report.pending_work + ctx.pending_work))), report.errors, report.connected
            )
            with self._lock:
                terminal_phase = phase
                if not report.released:
                    phase = "blocked"
                try:
                    self.store.update(
                        ctx.job_id,
                        {
                            "phase": phase,
                            "terminal_phase": terminal_phase,
                            "result": result,
                            "cleanup": {**asdict(report), "released": False, "release_ready": report.released},
                        },
                        event_kind="finished",
                        event_data={"phase": phase},
                    )
                    if self.resources.finish(ctx.lease, report):
                        self.store.update(ctx.job_id, {"cleanup": {**asdict(report), "released": True}})
                        self._operations.pop(ctx.job_id, None)
                except Exception as exc:
                    self.storage_failed(exc)
                    raise

    def storage_failed(self, exc):
        self.persistence_failed = True

    def get_job(self, job_id):
        with self._lock:
            return self.store.get(job_id)

    def get_runtime_state(self):
        return {"busy": bool(self._operations)}

    def list_invocations(self, job_id):
        return self.store.list_invocations(job_id)

    def get_invocation(self, invocation_id):
        return self.store.get_invocation(invocation_id)

    def read_events(self, job_id):
        return self.store.read_events(job_id)

    def wait_for_job(self, job_id, timeout=None):
        with self._lock:
            control = self._operations.get(job_id)
        if control:
            control[0].join(timeout)
        return self.get_job(job_id)

    def cancel(self, job_id):
        with self._lock:
            control = self._operations.get(job_id)
            if control and control[0].is_alive():
                control[1].set()
                self.store.update(job_id, {"cancel_requested": True})

    def close(self, timeout=5.0):
        with self._lock:
            self.closing = True
            controls = list(self._operations.values())
        stop_workers(controls, timeout)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        self.store.close()

    def reconcile_invocation(
        self,
        invocation_id: str,
        *,
        status: str,
        completion_evidence: dict[str, Any],
        cleanup_report: CleanupReport,
        result: Any = None,
    ) -> dict[str, Any]:
        """Trusted operator reconciliation; never an exported/model-callable tool.

        External physical and connection cleanup evidence is required. Resolving
        one uncertain action does not claim that its abandoned user plan ran to
        completion. The plan remains incomplete and is never replayed here.
        """
        if not isinstance(cleanup_report, CleanupReport) or not cleanup_report.released:
            raise ValueError("confirmed device and connection cleanup is required")
        if not isinstance(completion_evidence, dict) or not completion_evidence:
            raise ValueError("completion evidence is required")
        with self._lock:
            record = self.store.get_invocation(invocation_id)
            if record["status"] != "unknown":
                raise ValueError("only an unknown invocation can be reconciled")
            job_id = record["job_id"]
            control = self._operations.get(job_id)
            if control is not None and control[0].is_alive():
                raise ResourceBusyError("execution owner is still monitoring this invocation")
            if control is None and not owner_exited(record.get("owner_pid")):
                raise ResourceBusyError("reconcile through the live execution owner")
            updated = self.store.update_invocation(
                invocation_id,
                {"status": status, "completion_evidence": completion_evidence, "result": result},
                reconciled=True,
            )
            if control is None:
                self.store.update(
                    job_id, {"owner_pid": record["owner_pid"], "lease_operation_id": record["lease_operation_id"]}
                )
            if not self._unresolved(job_id):
                self.reconcile_cleanup(job_id, cleanup_report=cleanup_report, completion_evidence=completion_evidence)
            return updated

    def _unresolved(self, job_id):
        return any(
            item["job_id"] == job_id and item["status"] not in {"succeeded", "failed"}
            for item in self.store.list_invocations(job_id)
        )

    def reconcile_cleanup(self, job_id, *, cleanup_report: CleanupReport, completion_evidence: dict[str, Any]):
        """Trusted recovery for a confirmed idle device, including a crash during cleanup."""
        if not isinstance(cleanup_report, CleanupReport) or not cleanup_report.released:
            raise ValueError("confirmed cleanup required")
        if not isinstance(completion_evidence, dict) or not completion_evidence:
            raise ValueError("external evidence required")
        with self._lock:
            job = self.store.get(job_id)
            control = self._operations.get(job_id)
            if self._unresolved(job_id):
                raise ValueError("job has unresolved invocations")
            if job["cleanup"].get("released"):
                return
            if control is not None:
                if control[0].is_alive():
                    raise ResourceBusyError("worker is active")
            elif not owner_exited(job.get("owner_pid")):
                raise ResourceBusyError("execution owner is still live or unknown")
            if job.get("resource_directory", str(self.resources.directory)) != str(self.resources.directory):
                raise ResourceBlockedError("recovery requires the original resource directory")
            if control is not None:
                self.resources.finish(control[2], cleanup_report)
            else:
                self.resources.reconcile(
                    job.get("lease_operation_id") or job.get("operation_id"),
                    cleanup_report,
                    keys=job.get("lease_keys", ()),
                    generation=job.get("lease_generation"),
                    owner=job["owner_pid"],
                )
            self.store.update(
                job_id,
                {
                    "phase": job.get("terminal_phase", "incomplete"),
                    "reconciled": True,
                    "cleanup": {**asdict(cleanup_report), "released": True},
                },
                event_kind="cleanup_confirmed",
                event_data=completion_evidence,
            )
            self._operations.pop(job_id, None)
