"""Use compatible physical file locks without touching the robot process slot."""

import fcntl
import hashlib
import json
import os
import threading
import uuid
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from jiuwensymbiosis.runtime import (
    CleanupReport,
    ResourceBlockedError,
    ResourceBusyError,
    ResourceLease,
    ResourceManager,
)


class InstrumentResources:
    def __init__(self, directory=None):
        self._shared = ResourceManager(directory)
        self._shared_directory = self._shared.directory
        self._leases: dict[str, ResourceLease] = {}
        self.directory = self._shared_directory / "instruments"
        self.directory.mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self._migrate_hardware_records()

    @staticmethod
    def _hardware(key):
        return key.startswith(("physical:", "serial:", "tcp:"))

    def _migrate_hardware_records(self):
        """Upgrade private crash records under the same locks as robot admission."""
        batch = []
        with ExitStack() as locks:
            for source in sorted(self.directory.glob("*.json")):
                try:
                    record = json.loads(source.read_text())
                    key = record["resource"]
                    if not self._hardware(key):
                        continue
                    target = self._path(key, ".json")
                    if source.name != target.name or not record.get("operation_id"):
                        raise ValueError("invalid lease identity")
                    self._lock_key(locks, key)
                    if json.loads(source.read_text()) != record:
                        raise ValueError("record changed")
                    upgraded = {**record, "operation": "instrument"}
                    if target.exists() and self._record(key) != upgraded:
                        raise ValueError("conflicting hardware owner")
                    batch.append((source, key, upgraded))
                except FileNotFoundError as exc:
                    if source.exists():
                        raise ResourceBlockedError(f"cannot verify private lease {source.name}") from exc
                except (ResourceBusyError, OSError, KeyError, ValueError, AttributeError, TypeError) as exc:
                    raise ResourceBlockedError(f"cannot verify private lease {source.name}") from exc
            # Keep every source until all destinations are durable. A retry
            # accepts identical copies but never replaces a different owner.
            for source, key, upgraded in batch:
                try:
                    self._write(key, upgraded)
                except OSError as exc:
                    raise ResourceBlockedError(f"cannot migrate private lease {source.name}") from exc
            for source, _, _ in batch:
                try:
                    source.unlink()
                except OSError as exc:
                    raise ResourceBlockedError(f"cannot retire private lease {source.name}") from exc

    def _path(self, resource: str, suffix: str) -> Path:
        root = (
            self._shared_directory if self._hardware(resource) or suffix in {".lock", ".authority"} else self.directory
        )
        return root / (hashlib.sha256(resource.encode()).hexdigest() + suffix)

    def _lock_key(self, stack, key):
        # Each handle has its own exit stack so one failed close cannot
        # replace the admission error or hide another handle's diagnostics.
        path = self._path(key, ".lock")
        cleanup = ExitStack()

        def close_lock(_type, error, _tb):
            try:
                cleanup.close()
            except BaseException as failure:
                if error is None:
                    raise
                error.add_note(f"Resource rollback could not close lock {path}: {type(failure).__name__}: {failure}")

        stack.push(close_lock)
        handle = cleanup.enter_context(path.open("a+"))
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ResourceBusyError(f"资源正在使用: {key}") from exc
        return handle

    def _record(self, resource):
        path = self._path(resource, ".json")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict) or record.get("resource") != resource or not record.get("operation_id"):
                raise ValueError("invalid lease record")
            return record
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            raise ResourceBlockedError("cannot verify instrument lease") from exc

    def records(self):
        shared = [r for r in self._shared.records() if r.get("operation") == "instrument"]
        for path in sorted(self.directory.glob("*.json")):
            try:
                shared.append(json.loads(path.read_text()))
            except FileNotFoundError:
                # A concurrent delegated caller completed while listing.
                continue
        return shared

    def release_complete(self, operation_id, keys):
        """Never infer a release from a stale listing or a corrupt replacement."""
        if not operation_id or not keys:
            return False
        return not any(self._path(key, ".json").exists() for key in keys) and not any(
            record.get("operation_id") == operation_id for record in self.records()
        )

    def _write(self, resource, record):
        path = self._path(resource, ".json")
        temp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            with temp.open("x", encoding="utf-8") as handle:
                json.dump(record, handle)
                handle.flush()
                os.fsync(handle.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    def reconcile(self, operation_id, report, *, keys=(), generation=None, owner=None, pre_dispatch=False):
        """Only remove records after checking all original owners and reacquiring their physical locks."""
        if not report.released:
            raise ResourceBlockedError("cleanup unconfirmed")
        with self._lock, ExitStack() as stack:
            records = [item for item in self.records() if item.get("operation_id") == operation_id]
            if not operation_id:
                raise ResourceBlockedError("missing lease identity")
            if generation and keys and any(r["resource"] not in keys for r in records):
                raise ResourceBlockedError("unexpected resource in lease")
            for key in set(keys) - {r["resource"] for r in records}:
                self._lock_key(stack, key)
                if self._record(key) is not None:
                    raise ResourceBlockedError("resource belongs to another operation")
            for record in records:
                key = record["resource"]
                if pre_dispatch and record.get("state") != "reserved":
                    raise ResourceBlockedError("unconfirmed execution state")
                generation_changed = generation and record.get("generation") != generation
                owner_changed = owner and record.get("pid") != owner
                if generation_changed or owner_changed:
                    raise ResourceBlockedError("resource owner or generation changed")
                try:
                    os.kill(int(record["pid"]), 0)
                except ProcessLookupError:
                    pass
                else:
                    raise ResourceBusyError("execution owner is still alive")
                self._lock_key(stack, key)
                if self._record(key) != record:
                    raise ResourceBlockedError("lease changed during reconciliation")
            for record in records:
                self._path(record["resource"], ".json").unlink()

    def acquire(self, resources: tuple[str, ...], *, before_write=None) -> ResourceLease:
        """Reserve every resource or roll back, without starting any hardware."""
        if not resources or any(not isinstance(key, str) or not key.strip() for key in resources):
            raise ValueError("resource keys must be non-empty strings")
        keys = tuple(sorted(set(resources)))
        with self._lock, ExitStack() as rollback:
            lease = ResourceLease(uuid.uuid4().hex, keys, "instrument", os.getpid(), uuid.uuid4().hex)
            written: list[str] = []
            try:
                for key in keys:
                    lease.handles.append(self._lock_key(rollback, key))
                    shared_record = self._shared_directory / self._path(key, ".json").name
                    legacy = self.directory / shared_record.name
                    if legacy.exists() or shared_record.exists():
                        raise ResourceBlockedError(f"资源上次收尾未确认: {key}")
                if before_write is not None:
                    before_write(lease)
                for key in keys:
                    self._write(
                        key,
                        {
                            "resource": key,
                            "operation_id": lease.operation_id,
                            "generation": lease.generation,
                            "pid": lease.pid,
                            "operation": lease.operation,
                            "state": "reserved",
                        },
                    )
                    written.append(key)
            except BaseException as error:
                # This acquisition boundary has not connected hardware. Roll back even
                # for an interrupt. A cleanup failure must not skip other resources
                # or replace the original exception (including cancellation).
                for key in written:
                    try:
                        self._path(key, ".json").unlink(missing_ok=True)
                    except BaseException as cleanup_error:
                        error.add_note(
                            f"Resource rollback could not remove record for {key!r}: "
                            f"{type(cleanup_error).__name__}: {cleanup_error}"
                        )
                raise
            self._leases[lease.operation_id] = lease
            # The lease now owns the handles until finish confirms cleanup.
            rollback.pop_all()
            return lease

    def finish(self, lease: ResourceLease, report: CleanupReport) -> bool:
        """Release confirmed resources; retry unfinished cleanup without touching new owners."""
        with self._lock:
            if lease.released:
                return True
            if self._leases.get(lease.operation_id) is not lease or lease.pid != os.getpid():
                raise ValueError("lease does not belong to this manager/process")
            remaining = [
                (key, handle)
                for key, handle in zip(lease.resources, lease.handles, strict=True)
                if key not in lease.released_resources
            ]
            for key, _handle in remaining:
                record = self._record(key)
                if (
                    not record
                    or record.get("operation_id") != lease.operation_id
                    or record.get("generation") != lease.generation
                ):
                    raise ResourceBlockedError(f"占用代次不一致: {key}")
            lease.report = report
            if not report.released:
                for key, _handle in remaining:
                    record = self._record(key)
                    # Validated moments ago while holding the same owner lock; a
                    # vanished record still fails closed rather than silently
                    # writing a blocked state for an unknown generation.
                    if record is None:
                        raise ResourceBlockedError(f"占用记录在标记阻断前消失: {key}")
                    self._write(key, {**record, "state": "blocked", "cleanup": asdict(report)})
                return False
            failures: list[tuple[str, BaseException]] = []
            for key, handle in remaining:
                try:
                    # Keep the record until close succeeds. If record deletion
                    # fails, it still blocks admission and can be validated on retry.
                    if not handle.closed:
                        handle.close()
                    self._path(key, ".json").unlink(missing_ok=True)
                except BaseException as exc:
                    # Complete the other resources even during an interrupt, then
                    # propagate the first failure with all cleanup diagnostics.
                    failures.append((key, exc))
                else:
                    # A later finish must not inspect or delete a new owner's record.
                    lease.released_resources.add(key)
            if failures:
                error = failures[0][1]
                for key, failure in failures:
                    error.add_note(f"Resource release failed for {key!r}: {type(failure).__name__}: {failure}")
                raise error
            lease.released = True
            self._leases.pop(lease.operation_id)
            return True

    def bind_authority(self, lease: ResourceLease, resource: str, store_path: Path) -> None:
        """Pin a physical execution owner to its existing JobStore.

        Locks alone cannot preserve action dedupe across two unrelated workspace
        databases. This routing record survives lease release, so another host
        workspace must use the same authority rather than silently start a fresh
        execution history. It stores no action state and owns no second database.
        Delegated MCP caller resources are not physical execution authorities.
        """
        if not resource.startswith("physical:"):
            return
        with self._lock:
            if lease.released or self._leases.get(lease.operation_id) is not lease or resource not in lease.resources:
                raise ResourceBlockedError("authority registration requires its active resource lease")
            path = self._path(resource, ".authority")
            authority = {"resource": resource, "job_store": str(store_path.resolve())}
            if path.exists():
                try:
                    previous = json.loads(path.read_text())
                except (OSError, ValueError) as exc:
                    raise ResourceBlockedError("device authority record cannot be verified") from exc
                if previous != authority:
                    raise ResourceBlockedError("physical device belongs to another Runtime JobStore authority")
                return
            temp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
            try:
                with temp.open("x", encoding="utf-8") as handle:
                    json.dump(authority, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
