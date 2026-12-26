"""Instrument-only evidence tables in a separate workspace database."""

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jiuwensymbiosis.runtime import CleanupReport, RequestConflictError, ResourceBusyError


def _timestamp():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _encode_object(value, *, label):
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _decode_object(encoded, *, label):
    value = json.loads(encoded)
    if not isinstance(value, dict):
        raise ValueError(f"invalid {label}")
    return value


class EvidenceStore:
    """Own the instrument database, preserving the original job and event file format."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(path, isolation_level=None, check_same_thread=False, timeout=30)
        self._connection.row_factory = sqlite3.Row
        self._connection.executescript("""
            PRAGMA foreign_keys=ON;
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY, request_id TEXT NOT NULL UNIQUE,
                fingerprint TEXT NOT NULL, snapshot_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                job_id TEXT NOT NULL REFERENCES jobs(job_id), seq INTEGER NOT NULL,
                timestamp TEXT NOT NULL, kind TEXT NOT NULL, data_json TEXT NOT NULL,
                PRIMARY KEY(job_id,seq)
            );
            CREATE TABLE IF NOT EXISTS invocations (
                invocation_id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL REFERENCES jobs(job_id),
                resource_key TEXT NOT NULL,
                request_key TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                snapshot_json TEXT NOT NULL,
                UNIQUE(resource_key, request_key)
            );
            CREATE INDEX IF NOT EXISTS invocations_job ON invocations(job_id);
            CREATE TABLE IF NOT EXISTS job_invocations (
                job_id TEXT NOT NULL REFERENCES jobs(job_id),
                invocation_id TEXT NOT NULL REFERENCES invocations(invocation_id),
                PRIMARY KEY (job_id, invocation_id)
            );
            INSERT OR IGNORE INTO job_invocations SELECT job_id, invocation_id FROM invocations;
        """)

    @contextmanager
    def _transaction(self):
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            yield self._connection

    def close(self):
        with self._lock:
            self._connection.close()

    @staticmethod
    def _append_event_locked(connection, job_id, kind, data):
        connection.execute(
            """
            INSERT INTO events(job_id,seq,timestamp,kind,data_json)
            SELECT ?,COALESCE(MAX(seq),0)+1,?,?,? FROM events WHERE job_id=?
        """,
            (job_id, _timestamp(), kind, _encode_object(data, label="event"), job_id),
        )
        connection.execute(
            "DELETE FROM events WHERE job_id=? AND seq <= (SELECT MAX(seq)-10000 FROM events WHERE job_id=?)",
            (job_id, job_id),
        )

    def read_events(self, job_id, after_seq=0, limit=100):
        with self._lock:
            self.get(job_id)
            rows = self._connection.execute(
                "SELECT * FROM events WHERE job_id=? AND seq>? ORDER BY seq LIMIT ?",
                (job_id, after_seq, min(1000, max(1, limit))),
            )
            events = [dict(row) for row in rows]
            for event in events:
                event["data"] = _decode_object(event.pop("data_json"), label="event")
            oldest = self._connection.execute("SELECT MIN(seq) FROM events WHERE job_id=?", (job_id,)).fetchone()[0]
            return {
                "events": events,
                "next_seq": events[-1]["seq"] if events else after_seq,
                "gap": oldest is not None and after_seq < oldest - 1,
                "oldest_available_seq": oldest,
            }

    def find_request(self, request_id, fingerprint):
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("missing request id")
        with self._lock:
            row = self._connection.execute(
                "SELECT fingerprint,snapshot_json FROM jobs WHERE request_id=?", (request_id,)
            ).fetchone()
            if row is None:
                return None
            if row["fingerprint"] != fingerprint:
                raise RequestConflictError("request id already used for a different job")
            return _decode_object(row["snapshot_json"], label="job")

    def create(self, request_id, fingerprint, initial):
        with self._transaction() as db:
            existing = self.find_request(request_id, fingerprint)
            if existing is not None:
                return existing, False
            db.execute(
                "INSERT INTO jobs(job_id,request_id,fingerprint,snapshot_json) VALUES(?,?,?,?)",
                (initial["job_id"], request_id, fingerprint, _encode_object(initial, label="job")),
            )
            self._append_event_locked(db, initial["job_id"], "accepted", {"phase": initial["phase"]})
            return initial, True

    def get(self, job_id):
        with self._lock:
            row = self._connection.execute("SELECT snapshot_json FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            return _decode_object(row[0], label="job")

    def update(self, job_id, changes, *, event_kind=None, event_data=None):
        with self._transaction() as db:
            job = self.get(job_id)
            job.update(changes)
            if job["job_id"] != job_id:
                raise ValueError("job identity is immutable")
            db.execute("UPDATE jobs SET snapshot_json=? WHERE job_id=?", (_encode_object(job, label="job"), job_id))
            if event_kind:
                self._append_event_locked(db, job_id, event_kind, event_data or {})
            return job

    @staticmethod
    def _verified_success(job, calls, owner, operation):
        result = job.get("result") or {}
        if not operation or not calls or result.get("ok") is not True:
            return False
        return all(
            call["status"] == "succeeded"
            and call.get("owner_pid") == owner
            and call.get("lease_operation_id") == operation
            for call in calls
        )

    @staticmethod
    def _can_restore_release(job, calls, resources):
        cleanup = job.get("cleanup", {})
        operation = job["lease_operation_id"]
        if not operation or cleanup.get("release_ready") is not True:
            return False
        if any(cleanup.get(k) for k in ("errors", "connected", "pending_work")):
            return False
        if any(call["status"] not in {"succeeded", "failed", "cancelled"} for call in calls):
            return False
        directory = str(resources.directory)
        if job.get("resource_directory", directory) != directory:
            return False
        return resources.release_complete(operation, job.get("lease_keys", ()))

    @classmethod
    def _legacy_success(cls, db, job, calls):
        """Require the original terminal and cleanup events before undoing an old orphan classification."""
        if job.get("phase") != "blocked" or not cls._verified_success(
            job, calls, job.get("owner_pid"), job.get("operation_id")
        ):
            return False
        events = db.execute(
            "SELECT kind, data_json FROM events WHERE job_id=? AND kind IN ('run_finished','cleanup') ORDER BY seq",
            (job["job_id"],),
        ).fetchall()
        return (
            [event["kind"] for event in events] == ["run_finished", "cleanup"]
            and _decode_object(events[0]["data_json"], label="event") == job["result"]
            and _decode_object(events[1]["data_json"], label="event") == job["cleanup"]
        )

    def recover_orphans(self, resources):
        """Convert abandoned intents to uncertainty in the same transaction as their job."""
        from .recovery import owner_exited

        with self._transaction() as db:
            for row in db.execute("SELECT job_id,snapshot_json FROM jobs").fetchall():
                job = _decode_object(row["snapshot_json"], label="job")
                if job.get("cleanup", {}).get("released"):
                    continue
                job_id = row["job_id"]
                records = db.execute("SELECT snapshot_json FROM invocations WHERE job_id=?", (job_id,)).fetchall()
                calls = [_decode_object(r[0], label="invocation") for r in records]
                owner = job.get("owner_pid") or (calls[0].get("owner_pid") if calls else None)
                if not owner_exited(owner):
                    continue
                operation = job.get("lease_operation_id") or job.get("operation_id")
                unstarted = job["phase"] == "reserving" and not calls
                has_lease = operation and job.get("lease_generation") and job.get("lease_keys")
                if unstarted and has_lease and job.get("resource_directory") == str(resources.directory):
                    try:
                        resources.reconcile(
                            operation,
                            CleanupReport(),
                            keys=job["lease_keys"],
                            generation=job["lease_generation"],
                            owner=owner,
                            pre_dispatch=True,
                        )
                    except (ResourceBusyError, OSError):
                        # Never remove a replacement or release an ambiguous reservation.
                        pass
                    else:
                        job.update(phase="failed", cleanup={"released": True})
                        db.execute(
                            "UPDATE jobs SET snapshot_json=? WHERE job_id=?", (_encode_object(job, label="job"), job_id)
                        )
                        self._append_event_locked(db, job_id, "reservation_recovered", {})
                        continue
                if calls:
                    operation = operation or calls[0].get("lease_operation_id")
                    job.setdefault("lease_keys", sorted({c["resource_key"] for c in calls}))
                job["lease_operation_id"] = operation
                cleanup = job.get("cleanup", {})
                terminal = job["phase"]
                if job.get("orphaned") and not job.get("operation_id"):
                    # The intermediate format has a finished event but no release_ready proof.
                    # Preserve its terminal result only for explicit operator reconciliation.
                    events = db.execute(
                        "SELECT data_json FROM events WHERE job_id=? AND kind='finished'", (job_id,)
                    ).fetchall()
                    needs_terminal = job["phase"] == "blocked" and not job.get("terminal_phase")
                    if needs_terminal and self._verified_success(job, calls, owner, operation) and len(events) == 1:
                        if _decode_object(events[0][0], label="event").get("phase") != "succeeded":
                            continue
                        job["terminal_phase"] = "succeeded"
                        db.execute(
                            "UPDATE jobs SET snapshot_json=? WHERE job_id=?", (_encode_object(job, label="job"), job_id)
                        )
                    continue
                if job.get("orphaned"):
                    if not self._legacy_success(db, job, calls) or operation != job["operation_id"]:
                        continue
                    terminal = "succeeded"
                if terminal in {"succeeded", "failed", "incomplete", "cancelled"}:
                    job["terminal_phase"] = terminal
                    if self._can_restore_release(job, calls, resources):
                        job["phase"] = terminal
                        job.pop("orphaned", None)
                        cleanup["released"] = True
                        db.execute(
                            "UPDATE jobs SET snapshot_json=? WHERE job_id=?", (_encode_object(job, label="job"), job_id)
                        )
                        self._append_event_locked(db, job_id, "cleanup_recovered", {})
                        continue
                if job.get("orphaned"):
                    continue
                for call in calls:
                    if call["status"] in {"intent", "pending"}:
                        call.update(
                            status="unknown",
                            uncertainty="owner exited before terminal evidence",
                            updated_at=_timestamp(),
                        )
                        db.execute(
                            "UPDATE invocations SET snapshot_json=? WHERE invocation_id=?",
                            (_encode_object(call, label="invocation"), call["invocation_id"]),
                        )
                        self._append_event_locked(db, job_id, "invocation_updated", call)
                job.update(phase="blocked", orphaned=True, owner_pid=owner)
                db.execute("UPDATE jobs SET snapshot_json=? WHERE job_id=?", (_encode_object(job, label="job"), job_id))
                self._append_event_locked(db, job_id, "owner_exited", {"phase": "blocked"})

    def begin_invocation(
        self,
        job_id: str,
        resource_key: str,
        request_key: str,
        fingerprint: str,
        initial: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Commit a device dispatch intent and event before the first hardware write.

        The stable request key is scoped to the physical resource, not the job,
        transport connection, action name or RPC ID. A retry can only read the
        original record; it never authorizes another dispatch.
        """
        for label, value in (
            ("resource_key", resource_key),
            ("request_key", request_key),
            ("fingerprint", fingerprint),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be a non-empty string")
        payload = _decode_object(_encode_object(initial, label="invocation"), label="invocation")
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT fingerprint, snapshot_json FROM invocations WHERE resource_key = ? AND request_key = ?",
                (resource_key, request_key),
            ).fetchone()
            if existing is not None:
                if existing["fingerprint"] != fingerprint:
                    raise RequestConflictError(
                        "device request key was reused with different action parameters or binding"
                    )
                snapshot = _decode_object(existing["snapshot_json"], label="invocation")
                self._link_invocation_locked(connection, job_id, snapshot)
                return snapshot, False
            if connection.execute("SELECT 1 FROM jobs WHERE job_id = ?", (job_id,)).fetchone() is None:
                raise KeyError(job_id)
            payload.update(
                invocation_id=uuid.uuid4().hex,
                job_id=job_id,
                resource_key=resource_key,
                request_key=request_key,
                fingerprint=fingerprint,
                status="intent",
                dispatch_intent_at=_timestamp(),
            )
            connection.execute(
                "INSERT INTO invocations VALUES (?, ?, ?, ?, ?, ?)",
                (
                    payload["invocation_id"],
                    job_id,
                    resource_key,
                    request_key,
                    fingerprint,
                    _encode_object(payload, label="invocation"),
                ),
            )
            connection.execute("INSERT INTO job_invocations VALUES (?, ?)", (job_id, payload["invocation_id"]))
            self._append_event_locked(connection, job_id, "invocation_intent", payload)
            return payload, True

    def find_invocation(self, resource_key: str, request_key: str, fingerprint: str) -> dict[str, Any] | None:
        """Look up an action retry without creating another dispatch intent."""
        with self._lock:
            row = self._connection.execute(
                "SELECT fingerprint, snapshot_json FROM invocations WHERE resource_key = ? AND request_key = ?",
                (resource_key, request_key),
            ).fetchone()
            if row is None:
                return None
            if row["fingerprint"] != fingerprint:
                raise RequestConflictError("device request key has a different fingerprint")
            return _decode_object(row["snapshot_json"], label="invocation")

    def link_invocation(self, job_id: str, invocation_id: str) -> None:
        """Associate a retrying job with the original authoritative action record."""
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT snapshot_json FROM invocations WHERE invocation_id = ?", (invocation_id,)
            ).fetchone()
            if row is None:
                raise KeyError(invocation_id)
            self._link_invocation_locked(connection, job_id, _decode_object(row["snapshot_json"], label="invocation"))

    def _link_invocation_locked(self, connection: sqlite3.Connection, job_id: str, record: dict[str, Any]) -> None:
        linked = connection.execute(
            "INSERT OR IGNORE INTO job_invocations VALUES (?, ?)", (job_id, record["invocation_id"])
        )
        if linked.rowcount:
            self._append_event_locked(connection, job_id, "invocation_reused", record)

    def get_invocation(self, invocation_id: str) -> dict[str, Any]:
        """Return a detached durable action record, including completion evidence."""
        with self._lock:
            row = self._connection.execute(
                "SELECT snapshot_json FROM invocations WHERE invocation_id = ?", (invocation_id,)
            ).fetchone()
            if row is None:
                raise KeyError(invocation_id)
            return _decode_object(row["snapshot_json"], label="invocation")

    def list_invocations(self, job_id: str | None = None) -> list[dict[str, Any]]:
        """Read action records in acceptance order without resuming hardware."""
        with self._lock:
            if job_id is None:
                rows = self._connection.execute("SELECT snapshot_json FROM invocations ORDER BY rowid").fetchall()
            else:
                rows = self._connection.execute(
                    "SELECT i.snapshot_json FROM invocations AS i JOIN job_invocations AS j "
                    "ON i.invocation_id = j.invocation_id WHERE j.job_id = ? ORDER BY i.rowid",
                    (job_id,),
                ).fetchall()
            return [_decode_object(row["snapshot_json"], label="invocation") for row in rows]

    def unresolved_invocations(self, resource_key: str) -> list[dict[str, Any]]:
        """Find physical uncertainty even after a lease was externally reconciled."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT snapshot_json FROM invocations WHERE resource_key = ? ORDER BY rowid", (resource_key,)
            ).fetchall()
            records = [_decode_object(row["snapshot_json"], label="invocation") for row in rows]
            return [record for record in records if record["status"] not in {"succeeded", "failed"}]

    def update_invocation(
        self, invocation_id: str, changes: dict[str, Any], *, reconciled: bool = False
    ) -> dict[str, Any]:
        """Commit execution facts and their event in the same SQLite transaction.

        Only trusted reconciliation may turn an unknown result into a terminal
        fact. Runtime retries cannot change an uncertain record into a new intent.
        """
        immutable = {
            "invocation_id",
            "job_id",
            "resource_key",
            "request_key",
            "fingerprint",
            "binding_id",
            "contract_version",
            "action_name",
            "parameters_fingerprint",
            "owner_pid",
            "device_binding",
            "lease_operation_id",
            "principal",
            "dispatch_intent_at",
        }
        if immutable.intersection(changes):
            raise ValueError("invocation identity is immutable")
        _encode_object(changes, label="invocation changes")
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT snapshot_json FROM invocations WHERE invocation_id = ?", (invocation_id,)
            ).fetchone()
            if row is None:
                raise KeyError(invocation_id)
            payload = _decode_object(row["snapshot_json"], label="invocation")
            status = changes.get("status", payload["status"])
            if status not in {"intent", "pending", "succeeded", "failed", "unknown"}:
                raise ValueError("invalid invocation status")
            if status == "intent" and payload["status"] != "intent":
                raise ValueError("an invocation cannot be dispatched again")
            if payload["status"] in {"succeeded", "failed"}:
                raise ValueError("terminal invocation records are immutable")
            if payload["status"] == "unknown" and status != "unknown" and not reconciled:
                raise ValueError("unknown invocation requires trusted reconciliation")
            if reconciled and (status not in {"succeeded", "failed"} or not changes.get("completion_evidence")):
                raise ValueError("reconciliation requires terminal status and completion evidence")
            payload.update(changes)
            payload["updated_at"] = _timestamp()
            connection.execute(
                "UPDATE invocations SET snapshot_json = ? WHERE invocation_id = ?",
                (_encode_object(payload, label="invocation"), invocation_id),
            )
            self._append_event_locked(
                connection, payload["job_id"], "invocation_reconciled" if reconciled else "invocation_updated", payload
            )
            return payload
