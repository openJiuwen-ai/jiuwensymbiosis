"""Reopen actual f0bf5a0 JobStore snapshots with the new deployment envelope."""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.instruments.common.naming import tool_name
from jiuwensymbiosis.instruments.direct.providers import MappedAdapterProvider
from jiuwensymbiosis.instruments.execution.executor import InstrumentExecutor
from jiuwensymbiosis.runtime import ResourceBlockedError
from tests.unit_tests.instruments.direct.test_session import Hardware


@pytest.fixture(params=[("direct", "succeeded"), ("direct", "unknown"), ("mcp", "succeeded"), ("mcp", "unknown")])
def legacy_host(request, tmp_path, monkeypatch):
    access, mode = request.param
    source = Path(__file__).resolve().parents[1] / access / "fixtures" / f"legacy-{mode}.json"
    # Only filesystem roots are substituted, never action identities or hashes.
    fixture = json.loads(
        source.read_text()
        .replace("__LEGACY_ROOT__/work/runtime", str(tmp_path / "work/instruments"))
        .replace("__LEGACY_ROOT__", str(tmp_path))
    )
    assert fixture["generated_by"] == "f0bf5a0f0124f469c825d73435af84a8cdb84c08"
    directory = tmp_path / "work/instruments"
    directory.mkdir(parents=True)
    with sqlite3.connect(directory / "jobs.sqlite3") as db:
        db.executescript(fixture["sql"])
    locks = tmp_path / "locks"
    (locks / "instruments").mkdir(parents=True)
    for name, data in fixture["locks"].items():
        target = locks / "instruments" if name.endswith(".json") else locks
        (target / name).write_text(data)
    hardware = Hardware()
    monkeypatch.setattr(MappedAdapterProvider, "create_adapter", lambda *_: hardware)
    # The archived fixture owner exited after generation. Avoid PID reuse in
    # future test runs changing the meaning of that recorded historical fact.
    import os

    original_kill = os.kill
    runtime = InstrumentExecutor(tmp_path / "work", resource_directory=locks)
    record = runtime.get_invocation(fixture["invocation_id"])
    old_pid = record["owner_pid"]

    def exited_owner(pid, signal):
        if pid == old_pid:
            raise ProcessLookupError("archived fixture owner exited")
        return original_kill(pid, signal)

    monkeypatch.setattr(os, "kill", exited_owner)
    old = fixture["old_config"]
    fixture["access"] = access
    if access == "direct":
        config = {
            "instrument": {
                "access": "direct",
                "installation": old["instruments"],
                "permissions": old["instrument_permissions"],
            },
        }
    else:
        from jiuwensymbiosis.instruments.mcp.client import MCPConnection
        from tests.unit_tests.instruments.mcp.test_client import SERVER

        config = {"instrument": {"access": "mcp", **old["instrument_mcp"]}}
        # The archived command belongs to its generation host; the new deployment
        # uses this environment without rewriting historical identities or hashes.
        config["instrument"]["command"] = sys.executable
        config["instrument"]["args"] = [str(SERVER), "stdio", str(tmp_path / "commands.jsonl")]
        monkeypatch.setattr(MCPConnection, "call_tool", lambda *_args, **_kw: pytest.fail("old action was resent"))
    path = tmp_path / "new.json"
    path.write_text(json.dumps(config))
    binding = runtime.prepare_binding(path)
    try:
        yield fixture, runtime, binding, hardware
    finally:
        runtime.close()
        for record in runtime.store.list_invocations():
            if record["status"] == "unknown":
                runtime.reconcile_invocation(
                    record["invocation_id"],
                    status="failed",
                    completion_evidence={"software_fixture_exited": True},
                    cleanup_report=CleanupReport(),
                )
        runtime.store.close()


def test_old_call_is_readable_and_cannot_be_replayed_by_a_new_binding(legacy_host):
    fixture, runtime, binding, hardware = legacy_host
    old = runtime.get_invocation(fixture["invocation_id"])
    assert old["binding_id"] != binding.binding_id
    assert old["status"] == fixture["mode"]
    assert runtime.get_job(fixture["job_id"])["job_id"] == fixture["job_id"]
    if fixture["mode"] == "succeeded":
        job = runtime.get_job(fixture["job_id"])
        assert job["phase"] == "succeeded" and job["cleanup"]["released"]
        assert job["lease_operation_id"] == old["lease_operation_id"]
    assert runtime.read_events(fixture["job_id"])["events"]
    step = {
        "op": tool_name("controller", "controller_set") if fixture["access"] == "direct" else old["action_name"],
        "params": {"level": 2} if fixture["access"] == "direct" else fixture.get("parameters", {}),
        "request_key": "legacy-action-key",
    }
    if fixture["mode"] == "unknown":
        with pytest.raises(ResourceBlockedError):
            runtime.submit_actions(binding.binding_id, "new-envelope", [step])
        assert runtime.get_invocation(old["invocation_id"])["status"] == "unknown"
        runtime.reconcile_invocation(
            old["invocation_id"],
            status="failed",
            completion_evidence={"software_fixture_exited": True},
            cleanup_report=CleanupReport(),
        )
    job = runtime.submit_actions(binding.binding_id, "new-envelope", [step])
    result = runtime.wait_for_job(job["job_id"], 5)
    assert result["phase"] == ("succeeded" if fixture["mode"] == "succeeded" else "incomplete"), result
    assert runtime.list_invocations(job["job_id"])[0]["invocation_id"] == old["invocation_id"]
    assert not hardware.calls
    changed = {"level": 3} if fixture["access"] == "direct" else {"temperature_c": 21}
    conflict = runtime.submit_actions(binding.binding_id, "changed-parameters", [{**step, "params": changed}])
    final = runtime.wait_for_job(conflict["job_id"], 5)
    assert final["phase"] == "incomplete"
    # write_timeout has an empty schema, so changed parameters fail before deduplication.
    expected = (
        "ValidationError" if fixture["access"] == "mcp" and fixture["mode"] == "unknown" else "RequestConflictError"
    )
    assert final["result"]["error_type"] == expected
    assert not hardware.calls


@pytest.mark.parametrize("access", ["direct", "mcp"])
@pytest.mark.parametrize(
    "damage", [None, "missing_success", "missing_cleanup", "uncertain", "different_owner", "different_result"]
)
def test_already_orphaned_success_needs_matching_evidence(tmp_path, monkeypatch, access, damage):
    source = Path(__file__).resolve().parents[1] / access / "fixtures" / "legacy-succeeded.json"
    fixture = json.loads(source.read_text())
    root = tmp_path / "instruments"
    root.mkdir()
    with sqlite3.connect(root / "jobs.sqlite3") as db:
        db.executescript(fixture["sql"])
        job = json.loads(db.execute("SELECT snapshot_json FROM jobs").fetchone()[0])
        job.update(phase="blocked", orphaned=True)
        if damage == "different_result":
            job["result"]["ok"] = False
        if damage == "different_owner":
            job["owner_pid"] += 1
        db.execute("UPDATE jobs SET snapshot_json=?", (json.dumps(job),))
        if damage in ("missing_success", "missing_cleanup"):
            db.execute(
                "DELETE FROM events WHERE kind=?", ("cleanup" if damage == "missing_cleanup" else "run_finished",)
            )
        if damage == "uncertain":
            call = json.loads(db.execute("SELECT snapshot_json FROM invocations").fetchone()[0])
            call["status"] = "unknown"
            db.execute("UPDATE invocations SET snapshot_json=?", (json.dumps(call),))
    monkeypatch.setattr("jiuwensymbiosis.instruments.execution.recovery.owner_exited", lambda pid: True)
    for _ in range(2):
        with InstrumentExecutor(tmp_path, resource_directory=tmp_path / "locks") as executor:
            restored = executor.get_job(job["job_id"])
            assert restored["phase"] == ("blocked" if damage else "succeeded")
            assert restored["cleanup"]["released"] is (damage is None)
            assert bool(restored.get("orphaned")) == bool(damage)
            events = executor.read_events(job["job_id"])["events"]
            assert sum(e["kind"] == "cleanup_recovered" for e in events) == int(not damage)
