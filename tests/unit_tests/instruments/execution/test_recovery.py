"""Crash, interrupted startup and blocked-driver tests with synthetic resources only."""

import subprocess
import sys
import threading
from unittest.mock import patch

import pytest

from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.instruments.execution.executor import InstrumentExecutor
from jiuwensymbiosis.runtime.resources import ResourceBlockedError, ResourceBusyError, ResourceManager
from tests.unit_tests.instruments.direct.test_session import host as host


@pytest.mark.parametrize("started", [False, True])
def test_interrupted_start_never_admits_worker(host, started):
    executor, binding, hardware, names, _ = host
    original = threading.Thread.start
    workers = []

    def interrupt(thread):
        if started:
            original(thread)
            workers.append(thread)
        raise KeyboardInterrupt

    steps = [{"op": names[0], "params": {"level": 2}}]
    with patch.object(threading.Thread, "start", interrupt), pytest.raises(KeyboardInterrupt):
        executor.submit_actions(binding.binding_id, "interrupt", steps)
    for worker in workers:
        worker.join(2)
        assert not worker.is_alive()
    assert not hardware.calls and not hardware.closed
    assert not executor.resources.records()
    job = executor.submit_actions(binding.binding_id, "interrupt", steps)
    assert job["phase"] == "failed" and job["cleanup"]["released"]


def test_shutdown_timeout_retains_lock_and_storage(host, monkeypatch):
    executor, binding, hardware, names, _ = host
    entered = threading.Event()
    release = threading.Event()

    def blocked(*args):
        entered.set()
        release.wait(5)
        raise TimeoutError

    monkeypatch.setattr(hardware, "start", blocked)
    job = executor.submit_actions(binding.binding_id, "stall", [{"op": names[0], "params": {"level": 2}}])
    try:
        assert entered.wait(2)
        with pytest.raises(TimeoutError):
            executor.close(timeout=0.01)
        assert not executor.get_job(job["job_id"])["cleanup"]["released"]
        with pytest.raises(ResourceBusyError):
            executor.resources.acquire(binding.resources)
    finally:
        release.set()
    executor.close(timeout=2)
    assert executor.get_job(job["job_id"])["phase"] == "blocked"
    assert executor.list_invocations(job["job_id"])[0]["status"] == "unknown"


_CRASH = """
import os,sys
from pathlib import Path
from jiuwensymbiosis.instruments.execution.executor import InstrumentExecutor
root=Path(sys.argv[1])
stage=sys.argv[2]
executor=InstrumentExecutor(root,resource_directory=root/'locks')
lease=executor.resources.acquire(('physical:synthetic','serial:/fake/fixture'))
store=executor.store
store.create('request','fingerprint',dict(job_id='job',owner_pid=os.getpid(),lease_operation_id=lease.operation_id,
             phase='running',cleanup={'released':False}))
if stage!='before':
    record,_=store.begin_invocation('job','physical:synthetic','command','digest',
            dict(owner_pid=os.getpid(),lease_operation_id=lease.operation_id))
    if stage!='intent':
        store.update_invocation(record['invocation_id'],{'status':stage})
os._exit(17)
"""


@pytest.mark.parametrize("stage", ["before", "intent", "pending", "succeeded", "unknown"])
def test_crash_blocks_instrument_and_endpoint_until_trusted_recovery(tmp_path, stage):
    process = subprocess.run([sys.executable, "-c", _CRASH, str(tmp_path), stage], timeout=15, check=False)
    assert process.returncode == 17
    root = tmp_path / "locks"
    robot = ResourceManager(root)
    assert len(robot.records()) == 2
    for key in ("physical:synthetic", "serial:/fake/fixture"):
        with pytest.raises(ResourceBlockedError):
            robot.acquire((key,))
    other = robot.acquire(("physical:other",))
    assert robot.finish(other, CleanupReport())
    confirmed = {"cleanup_report": CleanupReport(), "completion_evidence": {"fixture_idle": True}}
    with InstrumentExecutor(tmp_path, resource_directory=root) as executor:
        assert executor.get_job("job")["phase"] == "blocked"
        with pytest.raises(ResourceBlockedError):
            executor.resources.acquire(("physical:synthetic",))
        with pytest.raises(ResourceBlockedError):
            executor.resources.acquire(("physical:different", "serial:/fake/fixture"))
        records = executor.list_invocations("job")
        if stage in {"pending", "intent", "unknown"}:
            assert len(records) == 1 and records[0]["status"] == "unknown"
            with pytest.raises(ValueError):
                executor.reconcile_cleanup("job", **confirmed)
            executor.reconcile_invocation(records[0]["invocation_id"], status="failed", **confirmed)
        else:
            assert not records or records[0]["status"] == "succeeded"
            executor.reconcile_cleanup("job", **confirmed)
        assert executor.get_job("job")["cleanup"]["released"]
        assert len(executor.list_invocations("job")) == len(records)
        assert executor.resources.records() == []
    lease = robot.acquire(("physical:synthetic", "serial:/fake/fixture"))
    assert robot.finish(lease, CleanupReport())


def test_second_executor_cannot_recover_live_owner(host):
    executor, binding, _, _, _ = host
    import os

    executor.store.create(
        "active",
        "fp",
        {"job_id": "active", "owner_pid": os.getpid(), "phase": "running", "cleanup": {"released": False}},
    )
    with InstrumentExecutor(
        executor.store.path.parents[1], resource_directory=executor.resources.directory.parent
    ) as other:
        assert other.get_job("active")["phase"] == "running"
        with pytest.raises(ResourceBusyError):
            other.reconcile_cleanup("active", cleanup_report=CleanupReport(), completion_evidence={"fake": True})


def test_crash_after_unlock_before_db_commit_preserves_success(tmp_path):
    script = _CRASH.replace(
        "os._exit(17)",
        """
from jiuwensymbiosis.agent.lifecycle import CleanupReport
store.update('job', dict(phase='succeeded',cleanup=dict(released=False,release_ready=True)))
executor.resources.finish(lease, CleanupReport())
os._exit(17)
""",
    )
    assert subprocess.run([sys.executable, "-c", script, str(tmp_path), "succeeded"], timeout=15).returncode == 17
    with InstrumentExecutor(tmp_path, resource_directory=tmp_path / "locks") as executor:
        job = executor.get_job("job")
        assert job["phase"] == "succeeded" and job["cleanup"]["released"]
        executor.reconcile_cleanup("job", cleanup_report=CleanupReport(), completion_evidence={"idle": True})
        assert executor.get_job("job")["phase"] == "succeeded"


def test_generation_mismatch_cannot_remove_any_record(tmp_path):
    import json

    assert subprocess.run([sys.executable, "-c", _CRASH, str(tmp_path), "before"], timeout=15).returncode == 17
    root = tmp_path / "locks"
    with InstrumentExecutor(tmp_path, resource_directory=root) as executor:
        executor.store.update("job", {"lease_generation": "original"})
        for path in root.glob("*.json"):
            record = json.loads(path.read_text())
            record["generation"] = "replacement" if record["resource"].startswith("serial:") else "original"
            path.write_text(json.dumps(record))
        with pytest.raises(ResourceBlockedError):
            executor.reconcile_cleanup("job", cleanup_report=CleanupReport(), completion_evidence={"idle": True})
        assert len(ResourceManager(root).records()) == 2
        assert executor.get_job("job")["phase"] == "blocked"


_RESERVE_CRASH = """
import os,sys
from pathlib import Path
from jiuwensymbiosis.instruments.execution.executor import InstrumentExecutor
root=Path(sys.argv[1])
e=InstrumentExecutor(root,resource_directory=root/'locks')
binding=e.prepare_binding(root/'devices.json')
write=e.resources._write
def crash(key,record):
    if sys.argv[3]=='zero':
        os._exit(27)
    write(key,record)
    if sys.argv[3]=='one' or key.startswith('serial:'):
        os._exit(27)
e.resources._write=crash
if sys.argv[3]=='before_create':
    e.store.create=lambda *_args,**_kwargs:os._exit(27)
e.submit_actions(binding.binding_id,'request',[{'op':sys.argv[2]}])
"""


@pytest.mark.parametrize("stage", ["zero", "one", "all", "generation", "blocked", "owner"])
def test_crash_during_registration_recovers_only_proven_unsent(tmp_path, stage):
    import json
    import sqlite3

    from tests.unit_tests.instruments.execution.test_endpoints import two_devices

    _, names = two_devices(tmp_path)
    locks = tmp_path / "locks"
    result = subprocess.run([sys.executable, "-c", _RESERVE_CRASH, str(tmp_path), names[0], stage], timeout=15)
    assert result.returncode == 27
    robot = ResourceManager(locks)
    with sqlite3.connect(tmp_path / "instruments/jobs.sqlite3") as db:
        job = json.loads(db.execute("SELECT snapshot_json FROM jobs").fetchone()[0])
    assert job["phase"] == "reserving" and len(job["lease_keys"]) == 2
    assert len(robot.records()) == {"zero": 0, "one": 1}.get(stage, 2)
    independent = robot.acquire((f"serial:{tmp_path / 'B'}",))
    assert robot.finish(independent, CleanupReport())
    conflict = stage in {"generation", "blocked", "owner"}
    if conflict:
        path = next(locks.glob("*.json"))
        record = json.loads(path.read_text())
        record.update(
            {"generation": {"generation": "new"}, "blocked": {"state": "blocked"}, "owner": {"pid": 1}}[stage]
        )
        path.write_text(json.dumps(record))
    with InstrumentExecutor(tmp_path, resource_directory=locks) as executor:
        recovered = executor.get_job(job["job_id"])
        assert recovered["phase"] == ("blocked" if conflict else "failed")
        assert recovered["cleanup"]["released"] is not conflict
        assert not executor.list_invocations(job["job_id"])
        if conflict:
            assert len(robot.records()) == 2
            with pytest.raises(ResourceBlockedError):
                robot.acquire((f"serial:{tmp_path / 'A'}",))
        else:
            assert not robot.records()
            assert robot.finish(robot.acquire(tuple(job["lease_keys"])), CleanupReport())


def test_exit_before_job_insert_leaves_no_robot_records(tmp_path):
    from tests.unit_tests.instruments.execution.test_endpoints import two_devices

    _, names = two_devices(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", _RESERVE_CRASH, str(tmp_path), names[0], "before_create"], timeout=15
    )
    assert result.returncode == 27
    robot = ResourceManager(tmp_path / "locks")
    assert robot.records() == []
    assert robot.finish(robot.acquire((f"serial:{tmp_path / 'A'}",)), CleanupReport())


def test_intermediate_orphan_needs_explicit_cleanup_confirmation(tmp_path):
    script = _CRASH.replace(
        "os._exit(17)",
        """
from jiuwensymbiosis.runtime import CleanupReport
store.update('job',dict(phase='succeeded',result={'ok': True}),event_kind='finished',event_data={'phase':'succeeded'})
executor.resources.finish(lease,CleanupReport())
store.update('job',dict(phase='blocked',orphaned=True))
os._exit(17)
""",
    )
    assert subprocess.run([sys.executable, "-c", script, str(tmp_path), "succeeded"], timeout=15).returncode == 17
    with InstrumentExecutor(tmp_path, resource_directory=tmp_path / "locks") as executor:
        job = executor.get_job("job")
        assert job["phase"] == "blocked" and not job["cleanup"]["released"]
        executor.reconcile_cleanup("job", cleanup_report=CleanupReport(), completion_evidence={"fixture_idle": True})
        assert executor.get_job("job")["phase"] == "succeeded"
