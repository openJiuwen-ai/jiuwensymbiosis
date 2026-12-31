"""Regression checks for the robot entry point and shared hardware locks."""

import subprocess
import sys
from importlib.util import find_spec

import pytest

from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.runtime.resources import ResourceBusyError


def test_robot_imports_do_not_load_instruments():
    probe = """
import sys
import jiuwensymbiosis.agent.builder
import jiuwensymbiosis.runtime.worker
import jiuwensymbiosis.tools.builder
import examples.run_task
assert not any(name.startswith("jiuwensymbiosis.instruments") for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", probe], check=True, timeout=30)


def test_instruments_are_not_discoverable_as_robot_adapters():
    for adapter in ("instrument", "instrument_mcp", "mixed"):
        assert find_spec(f"jiuwensymbiosis.adapters.{adapter}") is None


def test_robot_slot_is_independent_but_physical_lock_is_shared(tmp_path):
    from jiuwensymbiosis.instruments.execution.resources import InstrumentResources
    from jiuwensymbiosis.runtime import Runtime

    runtime = Runtime(tmp_path / "robot-workspace", resource_directory=tmp_path)
    robot = runtime.resources
    instruments = InstrumentResources(tmp_path)
    lease = instruments.acquire(("physical:instrument",))
    try:
        assert runtime.get_runtime_state()["busy"]
        assert not (tmp_path / "robot-workspace/instruments").exists()
        with pytest.raises(ResourceBusyError):
            robot.acquire(("physical:instrument",))
        robot_lease = robot.acquire(("physical:robot",))
        try:
            with pytest.raises(ResourceBusyError):
                instruments.acquire(("physical:robot",))
        finally:
            assert robot.finish(robot_lease, CleanupReport())
    finally:
        assert not instruments.finish(lease, CleanupReport(pending_work=("unknown",)))
        assert runtime.get_runtime_state()["blocked"]
        assert instruments.finish(lease, CleanupReport())
        runtime.close()
        runtime.store.close()


def test_remote_identity_never_marks_robot_busy(tmp_path):
    from jiuwensymbiosis.instruments.execution.resources import InstrumentResources
    from jiuwensymbiosis.runtime.resources import ResourceManager

    manager = InstrumentResources(tmp_path)
    lease = manager.acquire(("remote-owner:host:physical:meter",))
    try:
        assert not ResourceManager(tmp_path).records()
        assert len(manager.records()) == 1
    finally:
        manager.finish(lease, CleanupReport())


def test_crashed_robot_blocks_instrument_but_not_other_ports(tmp_path):
    from jiuwensymbiosis.instruments.execution.resources import InstrumentResources
    from jiuwensymbiosis.runtime.resources import ResourceBlockedError, ResourceManager

    probe = """
import os, sys
from jiuwensymbiosis.runtime.resources import ResourceManager
manager = ResourceManager(sys.argv[1])
lease = manager.acquire(("serial:/fake/shared",))
os._exit(13)
"""
    assert subprocess.run([sys.executable, "-c", probe, str(tmp_path)], timeout=20).returncode == 13
    manager = InstrumentResources(tmp_path)
    with pytest.raises(ResourceBlockedError):
        manager.acquire(("physical:meter", "serial:/fake/shared"))
    other = manager.acquire(("physical:meter", "serial:/fake/other"))
    assert manager.finish(other, CleanupReport())
    assert [r["resource"] for r in ResourceManager(tmp_path).records()] == ["serial:/fake/shared"]


def test_blocked_endpoint_only_denies_matching_robot_submission(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.runtime import ResourceBlockedError, Runtime, worker
    from tests.unit_tests.runtime.test_jobs import Binding

    probe = """
import os, sys
from jiuwensymbiosis.instruments.execution.resources import InstrumentResources
manager=InstrumentResources(sys.argv[1])
lease=manager.acquire(("physical:controller","serial:/fake/A"))
os._exit(17)
"""
    root = tmp_path / "locks"
    assert subprocess.run([sys.executable, "-c", probe, str(root)], timeout=20).returncode == 17
    robot = Runtime(tmp_path / "robot", resource_directory=root)
    try:
        session = Mock()
        session.env.get_observation.return_value = SimpleNamespace(joints=None, rgb=None)
        session.cleanup_report.return_value = CleanupReport()
        binding = Binding(robot.workspace, session, resources=("serial:/fake/A",))
        robot._bindings[binding.binding_id] = binding
        run = Mock(return_value={"result_type": "success", "output": "done"})
        monkeypatch.setattr(worker, "run_robot_task", run)
        assert robot.get_runtime_state()["blocked"]
        with pytest.raises(ResourceBlockedError):
            robot.submit_task(binding.binding_id, "shared", "test")
        run.assert_not_called()
        other = Binding(robot.workspace, session, binding_id="other", resources=("serial:/fake/B",))
        robot._bindings[other.binding_id] = other
        job = robot.submit_task(other.binding_id, "independent", "test")
        assert robot.wait_for_job(job["job_id"], 5)["cleanup"]["released"]
        run.assert_called_once()
        assert robot.get_runtime_state()["blocked"]
        assert {r["resource"] for r in robot.resources.records()} == {"serial:/fake/A", "physical:controller"}
    finally:
        robot.close()
        robot.store.close()


def test_second_record_write_failure_rolls_back_before_robot_admission(tmp_path, monkeypatch):
    from jiuwensymbiosis.instruments.execution.resources import InstrumentResources
    from jiuwensymbiosis.runtime import ResourceManager

    manager = InstrumentResources(tmp_path)
    original = manager._write
    keys = ("physical:meter", "serial:/fake/A")

    def fail_second(key, record):
        if key == keys[1]:
            raise OSError("simulated full disk")
        original(key, record)

    monkeypatch.setattr(manager, "_write", fail_second)
    with pytest.raises(OSError, match="full disk"):
        manager.acquire(keys)
    robot = ResourceManager(tmp_path)
    assert not robot.records()
    assert robot.finish(robot.acquire(keys), CleanupReport())


def test_legacy_migration_never_replaces_a_robot_owner(tmp_path):
    import json

    from jiuwensymbiosis.instruments.execution.resources import InstrumentResources
    from jiuwensymbiosis.runtime import ResourceBlockedError, ResourceManager

    robot = ResourceManager(tmp_path)
    key = "serial:/fake/shared"
    lease = robot.acquire((key,))
    try:
        before = robot.records()
        legacy = tmp_path / "instruments"
        legacy.mkdir()
        path = legacy / next(tmp_path.glob("*.json")).name
        path.write_text(json.dumps({**before[0], "operation_id": "legacy-job", "state": "blocked"}))
        with pytest.raises(ResourceBlockedError):
            InstrumentResources(tmp_path)
        assert robot.records() == before and path.exists()
    finally:
        assert robot.finish(lease, CleanupReport())
    InstrumentResources(tmp_path)
    assert not path.exists() and robot.records()[0]["operation_id"] == "legacy-job"
    with pytest.raises(ResourceBlockedError):
        robot.acquire((key,))


def test_recovery_cannot_clear_replacement_or_corrupt_lease(tmp_path):
    from jiuwensymbiosis.instruments.execution.resources import InstrumentResources
    from jiuwensymbiosis.runtime import ResourceBlockedError, ResourceManager

    key = "tcp:loopback:8123"
    manager = InstrumentResources(tmp_path)
    lease = manager.acquire((key,))
    assert manager.finish(lease, CleanupReport())
    robot = ResourceManager(tmp_path)
    new = robot.acquire((key,))
    try:
        assert not manager.release_complete(lease.operation_id, (key,))
        with pytest.raises(ResourceBusyError):
            manager.reconcile(lease.operation_id, CleanupReport(), keys=(key,))
        assert robot.records()[0]["operation_id"] == new.operation_id
    finally:
        assert robot.finish(new, CleanupReport())
    path = manager._path(key, ".json")
    path.write_text("{")
    with pytest.raises(ResourceBlockedError):
        manager.reconcile(lease.operation_id, CleanupReport(), keys=(key,))
    assert path.read_text() == "{"
