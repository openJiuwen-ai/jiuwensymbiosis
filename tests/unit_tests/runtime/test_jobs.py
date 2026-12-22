"""Runtime uses its real store/admission with fake sessions and task execution."""

import gc
import logging
import weakref
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from jiuwensymbiosis.agent.cancel import cancellable_call
from jiuwensymbiosis.agent.lifecycle import CleanupReport, HardwareCleanupError
from jiuwensymbiosis.runtime import RequestConflictError, ResourceBusyError, Runtime, RuntimeClosedError, worker


@dataclass
class Binding:
    workspace: Path
    session: object
    binding_id: str = "frozen-binding"
    fingerprint: str = "frozen-fingerprint"
    adapter: str = "stub"
    resources: tuple = ("device:test",)

    def config_data(self):
        return {"model": {"api_key": "sensitive-key"}, "agent": {"execution": {"mode": "stepagent"}}}

    def build_session(self):
        return self.session


@pytest.fixture
def runtime(tmp_path):
    runtime = Runtime(tmp_path / "workspace", resource_directory=tmp_path / "locks", cleanup_timeout=0.01)
    session = Mock()
    session.env.get_observation.return_value = SimpleNamespace(joints=None, rgb=None)
    session.cleanup_report.side_effect = lambda: CleanupReport(pending_work=session.cancel_token.pending_work)
    binding = Binding(runtime.workspace, session)
    runtime._bindings[binding.binding_id] = binding
    yield runtime, binding
    runtime.close(timeout=3)
    runtime.store.close()


def wait_job(runtime, job):
    final = runtime.wait_for_job(job["job_id"], 3)
    assert final["phase"] not in {"reserved", "connecting", "running"}
    return final


def test_completed_task_controls_are_collectable_but_history_survives(runtime, monkeypatch):
    runtime, binding = runtime
    tokens = []

    def run(_session, *_args, cancel_token, **_kwargs):
        tokens.append(weakref.ref(cancel_token))
        return {"result_type": "success", "output": "done"}

    monkeypatch.setattr(worker, "run_robot_task", run)
    jobs = []
    for index in range(3):
        job = runtime.submit_task(binding.binding_id, f"request-{index}", "hello")
        jobs.append(job)
        assert runtime.wait_for_job(job["job_id"], 3)["cleanup"]["released"]
    # The fixture's reused fake session owns the latest token independently.
    binding.session.cancel_token = None
    runtime.get_runtime_state()
    gc.collect()
    assert all(token() is None for token in tokens)
    for index, job in enumerate(jobs):
        assert runtime.get_job(job["job_id"])["phase"] == "succeeded"
        assert runtime.read_events(job["job_id"])["events"]
        assert runtime.submit_task(binding.binding_id, f"request-{index}", "hello")["job_id"] == job["job_id"]


def test_headless_submit_deduplicates_and_events_have_separate_cursors(runtime, monkeypatch):
    runtime, binding = runtime
    calls = Mock(return_value={"result_type": "success", "output": "done sensitive-key"})
    monkeypatch.setattr(worker, "run_robot_task", calls)
    job = runtime.submit_task(binding.binding_id, "request1", "hello")
    final = wait_job(runtime, job)
    assert final["phase"] == "succeeded"
    assert final["cleanup"]["released"]
    runtime.storage_failed(OSError("disk full"))
    with pytest.raises(RuntimeError, match="disk full"):
        runtime.submit_task(binding.binding_id, "request2", "hello")
    assert runtime.submit_task(binding.binding_id, "request1", "hello")["job_id"] == job["job_id"]
    calls.assert_called_once()
    with pytest.raises(RequestConflictError):
        runtime.submit_task(binding.binding_id, "request1", "different")
    first = runtime.read_events(job["job_id"], limit=2)
    assert first == runtime.read_events(job["job_id"], limit=2)
    assert "sensitive-key" not in str(runtime.get_job(job["job_id"]))
    assert runtime.read_events(job["job_id"], first["next_seq"])["events"]


def test_busy_retry_is_deduplicated_before_new_admission(runtime, monkeypatch):
    runtime, binding = runtime
    entered, release = Event(), Event()

    def run(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        return {"output": "done"}

    monkeypatch.setattr(worker, "run_robot_task", run)
    job = runtime.submit_task(binding.binding_id, "request1", "hello")
    try:
        assert entered.wait(3)
        assert runtime.submit_task(binding.binding_id, "request1", "hello")["job_id"] == job["job_id"]
        with pytest.raises(ResourceBusyError):
            runtime.submit_task(binding.binding_id, "request2", "hello")
    finally:
        release.set()
        wait_job(runtime, job)


def test_cancelled_helper_holds_resources_until_actual_completion(runtime, monkeypatch):
    runtime, binding = runtime
    entered, release = Event(), Event()

    def slow_operation():
        entered.set()
        release.wait(3)

    def run(session, *args, cancel_token, **kwargs):
        return cancellable_call(slow_operation, cancel_token)

    monkeypatch.setattr(worker, "run_robot_task", run)
    job = runtime.submit_task(binding.binding_id, "request1", "hello")
    try:
        assert entered.wait(3)
        assert runtime.cancel(job["job_id"])["accepted"]
        result = runtime.close(timeout=0.2)
        assert not result["closed"]
        assert result["busy"]
    finally:
        release.set()
        final = wait_job(runtime, job)
    assert final["phase"] == "cancelled"
    assert final["cleanup"]["released"]
    assert runtime.close()["closed"]
    with pytest.raises(RuntimeClosedError):
        runtime.submit_task(binding.binding_id, "new", "hello")


def test_cancel_signals_the_owner_even_when_the_snapshot_cannot_be_read(runtime, monkeypatch):
    runtime, binding = runtime
    entered, release = Event(), Event()

    def run(*args, cancel_token, **kwargs):
        entered.set()
        release.wait(3)
        cancel_token.raise_if_set()

    monkeypatch.setattr(worker, "run_robot_task", run)
    job = runtime.submit_task(binding.binding_id, "cancel", "test")
    try:
        assert entered.wait(3)
        with monkeypatch.context() as patch:
            patch.setattr(runtime.store, "get", Mock(side_effect=OSError("read failed")))
            with pytest.raises(OSError, match="read failed"):
                runtime.cancel(job["job_id"])
        assert binding.session.cancel_token.is_set()
    finally:
        release.set()
        final = wait_job(runtime, job)
    assert final["phase"] == "cancelled" and final["cleanup"]["released"]


@pytest.mark.parametrize("fault", ["blocked", "cleanup", "persistent"])
def test_storage_failure_does_not_abandon_the_owner_of_a_pending_action(runtime, monkeypatch, fault):
    from tests.mocks.scripted_agent import robot

    runtime, binding = runtime
    binding.session = session = robot()
    entered, release, failed = Event(), Event(), Event()
    update = runtime.store.update

    def fail_write(*args, event_kind, **kwargs):
        if (event_kind == fault and not failed.is_set()) or (
            fault == "persistent" and event_kind in {"blocked", "cleanup", "run_finished"}
        ):
            failed.set()
            raise OSError("disk full")
        return update(*args, event_kind=event_kind, **kwargs)

    def slow_action():
        entered.set()
        release.wait(5)

    def run(*args, cancel_token, **kwargs):
        return cancellable_call(slow_action, cancel_token)

    monkeypatch.setattr(runtime.store, "update", fail_write)
    monkeypatch.setattr(worker, "run_robot_task", run)
    job = runtime.submit_task(binding.binding_id, "cancel", "test")
    thread, token, lease = runtime._operations[job["job_id"]]
    try:
        assert entered.wait(3)
        runtime.cancel(job["job_id"])
        assert failed.wait(3)
        assert token.pending_work and session.cleanup_report().connected
        assert not lease.released and not runtime.close(timeout=0.05)["closed"]
    finally:
        release.set()
        thread.join(3)
    assert runtime.get_runtime_state()["storage_error"]
    assert session.cleanup_report().released and lease.released and runtime.close()["closed"]
    assert not runtime.resources.records()
    if fault != "persistent":
        final = runtime.get_job(job["job_id"])
        assert final["phase"] == "cancelled" and final["cleanup"]["released"]


def test_failed_persistence_never_starts_hardware_and_rolls_back(runtime, monkeypatch):
    runtime, binding = runtime
    monkeypatch.setattr(runtime.store, "create", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        runtime.submit_task(binding.binding_id, "req", "hello")
    binding.session.connect.assert_not_called()
    assert not runtime.resources.records()


def test_thread_start_failure_is_persisted_without_hardware(runtime, monkeypatch):
    runtime, binding = runtime
    monkeypatch.setattr("threading.Thread.start", Mock(side_effect=RuntimeError("cannot start")))
    with pytest.raises(RuntimeError, match="cannot start"):
        runtime.submit_task(binding.binding_id, "req", "hello")
    assert not runtime.resources.records()
    binding.session.connect.assert_not_called()


def test_cleanup_failure_is_not_successfully_released(runtime, monkeypatch):
    runtime, binding = runtime
    binding.session.cleanup_report.side_effect = None
    binding.session.cleanup_report.return_value = CleanupReport(errors=("driver close failed",), connected=True)
    monkeypatch.setattr(worker, "run_robot_task", lambda *a, **kw: {"output": "done"})
    job = runtime.submit_task(binding.binding_id, "req", "hello")
    final = wait_job(runtime, job)
    assert final["phase"] == "blocked"
    assert not final["cleanup"]["released"]
    assert runtime.get_runtime_state()["blocked"]
    # Test fixture supplies explicit successful cleanup after verifying blocking.
    lease = runtime._operations[job["job_id"]][2]
    runtime.resources.finish(lease, CleanupReport())


def test_a_still_connected_session_keeps_a_job_s_lease_after_its_report_is_redacted(runtime, monkeypatch):
    """Redacting a report changes its texts only: one that says nothing but "still connected" still blocks."""
    runtime, binding = runtime
    binding.session.cleanup_report.side_effect = None
    binding.session.cleanup_report.return_value = CleanupReport(connected=True)
    monkeypatch.setattr(worker, "run_robot_task", lambda *a, **kw: {"output": "done"})
    job = runtime.submit_task(binding.binding_id, "req", "hello")
    lease = runtime._operations[job["job_id"]][2]
    try:
        final = wait_job(runtime, job)
        assert final["phase"] == "blocked" and not final["cleanup"]["released"] and not lease.released
        assert [record["state"] for record in runtime.resources.records()] == ["blocked"]
    finally:
        runtime.resources.finish(lease, CleanupReport())


def test_an_unconfirmed_cleanup_quoting_a_credential_is_recorded_redacted(runtime, monkeypatch):
    """The blocked and cleanup facts carry the cleanup errors, which may quote the configuration."""
    import json

    runtime, binding = runtime
    binding.session.cleanup_report.side_effect = None
    binding.session.cleanup_report.return_value = CleanupReport(
        errors=("driver close failed at https://user:sensitive-key@arm.local",), connected=True
    )
    monkeypatch.setattr(worker, "run_robot_task", lambda *a, **kw: {"output": "done"})
    job = runtime.submit_task(binding.binding_id, "req", "hello")
    try:
        final = wait_job(runtime, job)
        events = runtime.read_events(job["job_id"], limit=500)["events"]
    finally:
        runtime.resources.finish(runtime._operations[job["job_id"]][2], CleanupReport())

    recorded = [event for event in events if event["kind"] in ("blocked", "cleanup")]
    shown = json.dumps([final["cleanup"], recorded], ensure_ascii=False)
    assert final["phase"] == "blocked" and len(recorded) == 2
    assert "driver close failed" in shown and "[redacted]" in shown and "sensitive-key" not in shown


def _what_the_operator_reads_of_the_resources(runtime, monkeypatch, capsys) -> str:
    """The durable resource records as the Runtime, its state snapshot and the ``resources`` command show them."""
    import json

    from jiuwensymbiosis.runtime.__main__ import main

    monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(runtime.resources.directory))
    capsys.readouterr()
    assert main(["resources"]) == 0
    listed = capsys.readouterr().out
    records, operations = runtime.resources.records(), runtime.get_runtime_state()["operations"]
    assert any(record.get("state") == "blocked" for record in records)
    return json.dumps([records, operations], ensure_ascii=False) + listed


def test_a_task_s_unconfirmed_cleanup_quoting_a_credential_leaves_none_in_the_resource_records(
    runtime, monkeypatch, capsys
):
    """A blocked record outlives the job; every Runtime sharing the directory and the operator read it."""
    runtime, binding = runtime
    binding.session.cleanup_report.side_effect = None
    binding.session.cleanup_report.return_value = CleanupReport(
        errors=("driver close failed at https://user:sensitive-key@arm.local",), connected=True
    )
    monkeypatch.setattr(worker, "run_robot_task", lambda *a, **kw: {"output": "done"})
    job = runtime.submit_task(binding.binding_id, "req", "hello")
    try:
        assert wait_job(runtime, job)["phase"] == "blocked"
        shown = _what_the_operator_reads_of_the_resources(runtime, monkeypatch, capsys)
    finally:
        runtime.resources.finish(runtime._operations[job["job_id"]][2], CleanupReport())

    assert "driver close failed" in shown and "sensitive-key" not in shown


def test_a_cleanup_recorded_after_the_job_store_failed_leaves_no_credential_in_the_resource_records(
    runtime, monkeypatch, capsys
):
    """When the job's final facts cannot be stored, the worker still records the cleanup, redacted the same way."""
    runtime, binding = runtime
    binding.session.cleanup_report.side_effect = None
    binding.session.cleanup_report.return_value = CleanupReport(
        errors=("driver close failed at https://user:sensitive-key@arm.local",), connected=True
    )
    store_update = runtime.store.update

    def update(job_id, changes, **kwargs):
        if kwargs.get("event_kind") in ("run_finished", "blocked"):
            raise OSError("disk full")
        return store_update(job_id, changes, **kwargs)

    monkeypatch.setattr(runtime.store, "update", update)
    monkeypatch.setattr(worker, "run_robot_task", lambda *a, **kw: {"output": "done"})
    job = runtime.submit_task(binding.binding_id, "req", "hello")
    lease = runtime._operations[job["job_id"]][2]
    try:
        runtime.wait_for_job(job["job_id"], 3)
        shown = _what_the_operator_reads_of_the_resources(runtime, monkeypatch, capsys)
    finally:
        runtime.resources.finish(lease, CleanupReport())

    assert "driver close failed" in shown and "sensitive-key" not in shown


@pytest.mark.parametrize(
    "report",
    [
        CleanupReport(errors=("disconnect failed at https://user:sensitive-key@arm.local",), connected=True),
        CleanupReport(pending_work=("disconnect failed at https://user:sensitive-key@arm.local",)),
    ],
    ids=["errors", "pending work"],
)
def test_a_maintenance_lease_s_unconfirmed_cleanup_quoting_a_credential_leaves_none_in_the_resource_records(
    runtime, monkeypatch, capsys, report
):
    """A workbench tool (a conversation, a calibration stage) records its cleanup through the same Runtime."""
    runtime, binding = runtime
    lease = runtime.acquire_maintenance(binding, "chat_session")
    try:
        assert runtime.finish_maintenance(lease, report) is False
        shown = _what_the_operator_reads_of_the_resources(runtime, monkeypatch, capsys)
    finally:
        runtime.finish_maintenance(lease, CleanupReport())

    assert "disconnect failed" in shown and "sensitive-key" not in shown


@pytest.mark.parametrize(
    "joint_driver,joints,expected", [(True, [1.0, 2.0], True), (False, [1.0], False), (True, None, False)]
)
def test_start_pose_is_tied_to_binding_and_driver_contract(runtime, monkeypatch, joint_driver, joints, expected):
    runtime, binding = runtime
    binding.session.env.low_level = (
        SimpleNamespace(get_angles=lambda: joints, move_joint_blocking=lambda q: None)
        if joint_driver
        else SimpleNamespace()
    )
    binding.session.env.get_observation.return_value = SimpleNamespace(joints=joints, rgb=None)
    monkeypatch.setattr(worker, "run_robot_task", lambda *a, **kw: {"output": "done"})
    job = runtime.submit_task(binding.binding_id, "pose", "hello")
    final = wait_job(runtime, job)
    assert ("start_pose" in final) == expected
    if expected:
        assert final["start_pose"]["binding_id"] == binding.binding_id
        assert final["start_pose"]["joints"] == joints


def test_reopening_marks_orphan_job_blocked_without_replaying(tmp_path):
    first = Runtime(tmp_path / "workspace", resource_directory=tmp_path / "locks")
    first.store.create("request", "fingerprint", {"job_id": "orphan", "phase": "running", "owner_pid": 0})
    first.store.close()
    reopened = Runtime(tmp_path / "workspace", resource_directory=tmp_path / "locks")
    try:
        job = reopened.get_job("orphan")
        assert job["phase"] == "blocked"
        assert not job["cleanup"]["released"]
        assert not reopened._operations
    finally:
        reopened.store.close()


def test_partial_construction_rollback_failure_stays_blocked(runtime, monkeypatch):
    runtime, binding = runtime
    monkeypatch.setattr(binding, "build_session", Mock(side_effect=HardwareCleanupError("driver constructor")))
    job = runtime.submit_task(binding.binding_id, "constructor", "hello")
    try:
        final = wait_job(runtime, job)
        assert final["phase"] == "blocked"
        assert final["cleanup"]["errors"]
        assert not final["cleanup"]["released"]
    finally:
        runtime.resources.finish(runtime._operations[job["job_id"]][2], CleanupReport())


def test_connection_rollback_error_is_recorded_once_by_the_session_and_worker(runtime):
    from jiuwensymbiosis.agent.session import RobotSession

    runtime, binding = runtime
    error = HardwareCleanupError("driver connect")
    env = Mock()
    env.connect.side_effect = error
    binding.session = RobotSession(env=env, api=Mock())
    job = runtime.submit_task(binding.binding_id, "connect", "hello")
    lease = runtime._operations[job["job_id"]][2]
    try:
        final = wait_job(runtime, job)
        assert final["phase"] == "blocked" and not lease.released
        assert binding.session.cleanup_report().errors == (str(error),)
        assert final["cleanup"]["errors"] == [str(error)]
        events = {event["kind"]: event["data"] for event in runtime.read_events(job["job_id"])["events"]}
        assert events["blocked"]["cleanup"]["errors"] == events["cleanup"]["errors"] == [str(error)]
        assert runtime.resources.records()[0]["cleanup"]["errors"] == [str(error)]
    finally:
        runtime.resources.finish(lease, CleanupReport())


@pytest.mark.parametrize("stage", ["build", "run"])
def test_failed_resource_write_retry_preserves_one_rollback_error(runtime, monkeypatch, stage):
    runtime, binding = runtime
    error = HardwareCleanupError("hardware rollback")
    if stage == "build":
        monkeypatch.setattr(binding, "build_session", Mock(side_effect=error))
    else:
        monkeypatch.setattr(worker, "run_robot_task", Mock(side_effect=error))
    write = runtime.resources._write
    failed = False

    def fail_first_blocked_write(resource, record):
        nonlocal failed
        if record["state"] == "blocked" and not failed:
            failed = True
            raise OSError("resource write failed")
        write(resource, record)

    monkeypatch.setattr(runtime.resources, "_write", fail_first_blocked_write)
    job = runtime.submit_task(binding.binding_id, stage, "hello")
    lease = runtime._operations[job["job_id"]][2]
    try:
        assert wait_job(runtime, job)["phase"] == "blocked"
        assert "resource write failed" in runtime.get_runtime_state()["storage_error"]
        (record,) = runtime.resources.records()
        assert record["state"] == "blocked" and not lease.released
        assert record["cleanup"]["errors"] == [str(error)]
    finally:
        runtime.resources.finish(lease, CleanupReport())


def test_next_job_cannot_enter_until_finalization_and_logs_are_detached(runtime, monkeypatch):
    runtime, binding = runtime
    finalize_entered, finish_finalization = Event(), Event()
    lease_released, finish_old_worker = Event(), Event()
    original_update = runtime.store.update
    original_cleanup = runtime.record_cleanup
    held_job = []

    def update(job_id, changes, **kwargs):
        if kwargs.get("event_kind") == "run_finished" and not held_job:
            held_job.append(job_id)
            finalize_entered.set()
            assert finish_finalization.wait(5)
        return original_update(job_id, changes, **kwargs)

    def cleanup(job_id, lease, report, **kwargs):
        result = original_cleanup(job_id, lease, report, **kwargs)
        if held_job == [job_id]:
            lease_released.set()
            assert finish_old_worker.wait(5)
        return result

    def run(_session, query, *_args, **_kwargs):
        logging.getLogger("jiuwensymbiosis.job_handoff").warning("message for %s", query)
        return {"output": query}

    monkeypatch.setattr(runtime.store, "update", update)
    monkeypatch.setattr(runtime, "record_cleanup", cleanup)
    monkeypatch.setattr(worker, "run_robot_task", run)
    first = runtime.submit_task(binding.binding_id, "first-request", "first-job")
    try:
        assert finalize_entered.wait(3)
        with pytest.raises(ResourceBusyError):
            runtime.submit_task(binding.binding_id, "second-request", "second-job")
        finish_finalization.set()
        assert lease_released.wait(3)
        second = runtime.submit_task(binding.binding_id, "second-request", "second-job")
        wait_job(runtime, second)
        # Released hardware is insufficient to discard a still-finishing thread.
        assert not runtime.close(timeout=0)["closed"]
    finally:
        finish_finalization.set()
        finish_old_worker.set()
        wait_job(runtime, first)
    first_events = str(runtime.read_events(first["job_id"], limit=1000))
    assert "message for first-job" in first_events
    assert "second-job" not in first_events


@pytest.mark.parametrize("control", [False, True])
def test_synchronous_action_timeout_retains_lease(runtime, monkeypatch, tmp_path, control):
    """The call deadline expires before the driver returns. No second task may enter."""
    from jiuwensymbiosis.agent import builder
    from tests.mocks.scripted_agent import CONTROL, MOVE, Script, counts, robot

    runtime, binding = runtime
    binding.session = session = robot()
    entered, release = Event(), Event()

    def blocked(*args):
        entered.set()
        release.wait(8)
        raise RuntimeError("late driver failure")

    session.env.move.side_effect = blocked
    observe = session.env.get_observation
    contested = Event()

    def checked_observation():
        if entered.is_set() and not release.is_set():
            contested.set()
        return observe()

    session.env.get_observation = checked_observation
    call = ("robot_control", CONTROL) if control else ("goto_xyzr", MOVE)
    script = Script(tmp_path, call, call, skills=control, feedback=True)
    monkeypatch.setattr(worker, "build_agent_config", lambda *args: script.config)
    build_tools = builder._build_tools

    def tools(*args, **kwargs):
        result = build_tools(*args, **kwargs)
        for tool in result:
            if tool.card.name == call[0]:
                tool.card.properties["resilience"] = {"timeout_s": 0.15}
        return result

    monkeypatch.setattr(builder, "_build_tools", tools)
    job = runtime.submit_task(binding.binding_id, "timeout", "move")
    try:
        assert entered.wait(3)
        snapshot = runtime.wait_for_job(job["job_id"], 1)
        assert snapshot["phase"] == "blocked"
        assert session.cancel_token.is_set() and session.cancel_token.pending_work
        assert session.cleanup_report().connected
        assert counts(session) == (1, 0, 0)
        with pytest.raises(ResourceBusyError):
            runtime.submit_task(binding.binding_id, "other", "move")
    finally:
        release.set()
        final = wait_job(runtime, job)
    assert final["phase"] == "cancelled"
    assert not contested.is_set()
    assert len(script.requests) == 1
    assert final["cleanup"]["released"] and session.cleanup_report().released
    assert counts(session) == (1, 0, 0)


def test_a_job_s_events_show_no_configured_credential_however_short_or_wherever_cut(runtime, monkeypatch):
    """A three-character password is replaced like a long token, and a step output cut to its bound keeps
    none of a credential the cut runs through."""
    import asyncio
    import json

    runtime, binding = runtime
    short, long_secret = "Zq7", "do-not-show-this-credential"
    config = {
        "model": {"api_key": "EMPTY"},
        "detector": {"password": short, "token": long_secret},
        "agent": {"execution": {"mode": "stepagent"}},
    }
    monkeypatch.setattr(binding, "config_data", lambda: config)
    padding = "y" * (16000 - len("{'log': '") - 5)  # the bound falls five characters into the credential

    def run(_session, _query, agent_config, **_kwargs):
        rail = agent_config.extra_rails[0]
        inputs = SimpleNamespace(tool_name="get_pose", tool_args={}, tool_result={"log": padding + long_secret})
        ctx = SimpleNamespace(inputs=inputs, extra={}, request_force_finish=lambda _result: None)
        asyncio.run(rail.before_tool_call(ctx))
        asyncio.run(rail.after_tool_call(ctx))
        logging.getLogger("jiuwensymbiosis.job_credentials").warning("login with %s refused", short)
        return {"result_type": "success", "output": f"done, key {short}"}

    monkeypatch.setattr(worker, "run_robot_task", run)
    job = runtime.submit_task(binding.binding_id, "request-credentials", f"use {short}")
    final = wait_job(runtime, job)

    events = runtime.read_events(job["job_id"], limit=500)["events"]
    shown = json.dumps([final, events], ensure_ascii=False)
    assert final["phase"] == "succeeded" and "[redacted]" in shown
    assert short not in shown and long_secret[:5] not in shown
