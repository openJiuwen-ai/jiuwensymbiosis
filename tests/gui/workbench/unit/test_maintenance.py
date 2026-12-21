# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Shared maintenance admission and event-queue contracts (no hardware)."""

from __future__ import annotations

import queue
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.runtime.resources import ResourceBusyError, ResourceManager
from jiuwensymbiosis_gui.workbench.maintenance import (
    BoundedEventQueue,
    MaintenanceOwner,
    cleanup_report_for,
)


class _RuntimeWithResources:
    def __init__(self, resources: ResourceManager) -> None:
        self.resources = resources
        self.stop_callbacks: list[Any] = []

    def acquire_maintenance(self, binding, operation, *, stop=None):
        self.stop_callbacks.append(stop)
        return self.resources.acquire(binding.resources, operation=operation)

    def finish_maintenance(self, lease, report):
        return self.resources.finish(lease, report)


def test_bounded_event_queue_reports_dropped_old_events() -> None:
    events = BoundedEventQueue(maxsize=2)
    events.put(("frame", 1))
    events.put(("frame", 2))
    events.put(("frame", 3))
    events.put(("frame", 4))

    assert events.get_nowait() == ("gap", {"dropped": 2})
    assert events.get_nowait() == ("frame", 3)
    assert events.get_nowait() == ("frame", 4)
    with pytest.raises(queue.Empty):
        events.get_nowait()


def test_bounded_event_queue_validates_capacity() -> None:
    with pytest.raises(ValueError, match="positive"):
        BoundedEventQueue(maxsize=0)


def test_maintenance_owner_uses_selected_config_and_excludes_sidecars(tmp_path: Path, monkeypatch) -> None:
    import jiuwensymbiosis.runtime.bindings as bindings_module

    source = tmp_path / "selected.yaml"
    source.write_text("adapter: fake\n", encoding="utf-8")
    workspace = tmp_path / "workspace"
    resources = ResourceManager(tmp_path / "leases")
    runtime = _RuntimeWithResources(resources)
    binding = SimpleNamespace(resources=("fake-device:1",))
    calls: list[dict[str, Any]] = []

    def prepare(config_source, **kwargs):
        calls.append({"source": config_source, **kwargs})
        return binding

    monkeypatch.setattr(bindings_module, "prepare_binding", prepare)
    owner = MaintenanceOwner(runtime, source, workspace)

    def stop() -> None:
        pass

    prepared, lease = owner.acquire({"adapter": "fake"}, "perception_preview", stop=stop)
    assert prepared is binding
    assert calls == [
        {
            "source": source.resolve(),
            "config_snapshot": {"adapter": "fake"},
            "workspace": workspace.resolve(),
            "include_sidecars": False,
        }
    ]
    assert runtime.stop_callbacks == [stop]
    assert owner.finish(lease, CleanupReport()) is True


def test_running_task_lease_rejects_maintenance_before_session_creation(tmp_path: Path, monkeypatch) -> None:
    import jiuwensymbiosis.runtime.bindings as bindings_module

    source = tmp_path / "selected.yaml"
    source.write_text("adapter: fake\n", encoding="utf-8")
    manager = ResourceManager(tmp_path / "leases")
    runtime = _RuntimeWithResources(manager)
    binding = SimpleNamespace(resources=("camera:serial-1", "robot:bus-1"))
    monkeypatch.setattr(bindings_module, "prepare_binding", lambda *_args, **_kwargs: binding)
    owner = MaintenanceOwner(runtime, source, tmp_path / "workspace")
    task_lease = manager.acquire(binding.resources, operation="task")
    try:
        with pytest.raises(ResourceBusyError):
            owner.acquire({"adapter": "fake"}, "hardware_guiding")
    finally:
        manager.finish(task_lease, CleanupReport())


def test_selected_body_supplies_legacy_adapter_and_rejects_mismatch(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from jiuwensymbiosis.runtime import bindings

    prepare = Mock(return_value=SimpleNamespace(resources=("device:fake",)))
    monkeypatch.setattr(bindings, "prepare_binding", prepare)
    runtime = Mock()
    owner = MaintenanceOwner(runtime, tmp_path / "old.yaml", tmp_path, adapter="so101")
    original = {"env": {}}
    owner.acquire(original, "test")
    assert prepare.call_args.kwargs["config_snapshot"]["adapter"] == "so101"
    assert "adapter" not in original
    with pytest.raises(ValueError, match="adapter"):
        owner.acquire({"adapter": "piper"}, "test")
    assert prepare.call_count == 1


def test_missing_public_cleanup_report_keeps_session_blocked() -> None:
    session = SimpleNamespace(disconnect=lambda: None)

    report = cleanup_report_for(session)

    assert not report.released
    assert report.connected is True
    assert "no public cleanup_report" in report.errors[0]


class TestAnAdmissionRefusal:
    """Who refused is told apart by the refusal's type: this process's slot, or another program's device."""

    @pytest.fixture
    def runtime(self, tmp_path):
        from jiuwensymbiosis.runtime import Runtime

        runtime = Runtime(tmp_path / "workspace", resource_directory=tmp_path / "locks")
        yield runtime
        runtime.store.close()

    @staticmethod
    def _refusal(runtime, device: str) -> BaseException:
        with pytest.raises(ResourceBusyError) as refused:
            runtime.acquire_maintenance(SimpleNamespace(resources=(device,)), "perception_preview")
        return refused.value

    def test_another_operation_of_this_workbench_is_not_called_another_program(self, runtime):
        from jiuwensymbiosis_gui.workbench.maintenance import failure_reason

        lease = runtime.acquire_maintenance(SimpleNamespace(resources=("can:left",)), "chat_session")
        try:
            shown = failure_reason(self._refusal(runtime, "can:right"))
        finally:
            runtime.finish_maintenance(lease, CleanupReport())
        assert "本程序的另一个操作" in shown and "命令行" not in shown

    def test_an_operation_through_another_runtime_of_this_workbench_is_not_called_another_program(
        self, runtime, tmp_path
    ):
        """The workspace was switched: the old Runtime still holds a lease, in the same resource directory."""
        from jiuwensymbiosis.runtime import Runtime
        from jiuwensymbiosis_gui.workbench.maintenance import failure_reason

        before = Runtime(tmp_path / "earlier-workspace", resource_directory=tmp_path / "locks")
        lease = before.acquire_maintenance(SimpleNamespace(resources=("can:left",)), "chat_session")
        try:
            shown = failure_reason(self._refusal(runtime, "can:right"))
        finally:
            before.finish_maintenance(lease, CleanupReport())
            before.store.close()
        assert "本程序的另一个操作" in shown and "命令行" not in shown

    def test_this_workbench_s_unconfirmed_release_is_called_its_own(self, runtime):
        from jiuwensymbiosis.runtime import ResourceBlockedError
        from jiuwensymbiosis_gui.workbench.maintenance import failure_reason

        lease = runtime.acquire_maintenance(SimpleNamespace(resources=("can:left",)), "hardware_guiding")
        runtime.finish_maintenance(lease, CleanupReport(connected=True))
        try:
            refused = self._refusal(runtime, "can:right")
            shown = failure_reason(refused)
        finally:
            runtime.finish_maintenance(lease, CleanupReport())
        assert isinstance(refused, ResourceBlockedError)
        assert "本程序上一个操作的硬件释放未确认" in shown and "上一个占用者" not in shown

    def test_another_program_s_device_is_named_by_the_runtime(self, runtime):
        from jiuwensymbiosis_gui.workbench.maintenance import failure_reason
        from tests.gui.workbench.other_program import OtherProgram

        other = OtherProgram()
        other.hold(runtime.resources, ["can:left"])
        try:
            shown = failure_reason(self._refusal(runtime, "can:left"))
        finally:
            other.leave()
        assert "can:left" in shown and "命令行或另一个工作台" in shown and "本程序" not in shown


class TestTheAdmissionDoubles:
    """The other program and the other operation the workbench tests hold devices with."""

    def test_a_program_that_left_holds_nothing_and_can_take_the_device_again(self, tmp_path):
        from tests.gui.workbench.other_program import OtherProgram

        manager, other = ResourceManager(tmp_path / "locks"), OtherProgram()
        other.hold(manager, ["can:left"])
        other.leave()
        assert other.held == []
        manager.finish(manager.acquire(("can:left",)), CleanupReport())

        other.hold(manager, ["can:left"])
        try:
            with pytest.raises(ResourceBusyError):
                manager.acquire(("can:left",))
        finally:
            other.leave()

    def test_the_other_program_refuses_a_device_this_process_already_holds(self, other_program, tmp_path):
        """Its own hold would fail first and surface as an I/O error, not as the admission's refusal."""
        import fcntl

        manager = ResourceManager(tmp_path / "locks")
        with manager._path("can:left", ".lock").open("a+") as own:  # as a lease of this process holds it
            fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with pytest.raises(AssertionError, match="already holds"):
                manager.acquire(("can:left",))

    def test_the_other_operation_takes_no_lease_outside_the_test_s_directory(
        self, another_operation_here, tmp_path_factory
    ):
        elsewhere = ResourceManager(tmp_path_factory.mktemp("elsewhere"))
        with pytest.raises(AssertionError, match="outside"):
            elsewhere.acquire(("can:left",))
        assert not elsewhere.records()
