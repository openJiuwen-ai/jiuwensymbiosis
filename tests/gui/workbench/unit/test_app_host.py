import gc
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from jiuwensymbiosis.agent.lifecycle import HardwareCleanupError
from jiuwensymbiosis.runtime import CleanupReport, Runtime
from jiuwensymbiosis_gui.workbench.app_host import AppHost
from jiuwensymbiosis_gui.workbench.app_state import AppState


def test_client_refresh_retains_owner_and_uses_new_subscription():
    host = AppHost()
    first, refreshed = AppState(host=host), AppState(host=host)
    engine = Mock()
    first.engine = engine
    assert first.engine is engine
    assert refreshed.engine is engine.subscribe.return_value
    assert host.current_engine is engine


def test_host_retains_tool_and_waits_for_real_completion():
    host = AppHost()
    tool = Mock()
    tool.is_running.return_value = True
    tool.can_dispose.return_value = False
    host.start_tool(tool)
    assert not host.close(timeout=0)["closed"]
    tool.stop.assert_called()
    tool.is_running.return_value = False
    tool.can_dispose.return_value = True
    assert host.close(timeout=0)["closed"]


def test_return_to_start_uses_driver_target_and_admission(tmp_path):
    runtime = Runtime(tmp_path / "ws", resource_directory=tmp_path / "locks")
    host = AppHost()
    session = MagicMock()
    session.cleanup_report.return_value = CleanupReport()
    binding = SimpleNamespace(resources=("device:fake",), build_session=lambda: session)
    events = []
    operation = host.return_to(runtime, binding, [1.0, 2.0], lambda kind, data: events.append((kind, data)))
    operation.join(2)
    session.env.low_level.move_joint_blocking.assert_called_once_with([1.0, 2.0])
    session.env.low_level.home.assert_not_called()
    assert events[-1] == ("pose_return_finished", {"ok": True})
    assert runtime.close()["closed"]
    runtime.store.close()


def test_completed_tools_are_collectable_after_host_poll(tmp_path):
    runtime = Runtime(tmp_path / "ws", resource_directory=tmp_path / "locks")
    host = AppHost()
    session = MagicMock()
    session.cleanup_report.return_value = CleanupReport()
    binding = SimpleNamespace(resources=("device:fake",), build_session=lambda: session)
    references = []
    try:
        for _ in range(3):
            operation = host.return_to(runtime, binding, [1.0], lambda *_: None)
            operation.join(2)
            assert not operation.is_running()
            references.append(weakref.ref(operation))
            del operation
            assert not host.is_busy()
        gc.collect()
        assert all(reference() is None for reference in references)
        assert host.close()["closed"]
    finally:
        runtime.close()
        runtime.store.close()


def test_return_construction_with_failed_rollback_keeps_resource_blocked(tmp_path):
    runtime = Runtime(tmp_path / "ws", resource_directory=tmp_path / "locks")
    host = AppHost()
    binding = SimpleNamespace(
        resources=("device:fake",),
        build_session=Mock(side_effect=HardwareCleanupError("open")),
        config_data=lambda: {},  # the unconfirmed release is recorded redacted with the admitted config
    )
    operation = host.return_to(runtime, binding, [1.0], lambda *_: None)
    operation.join(2)
    lease = operation._lease
    try:
        assert runtime.get_runtime_state()["blocked"]
        assert not runtime.close(timeout=0)["closed"]
        reference = weakref.ref(operation)
        del operation
        assert host.is_busy()
        assert not host.close(timeout=0)["closed"]
        gc.collect()
        assert reference() is not None  # an exited but blocked owner must survive
    finally:
        # The fake constructor acquired no hardware; restore the process slot.
        runtime.finish_maintenance(lease, CleanupReport())
        assert host.close()["closed"]
        runtime.store.close()


class _RuntimeAdmission:
    """A tool's admission straight onto a real Runtime, so its lease is one the host lists."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.binding = SimpleNamespace(resources=("device:fake",), config_data=lambda: {})

    def prepare(self, _config_snapshot):
        return self.binding

    def admit(self, binding, operation, *, stop=None):
        return self.runtime.acquire_maintenance(binding, operation, stop=stop)

    def finish(self, lease, report):
        return bool(self.runtime.finish_maintenance(lease, report))


def _tool(kind, runtime, worker):
    """A tool of ``kind`` whose worker thread runs ``worker``; returns it, its start and its operation."""
    from jiuwensymbiosis_gui.workbench import operations
    from jiuwensymbiosis_gui.workbench.app_host import ReturnToStart
    from jiuwensymbiosis_gui.workbench.board_print import BoardParams
    from jiuwensymbiosis_gui.workbench.calibration_engine import CalibrationEngine, CalibrationSetup
    from jiuwensymbiosis_gui.workbench.hardware_engine import HardwareEngine, HardwareSetup
    from jiuwensymbiosis_gui.workbench.perception_engine import PerceptionEngine

    admission = _RuntimeAdmission(runtime)
    if kind == "perception":
        tool = PerceptionEngine(Mock, admission=admission, config_snapshot={"adapter": "fake"})
        tool._run = worker
        return tool, tool.start, operations.PERCEPTION_PREVIEW
    if kind == "hardware":
        tool = HardwareEngine(HardwareSetup(build_session=Mock, config_data={"env": {}}), admission=admission)
        tool._run = worker
        return tool, tool.start, operations.HARDWARE_GUIDING
    if kind == "calibration":
        setup = CalibrationSetup(
            adapter_module="jiuwensymbiosis.adapters.so101",
            config_data={"env": {"cfg": {"low_level": {"port": "/dev/ttyACM0"}}}},
            board=BoardParams(),
            out_path=Path(runtime.workspace) / "calib.json",
            waypoint_path=Path(runtime.workspace) / "wp.npz",
            calibration_profile={"output_relpath": "so101/calib.json", "profile": {}, "env_overrides": {}},
        )
        tool = CalibrationEngine(setup, admission=admission)
        tool._run_teaching = worker
        return tool, tool.start_teaching, operations.CALIBRATION_TEACHING
    tool = ReturnToStart(runtime, admission.binding, [0.0], lambda *_: None)
    tool._run = worker
    return tool, tool.start, operations.RETURN_TO_START


@pytest.mark.parametrize("kind", ["perception", "hardware", "calibration", "return"])
def test_every_tool_holds_its_lease_when_the_host_has_started_it(tmp_path, kind):
    """A tool takes its lease inside its start, under the host's lock: the gate never meets one started without it.

    So the gate names the tool as the holder, never as an operation winding down.
    """
    from jiuwensymbiosis_gui.workbench import operations

    runtime = Runtime(tmp_path / "ws", resource_directory=tmp_path / "locks")
    host = AppHost()
    host._runtimes[str(Path(runtime.workspace).resolve())] = runtime
    release = threading.Event()
    tool, start, operation = _tool(kind, runtime, lambda: release.wait(5))
    try:
        host.start_tool(tool, start)

        assert [record["operation"] for record in host.operations()] == [operation]
        refusal = AppState(host=host).hardware_refusal("运行")
        assert refusal is not None and refusal.startswith(operations.LABELS[operation])
    finally:
        release.set()
        tool.join(5)
        lease = tool._lease
        if lease is not None and not lease.released:  # a stand-in worker does not finish its own admission
            runtime.finish_maintenance(lease, CleanupReport())
        assert host.close()["closed"]
        runtime.store.close()


def test_asset_jobs_survive_page_refresh_and_stop_on_host_close(monkeypatch):
    from jiuwensymbiosis.simulators.assets import AssetProvisioner, profiles
    from jiuwensymbiosis.simulators.assets.downloads import check_cancelled
    from jiuwensymbiosis.simulators.assets.models import AssetError

    started = threading.Event()

    def check(*args, cancel_event, **kwargs):
        started.set()
        assert cancel_event.wait(5)
        check_cancelled(cancel_event)

    monkeypatch.setattr(profiles, "check_registered_assets", check)
    host = AppHost()
    first, second = AppState(host=host), AppState(host=host)
    jobs = first.host.asset_provisioner
    assert isinstance(jobs, AssetProvisioner)
    job = jobs.start_registered_check("genesis_nyx")
    assert started.wait(2)
    assert second.host.asset_provisioner.snapshot()["job_id"] == job["job_id"]
    assert host.close()["closed"]
    assert jobs.snapshot()["status"] == "cancelled"
    with pytest.raises(AssetError, match="已关闭"):
        jobs.start_rebuild_index()
    with pytest.raises(RuntimeError, match="closing"):
        _ = host.asset_provisioner


def test_slow_asset_cleanup_allows_interactive_retry_and_reports_shutdown_status(monkeypatch):
    from jiuwensymbiosis.simulators.assets import profiles

    host = AppHost()
    jobs = host.asset_provisioner
    started = threading.Event()
    release = threading.Event()

    def slow_rebuild(home):
        started.set()
        assert release.wait(5)
        return {}

    monkeypatch.setattr(profiles, "rebuild_asset_index", slow_rebuild)
    jobs.start_rebuild_index()
    try:
        assert started.wait(2)
        assert not host.drain_asset_jobs(timeout=0)
        assert not host.is_closing and host.asset_provisioner is jobs
        report = host.close(timeout=0)
        assert not report["closed"] and not report["assets_closed"]
        assert report["hardware_closed"]
    finally:
        release.set()
    assert host.close()["closed"]
