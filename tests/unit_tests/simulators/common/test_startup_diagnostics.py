"""Startup evidence comes from the active SDK config, without requiring a GPU."""

import json
import logging
import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from jiuwensymbiosis.simulators.common import startup_diagnostics as diagnostics
from jiuwensymbiosis.simulators.common.preview import _WORKER


@pytest.fixture
def cache_config():
    return SimpleNamespace(
        offline_cache=True,
        offline_cache_file_path="/actual/quadrants/cache",
        offline_cache_max_size_of_files=104857600,
        offline_cache_cleaning_policy="lru",
        offline_cache_cleaning_factor=0.25,
    )


def quadrants(cfg):
    return SimpleNamespace(lang=SimpleNamespace(impl=SimpleNamespace(current_cfg=Mock(return_value=cfg))))


def test_cache_snapshot_reads_active_config_instead_of_requested_environment(cache_config, monkeypatch):
    monkeypatch.setenv("QD_OFFLINE_CACHE_MAX_SIZE_OF_FILES", "2147483647")
    monkeypatch.setenv("QD_OFFLINE_CACHE_FILE_PATH", "/requested/cache")
    sdk = quadrants(cache_config)
    result = diagnostics.quadrants_cache_config(sdk)
    sdk.lang.impl.current_cfg.assert_called_once_with()
    assert result == {"available": True, "source": "quadrants.lang.impl.current_cfg", **vars(cache_config)}
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "failure", [AttributeError("missing"), RuntimeError("not initialized"), OSError("SDK readback")]
)
def test_cache_snapshot_reports_unavailable_instead_of_inventing_values(failure):
    sdk = quadrants(None)
    sdk.lang.impl.current_cfg.side_effect = failure
    assert diagnostics.quadrants_cache_config(sdk) == {"available": False, "reason": type(failure).__name__}


def test_package_versions_reports_missing_distribution_without_importing_it(monkeypatch):
    def version(name):
        if name == "quadrants":
            raise PackageNotFoundError(name)
        return "test-version"

    monkeypatch.setattr(diagnostics, "version", version)
    assert diagnostics.package_versions() == {
        "genesis-world": "test-version",
        "quadrants": None,
        "gs-nyx": "test-version",
        "gs-nyx-plugin": "test-version",
        "torch": "test-version",
        "mujoco-core": "test-version",
        "onnxruntime": "test-version",
        "better-actuator-models": "test-version",
    }


def test_unreadable_distribution_metadata_does_not_prevent_startup(monkeypatch):
    def version(name):
        if name == "quadrants":
            raise OSError("metadata is temporarily unreadable")
        return "test-version"

    monkeypatch.setattr(diagnostics, "version", version)
    startup = diagnostics.StartupDiagnostics(logger=Mock())
    result = startup.snapshot()
    assert result["versions"]["quadrants"] is None
    assert result["versions"]["genesis-world"] == "test-version"
    assert result["state"] == "running"


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(1)])
def test_optional_diagnostics_preserve_process_interruption(error, monkeypatch):
    sdk = quadrants(None)
    sdk.lang.impl.current_cfg.side_effect = error
    with pytest.raises(type(error)):
        diagnostics.quadrants_cache_config(sdk)
    monkeypatch.setattr(diagnostics, "version", Mock(side_effect=error))
    with pytest.raises(type(error)):
        diagnostics.package_versions()


def test_worker_startup_logs_survive_genesis_sdk_warning_level(monkeypatch, caplog):
    monkeypatch.syspath_prepend(str(_WORKER.parent))
    import worker

    # The real SDK changes its own namespace's level in gs.init. Leave the
    # worker logger inherited, so placing it under genesis would hide INFO.
    monkeypatch.setattr(logging.getLogger("genesis"), "level", logging.WARNING)
    for name in ("jiuwensymbiosis", "jiuwensymbiosis.simulators", "jiuwensymbiosis.simulators.genesis"):
        monkeypatch.setattr(logging.getLogger(name), "level", logging.NOTSET)
        monkeypatch.setattr(logging.getLogger(name), "propagate", True)
    caplog.set_level(logging.INFO)
    startup = worker.StartupDiagnostics(logger=worker.logger)
    startup.finish()
    assert any(
        record.name == "jiuwensymbiosis.simulators.common.worker" and "Simulation startup summary" in record.message
        for record in caplog.records
    )


def test_phases_publish_progress_preserve_nested_timings_and_freeze_at_completion(cache_config, monkeypatch, caplog):
    versions = Mock(return_value={"genesis-world": "test-version"})
    monkeypatch.setattr(diagnostics, "package_versions", versions)
    clock = [10.0]
    updates = []
    logger = logging.getLogger("startup_diagnostics_test")
    caplog.set_level(logging.INFO, logger=logger.name)
    startup = diagnostics.StartupDiagnostics(logger=logger, publish=updates.append, clock=lambda: clock[0])
    sdk = quadrants(cache_config)
    startup.collect_runtime(sdk)
    with startup.phase("runtime_scene"):
        clock[0] += 1
        with startup.phase("scene_build"):
            assert updates[-1]["current_phase"] == "scene_build"
            clock[0] += 2
        assert updates[-1]["current_phase"] == "runtime_scene"
        clock[0] += 1
    result = startup.finish()
    assert result["state"] == "complete"
    assert result["current_phase"] is None
    assert result["phases_ms"] == {"scene_build": 2000.0, "runtime_scene": 4000.0}
    assert result["total_ms"] == 4000.0
    assert result["quadrants_cache"]["offline_cache_max_size_of_files"] == 104857600
    clock[0] += 100
    assert startup.finish() == result
    assert startup.snapshot() == result
    result["phases_ms"]["scene_build"] = -1
    assert startup.snapshot()["phases_ms"]["scene_build"] == 2000.0
    versions.assert_called_once()
    sdk.lang.impl.current_cfg.assert_called_once()
    assert "Simulation startup phase scene_build: 2000.000 ms" in caplog.text
    json.dumps(startup.snapshot(), allow_nan=False)


def test_failed_nested_phase_retains_partial_timing_and_original_exception(monkeypatch):
    monkeypatch.setattr(diagnostics, "package_versions", lambda: {})
    clock = [0.0]
    startup = diagnostics.StartupDiagnostics(logger=Mock(), clock=lambda: clock[0])
    error = RuntimeError("scene failure")
    with pytest.raises(RuntimeError) as caught, startup.phase("runtime_scene"), startup.phase("scene_build"):
        clock[0] = 3
        raise error
    assert caught.value is error
    result = startup.finish()
    assert result["state"] == "failed"
    assert result["failed_phase"] == "scene_build"
    assert result["phases_ms"] == {"scene_build": 3000.0, "runtime_scene": 3000.0}
    assert result["quadrants_cache"] == {"available": False, "reason": "not_initialized"}


@pytest.mark.parametrize("already_ready", [False, True])
def test_unscoped_failure_only_marks_an_unfinished_startup_failed(monkeypatch, already_ready):
    monkeypatch.setattr(diagnostics, "package_versions", lambda: {})
    startup = diagnostics.StartupDiagnostics(logger=Mock())
    if already_ready:
        previous = startup.finish()
    result = startup.finish(error=True)
    assert result["state"] == ("complete" if already_ready else "failed")
    assert result["failed_phase"] == (None if already_ready else "unscoped")
    if already_ready:
        assert result == previous


def test_first_rgb_and_completed_total_are_stable_without_republishing_starting(monkeypatch):
    monkeypatch.setattr(diagnostics, "package_versions", lambda: {})
    clock = [10.0]
    updates = []
    startup = diagnostics.StartupDiagnostics(logger=Mock(), publish=updates.append, clock=lambda: clock[0])
    assert startup.snapshot()["first_frame_ms"] is None
    clock[0] = 15
    startup.mark_first_frame()
    ready = startup.finish()
    assert ready["start_boundary"] == "run_preview_before_sdk_imports"
    assert ready["end_boundary"] == "first_rgb_frame_completed"
    result = startup.snapshot()
    assert result["first_frame_ms"] == 5000.0
    assert result["total_ms"] == 5000.0
    assert result["state"] == "complete"
    assert updates == []
    clock[0] = 20
    startup.mark_first_frame()
    assert startup.snapshot() == result


@pytest.mark.parametrize(
    "mode",
    ["ready", "build_failure", "quality_change", "unscoped_before_ready", "unscoped_after_ready", "delayed_frame"],
)
def test_worker_publishes_startup_evidence_without_gpu(tmp_path, mode):
    # Exercise the real worker loop in an isolated interpreter. Fake only the
    # GPU-owned resources so optional imports cannot initialize a real device.
    probe = Path(__file__).with_name("startup_diagnostics_probe.py")
    result = subprocess.run(
        [sys.executable, str(probe), str(_WORKER.parent), mode],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    state = json.loads(result.stdout)
    assert "jiuwensymbiosis.simulators.common.worker:Simulation startup summary" in result.stderr
    failed = mode in {"build_failure", "unscoped_before_ready", "unscoped_after_ready"}
    assert state["state"] == ("failed" if failed else "ready")
    startup = state["startup"]
    assert startup["state"] == ("failed" if mode in {"build_failure", "unscoped_before_ready"} else "complete")
    assert startup["failed_phase"] == {"build_failure": "scene_build", "unscoped_before_ready": "unscoped"}.get(mode)
    assert startup["quadrants_cache"]["offline_cache_max_size_of_files"] == 123456
    assert {"imports", "genesis_init", "nyx_startup", "runtime_scene", "scene_build"} <= startup["phases_ms"].keys()
    assert all(ms >= 0 for ms in startup["phases_ms"].values())
    assert "genesis-world" in startup["versions"]
