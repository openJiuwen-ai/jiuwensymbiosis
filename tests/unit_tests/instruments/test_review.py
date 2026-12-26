"""Failure paths that must work even without optional hardware dependencies."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from jiuwensymbiosis.instruments.__main__ import write_result
from jiuwensymbiosis.instruments.execution.resources import InstrumentResources
from jiuwensymbiosis.runtime import ResourceBlockedError, ResourceBusyError


@pytest.mark.parametrize("exception", [ResourceBusyError, ResourceBlockedError, OSError, KeyboardInterrupt])
def test_rollback_preserves_original_and_reports_all_failures(tmp_path, monkeypatch, exception):
    manager = InstrumentResources(tmp_path)
    original = exception("admission failed")
    real_open = Path.open
    handles = []

    def opening(path, *args, **kwargs):
        file = real_open(path, *args, **kwargs)
        if path.suffix != ".lock":
            return file
        handles.append(file)
        close = file.close

        def fail_close():
            close()
            raise OSError("close failed")

        file.close = fail_close
        return file

    real_write = manager._write

    def write(key, record):
        if key == "physical:B":
            raise original
        real_write(key, record)

    unlink = Path.unlink

    def remove(path, **kwargs):
        if path.suffix == ".json":
            raise OSError("unlink failed")
        unlink(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", opening)
        patch.setattr(Path, "unlink", remove)
        patch.setattr(manager, "_write", write)
        with pytest.raises(exception) as caught:
            manager.acquire(("physical:A", "physical:B"))
    assert caught.value is original
    assert len(handles) == 2 and all(handle.closed for handle in handles)
    notes = "\n".join(original.__notes__)
    assert "unlink failed" in notes and notes.count("close failed") == 2
    assert all(handle.name in notes for handle in handles)


@pytest.mark.parametrize("stage", ["write", "short", "flush"])
def test_machine_output_propagates_failure(stage):
    stream = Mock()
    stream.write.side_effect = len
    if stage == "short":
        stream.write.side_effect = lambda _: 1
    else:
        getattr(stream, stage).side_effect = BrokenPipeError("pipe closed")
    with pytest.raises(OSError):
        write_result({"result": "测量"}, stream)


def test_cli_machine_output_ascii_and_closed_pipe(tmp_path):
    from importlib.util import find_spec

    if find_spec("jsonschema") is None:
        pytest.skip("direct config needs jsonschema")
    root = Path(__file__).resolve().parents[3]
    source = root / "configs/instruments/direct.example.yaml"
    path = tmp_path / "cli.yaml"
    path.write_text(source.read_text().replace("synthetic-meter-001", "测试仪器"))
    command = [sys.executable, "-m", "jiuwensymbiosis.instruments", "--config", str(path)]
    run = subprocess.run(
        command, capture_output=True, env={**os.environ, "PYTHONIOENCODING": "ascii"}, timeout=20, check=True
    )
    assert "physical:测试仪器" in json.loads(run.stdout.decode("ascii"))["resources"]
    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, "wb") as output:
        run = subprocess.run(command, stdout=output, stderr=subprocess.PIPE, timeout=20)
    assert run.returncode != 0 and b"BrokenPipeError" in run.stderr


def test_migration_preflights_entire_batch(tmp_path):
    manager = InstrumentResources(tmp_path)
    old = manager.directory
    for key in ("physical:fixture", "serial:/fake"):
        path = old / manager._path(key, ".json").name
        path.write_text(json.dumps({"resource": key, "operation_id": "old"}))
    first, second = sorted(old.glob("*.json"))
    conflict = tmp_path / second.name
    conflict.write_text(json.dumps({**json.loads(second.read_text()), "operation_id": "robot"}))
    with pytest.raises(ResourceBlockedError, match=second.name):
        InstrumentResources(tmp_path)
    assert first.exists() and second.exists() and not (tmp_path / first.name).exists()
    assert json.loads(conflict.read_text())["operation_id"] == "robot"


def test_corrupt_private_record_reports_filename(tmp_path):
    path = InstrumentResources(tmp_path).directory / "unreadable.json"
    path.write_text("{")
    with pytest.raises(ResourceBlockedError, match=path.name):
        InstrumentResources(tmp_path)


def test_batch_migration_retry_after_second_write_fails(tmp_path, monkeypatch):
    manager = InstrumentResources(tmp_path)
    for key in ("physical:fixture", "serial:/fake"):
        source = manager.directory / manager._path(key, ".json").name
        source.write_text(json.dumps({"resource": key, "operation_id": "old"}))
    sources = sorted(manager.directory.glob("*.json"))
    original = InstrumentResources._write

    def interrupted(self, key, record):
        if self._path(key, ".json").name == sources[1].name:
            raise OSError("full disk")
        original(self, key, record)

    with monkeypatch.context() as patch:
        patch.setattr(InstrumentResources, "_write", interrupted)
        with pytest.raises(ResourceBlockedError, match=sources[1].name):
            InstrumentResources(tmp_path)
    assert all(path.exists() for path in sources)
    recovered = InstrumentResources(tmp_path)
    assert {r["resource"] for r in recovered.records()} == {"physical:fixture", "serial:/fake"}
    assert not any(path.exists() for path in sources)


def test_successful_execution_does_not_swallow_output_failure(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from jiuwensymbiosis.instruments import __main__ as cli
    from jiuwensymbiosis.instruments import api

    executor = MagicMock()
    executor.return_value.__enter__.return_value.wait_for_job.return_value = {"phase": "succeeded"}
    monkeypatch.setattr(api, "InstrumentExecutor", executor)
    steps = tmp_path / "steps.json"
    steps.write_text('[{"op":"fixture"}]')
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "instruments",
            "--config",
            "offline",
            "--workspace",
            str(tmp_path),
            "--request-id",
            "one",
            "--execute",
            str(steps),
        ],
    )
    stream = Mock()
    stream.write.side_effect = BrokenPipeError("no reader")
    with pytest.raises(BrokenPipeError):
        cli._run(stream)
    executor.return_value.__enter__.return_value.submit_actions.assert_called_once()


@pytest.mark.parametrize("entry", [["-m", "jiuwensymbiosis.instruments"], ["examples/instruments/run_instrument.py"]])
def test_failed_plan_returns_nonzero_and_one_json_line(tmp_path, entry):
    pytest.importorskip("jsonschema")
    root = Path(__file__).resolve().parents[3]
    steps = tmp_path / "steps.json"
    steps.write_text('[{"op":"not_authorized"}]')
    command = [
        sys.executable,
        *entry,
        "--config",
        "configs/instruments/direct.example.yaml",
        "--execute",
        str(steps),
        "--workspace",
        str(tmp_path),
        "--request-id",
        "denied",
    ]
    result = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        timeout=20,
        env={**os.environ, "PYTHONPATH": str(root), "JIUWENSYMBIOSIS_RUNTIME_DIR": str(tmp_path / "locks")},
    )
    assert result.returncode == 1
    assert len(result.stdout.splitlines()) == 1
    assert json.loads(result.stdout)["result"]["error_type"] == "PermissionError"
    assert not list((tmp_path / "locks").glob("*.json"))
