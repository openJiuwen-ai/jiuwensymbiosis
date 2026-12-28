# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The benchmark only reports timings for complete, equivalent offline tasks."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from jiuwensymbiosis.agent.abstractions import CORE_BACKEND, ModelClientConfig
from scripts import benchmark_agent_core as benchmark


def test_offline_provider_defaults_to_no_credentials_or_endpoint():
    from jiuwensymbiosis.agent.mock_model import MockModelClient

    # As in _measure, the offline client must be registered before constructing its config.
    config = ModelClientConfig(client_provider=MockModelClient.__client_name__)
    assert config.api_key == ""
    assert config.api_base == ""


def test_current_backend_runs_in_a_fresh_process(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SYMBIOSIS_CORE_BACKEND", "invalid-in-parent")
    output = tmp_path / "results" / "report.json"
    benchmark.main(["--backend", CORE_BACKEND, "--iterations", "2", "--warmup", "1", "--output", str(output)])
    assert os.environ["SYMBIOSIS_CORE_BACKEND"] == "invalid-in-parent"
    data = output.read_text()
    assert capsys.readouterr().out == data
    report = json.loads(data)
    assert list(report["backends"]) == [CORE_BACKEND]
    result = report["backends"][CORE_BACKEND]
    assert result["interpreter"] == sys.executable
    assert bool(result["native_extension"]) == (CORE_BACKEND == "rust")
    assert Path(result["symbiosis_path"]).resolve().parents[1] == Path(__file__).resolve().parents[3]
    assert result["model_turns_per_task"] == 3
    assert result["tool_moves_per_task"] == [[200, 0, 100], [200, 0, 200]]
    assert len(result["samples_ms"]) == 2
    assert len(result["warmup_ms"]) == 1
    assert result["peak_rss_kib"] > 0


@pytest.mark.parametrize(
    "response,moves,turns",
    [
        ({"output": "failed"}, benchmark._TARGETS, 3),
        ({"output": "done", "ok": False}, benchmark._TARGETS, 3),
        ({"output": "done", "result_type": "stopped"}, benchmark._TARGETS, 3),
        ({"output": "done"}, [], 3),
        ({"output": "done"}, benchmark._TARGETS[::-1], 3),
        ({"output": "done"}, benchmark._TARGETS, 4),
    ],
)
def test_refuse_failed_or_different_workloads(response, moves, turns):
    with pytest.raises(RuntimeError, match="Invalid benchmark task"):
        benchmark._validate_task(response, moves, turns)


def test_first_run_and_warmup_do_not_affect_percentiles():
    samples = list(range(20, 0, -1))
    result = benchmark._latencies([400, 200, *samples], warmup=1)
    assert result["samples_ms"] == samples
    assert result["p50_ms"] == 10.5
    assert result["p95_ms"] == 19


def test_compare_uses_selected_interpreters_and_isolated_backend_env(tmp_path, monkeypatch, capsys):
    def worker(cmd, *, cwd, env, **kwargs):
        backend = env["SYMBIOSIS_CORE_BACKEND"]
        assert cmd[0] == tmp_path / backend
        assert str(Path("wheel").resolve()) in env["PYTHONPATH"].split(os.pathsep)
        sample = 4 if backend == "python" else 2
        result = {"cold_start_ms": sample, "peak_rss_kib": sample, **benchmark._latencies([sample, sample], 0)}
        (Path(cwd) / "result.json").write_text(json.dumps(result))
        return SimpleNamespace(returncode=0)

    monkeypatch.setenv("PYTHONPATH", "wheel")
    monkeypatch.setattr(subprocess, "run", worker)
    benchmark.main(["--python-bin", str(tmp_path / "python"), "--rust-bin", str(tmp_path / "rust")])
    assert json.loads(capsys.readouterr().out)["rust_over_python"]["p50_ms"] == 0.5


@pytest.mark.parametrize("failure", ["benchmark failed", "benchmark exceeded", "Missing benchmark metric"])
def test_worker_failure_does_not_write_comparison(tmp_path, monkeypatch, capsys, failure):
    def worker(cmd, *, cwd, timeout, **kwargs):
        if failure == "benchmark exceeded":
            raise subprocess.TimeoutExpired(cmd, timeout)
        if failure == "benchmark failed":
            return SimpleNamespace(returncode=1)
        (Path(cwd) / "result.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    output = tmp_path / "failed.json"
    monkeypatch.setattr(subprocess, "run", worker)
    with pytest.raises(RuntimeError, match=failure):
        benchmark.main(["--output", str(output)])
    assert capsys.readouterr().out == ""
    assert not output.exists()
