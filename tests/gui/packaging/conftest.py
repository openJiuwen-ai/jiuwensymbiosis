"""Build one isolated distribution and reuse its installation for packaging checks."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest


def _run(args, *, cwd, environment=None):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("JIUWENSYMBIOSIS_SIMULATOR_HOME", None)
    env.update(environment or {})
    result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture(scope="session")
def wheel_archive(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("wheel-build")
    repo = Path(__file__).resolve().parents[3]
    source = tmp_path / "source"
    source.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE", "Open_Source_Software_Notice.txt"):
        shutil.copy2(repo / name, source / name)
    for name in ("jiuwensymbiosis", "jiuwensymbiosis_gui", "examples", "scripts"):
        shutil.copytree(repo / name, source / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--no-index",
            "--wheel-dir",
            str(tmp_path / "dist"),
            str(source),
        ],
        cwd=tmp_path,
    )
    (wheel,) = (tmp_path / "dist").glob("*.whl")
    # Clear the copied checkout before any probe can resolve package data from it.
    shutil.rmtree(source)
    return wheel


@pytest.fixture(scope="session")
def installed_wheel(wheel_archive, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("wheel-install")
    installed = tmp_path / "installed"
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--ignore-installed",
            "--target",
            str(installed),
            str(wheel_archive),
        ],
        cwd=tmp_path,
    )
    return installed


@pytest.fixture
def run(tmp_path):
    return partial(_run, cwd=tmp_path)
