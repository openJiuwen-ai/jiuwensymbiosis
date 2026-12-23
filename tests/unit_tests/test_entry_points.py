# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The task runner can build a session for every shipped adapter.

SO-101 once shipped without a runner entry, so this pins the runner's adapter
registry to the set of adapters that actually ship a default config. The
workbench's corresponding list is covered by its own GUI suite.
"""

from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO_ROOT = Path(__file__).resolve().parents[2]
SHIPPED = ("piper", "so101", "cruzr")


def test_pinned_install_covers_core_and_full_direct_dependencies():
    """The quick start installs the project with --no-deps after this file."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    pins = {}
    for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        requirement = Requirement(line)
        (pin,) = requirement.specifier
        assert pin.operator == "==" and "*" not in pin.version
        pins[canonicalize_name(requirement.name)] = pin.version
    for spec in project["dependencies"] + project["optional-dependencies"]["full"]:
        dependency = Requirement(spec)
        assert pins[canonicalize_name(dependency.name)] in dependency.specifier, spec


@pytest.fixture(scope="module")
def runner():
    """``examples/run_task.py`` loaded as a module (it is normally run via runpy)."""
    spec = importlib.util.spec_from_file_location("_run_task", REPO_ROOT / "examples" / "run_task.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("adapter", SHIPPED)
def test_shipped_adapter_has_a_default_config(adapter):
    cfg = REPO_ROOT / "configs" / adapter / f"{adapter}.yaml"
    assert yaml.safe_load(cfg.read_text(encoding="utf-8"))["adapter"] == adapter


@pytest.mark.parametrize("adapter", SHIPPED)
def test_runner_registers_shipped_adapter(runner, adapter):
    assert adapter in runner._robot_session_builders()
