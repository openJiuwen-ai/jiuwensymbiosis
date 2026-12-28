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
    cfg = REPO_ROOT / "configs" / "robots" / adapter / f"{adapter}.yaml"
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert data["adapter"] == adapter
    low_level = data["env"]["cfg"]["low_level"]
    calibration = cfg.parent / (low_level.get("camera_calib_path") or low_level["calib_path"])
    assert calibration.parent == cfg.parent / "calibration"
    assert calibration.is_file()


@pytest.mark.parametrize(("adapter", "field"), [("piper", "calib_path"), ("cruzr", "camera_calib_path")])
def test_local_config_selects_cli_calibration_without_overwriting_baseline(tmp_path, adapter, field):
    from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
    from jiuwensymbiosis.adapters.piper.config import PiperConfig
    from scripts.calibrate import calibrate_hand_eye
    from scripts.cruzr import calibrate_extrinsic

    if adapter == "piper":
        output = Path(calibrate_hand_eye._parse_args([]).out)
        config_type = PiperConfig
    else:
        output = Path(calibrate_extrinsic._parse_args([]).output)
        config_type = CruzrConfig

    directory = Path("configs/robots") / adapter
    shipped = REPO_ROOT / directory / f"{adapter}.yaml"
    data = yaml.safe_load(shipped.read_text(encoding="utf-8"))
    low_level = data["env"]["cfg"]["low_level"]
    baseline = directory / low_level[field]
    assert output == baseline.with_suffix(".local.json")
    assert Path(getattr(config_type.from_yaml(shipped), field)) == REPO_ROOT / baseline

    local = tmp_path / directory / f"{adapter}.local.yaml"
    artifact = tmp_path / output
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes((REPO_ROOT / baseline).read_bytes())
    low_level[field] = output.relative_to(directory).as_posix()
    local.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert Path(getattr(config_type.from_yaml(local), field)) == artifact


@pytest.mark.parametrize("adapter", SHIPPED)
def test_runner_registers_shipped_adapter(runner, adapter):
    assert adapter in runner._robot_session_builders()
