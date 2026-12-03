"""Backend selection and advertised capabilities stay independent of display labels."""

import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest

from jiuwensymbiosis.simulators.common.camera import PreviewSettings
from jiuwensymbiosis.simulators.common.preview_backends import (
    MODES,
    POLICY_MODES,
    RobotMode,
    installation_extra,
    preview_backend,
    required_modules,
    supported_modes,
)


def test_public_modes_have_exactly_one_factory():
    assert set(get_args(RobotMode)) == set(MODES)
    assert all(spec.module and spec.runtime for spec in MODES.values())


@pytest.mark.parametrize("platform", ["darwin", "linux"])
@pytest.mark.parametrize("mode", POLICY_MODES)
def test_native_install_hint_contains_all_required_extras(platform, mode):
    profile = preview_backend("mujoco", platform)
    assert profile.id == "mujoco" and profile.software_encoding
    assert not any(profile.features.values())
    assert installation_extra("mujoco", mode, platform) == f"mujoco,{mode}"
    assert {"mujoco", "onnxruntime"} <= set(required_modules("mujoco", mode, platform))
    assert ("bam" in required_modules("mujoco", mode, platform)) is (mode == "microduck")
    assert not {"genesis", "torch", "gs_nyx_plugin"} & set(required_modules("mujoco", mode, platform))


@pytest.mark.parametrize(
    "backend, mode",
    [("genesis", "jumper"), ("genesis", "microduck"), ("mujoco", "moz1_wheels"), ("unknown", "inspection")],
)
def test_invalid_engine_controller_combinations_fail_before_start(backend, mode):
    with pytest.raises(ValueError):
        PreviewSettings(backend=backend, robot_mode=mode)


def test_both_engines_support_inspection_without_a_policy_dependency():
    assert PreviewSettings().backend == "genesis"
    assert PreviewSettings(backend="mujoco").robot_mode == "inspection"
    assert "onnxruntime" not in required_modules("mujoco", "inspection")


def test_native_velocity_commands_do_not_require_genesis(tmp_path):
    worker = Path(__file__).resolve().parents[4] / "jiuwensymbiosis/simulators/common/worker.py"
    probe = """
import runpy, sys
from types import SimpleNamespace

sys.modules["_jiuwensymbiosis_simulators.genesis"] = None
sys.modules["jiuwensymbiosis.simulators.genesis"] = None
sys.modules["genesis"] = None
runpy.run_path(sys.argv[1])
from _jiuwensymbiosis_simulators.mujoco.jumper_runtime import JumperRuntime
from _jiuwensymbiosis_simulators.mujoco.microduck_runtime import MicroduckRuntime

jumper = JumperRuntime.__new__(JumperRuntime)
jumper.policy = SimpleNamespace(fsm=SimpleNamespace(mode="locomotion"), operators=[])
duck = MicroduckRuntime.__new__(MicroduckRuntime)
duck.policy = SimpleNamespace(sit_mode=False)
duck.rollers = False
duck.upright = lambda: True
roller_duck = MicroduckRuntime.__new__(MicroduckRuntime)
roller_duck.policy = SimpleNamespace(sit_mode=False)
roller_duck.rollers = True
roller_duck.max_linear_rate, roller_duck.max_yaw_rate = 0.6, 1.0
roller_duck.upright = lambda: True
for body, linear, yaw in ((jumper, 0.3, 0.6), (duck, 0.4, 1.5), (roller_duck, 0.6, 1.0)):
    body.data = SimpleNamespace(time=2.0)
    body.command(linear, 0, yaw, 0.25)
    assert body._command == (linear, 0, yaw) and body._command_until == 2.25
    body.data.time = 2.249
    assert body._active_pulse() == (linear, 0, yaw)
    body.data.time = 2.25
    assert body._active_pulse() == (0., 0., 0.) and body._command == (linear, 0, yaw)
    body.stop()
    assert body._command == (0., 0., 0.) and body._command_until == 0.
    for command in ((linear + 0.01, 0, 0), (0, 0, yaw + 0.01)):
        try:
            body.command(*command, 0.25)
        except ValueError as exc:
            assert str(exc) == f"Experimental base limits: translation <= {linear} m/s, yaw <= {yaw} rad/s"
        else:
            raise AssertionError(f"{type(body).__name__} accepted {command}")
for invalid in ((0.0, 0.1, 0.0), (-0.51, 0.0, 0.0)):
    try:
        roller_duck.command(*invalid, 0.25)
    except ValueError as exc:
        assert "轮滑策略仅支持前进、制动和航向指令" in str(exc)
    else:
        raise AssertionError(f"roller Microduck accepted {invalid}")
"""
    subprocess.run([sys.executable, "-I", "-c", probe, str(worker)], cwd=tmp_path, check=True, timeout=30)


def test_platform_changes_genesis_renderer_without_changing_robot_identity():
    mac = preview_backend("genesis", "darwin")
    assert mac.id == "genesis_raster" and mac.software_encoding and not any(mac.features.values())
    assert supported_modes("genesis", "darwin") == ("inspection",)
    assert "gs_nyx_plugin" not in required_modules("genesis", "inspection", "darwin")
    linux = preview_backend("genesis", "linux")
    assert linux.id == "genesis_nyx" and linux.depth and linux.truth and linux.pick
    with pytest.raises(ValueError):
        preview_backend("not-a-mode")


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_genesis_install_hint_uses_the_shared_extra(platform):
    assert installation_extra("genesis", "inspection", platform) == "genesis"


@pytest.mark.parametrize("settings", [{"scene_id": "room"}, {"camera_name": "head_cam"}])
def test_macos_genesis_restricts_preview_to_the_demo_observer(monkeypatch, settings):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert PreviewSettings().scene_id == "demo"
    with pytest.raises(ValueError, match="observer"):
        PreviewSettings(**settings)
