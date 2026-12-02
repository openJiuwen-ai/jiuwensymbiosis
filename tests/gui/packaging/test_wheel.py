"""Wheel contents and installed CLI and workbench resources."""

from __future__ import annotations

import sys
from email.parser import BytesParser
from zipfile import ZipFile

from packaging.markers import default_environment
from packaging.requirements import Requirement


def test_wheel_platform_requirements_and_contents(wheel_archive):
    with ZipFile(wheel_archive) as distribution:
        metadata_name = next(name for name in distribution.namelist() if name.endswith(".dist-info/METADATA"))
        metadata = BytesParser().parsebytes(distribution.read(metadata_name))
        extras = metadata.get_all("Provides-Extra", [])
        assert "genesis" in extras and "genesis-macos" not in extras
        requirements = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
        for platform, system, machine in (("darwin", "Darwin", "arm64"), ("linux", "Linux", "x86_64")):
            environment = {
                **default_environment(),
                "sys_platform": platform,
                "platform_system": system,
                "platform_machine": machine,
                "extra": "genesis",
            }
            selected = [req for req in requirements if req.marker is None or req.marker.evaluate(environment)]
            (torch,) = [req for req in selected if req.name == "torch"]
            (pillow,) = [req for req in selected if req.name == "pillow"]
            (sdk,) = [req for req in selected if req.name == "genesis-world"]
            assert str(pillow.specifier) == "==13.0.0"
            if platform == "linux":
                assert "2.11.0+cu130" in torch.specifier
                assert "2.11.0+cpu" not in torch.specifier and "2.11.0" not in torch.specifier
                assert sdk.extras == {"render", "usd"}
                assert {"gs-nyx", "gs-nyx-plugin"} <= {req.name for req in selected}
            else:
                assert "2.11.0" in torch.specifier and not sdk.extras
                assert {"gs-nyx", "gs-nyx-plugin"}.isdisjoint(req.name for req in selected)
        assert "jiuwensymbiosis/simulators/assets/robot_assets.py" in distribution.namelist()
        for removed in ("jumper_sim.py", "microduck_sim.py", "_robot_assets.py"):
            assert "examples/" + removed not in distribution.namelist()
        for name in distribution.namelist():
            assert not name.endswith((".onnx", ".rknn", ".so", ".pyd", ".stl", ".STL")), name
            assert "/outputs/vendor/" not in name, name


def test_installed_wheel_entries_and_workbench_resources(installed_wheel, run):
    probe = """
import importlib.metadata
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
root = Path(sys.argv[1])
user_dir = Path.cwd() / "user"
Path.home = classmethod(lambda cls: user_dir)
import examples
import jiuwensymbiosis
import jiuwensymbiosis_gui
from jiuwensymbiosis_gui.workbench import registry
for module in (examples, jiuwensymbiosis, jiuwensymbiosis_gui):
    assert Path(module.__file__).is_relative_to(root), module.__file__
gui = root / "jiuwensymbiosis_gui" / "workbench"
for filename in ("bodies.yaml", "tasks.yaml", "calibration_profiles.yaml"):
    assert (gui / "data" / filename).is_file(), filename
for filename in ("favicon.svg", "app_icon.png"):
    assert (gui / "assets" / filename).stat().st_size > 0, filename
for body in registry.list_bodies():
    config = body.config_path()
    assert config.is_relative_to(user_dir), config
    packaged = gui / "data" / "configs" / body.key / config.name
    assert config.read_bytes() == packaged.read_bytes()
dist = importlib.metadata.distribution("jiuwensymbiosis")
entry = next(e for e in dist.entry_points if e.name == sys.argv[2])
sys.argv = [entry.name, "--help"]
entry.load()()
"""
    for entry in ("jiuwensymbiosis-run", "jiuwensymbiosis-gui"):
        assert "--config" in run([sys.executable, "-I", "-c", probe, str(installed_wheel), entry])
    assert "--gui" in run(
        [sys.executable, "-m", "jiuwensymbiosis.gui", "--help"],
        environment={"PYTHONPATH": str(installed_wheel)},
    )
