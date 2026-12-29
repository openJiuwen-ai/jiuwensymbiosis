"""Local USD packages are immutable and resolvable without a registry service."""

import json
import shutil

import pytest

from jiuwensymbiosis.simulators.assets import AssetError, generated
from jiuwensymbiosis.simulators.assets.__main__ import main
from jiuwensymbiosis.simulators.common.scene_catalog import resolve_scene


@pytest.fixture
def package(tmp_path, monkeypatch):
    monkeypatch.setenv("JIUWENSYMBIOSIS_SIMULATOR_HOME", str(tmp_path / "home"))
    source = tmp_path / "input"
    source.mkdir()
    (source / "room.usda").write_text("#usda 1.0\n( subLayers = [@part.usda@] )\n")
    (source / "part.usda").write_text('#usda 1.0\ndef Xform "Room" {}\n')
    return source


def test_registration_is_idempotent_and_independent_of_source(package, capsys):
    pytest.importorskip("pxr.Usd")
    args = ["register-scene", "--entry", "room.usda", "--title", "Room", "--source", str(package)]
    assert main(args) == 0
    scene = json.loads(capsys.readouterr().out)["scene_id"]
    assert generated.register_scene(package, "room.usda", "Duplicate") == scene
    shutil.rmtree(package)
    assert [item["id"] for item in generated.catalog()] == [scene]
    entry = resolve_scene(scene, "genesis").preview_path
    assert main(["show", scene]) == 0
    assert json.loads(capsys.readouterr().out)["paths"]["source"] == str(entry)
    from pxr import Usd

    stage = Usd.Stage.Open(str(entry))
    assert stage.GetPrimAtPath("/Room")
    with pytest.raises(AssetError):
        resolve_scene(scene, "mujoco")
    (entry.parent / "part.usda").write_text("tampered")
    with pytest.raises(AssetError, match="依赖已改变"):
        resolve_scene(scene, "genesis")


@pytest.mark.parametrize("entry", ["../room.usda", "/room.usda", "missing.usda", "a/./room.usda", "room.txt"])
def test_bad_entry_never_publishes(package, entry):
    with pytest.raises(AssetError):
        generated.register_scene(package, entry, "Room")
    assert not generated.catalog()


def test_reject_external_link(package):
    (package / "external").symlink_to(package.parent, target_is_directory=True)
    with pytest.raises(AssetError, match="符号链接"):
        generated.register_scene(package, "room.usda", "Room")
    assert not generated.catalog()


@pytest.mark.parametrize("external", [False, True])
def test_missing_or_external_dependency_never_publishes(package, external):
    pytest.importorskip("pxr.Usd")
    ref = package.parent / "other.usda"
    if external:
        shutil.copyfile(package / "part.usda", ref)
    (package / "room.usda").write_text(f"#usda 1.0\n( subLayers = [@{ref}@] )\n")
    with pytest.raises(AssetError):
        generated.register_scene(package, "room.usda", "Room")
    assert not list(generated.directory().iterdir())
