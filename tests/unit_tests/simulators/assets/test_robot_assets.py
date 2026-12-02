"""Registration and scanner behavior for Jumper and Microduck model packages."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from jiuwensymbiosis.simulators.assets import AssetError, AssetLibrary, build_index, load_config
from jiuwensymbiosis.simulators.assets.config import RootSpec
from jiuwensymbiosis.simulators.assets.robot_assets import register_robot
from jiuwensymbiosis.simulators.assets.scanners import scan_root
from jiuwensymbiosis.simulators.common.camera import PreviewSettings


def jumper_checkout(root):
    for name in (
        "assets/jumper/jumper.xml",
        "assets/jumper/motor/motor_config.yaml",
        "out/bundle_example/jumper/bundle.json",
    ):
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("fixture")
    return root


def test_registration_is_idempotent_and_resolves_original_files(tmp_path):
    source = jumper_checkout(tmp_path / "upstream")
    home = tmp_path / "home"
    result = register_robot("jumper", source, home)
    assert register_robot("jumper", source, home) == result
    config = load_config(Path(result["config"]))
    assert len(config.spec.roots) == 1
    resolved = AssetLibrary(config.index).resolve(result["scene_id"])
    assert resolved.asset.preview_mode == "jumper"
    assert resolved.preview_path == source / "assets/jumper/jumper.xml"
    assert resolved.paths["policy_bundle"] == source / "out/bundle_example/jumper/bundle.json"
    assert PreviewSettings(scene_id=result["scene_id"], backend="mujoco", robot_mode="jumper").robot_id == ""
    with pytest.raises(ValueError, match="elsewhere"):
        register_robot("jumper", jumper_checkout(tmp_path / "other"), home)
    assert load_config(Path(result["config"])).roots["jumper"] == source


def test_scan_refuses_missing_and_escaping_assets(tmp_path):
    spec = RootSpec(id="jumper", scanner="jumper", path=str(tmp_path))
    with pytest.raises(AssetError, match="缺失"):
        scan_root(spec, tmp_path)
    source = jumper_checkout(tmp_path)
    model = source / "assets/jumper/jumper.xml"
    model.unlink()
    model.symlink_to(Path(__file__).resolve())
    with pytest.raises(AssetError, match="离开根目录"):
        scan_root(spec, source)


def test_asset_cli_registers_without_examples_or_optional_sdks(tmp_path):
    source = jumper_checkout(tmp_path / "upstream")
    home = tmp_path / "home"
    from jiuwensymbiosis.simulators import assets

    directory = Path(assets.__file__).resolve().parent
    result = subprocess.run(
        [sys.executable, str(directory), "register-robot", "jumper", "--source", str(source), "--home", str(home)],
        capture_output=True,
        text=True,
        check=True,
    )
    entry = json.loads(result.stdout)
    assert entry["backend"] == "mujoco" and entry["robot_mode"] == "jumper"
    config = load_config(entry["config"])
    assert AssetLibrary(config.index).resolve(entry["scene_id"]).preview_path == source / "assets/jumper/jumper.xml"


def test_asset_cli_fetch_flag_downloads_before_registration(tmp_path, monkeypatch, capsys):
    from jiuwensymbiosis.simulators.assets import __main__ as cli

    source = tmp_path / "download"
    calls = []

    def fetch(body, destination):
        calls.append((body, destination))
        jumper_checkout(destination)

    monkeypatch.setattr(cli, "fetch_assets", fetch)
    assert (
        cli.main(["register-robot", "jumper", "--fetch", "--source", str(source), "--home", str(tmp_path / "home")])
        == 0
    )
    assert calls == [("jumper", source)]
    assert json.loads(capsys.readouterr().out)["robot_mode"] == "jumper"


def test_asset_cli_never_overwrites_an_existing_fetch_destination(tmp_path, capsys):
    from jiuwensymbiosis.simulators.assets import __main__ as cli

    source = jumper_checkout(tmp_path / "existing")
    home = tmp_path / "home"
    assert cli.main(["register-robot", "jumper", "--fetch", "--source", str(source), "--home", str(home)]) == 1
    assert "already exists" in json.loads(capsys.readouterr().err)["error"]
    assert (source / "out/bundle_example/jumper/bundle.json").read_text() == "fixture"
    assert not home.exists()


def test_fetch_requires_git_before_creating_directories(tmp_path, monkeypatch):
    from jiuwensymbiosis.simulators.assets import robot_assets

    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: None)
    destination = tmp_path / "missing-parent" / "robot"
    with pytest.raises(AssetError, match="Git executable"):
        robot_assets.fetch_assets("jumper", destination)
    assert not destination.parent.exists()


def test_fetch_uses_resolved_git_and_verifies_downloaded_bundle(tmp_path, monkeypatch):
    from jiuwensymbiosis.simulators.assets import robot_assets

    executable = str(tmp_path / "bin" / "git")
    revision = robot_assets.REVISIONS["jumper"][1]
    model = b"downloaded-model"
    rel = "tasks/jumper/dance_waist/out/example/actor.onnx"
    digest = hashlib.sha256(model).hexdigest()
    monkeypatch.setattr(robot_assets, "jumper_export_files", lambda: [("dance_waist", "actor.onnx", rel, digest)])
    manifest = json.dumps({"files": {"model.onnx": {"sha256": hashlib.sha256(model).hexdigest()}}}).encode()
    commands = []

    def run(command, **kwargs):
        assert command[0] == executable
        commands.append(command)
        if command[1] == "init":
            bundle = Path(command[2]) / "out" / "bundle_example" / "jumper"
            bundle.mkdir(parents=True)
            (bundle / "bundle.json").write_bytes(manifest)
            (bundle / "model.onnx").write_bytes(model)
            export = Path(command[2]) / rel
            export.parent.mkdir(parents=True)
            export.write_bytes(model)

    def head(command, **kwargs):
        assert command[0] == executable and command[-2:] == ["rev-parse", "HEAD"]
        return revision + "\n"

    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: executable)
    monkeypatch.setattr(robot_assets.subprocess, "run", run)
    monkeypatch.setattr(robot_assets.subprocess, "check_output", head)
    monkeypatch.setattr(robot_assets, "JUMPER_MANIFEST", hashlib.sha256(manifest).hexdigest())
    destination = tmp_path / "robot"
    robot_assets.fetch_assets("jumper", destination)
    assert len(commands) == 5 and commands[3][-1] == revision
    assert (destination / "out" / "bundle_example" / "jumper" / "model.onnx").read_bytes() == model
    assert (destination / rel).read_bytes() == model


MODEL_DIR = "src/mjlab_microduck/robot/microduck"


def microduck_checkout(root):
    for name in (f"{MODEL_DIR}/robot_walk.xml", f"{MODEL_DIR}/scene_walk.xml", "LICENSE", "LICENSE-MODELS.md"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    return root


def test_microduck_is_indexed_without_enabling_control_or_preview(tmp_path):
    root = microduck_checkout(tmp_path / "upstream")
    config = tmp_path / "assets.yaml"
    index = tmp_path / "assets.sqlite"
    config.write_text(
        yaml.safe_dump({"index": str(index), "roots": [{"id": "duck", "path": str(root), "scanner": "microduck"}]})
    )
    build_index(load_config(config))
    library = AssetLibrary(index)
    page = library.search(query="Microduck", kind="robot")
    assert page.total == 1
    asset = page.items[0]
    assert asset.id == f"library://duck/{MODEL_DIR}/robot_walk"
    assert asset.preview_mode is None
    resolved = library.resolve(asset.id)
    assert resolved.paths["source"] == root / MODEL_DIR / "robot_walk.xml"
    assert resolved.paths["model_license"] == root / "LICENSE-MODELS.md"
    # Stale source files must fail at resolution rather than reaching a loader.
    resolved.paths["source"].write_text("changed")
    with pytest.raises(AssetError, match="已变化"):
        library.resolve(asset.id)


def test_microduck_refuses_incomplete_or_escaping_checkout(tmp_path):
    root = microduck_checkout(tmp_path / "upstream")
    spec = RootSpec(id="duck", path=str(root), scanner="microduck")
    license_file = root / "LICENSE-MODELS.md"
    license_file.unlink()
    with pytest.raises(AssetError, match="缺失"):
        scan_root(spec, root)
    license_file.symlink_to(Path(__file__).resolve())
    with pytest.raises(AssetError, match="离开根目录"):
        scan_root(spec, root)


def test_microduck_policy_registration_admits_only_complete_bundle(tmp_path):
    root = microduck_checkout(tmp_path / "upstream")
    home = tmp_path / "home"
    with pytest.raises(ValueError, match="下载官方"):
        register_robot("microduck", root, home)
    weight = root / "policies/velstand.onnx"
    weight.parent.mkdir()
    weight.write_text("fixture")
    with pytest.raises(AssetError, match="配套文件缺失"):
        register_robot("microduck", root, home)
    for name in ("policies/manifest.json", "scripts/infer_policy.py", f"{MODEL_DIR}/scene.xml"):
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("fixture")
    result = register_robot("microduck", root, home)
    assert register_robot("microduck", root, home) == result
    config = load_config(result["config"])
    library = AssetLibrary(config.index)
    resolved = library.resolve(result["scene_id"])
    assert resolved.asset.preview_mode == "microduck"
    assert resolved.paths["walking_policy"] == weight
    assert result["robot_mode"] == "microduck"
    assert len(config.spec.roots) == 1


def test_complete_download_is_verified_before_publication_and_preserves_existing_files(tmp_path, monkeypatch):
    from hashlib import sha256

    from jiuwensymbiosis.simulators.assets import robot_assets

    root = microduck_checkout(tmp_path / "upstream")
    (root / MODEL_DIR / "scene.xml").touch()
    upstream = tmp_path / "factory.onnx"
    upstream.write_bytes(b"factory")
    digest = sha256(upstream.read_bytes()).hexdigest()
    names = ("policies/one.onnx", "policies/two.onnx")
    sources = [(name, upstream.as_uri(), digest) for name in names]
    monkeypatch.setattr(robot_assets, "_policy_sources", lambda _: sources)

    sources[1] = (names[1], upstream.as_uri(), "0" * 64)
    with pytest.raises(AssetError, match="SHA256"):
        robot_assets.complete_policies("microduck", root)
    assert not any((root / name).exists() for name in names)

    sources[1] = (names[1], upstream.as_uri(), digest)
    robot_assets.complete_policies("microduck", root)
    upstream.unlink()
    robot_assets.complete_policies("microduck", root)
    assert all((root / name).read_bytes() == b"factory" for name in names)
    (root / names[0]).write_bytes(b"locally changed")
    with pytest.raises(AssetError, match="SHA256"):
        robot_assets.complete_policies("microduck", root)
    assert (root / names[0]).read_bytes() == b"locally changed"
