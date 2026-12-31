"""Unit tests for simulation environment preflight, Galbot One Golf, and profile provisioning."""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import subprocess
import sys
import types
import urllib.error
from pathlib import Path

import pytest

from jiuwensymbiosis.simulators.assets import (
    AssetError,
    AssetLibrary,
    AssetProvisioner,
    check_environment,
    import_local_asset,
    inspect_profiles,
    install_profile,
    load_config,
    load_storage_dir,
    preflight,
    probe_asset,
    profiles,
    robot_assets,
    save_storage_dir,
)
from jiuwensymbiosis.simulators.assets import (
    __main__ as assets_cli,
)
from jiuwensymbiosis.simulators.assets.config import RootSpec
from jiuwensymbiosis.simulators.assets.scanners import scan_root


def _make_galbot_checkout(root: Path) -> Path:
    (root / "urdf/meshes/collision").mkdir(parents=True, exist_ok=True)
    (root / "LICENSE").write_text("Apache License 2.0", encoding="utf-8")
    (root / "urdf/meshes/collision/base.stl").write_bytes(b"solid base\nendsolid base\n")
    (root / "urdf/galbot_one_golf.urdf").write_text(
        '<robot name="galbot"><link name="base_link">'
        '<collision><geometry><mesh filename="meshes/collision/base.stl"/></geometry></collision>'
        "</link></robot>",
        encoding="utf-8",
    )
    return root


def _make_moz1_root(root: Path, *, with_urdf: bool = True) -> Path:
    moz = root / "moz1"
    moz.mkdir(parents=True, exist_ok=True)
    (moz / "config.yaml").write_text("asset_path: moz1.usda\n", encoding="utf-8")
    (moz / "moz1.usda").write_text("#usda 1.0\n", encoding="utf-8")
    if with_urdf:
        urdf_dir = moz / "urdf"
        (urdf_dir / "meshes").mkdir(parents=True, exist_ok=True)
        (urdf_dir / "meshes/base.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
        (urdf_dir / "moz1.urdf").write_text(
            '<robot name="moz1"><link name="base_link">'
            '<visual><geometry><mesh filename="meshes/base.obj"/></geometry></visual>'
            "</link></robot>",
            encoding="utf-8",
        )
        (urdf_dir / "export_manifest.json").write_text(
            json.dumps({"source": "../moz1.usda", "urdf": "moz1.urdf", "file_meshes_are_zup": True}),
            encoding="utf-8",
        )
    return root


def _make_interioragent_root(root: Path) -> Path:
    scene = root / "kujiale_0065"
    scene.mkdir(parents=True, exist_ok=True)
    (scene / "kujiale_0065.usda").write_text("#usda 1.0\n", encoding="utf-8")
    return root


def test_galbot_one_golf_scan_register_and_fetch(tmp_path, monkeypatch):
    source = _make_galbot_checkout(tmp_path / "galbot_src")
    home = tmp_path / "home"
    reg = robot_assets.register_robot("galbot_one_golf", source, home)
    assert reg["backend"] == "genesis"
    assert reg["robot_mode"] == "inspection"
    assert reg["scene_id"] == "library://galbot_one_golf/urdf/galbot_one_golf"

    cfg = load_config(reg["config"])
    lib = AssetLibrary(cfg.index)
    resolved = lib.resolve(reg["scene_id"])
    assert resolved.asset.preview_mode == "urdf"
    assert resolved.asset.options["file_meshes_are_zup"] is False
    assert resolved.preview_path == source / "urdf/galbot_one_golf.urdf"
    report = probe_asset(lib, reg["scene_id"])
    assert report["urdf"]["genesis_urdf"]["dependencies"] == ["urdf/meshes/collision/base.stl"]

    # Missing LICENSE must fail scan.
    (source / "LICENSE").unlink()
    with pytest.raises(AssetError, match="Galbot One Golf 资产缺失"):
        scan_root(RootSpec(id="galbot_one_golf", path=str(source), scanner="galbot_one_golf"), source)


def test_galbot_fetch_uses_pinned_revision_and_verifies_digests(tmp_path, monkeypatch):
    from jiuwensymbiosis.simulators.assets import downloads

    executable = str(tmp_path / "bin" / "git")
    revision = robot_assets.REVISIONS["galbot_one_golf"][1]
    fixture = _make_galbot_checkout(tmp_path / "template")
    digests = {
        rel: hashlib.sha256((fixture / rel).read_bytes()).hexdigest()
        for rel in ("LICENSE", "urdf/galbot_one_golf.urdf")
    }
    commands = []

    def fake_run_download(command, **kwargs):
        commands.append(command)
        if command[1] == "init":
            _make_galbot_checkout(Path(command[2]))
        if command[-2:] == ["rev-parse", "HEAD"]:
            return revision + "\n"
        return ""

    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: executable)
    monkeypatch.setattr(downloads, "run_download", fake_run_download)
    monkeypatch.setattr(robot_assets, "GALBOT_ONE_GOLF_DIGESTS", digests)

    dest = tmp_path / "fetched"
    robot_assets.fetch_assets("galbot_one_golf", dest)
    assert len(commands) == 6
    assert commands[3][-1] == revision
    assert (dest / "urdf/galbot_one_golf.urdf").is_file()


def test_preflight_reports_commands(monkeypatch):
    monkeypatch.setattr(
        preflight,
        "_probe_nvidia_gpu",
        lambda: preflight.GpuInfo(available=True, name="RTX 5090", driver_version="595.0", memory="24 GiB"),
    )
    monkeypatch.delenv("JIUWEN_GENESIS_PYTHON", raising=False)
    monkeypatch.setenv("JIUWEN_MUJOCO_PYTHON", "/missing/test/interpreter")
    monkeypatch.setattr(preflight, "_dist_version", lambda name: {"usd-core": "25.11", "lerobot": "0.7.1"}.get(name))
    monkeypatch.setattr(preflight, "_has_module", lambda name: False)
    monkeypatch.setattr(preflight, "_check_git_lfs", lambda: False)
    monkeypatch.setattr(preflight.sys, "platform", "linux")

    # Other simulator tests may already have loaded these SDKs during collection.
    for module in ("genesis", "gs_nyx", "gs_nyx_plugin", "cv2"):
        monkeypatch.setitem(sys.modules, module, None)

    report = check_environment()
    assert report.profiles["mujoco_lite"].status == "missing_deps"
    assert not report.profiles["mujoco_lite"].install_commands
    assert "/missing/test/interpreter" in report.profiles["mujoco_lite"].summary
    assert report.profiles["genesis_nyx"].status == "missing_deps"
    assert ".[gui,genesis]" in report.profiles["genesis_nyx"].install_commands[0]
    assert any("lerobot" in w for w in report.profiles["genesis_nyx"].warnings)
    assert any("huggingface-hub" in w for w in report.profiles["genesis_nyx"].warnings)


def test_preflight_does_not_import_heavy_sdks():
    # Pytest collection can already have imported cv2 in the parent process.
    probe = """
import sys
from jiuwensymbiosis.simulators.assets import check_environment

check_environment()
loaded = {"genesis", "gs_nyx", "gs_nyx_plugin", "torch", "cv2"} & sys.modules.keys()
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", probe], check=True, timeout=30)


def test_preflight_marks_genesis_unsupported_on_macos(monkeypatch):
    monkeypatch.setattr(preflight.sys, "platform", "darwin")
    monkeypatch.setattr(preflight, "_probe_nvidia_gpu", lambda: preflight.GpuInfo(available=False))
    monkeypatch.delenv("JIUWEN_GENESIS_PYTHON", raising=False)
    monkeypatch.setenv("JIUWEN_MUJOCO_PYTHON", "/missing/test/interpreter")
    monkeypatch.setattr(preflight, "_dist_version", lambda name: None)
    report = check_environment()
    assert report.profiles["genesis_nyx"].status == "unsupported_platform"
    assert report.profiles["genesis_nyx"].platform_supported is False
    assert report.profiles["genesis_nyx"].install_commands == []
    assert report.profiles["mujoco_lite"].platform_supported is True

    monkeypatch.setattr(preflight.platform, "machine", lambda: "arm64")
    demo_report = preflight._check_genesis_profile(
        preflight.GpuInfo(available=False), hf_available=True, git_lfs_available=True, demo=True
    )
    assert demo_report.platform_supported is True
    assert demo_report.status == "missing_deps"
    assert len(demo_report.install_commands) == 1
    assert ".[gui,genesis]" in demo_report.install_commands[0]
    assert "--extra-index-url" not in demo_report.install_commands[0]


def test_storage_dir_preference_persists_and_rejects_relative(tmp_path):
    pref = tmp_path / "prefs.json"
    with pytest.raises(AssetError, match="绝对路径"):
        save_storage_dir("relative/path", pref)
    chosen = tmp_path / "my-sim-assets"
    saved = save_storage_dir(chosen, pref)
    assert saved == chosen.resolve()
    assert load_storage_dir(pref) == chosen.resolve()


def test_classify_error_identifies_network_failures():
    msg, is_net = profiles.classify_error(urllib.error.URLError("timed out"), source="GitHub")
    assert is_net is True
    assert "网络原因" in msg
    assert "GitHub" in msg

    cmd_err = subprocess.CalledProcessError(
        128, ["git", "fetch", "origin"], stderr="fatal: Could not resolve host: github.com"
    )
    msg2, is_net2 = profiles.classify_error(cmd_err)
    assert is_net2 is True
    assert "网络原因" in msg2

    msg3, is_net3 = profiles.classify_error(AssetError("缺少 URDF 文件"))
    assert is_net3 is False
    assert msg3 == "缺少 URDF 文件"


def test_import_local_moz1_normalizes_paths_and_requires_urdf(tmp_path):
    home = tmp_path / "home"
    no_urdf = _make_moz1_root(tmp_path / "no_urdf", with_urdf=False)
    with pytest.raises(AssetError, match="URDF"):
        import_local_asset("moz1", no_urdf, home=home)

    # Accept parent SpiritAIAssets/ containing Robots/moz1/
    spirit_parent = tmp_path / "SpiritAIAssets"
    _make_moz1_root(spirit_parent / "Robots", with_urdf=True)
    res = import_local_asset("moz1", spirit_parent, home=home)
    assert res["robot_mode"] == "moz1_wheels"
    assert res["path"] == str((spirit_parent / "Robots").resolve())

    # Accept direct moz1/ folder too (idempotent replacement)
    res2 = import_local_asset("moz1", spirit_parent / "Robots/moz1", home=home)
    assert res2["scene_id"] == res["scene_id"]


def test_fetch_interioragent_downloads_full_official_dataset(tmp_path, monkeypatch):
    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        _make_interioragent_root(Path(kwargs["local_dir"]))
        return kwargs["local_dir"]

    fake_hf = types.SimpleNamespace(snapshot_download=fake_snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    dest = tmp_path / "storage" / "InteriorAgent"
    out = profiles.fetch_interioragent(dest)
    assert out == dest
    assert len(calls) == 1
    assert calls[0]["repo_id"] == profiles.INTERIORAGENT_REPO_ID
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["revision"] == profiles.INTERIORAGENT_REVISION
    assert "allow_patterns" not in calls[0]
    assert (dest / "kujiale_0065/kujiale_0065.usda").is_file()


def test_install_profile_genesis_and_inspect_presets(tmp_path, monkeypatch):
    home = tmp_path / "home"
    storage = tmp_path / "storage"
    prefs = tmp_path / "prefs.json"

    def fake_fetch(body, destination, **kwargs):
        assert body == "galbot_one_golf"
        _make_galbot_checkout(destination)

    monkeypatch.setattr(profiles, "fetch_assets", fake_fetch)

    result = install_profile("genesis_nyx", storage_dir=storage, home=home)
    assert len(result["installed"]) == 1
    assert result["installed"][0]["item_id"] == "galbot_one_golf"
    assert result["launch_preset"]["scene_id"] == "library://galbot_one_golf/urdf/galbot_one_golf"
    assert result["launch_preset"]["robot_mode"] == "inspection"

    assert result["launch_preset"]["prompts"] == ("查询当前机器人状态",)

    # A separate home has only the optional assets, without the default Galbot.
    home = tmp_path / "optional-only"
    ia_dir = _make_interioragent_root(tmp_path / "IA")
    import_local_asset("interioragent", ia_dir, home=home)
    state_ia = inspect_profiles(home=home, preferences_path=prefs)
    assert state_ia["items"]["interioragent"]["installed"] is True
    assert state_ia["profiles"]["genesis_nyx"]["launch_preset"]["robot_mode"] == "inspection"
    assert state_ia["profiles"]["genesis_nyx"]["launch_preset"]["scene_id"].startswith("library://interioragent/")

    moz_dir = _make_moz1_root(tmp_path / "SpiritAI/Robots", with_urdf=True)
    import_local_asset("moz1", moz_dir, home=home)
    state_full = inspect_profiles(home=home, preferences_path=prefs)
    preset = state_full["profiles"]["genesis_nyx"]["launch_preset"]
    assert not state_full["profiles"]["genesis_nyx"]["ready"]
    assert preset["robot_mode"] == "moz1_wheels"
    assert preset["robot_id"].startswith("library://spiritai/")
    assert preset["scene_id"].startswith("library://interioragent/")

    import_local_asset("galbot_one_golf", _make_galbot_checkout(tmp_path / "local-galbot"), home=home)
    catalog = inspect_profiles(home=home)["profiles"]
    genesis = catalog["genesis_nyx"]
    candidates = genesis["candidate_presets"]
    assert candidates[0] == genesis["launch_preset"] == preset
    assert [(p["scene_id"], p["robot_id"]) for p in candidates] == [
        (preset["scene_id"], preset["robot_id"]),
        (preset["scene_id"], ""),
        (result["launch_preset"]["scene_id"], ""),
        (preset["robot_id"], ""),
        ("demo", ""),
    ]
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(preflight.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(preflight, "_dist_version", lambda _: "1")
    report = preflight.check_catalog_environment(catalog)
    assert report.genesis_variants["demo"].ready
    assert not report.genesis_variants["external"].platform_supported


def test_provisioner_runs_phased_background_job_and_reports_network_error(tmp_path, monkeypatch):
    home = tmp_path / "home"
    storage = tmp_path / "storage"
    prefs = tmp_path / "prefs.json"

    env_calls = 0

    def unexpected_check_env(*args, **kwargs):
        nonlocal env_calls
        env_calls += 1
        raise AssertionError("asset install preflight must not invoke full check_environment()")

    monkeypatch.setattr(preflight, "check_environment", unexpected_check_env)
    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: "/usr/bin/git" if cmd == "git" else None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.ModuleType("huggingface_hub"))
    monkeypatch.setattr(profiles, "fetch_assets", lambda body, dest, **kwargs: _make_galbot_checkout(dest))

    completed = []
    provisioner = AssetProvisioner(home=home, preferences_path=prefs, on_complete=completed.append)
    provisioner.start_profile_install("genesis_nyx", storage_dir=storage)
    snap = provisioner.wait(timeout=5)
    assert snap["status"] == "succeeded"
    assert env_calls == 0
    assert all(step["status"] == "done" for step in snap["steps"])
    assert len(completed) == 1

    # Simulate a network failure on InteriorAgent download.
    def fail_hf(dest, **kwargs):
        raise profiles.AssetOperationError("下载失败，可能是网络原因导致无法稳定连接上游资源站。", network_hint=True)

    monkeypatch.setattr(profiles, "fetch_interioragent", fail_hf)
    provisioner.start_item_install("interioragent", storage_dir=storage)
    failed = provisioner.wait(timeout=5)
    assert failed["status"] == "failed"
    assert failed["network_hint"] is True
    assert "网络原因" in failed["error"]

    with pytest.raises(AssetError, match="状态已变化"):
        provisioner.retry_failed(snap["job_id"])
    monkeypatch.setattr(profiles, "fetch_interioragent", lambda dest, **_: _make_interioragent_root(dest))
    retried = provisioner.retry_failed(failed["job_id"])
    assert retried["job_id"] != failed["job_id"]
    assert provisioner.wait(timeout=5)["status"] == "succeeded"
    assert (storage / profiles.ASSET_ITEMS["interioragent"].default_folder).is_dir()
    with pytest.raises(AssetError, match="状态已变化"):
        provisioner.retry_failed(failed["job_id"])


def test_assets_cli_doctor_and_profiles_json(tmp_path, capsys):
    home = tmp_path / "home"
    assert assets_cli.main(["doctor", "--home", str(home)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert "profiles" in doc and "mujoco_lite" in doc["profiles"] and "genesis_nyx" in doc["profiles"]

    assert assets_cli.main(["profiles", "--home", str(home)]) == 0
    prof = json.loads(capsys.readouterr().out)
    assert prof["profiles"]["mujoco_lite"]["ready"] is False
    assert prof["profiles"]["genesis_nyx"]["ready"] is False


@pytest.mark.parametrize("failure", ["other_root", "index_publish"])
def test_registration_failure_preserves_both_published_files(tmp_path, monkeypatch, failure):
    home = tmp_path / "home"
    old = _make_interioragent_root(tmp_path / "old")
    new = _make_interioragent_root(tmp_path / "new")
    galbot = _make_galbot_checkout(tmp_path / "galbot")
    registered = import_local_asset("interioragent", old, home=home)
    import_local_asset("galbot_one_golf", galbot, home=home)
    config = load_config(registered["config"])
    previous = config.source.read_bytes(), config.index.read_bytes()
    if failure == "other_root":
        (galbot / "LICENSE").unlink()
    else:
        real_replace = Path.replace

        def fail_index(self, destination):
            if destination == config.index:
                raise OSError("index publish failed")
            return real_replace(self, destination)

        monkeypatch.setattr(Path, "replace", fail_index)
    with pytest.raises((AssetError, OSError)):
        import_local_asset("interioragent", new, home=home, replace_existing=True)
    assert (config.source.read_bytes(), config.index.read_bytes()) == previous
    assert AssetLibrary(config.index).resolve(registered["scene_id"]).root == old


def test_concurrent_registrations_keep_both_roots(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    home = tmp_path / "home"
    with ThreadPoolExecutor(max_workers=2) as pool:
        ga = pool.submit(import_local_asset, "galbot_one_golf", _make_galbot_checkout(tmp_path / "ga"), home=home)
        ia = pool.submit(import_local_asset, "interioragent", _make_interioragent_root(tmp_path / "ia"), home=home)
        config = load_config(ga.result()["config"])
        ia.result()
    config = load_config(config.source)
    manifest = AssetLibrary(config.index).status()
    assert manifest["config_digest"] == config.digest
    assert set(manifest["by_root"]) == set(config.roots) == {"galbot_one_golf", "interioragent"}
    assert manifest["build_config"] == str(config.source)


def test_moz1_identity_survives_a_mixed_or_non_moz1_library(tmp_path):
    home = tmp_path / "home"
    robots = _make_moz1_root(tmp_path / "Robots")
    (robots / "moz1").rename(robots / "aaa_other")
    with pytest.raises(AssetError, match="MOZ1"):
        import_local_asset("moz1", robots, home=home)
    _make_moz1_root(robots)
    with pytest.raises(AssetError, match="MOZ1"):
        import_local_asset("moz1", robots / "aaa_other", home=home)
    imported = import_local_asset("moz1", robots / "moz1", home=home)
    state = inspect_profiles(home=home)
    assert imported["scene_id"] == state["profiles"]["genesis_nyx"]["launch_preset"]["scene_id"]
    assert imported["scene_id"] == "library://spiritai/moz1/moz1"
    assert state["items"]["moz1"]["asset_count"] == 1


def test_galbot_local_and_cached_validation(tmp_path, monkeypatch):
    home = tmp_path / "home"
    source = _make_galbot_checkout(tmp_path / "galbot_one_golf")
    import_local_asset("galbot_one_golf", source, home=home)
    with pytest.raises(AssetError, match="SHA256"):
        profiles.install_item("galbot_one_golf", storage_dir=tmp_path, home=home)
    monkeypatch.setattr(
        robot_assets,
        "GALBOT_ONE_GOLF_DIGESTS",
        {
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in robot_assets.GALBOT_ONE_GOLF_DIGESTS
        },
    )
    (source / "urdf/meshes/collision/base.stl").unlink()
    with pytest.raises(AssetError, match="依赖缺失"):
        profiles.install_item("galbot_one_golf", storage_dir=tmp_path, home=home)
    with pytest.raises(AssetError, match="依赖缺失"):
        import_local_asset("galbot_one_golf", source, home=home)
    assert inspect_profiles(home=home)["items"]["galbot_one_golf"]["status"] == "incomplete"


def test_interioragent_requires_a_preview_scene_for_import_and_download(tmp_path, monkeypatch):
    root = tmp_path / "ia"

    def props_only(root):
        prop = root / "aaa/props/asset.usda"
        prop.parent.mkdir(parents=True)
        prop.write_text("#usda 1.0\n")

    props_only(root)
    with pytest.raises(AssetError, match="室内场景"):
        import_local_asset("interioragent", root, home=tmp_path / "home")
    hub = types.SimpleNamespace(snapshot_download=lambda **kw: props_only(Path(kw["local_dir"])))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    with pytest.raises(AssetError, match="室内场景"):
        profiles.fetch_interioragent(tmp_path / "target")
    assert not (tmp_path / "target").exists()
    _make_interioragent_root(root)
    result = import_local_asset("interioragent", root, home=tmp_path / "home")
    assert result["asset_count"] == 1
    assert result["scene_id"] == "library://interioragent/kujiale_0065/kujiale_0065"


def test_preflight_uses_configured_worker_even_with_all_host_distributions(tmp_path, monkeypatch):
    from jiuwensymbiosis.simulators.common import worker_python

    configured = tmp_path / "isolated" / "python"
    configured.parent.mkdir()
    configured.touch()
    monkeypatch.setenv("JIUWEN_MUJOCO_PYTHON", str(configured))
    monkeypatch.setattr(preflight, "_dist_version", lambda _: "4.0.1")
    probes = []

    def probe(python, modules, environment):
        probes.append((python, modules))
        return None

    monkeypatch.setattr(worker_python, "_probe_mujoco", probe)
    assert preflight._check_mujoco_profile().resolved_python == str(configured)
    assert probes == [(str(configured), worker_python.required_modules("mujoco", "microduck"))]
    assert "bam" in probes[0][1]
    configured.unlink()
    assert not preflight._check_mujoco_profile().ready


def test_macos_demo_checks_rasterizer_in_selected_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(preflight.platform, "machine", lambda: "arm64")
    python = tmp_path / "python"
    monkeypatch.setenv("JIUWEN_GENESIS_PYTHON", str(python))
    gpu = preflight.GpuInfo(available=False)
    options = {"hf_available": True, "git_lfs_available": True, "demo": True}

    # A complete host cannot make a missing worker executable usable.
    monkeypatch.setattr(preflight, "_dist_version", lambda _: "installed")
    report = preflight._check_genesis_profile(gpu, **options)
    assert not report.ready and report.resolved_python is None
    assert "JIUWEN_GENESIS_PYTHON" in report.summary and report.checks == []

    # A CPU Rasterizer worker can be ready even if the host has no SDK.
    python.touch()
    monkeypatch.setattr(preflight, "_dist_version", lambda _: None)
    missing_modules = []

    def probe(executable, environment, modules, packages):
        assert executable == str(python)
        assert set(modules) == {"genesis", "torch", "PIL", "av", "aiortc"}
        return missing_modules, {name: "installed" for name in packages if name != "lerobot"}

    monkeypatch.setattr(preflight, "inspect_interpreter", probe)
    report = preflight._check_genesis_profile(gpu, **options)
    assert report.ready and report.resolved_python == str(python)
    assert {check.distribution for check in report.checks} == {"torch", "genesis-world", "pillow", "av", "aiortc"}

    missing_modules.append("genesis")
    report = preflight._check_genesis_profile(gpu, **options)
    assert not report.ready and "缺少 genesis" in report.summary


def test_genesis_profile_uses_worker_packages_and_detects_a_missing_module(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.touch()
    monkeypatch.setenv("JIUWEN_GENESIS_PYTHON", str(python))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(preflight, "_dist_version", lambda name: "0.7.1" if name == "lerobot" else None)
    missing = []

    def probe(executable, environment, modules, packages):
        assert executable == str(python) and "gs_nyx" in modules
        return missing, {
            name: "2.11.0+cu130" if name == "torch" else "installed" for name in packages if name != "lerobot"
        }

    monkeypatch.setattr(preflight, "inspect_interpreter", probe)
    gpu = preflight.GpuInfo(available=True)
    report = preflight._check_genesis_profile(gpu, hf_available=True, git_lfs_available=True)
    assert report.ready and report.resolved_python == str(python)
    assert not any("lerobot" in warning for warning in report.warnings)
    missing.append("gs_nyx")
    report = preflight._check_genesis_profile(gpu, hf_available=True, git_lfs_available=True)
    assert not report.ready and "gs_nyx" in report.summary


def test_genesis_profile_surfaces_invalid_interpreter_without_fabricating_package_checks(monkeypatch):
    monkeypatch.setenv("JIUWEN_GENESIS_PYTHON", "/missing/genesis/python")
    monkeypatch.setattr(sys, "platform", "linux")

    with_gpu = preflight._check_genesis_profile(
        preflight.GpuInfo(available=True), hf_available=True, git_lfs_available=True
    )
    assert not with_gpu.ready
    assert with_gpu.checks == [] and with_gpu.missing == []
    assert "JIUWEN_GENESIS_PYTHON" in with_gpu.summary

    without_gpu = preflight._check_genesis_profile(
        preflight.GpuInfo(available=False), hf_available=True, git_lfs_available=True
    )
    assert not without_gpu.ready
    assert without_gpu.checks == [] and without_gpu.missing == []
    assert any("JIUWEN_GENESIS_PYTHON" in warning for warning in without_gpu.warnings)


def test_transfer_drains_verbose_output():
    from threading import Event, Timer

    from jiuwensymbiosis.simulators.assets.downloads import run_download

    cancel = Event()
    watchdog = Timer(5, cancel.set)
    watchdog.start()
    try:
        assert (
            run_download(
                [sys.executable, "-c", "import sys; sys.stderr.write('e'*1048576); print('done')"], cancel_event=cancel
            ).strip()
            == "done"
        )
    finally:
        watchdog.cancel()


def test_cancel_stalled_hub_transfer_reaps_worker_and_cleans_staging(tmp_path, monkeypatch):
    import os
    import time

    module = tmp_path / "huggingface_hub.py"
    marker = tmp_path / "transfer.pid"
    module.write_text(
        "import os, time\nfrom pathlib import Path\n"
        "def snapshot_download(**kwargs):\n"
        "    Path(os.environ['TRANSFER_PID']).write_text(str(os.getpid()))\n"
        "    time.sleep(30)\n"
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.ModuleType("huggingface_hub"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("TRANSFER_PID", str(marker))
    home, storage = tmp_path / "home", tmp_path / "storage"
    jobs = AssetProvisioner(home=home, preferences_path=tmp_path / "prefs")
    jobs.start_item_install("interioragent", storage_dir=storage)
    try:
        deadline = time.monotonic() + 5
        while not marker.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.is_file(), jobs.snapshot()
    finally:
        jobs.cancel()
    assert jobs.wait(5)["status"] == "cancelled"
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)
    assert list(storage.iterdir()) == []
    assert not (home / "configs/simulators/assets.yaml").exists()


def test_git_lfs_fallback_materializes_the_pinned_snapshot(tmp_path, monkeypatch):
    import shutil

    git = shutil.which("git")
    if not git or subprocess.run([git, "lfs", "version"], capture_output=True).returncode:
        pytest.skip("requires git-lfs")
    repo = tmp_path / "official"
    repo.mkdir()

    def run(*args):
        return subprocess.check_output([git, "-C", str(repo), *args], text=True).strip()

    run("init", "-q")
    run("config", "user.name", "Test")
    run("config", "user.email", "test@example.invalid")
    run("lfs", "install", "--local")
    run("lfs", "track", "*.usda")
    _make_interioragent_root(repo)
    scene = Path("kujiale_0065/kujiale_0065.usda")
    expected = (repo / scene).read_bytes()
    run("add", ".")
    run("commit", "-qm", "pinned")
    pinned = run("rev-parse", "HEAD")
    (repo / scene).write_text("#usda 1.0\n# latest\n")
    run("commit", "-qam", "latest")
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setattr(profiles, "INTERIORAGENT_REVISION", pinned)
    monkeypatch.setattr(profiles, "INTERIORAGENT_URL", str(repo))
    monkeypatch.setenv("GIT_LFS_SKIP_SMUDGE", "1")
    dest = profiles.fetch_interioragent(tmp_path / "dest")
    assert (dest / scene).read_bytes() == expected
    assert subprocess.check_output([git, "-C", str(dest), "rev-parse", "HEAD"], text=True).strip() == pinned


def test_worker_probe_and_repair_target_follow_the_selected_preset(tmp_path, monkeypatch):
    from jiuwensymbiosis.simulators.common import worker_python

    python = tmp_path / "worker env" / "python"
    python.parent.mkdir()
    python.touch()
    monkeypatch.setenv("JIUWEN_MUJOCO_PYTHON", str(python))
    monkeypatch.setattr(
        worker_python, "_probe_mujoco", lambda path, modules, env: "缺少 bam" if "bam" in modules else None
    )
    for mode in ("inspection", "jumper"):
        result = preflight._check_mujoco_profile(mode)
        assert result.ready and result.resolved_python == str(python)
    result = preflight._check_mujoco_profile("microduck")
    assert not result.ready and result.missing == ["缺少 bam"]
    assert result.install_commands == [f"'{python}' -m pip install -e '.[mujoco,microduck]'"]


def test_demo_chat_prompts_match_platform(tmp_path, monkeypatch):
    for platform, truth_supported in (("darwin", False), ("linux", True)):
        monkeypatch.setattr(sys, "platform", platform)
        catalog = inspect_profiles(home=tmp_path)["profiles"]
        assert not catalog["mujoco_lite"]["launch_preset"]["prompts"]
        assert bool(catalog["genesis_nyx"]["launch_preset"]["prompts"]) is truth_supported


def test_single_git_download_fails_in_preflight_without_git(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles.shutil, "which", lambda _: None)
    provisioner = AssetProvisioner(home=tmp_path, preferences_path=tmp_path / "prefs.json")
    provisioner.start_item_install("galbot_one_golf", storage_dir=tmp_path / "storage")
    failed = provisioner.wait(timeout=5)
    assert failed["status"] == "failed" and "未检测到 git" in failed["error"]
    assert [step["key"] for step in failed["steps"] if step["status"] == "failed"] == ["preflight"]
    assert not (tmp_path / "storage").exists()


def test_registered_check_reads_original_files_and_preserves_registration(tmp_path):
    source = _make_galbot_checkout(tmp_path / "imported")
    home = tmp_path / "home"
    import_local_asset("galbot_one_golf", source, home=home)
    config = home / "configs/simulators/assets.yaml"
    index = home / "outputs/simulator-assets/index.sqlite"
    before = (config.read_bytes(), index.read_bytes())
    manager = AssetProvisioner(home=home)
    manager.start_registered_check("genesis_nyx")
    assert manager.wait(timeout=5)["result"]["checked"] == {"galbot_one_golf": str(source)}
    (source / "urdf/meshes/collision/base.stl").unlink()
    manager.start_registered_check("galbot_one_golf")
    failed = manager.wait(timeout=5)
    assert failed["status"] == "failed" and "base.stl" in failed["error"]
    assert (config.read_bytes(), index.read_bytes()) == before


def test_registered_check_checks_partial_profile_registrations(tmp_path):
    home = tmp_path / "home"
    moz1_root = _make_moz1_root(tmp_path / "robots")
    interior_root = _make_interioragent_root(tmp_path / "interior")
    import_local_asset("moz1", moz1_root, home=home)
    import_local_asset("interioragent", interior_root, home=home)
    manager = AssetProvisioner(home=home)
    # Galbot (required) is missing, but checking already-imported Genesis assets must succeed.
    manager.start_registered_check("genesis_nyx")
    done = manager.wait(timeout=5)
    assert done["status"] == "succeeded"
    assert done["result"]["checked"] == {
        "interioragent": str(interior_root),
        "moz1": str(moz1_root),
    }

    manager.start_registered_check("mujoco_lite")
    empty = manager.wait(timeout=5)
    assert empty["status"] == "failed" and "尚未登记" in empty["error"]


def test_check_source_tools_checks_only_required_source_without_gpu_or_engine_probes(monkeypatch):
    probed: list[str] = []

    def forbid(name: str):
        def _fail(*args, **kwargs):
            probed.append(name)
            raise AssertionError(f"unexpected probe: {name}")

        return _fail

    monkeypatch.setattr(preflight, "_probe_nvidia_gpu", forbid("gpu"))
    monkeypatch.setattr(preflight, "_check_mujoco_profile", forbid("mujoco"))
    monkeypatch.setattr(preflight, "_check_genesis_profile", forbid("genesis"))

    # git_robot: checks git only; never probes git-lfs or huggingface_hub.
    monkeypatch.setattr(preflight, "_check_git_lfs", forbid("git_lfs"))
    monkeypatch.setattr(preflight, "_has_module", forbid("has_module"))
    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: "/usr/bin/git" if cmd == "git" else None)
    git_ok = preflight.check_source_tools("git_robot")
    assert git_ok.ready and git_ok.missing == []

    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: None)
    git_missing = preflight.check_source_tools("git_robot")
    assert not git_missing.ready and git_missing.missing == ["git"] and "未检测到 git" in git_missing.detail

    # local_import: checks no tools at all.
    local_ok = preflight.check_source_tools("local_import")
    assert local_ok.ready and local_ok.missing == []

    # hf_dataset: prefers huggingface_hub (without invoking git-lfs); falls back to git-lfs.
    monkeypatch.setattr(preflight, "_has_module", lambda name: name == "huggingface_hub")
    hf_ok = preflight.check_source_tools("hf_dataset")
    assert hf_ok.ready and hf_ok.missing == []

    lfs_calls: list[str] = []
    monkeypatch.setattr(preflight, "_has_module", lambda name: False)
    monkeypatch.setattr(preflight, "_check_git_lfs", lambda: (lfs_calls.append("lfs"), True)[1])
    lfs_ok = preflight.check_source_tools("hf_dataset")
    assert lfs_ok.ready and len(lfs_calls) == 1

    monkeypatch.setattr(preflight, "_check_git_lfs", lambda: False)
    hf_missing = preflight.check_source_tools("hf_dataset")
    assert not hf_missing.ready
    assert hf_missing.missing == ["huggingface-hub", "git-lfs"]
    assert preflight.HF_HUB_INSTALL_CMD in hf_missing.detail
    assert probed == []


def test_provisioner_install_preflight_is_source_scoped_and_preserves_explicit_full_check(tmp_path, monkeypatch):
    gpu_calls = 0
    engine_calls = 0

    def spy_gpu():
        nonlocal gpu_calls
        gpu_calls += 1
        return preflight.GpuInfo(available=False, detail="test")

    def spy_mujoco(*args, **kwargs):
        nonlocal engine_calls
        engine_calls += 1
        return preflight.ProfilePreflight(
            profile_id="mujoco_lite",
            title="MuJoCo",
            backend="mujoco",
            status="ready",
            ready=True,
            platform_supported=True,
            summary="ok",
        )

    def spy_genesis(*args, **kwargs):
        nonlocal engine_calls
        engine_calls += 1
        return preflight.ProfilePreflight(
            profile_id="genesis_nyx",
            title="Genesis",
            backend="genesis",
            status="ready",
            ready=True,
            platform_supported=True,
            summary="ok",
        )

    monkeypatch.setattr(preflight, "_probe_nvidia_gpu", spy_gpu)
    monkeypatch.setattr(preflight, "_check_mujoco_profile", spy_mujoco)
    monkeypatch.setattr(preflight, "_check_genesis_profile", spy_genesis)

    provisioner = AssetProvisioner(home=tmp_path / "home", preferences_path=tmp_path / "prefs.json")

    # Profile install without git fails in preflight with 0 GPU/engine probes and without creating storage.
    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: None)
    provisioner.start_profile_install("mujoco_lite", storage_dir=tmp_path / "storage_no_git")
    failed_git = provisioner.wait(timeout=5)
    assert failed_git["status"] == "failed" and "未检测到 git" in failed_git["error"]
    assert [step["key"] for step in failed_git["steps"] if step["status"] == "failed"] == ["preflight"]
    assert not (tmp_path / "storage_no_git").exists()
    assert gpu_calls == 0 and engine_calls == 0

    # HF dataset item install without huggingface_hub and git-lfs fails in preflight with 0 GPU/engine probes.
    monkeypatch.setattr(preflight, "_has_module", lambda name: False)
    monkeypatch.setattr(preflight, "_check_git_lfs", lambda: False)
    provisioner.start_item_install("interioragent", storage_dir=tmp_path / "storage_no_hf")
    failed_hf = provisioner.wait(timeout=5)
    assert failed_hf["status"] == "failed" and preflight.HF_HUB_INSTALL_CMD in failed_hf["error"]
    assert [step["key"] for step in failed_hf["steps"] if step["status"] == "failed"] == ["preflight"]
    assert gpu_calls == 0 and engine_calls == 0

    # Explicit full environment health check still probes GPU + both engines.
    report = check_environment()
    assert set(report.profiles) == {"mujoco_lite", "genesis_nyx"}
    assert gpu_calls == 1 and engine_calls == 2


def test_classify_error_detail_distinguishes_disk_full_permission_network_and_cancelled():
    from jiuwensymbiosis.simulators.assets.downloads import DownloadCancelled

    disk_os = profiles.classify_error_detail(OSError(errno.ENOSPC, "No space left on device", "/tmp/asset.bin"))
    assert disk_os.category == "disk_full" and disk_os.is_network is False
    assert "No space left on device" in disk_os.message and "No space left on device" in disk_os.root_cause

    perm_os = profiles.classify_error_detail(PermissionError(errno.EACCES, "Permission denied", "/readonly/asset"))
    assert perm_os.category == "permission_denied" and perm_os.is_network is False
    assert "Permission denied" in perm_os.message and "Permission denied" in perm_os.root_cause

    multiline_disk = subprocess.CalledProcessError(
        128,
        ["git", "fetch", "https://github.com/KingKongRobotics/jumper.git", "main"],
        stderr="fatal: write error: No space left on device\nfatal: fetch-pack: invalid index-pack output\n",
    )
    disk_git = profiles.classify_error_detail(multiline_disk, source="GitHub")
    assert disk_git.category == "disk_full" and disk_git.is_network is False
    assert disk_git.root_cause == "fatal: write error: No space left on device"

    perm_git = subprocess.CalledProcessError(
        128,
        ["git", "remote", "set-url", "origin", "https://huggingface.co/datasets/spatialverse/InteriorAgent"],
        stderr="error: could not lock config file .git/config: Permission denied\n",
    )
    perm_res = profiles.classify_error_detail(perm_git, source="HuggingFace")
    assert perm_res.category == "permission_denied" and perm_res.is_network is False
    assert "Permission denied" in perm_res.root_cause

    # Empty stderr on a git URL command must not trigger network misattribution.
    empty_git = subprocess.CalledProcessError(
        128, ["git", "fetch", "https://github.com/KingKongRobotics/jumper.git"], stderr=""
    )
    empty_res = profiles.classify_error_detail(empty_git, source="GitHub")
    assert empty_res.category == "other" and empty_res.is_network is False

    # Genuine transport error in stderr is still classified as network_error.
    net_git = subprocess.CalledProcessError(
        128,
        ["git", "fetch", "origin"],
        stderr="fatal: unable to access 'https://github.com/KingKongRobotics/jumper.git/': Could not resolve host: github.com\nfatal: fetch failed\n",
    )
    net_res = profiles.classify_error_detail(net_git, source="GitHub")
    assert net_res.category == "network_error" and net_res.is_network is True
    assert "Could not resolve host" in net_res.root_cause

    # Wrapped local OSError under a transport/runtime wrapper preserves local root cause.
    wrapped_perm = urllib.error.URLError(PermissionError(errno.EACCES, "Permission denied"))
    wrapped_res = profiles.classify_error_detail(wrapped_perm)
    assert wrapped_res.category == "permission_denied" and wrapped_res.is_network is False

    # Explicit cancellation is a distinct non-network category.
    cancelled_res = profiles.classify_error_detail(DownloadCancelled("用户取消了下载任务。"))
    assert cancelled_res.category == "cancelled" and cancelled_res.is_network is False
    assert cancelled_res.root_cause == "用户取消了下载任务。"


def test_provisioner_logs_preserve_root_cause_and_distinct_categories(tmp_path, monkeypatch, caplog):
    from jiuwensymbiosis.simulators.assets.downloads import DownloadCancelled

    monkeypatch.setattr(preflight.shutil, "which", lambda cmd: "/usr/bin/git" if cmd == "git" else None)
    caplog.set_level(logging.INFO, logger="jiuwensymbiosis.simulators.assets.jobs")

    cases = [
        (
            "disk_full",
            subprocess.CalledProcessError(
                128,
                ["git", "clone", "https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description"],
                stderr="fatal: write error: No space left on device\n",
            ),
            "failed",
            False,
            "No space left on device",
        ),
        (
            "permission_denied",
            subprocess.CalledProcessError(
                128,
                ["git", "clone", "https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description"],
                stderr="fatal: could not create work tree dir: Permission denied\n",
            ),
            "failed",
            False,
            "Permission denied",
        ),
        (
            "network_error",
            subprocess.CalledProcessError(
                128,
                ["git", "fetch", "origin"],
                stderr="fatal: unable to access 'https://github.com/org/repo': Could not resolve host: github.com\n",
            ),
            "failed",
            True,
            "Could not resolve host",
        ),
        (
            "cancelled",
            DownloadCancelled("已取消下载。"),
            "cancelled",
            False,
            "已取消下载。",
        ),
    ]

    for idx, (expected_cat, exc, expected_status, expected_net, root_fragment) in enumerate(cases):
        caplog.clear()

        def _raise(*args, _exc=exc, **kwargs):
            raise _exc

        monkeypatch.setattr(profiles, "fetch_assets", _raise)
        provisioner = AssetProvisioner(home=tmp_path / f"home_{idx}", preferences_path=tmp_path / f"prefs_{idx}.json")
        provisioner.start_item_install("galbot_one_golf", storage_dir=tmp_path / f"storage_{idx}")
        snap = provisioner.wait(timeout=5)
        assert snap["status"] == expected_status
        assert snap["error_category"] == expected_cat
        assert snap["network_hint"] is expected_net
        assert any(root_fragment in line for line in snap["logs"])
        assert root_fragment in caplog.text


def test_catalog_ssot_invariants_and_single_object_identity():
    import ast

    import jiuwensymbiosis.simulators.assets as assets_pkg
    from jiuwensymbiosis.simulators.assets import catalog, policy_files

    # Single-object identity across public surfaces and internal consumers (zero duplicated tables).
    assert assets_pkg.ASSET_ITEMS is catalog.ASSET_ITEMS is profiles.ASSET_ITEMS
    assert assets_pkg.PROFILES is catalog.PROFILES is profiles.PROFILES
    assert robot_assets.REVISIONS is catalog.REVISIONS
    assert robot_assets.GALBOT_ONE_GOLF_DIGESTS is catalog.GALBOT_ONE_GOLF_DIGESTS
    assert robot_assets.JUMPER_MANIFEST is catalog.JUMPER_MANIFEST is policy_files.JUMPER_MANIFEST
    assert policy_files.MICRODUCK_FILES is catalog.MICRODUCK_FILES
    assert policy_files.MICRODUCK_ARENA is catalog.MICRODUCK_ARENA
    assert policy_files.JUMPER_EXPORTS is catalog.JUMPER_EXPORTS

    # Pure stdlib leaf: catalog.py has zero intra-repo or third-party imports.
    tree = ast.parse(Path(catalog.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in sys.stdlib_module_names, alias.name
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None
            assert node.module.split(".")[0] in sys.stdlib_module_names, node.module

    # Cross-consistency across catalog cards, profiles, git sources, digests, scanners, and presets.
    for item_id, spec in catalog.ASSET_ITEMS.items():
        assert spec.id == item_id
        assert spec.profile_id in catalog.PROFILES
        assert item_id in catalog.PROFILES[spec.profile_id].item_ids
        validated = RootSpec.model_validate(catalog.root_entry(item_id, Path("/tmp/p2a-fixture")))
        assert validated.id == spec.root_id and validated.scanner == spec.scanner
        if spec.source_type == "git_robot":
            robot = catalog.GIT_ROBOTS[item_id]
            url, rev = catalog.REVISIONS[item_id]
            assert url == f"{spec.upstream_url}.git"
            assert len(rev) == 40 and all(ch in "0123456789abcdef" for ch in rev)
            patterns = robot.sparse_patterns()
            for rel in robot.required_files.values():
                assert any(
                    ("/" + rel) == pat or (pat.endswith("/") and ("/" + rel).startswith(pat)) for pat in patterns
                ), (item_id, rel, patterns)
            for digest in robot.file_digests.values():
                assert len(digest) == 64 and all(ch in "0123456789abcdef" for ch in digest)

    assert set(catalog.GIT_ROBOTS) == {
        iid for iid, spec in catalog.ASSET_ITEMS.items() if spec.source_type == "git_robot"
    }
    for profile_id, presets in catalog.LAUNCH_PRESETS.items():
        assert profile_id in catalog.PROFILES
        profile_items = set(catalog.PROFILES[profile_id].item_ids)
        for preset in presets:
            if preset.scene_item is not None:
                assert preset.scene_item in profile_items
            if preset.robot_item is not None:
                assert preset.robot_item in profile_items


def test_catalog_standalone_import_and_existing_yaml_compatibility(tmp_path):
    import yaml

    catalog_path = Path(profiles.__file__).with_name("catalog.py")
    probe = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('catalog', {str(catalog_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['catalog'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "assert set(mod.PROFILES) == {'mujoco_lite', 'genesis_nyx'}\n"
        "assert set(mod.GIT_ROBOTS) == {'jumper', 'microduck', 'galbot_one_golf'}\n"
        "assert not ({'jiuwensymbiosis', 'yaml', 'pydantic', 'genesis', 'mujoco'} & sys.modules.keys())\n"
    )
    subprocess.run([sys.executable, "-I", "-c", probe], check=True, timeout=15)

    # Legacy YAML format with all 5 catalog root schemas loads unchanged.
    config_file = tmp_path / "assets.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "index": str(tmp_path / "index.sqlite"),
                "roots": [
                    {"id": "jumper", "path": str(tmp_path / "jumper"), "scanner": "jumper"},
                    {"id": "microduck", "path": str(tmp_path / "microduck_rl"), "scanner": "microduck"},
                    {"id": "galbot_one_golf", "path": str(tmp_path / "galbot"), "scanner": "galbot_one_golf"},
                    {
                        "id": "interioragent",
                        "path": str(tmp_path / "InteriorAgent"),
                        "scanner": "content_tree",
                        "material_rules": "interioragent",
                        "families": {".": {"kind": "environment", "preview_depth": 2}},
                    },
                    {"id": "spiritai", "path": str(tmp_path / "Robots"), "scanner": "spiritai"},
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    loaded = load_config(config_file)
    assert set(loaded.roots) == {"jumper", "microduck", "galbot_one_golf", "interioragent", "spiritai"}


def _wait_for_descendant_exit(pid: int, timeout: float = 2.0) -> bool:
    """Wait for termination independently of when the container init reaps orphans."""
    import time

    deadline = time.monotonic() + timeout
    while True:
        try:
            # The command in parentheses may contain spaces and closing parentheses.
            stat = Path(f"/proc/{pid}/stat").read_bytes()
            if stat.rsplit(b") ", 1)[1].split()[0] == b"Z":
                return True
        except (FileNotFoundError, ProcessLookupError):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


@pytest.mark.skipif(sys.platform != "linux" or not Path("/proc/self/stat").is_file(), reason="requires Linux procfs")
def test_descendant_wait_rejects_live_process():
    import os

    assert not _wait_for_descendant_exit(os.getpid(), timeout=0)


@pytest.mark.parametrize("mode", ["timeout", "cancel"])
@pytest.mark.skipif(sys.platform != "linux" or not Path("/proc/self/stat").is_file(), reason="requires Linux procfs")
def test_run_download_stops_grandchild_process_group_on_timeout_and_cancel(tmp_path, mode):
    import threading
    import time

    from jiuwensymbiosis.simulators.assets.downloads import DownloadCancelled, run_download

    grandchild_pid_file = tmp_path / "grandchild.pid"
    child_script = (
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(grandchild_pid_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    cancel_event = threading.Event() if mode == "cancel" else None
    if cancel_event is not None:

        def _trigger_cancel() -> None:
            deadline = time.monotonic() + 5.0
            while not grandchild_pid_file.is_file() and time.monotonic() < deadline:
                time.sleep(0.02)
            cancel_event.set()

        threading.Thread(target=_trigger_cancel, daemon=True).start()
        with pytest.raises(DownloadCancelled):
            run_download([sys.executable, "-c", child_script], cancel_event=cancel_event, timeout=10.0)
    else:
        with pytest.raises(subprocess.TimeoutExpired):
            run_download([sys.executable, "-c", child_script], cancel_event=None, timeout=0.6)

    assert grandchild_pid_file.is_file()
    grandchild_pid = int(grandchild_pid_file.read_text(encoding="utf-8"))
    assert _wait_for_descendant_exit(grandchild_pid), f"grandchild process {grandchild_pid} leaked after {mode}"


@pytest.mark.skipif(sys.platform != "linux" or not Path("/proc/self/stat").is_file(), reason="requires Linux procfs")
def test_fetch_assets_failure_leaves_zero_partial_files_and_stops_children(tmp_path, monkeypatch):
    from jiuwensymbiosis.simulators.assets import downloads

    # 1. Real subprocess timeout via fake git script spawning a grandchild leaves zero partial dest/temp or child PIDs.
    gc_pid_file = tmp_path / "git_gc.pid"
    fake_git = tmp_path / "fake_git.py"
    fake_git.write_text(
        f"#!{sys.executable}\n"
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        "if 'fetch' in sys.argv:\n"
        "    gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"    Path({str(gc_pid_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        "    time.sleep(60)\n"
        "if len(sys.argv) >= 3 and sys.argv[1] == 'init':\n"
        "    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)\n",
        encoding="utf-8",
    )
    fake_git.chmod(0o755)
    monkeypatch.setattr(robot_assets.shutil, "which", lambda _: str(fake_git))
    monkeypatch.setenv(robot_assets.TIMEOUT_ENV, "0.6")
    storage = tmp_path / "store"
    dest = storage / "jumper"
    with pytest.raises(AssetError, match="git fetch timed out"):
        robot_assets.fetch_assets("jumper", dest)
    assert not dest.exists()
    assert list(storage.iterdir()) == []
    assert gc_pid_file.is_file()
    gc_pid = int(gc_pid_file.read_text(encoding="utf-8"))
    assert _wait_for_descendant_exit(gc_pid), f"fake git grandchild {gc_pid} survived timeout"

    # 2. Jumper bundle traversal, symlink escape, missing file, and digest mismatch all fail closed with zero publish.
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"secret")
    revision = robot_assets.REVISIONS["jumper"][1]
    monkeypatch.delenv(robot_assets.TIMEOUT_ENV, raising=False)
    monkeypatch.setattr(robot_assets, "jumper_export_files", lambda: [])

    for case in ("traversal", "backslash", "symlink", "missing", "digest_mismatch"):
        manifest_obj: dict[str, dict[str, dict[str, str]]]
        if case == "traversal":
            manifest_obj = {"files": {"../outside.bin": {"sha256": hashlib.sha256(b"secret").hexdigest()}}}
        elif case == "backslash":
            manifest_obj = {"files": {r"sub\model.onnx": {"sha256": "0" * 64}}}
        elif case == "symlink":
            manifest_obj = {"files": {"sym.bin": {"sha256": hashlib.sha256(b"secret").hexdigest()}}}
        elif case == "missing":
            manifest_obj = {"files": {"absent.onnx": {"sha256": "0" * 64}}}
        else:
            manifest_obj = {"files": {"bad.onnx": {"sha256": "0" * 64}}}
        manifest_bytes = json.dumps(manifest_obj).encode()
        monkeypatch.setattr(robot_assets, "JUMPER_MANIFEST", hashlib.sha256(manifest_bytes).hexdigest())

        def _fake_dl(command, *, _case=case, _manifest=manifest_bytes, **kwargs):
            if command[1] == "init":
                bundle = Path(command[2]) / "out/bundle_example/jumper"
                bundle.mkdir(parents=True)
                (bundle / "bundle.json").write_bytes(_manifest)
                if _case == "symlink":
                    (bundle / "sym.bin").symlink_to(outside)
                elif _case == "digest_mismatch":
                    (bundle / "bad.onnx").write_bytes(b"actual-data")
            if command[-2:] == ["rev-parse", "HEAD"]:
                return revision + "\n"
            return ""

        monkeypatch.setattr(downloads, "run_download", _fake_dl)
        target_dir = tmp_path / f"case_{case}"
        target_dest = target_dir / "jumper"
        with pytest.raises(AssetError):
            robot_assets.fetch_assets("jumper", target_dest)
        assert not target_dest.exists()
        assert list(target_dir.iterdir()) == []


def test_unified_path_guard_rejects_backslash_and_streams_sha256_without_read_bytes(tmp_path, monkeypatch):
    from jiuwensymbiosis.simulators.assets import companions, downloads, mjcf, models, probe

    root = tmp_path / "root"
    sub = root / "robot"
    sub.mkdir(parents=True)

    # 1. probe_urdf now rejects backslash paths in URDF, OBJ, MTL, and glTF.
    urdf_bs = sub / "bs.urdf"
    urdf_bs.write_text(
        r'<robot name="r"><link name="b"><visual><geometry><mesh filename="meshes\a.obj"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    with pytest.raises(AssetError, match="相对路径"):
        probe.probe_urdf(urdf_bs, root)

    gltf_bs = sub / "mesh.gltf"
    gltf_bs.write_text(json.dumps({"asset": {"version": "2.0"}, "images": [{"uri": r"tex\a.png"}]}), encoding="utf-8")
    urdf_gltf = sub / "gltf_bs.urdf"
    urdf_gltf.write_text(
        '<robot name="r"><link name="b"><visual><geometry><mesh filename="mesh.gltf"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    with pytest.raises(AssetError, match="相对路径"):
        probe.probe_urdf(urdf_gltf, root)

    # 2. mjcf_files rejects backslash, absolute include, and missing companion mesh.
    (root / "bs_inc.xml").write_text(r'<mujoco><include file="sub\inc.xml"/></mujoco>', encoding="utf-8")
    with pytest.raises(AssetError, match="离开资产根目录"):
        mjcf.mjcf_files(root, "bs_inc.xml")
    (root / "abs_inc.xml").write_text('<mujoco><include file="/etc/passwd"/></mujoco>', encoding="utf-8")
    with pytest.raises(AssetError, match="离开资产根目录"):
        mjcf.mjcf_files(root, "abs_inc.xml")
    (root / "missing_mesh.xml").write_text(
        '<mujoco><asset><mesh name="m" file="missing.stl"/></asset><worldbody/></mujoco>', encoding="utf-8"
    )
    with pytest.raises(AssetError, match="离开资产根目录"):
        mjcf.mjcf_files(root, "missing_mesh.xml")

    # 3. Streaming SHA-256 never calls Path.read_bytes() on large binaries.
    assert companions.file_sha256 is models.file_sha256
    payload = b"0123456789abcdef" * (128 * 1024)  # 2 MiB
    large = tmp_path / "weights.onnx"
    large.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("verify_digest/file_sha256 must stream"))
    assert models.file_sha256(large) == expected
    robot_assets.verify_digest(large, expected)
    with pytest.raises(AssetError, match="SHA256 mismatch"):
        robot_assets.verify_digest(large, "0" * 64)

    # 4. downloads.py runs standalone with python -P (stdlib-only isolation for cancellable transfers).
    copied = tmp_path / "downloaded.bin"
    subprocess.run(
        [sys.executable, "-P", downloads.__file__, "file", large.as_uri(), str(copied)],
        check=True,
        timeout=15,
    )
    assert models.file_sha256(copied) == expected

    # 5. download_file with cancel_event unlinks any partially written target after SIGKILL.
    import http.server
    import threading
    import time

    for proxy_var in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(proxy_var, raising=False)

    release_server = threading.Event()

    class _SlowHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(512 * 1024))
            self.end_headers()
            try:
                self.wfile.write(b"x" * (128 * 1024))
                self.wfile.flush()
                release_server.wait(timeout=10.0)
            except OSError:
                pass

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    partial_dest = tmp_path / "partial.bin"
    cancel_ev = threading.Event()
    saw_partial = threading.Event()

    def _cancel_once_partial() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if partial_dest.is_file() and partial_dest.stat().st_size > 0:
                saw_partial.set()
                cancel_ev.set()
                return
            time.sleep(0.02)
        cancel_ev.set()

    cancel_thread = threading.Thread(target=_cancel_once_partial, daemon=True)
    try:
        cancel_thread.start()
        with pytest.raises(downloads.DownloadCancelled):
            downloads.download_file(f"http://127.0.0.1:{port}/blob", partial_dest, cancel_event=cancel_ev, timeout=10.0)
        assert saw_partial.is_set()
        assert not partial_dest.exists()
    finally:
        release_server.set()
        cancel_thread.join(timeout=2.0)
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=2.0)


def test_p2c_single_scan_per_root_and_module_separation(tmp_path: Path, monkeypatch) -> None:
    import ast
    from collections import Counter

    import jiuwensymbiosis.simulators.assets as assets_pkg
    from jiuwensymbiosis.simulators.assets import index as asset_index
    from jiuwensymbiosis.simulators.assets import jobs, registry

    # Clean separation: jobs.py never touches locks/YAML/SQLite/scanners; registry.py never touches jobs/downloads.
    def _imported_names(module_path: Path) -> set[str]:
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    names.add(node.module.split(".")[0])
                else:
                    names.update(a.name.split(".")[0] for a in node.names)
        return names

    assert not (
        _imported_names(Path(jobs.__file__))
        & {"config", "index", "registry", "robot_assets", "scanners", "yaml", "sqlite3"}
    )
    assert not (_imported_names(Path(registry.__file__)) & {"jobs", "profiles", "downloads", "preflight", "threading"})
    assert assets_pkg.AssetProvisioner is jobs.AssetProvisioner is profiles.AssetProvisioner
    assert assets_pkg.rebuild_asset_index is registry.rebuild_asset_index is profiles.rebuild_asset_index

    # Single-scan verification across local import, multi-root add, and existing-dir install_item.
    real_scan = asset_index.scan_root
    calls: list[tuple[str, Path]] = []

    def counting_scan(spec, root: Path):
        calls.append((spec.id, root))
        return real_scan(spec, root)

    monkeypatch.setattr(asset_index, "scan_root", counting_scan)
    monkeypatch.setattr(profiles, "scan_root", counting_scan)
    monkeypatch.setattr(robot_assets, "scan_root", counting_scan)

    home = tmp_path / "home"
    storage = tmp_path / "storage"
    ia_root = _make_interioragent_root(tmp_path / "IA")
    moz_root = _make_moz1_root(tmp_path / "SpiritAI/Robots", with_urdf=True)
    galbot_root = _make_galbot_checkout(storage / "galbot_one_golf")
    monkeypatch.setattr(
        robot_assets,
        "GALBOT_ONE_GOLF_DIGESTS",
        {
            name: hashlib.sha256((galbot_root / name).read_bytes()).hexdigest()
            for name in robot_assets.GALBOT_ONE_GOLF_DIGESTS
        },
    )

    calls.clear()
    import_local_asset("interioragent", ia_root, home=home)
    assert dict(Counter(rid for rid, _ in calls)) == {"interioragent": 1}

    calls.clear()
    import_local_asset("moz1", moz_root, home=home)
    assert dict(Counter(rid for rid, _ in calls)) == {"interioragent": 1, "spiritai": 1}

    calls.clear()
    profiles.install_item("galbot_one_golf", storage_dir=storage, home=home)
    assert dict(Counter(rid for rid, _ in calls)) == {"interioragent": 1, "spiritai": 1, "galbot_one_golf": 1}


def test_p2c_content_change_between_prescan_or_scan_and_publish_fails_closed(tmp_path: Path, monkeypatch) -> None:
    from jiuwensymbiosis.simulators.assets import index as asset_index
    from jiuwensymbiosis.simulators.assets import registry
    from jiuwensymbiosis.simulators.assets.catalog import root_entry

    home = tmp_path / "home"
    ia_root = _make_interioragent_root(tmp_path / "IA")
    import_local_asset("interioragent", ia_root, home=home)
    cfg_path = home / "configs/simulators/assets.yaml"
    orig_cfg = load_config(cfg_path)
    orig_pair = (cfg_path.read_bytes(), orig_cfg.index.read_bytes())

    # 1. Mutation between prescan_root (preflight) and register_robot (lock/publish) is rejected fail-closed.
    galbot_root = _make_galbot_checkout(tmp_path / "galbot")
    pre = registry.prescan_root(root_entry("galbot_one_golf", galbot_root), galbot_root)
    (galbot_root / "urdf/meshes/collision/base.stl").unlink()
    with pytest.raises(AssetError, match="发生变化"):
        robot_assets.register_robot("galbot_one_golf", galbot_root, home, pre_scan=pre)
    assert (cfg_path.read_bytes(), orig_cfg.index.read_bytes()) == orig_pair

    # 2. Same-length in-place file edit between prescan and lock is also rejected fail-closed.
    galbot2 = _make_galbot_checkout(tmp_path / "galbot2")
    pre2 = registry.prescan_root(root_entry("galbot_one_golf", galbot2), galbot2)
    urdf_file = galbot2 / "urdf/galbot_one_golf.urdf"
    urdf_file.write_text(urdf_file.read_text(encoding="utf-8").replace("galbot", "TAMPER"), encoding="utf-8")
    with pytest.raises(AssetError, match="发生变化"):
        robot_assets.register_robot("galbot_one_golf", galbot2, home, pre_scan=pre2)
    assert (cfg_path.read_bytes(), orig_cfg.index.read_bytes()) == orig_pair

    # 3. Mutation inside the lock between scan_root and final swap (during index build) is rejected before swap.
    galbot3 = _make_galbot_checkout(tmp_path / "galbot3")
    real_write = asset_index.write_asset_index

    def mutate_during_index_build(cfg, *, pre_scans=None):
        result = real_write(cfg, pre_scans=pre_scans)
        (galbot3 / "LICENSE").write_text("tampered-during-build\n", encoding="utf-8")
        return result

    monkeypatch.setattr(asset_index, "write_asset_index", mutate_during_index_build)
    monkeypatch.setattr(robot_assets, "write_asset_index", mutate_during_index_build)
    with pytest.raises(AssetError, match="发生变化"):
        robot_assets.register_robot("galbot_one_golf", galbot3, home)
    assert (cfg_path.read_bytes(), orig_cfg.index.read_bytes()) == orig_pair
    assert sorted(p.name for p in cfg_path.parent.iterdir()) == ["assets.yaml"]
    assert sorted(p.name for p in orig_cfg.index.parent.iterdir()) == ["index.sqlite"]


def test_profile_install_git_check_does_not_invoke_full_environment_probe(tmp_path: Path, monkeypatch) -> None:
    forbidden_calls: list[str] = []

    def spy_forbidden(name: str):
        def _spy(*args: object, **kwargs: object) -> types.SimpleNamespace:
            del args, kwargs
            forbidden_calls.append(name)
            return types.SimpleNamespace(git_available=True)

        return _spy

    monkeypatch.setattr(preflight, "check_environment", spy_forbidden("check_environment"))
    monkeypatch.setattr(preflight, "_probe_nvidia_gpu", spy_forbidden("_probe_nvidia_gpu"))
    monkeypatch.setattr(preflight, "_check_mujoco_profile", spy_forbidden("_check_mujoco_profile"))
    monkeypatch.setattr(preflight, "_check_genesis_profile", spy_forbidden("_check_genesis_profile"))
    monkeypatch.setattr(profiles.shutil, "which", lambda cmd: "/usr/bin/git" if cmd == "git" else None)
    monkeypatch.setattr(profiles, "install_profile", lambda *a, **kw: {"status": "ok"})

    provisioner = AssetProvisioner(home=tmp_path / "home", preferences_path=tmp_path / "prefs.json")
    provisioner.start_profile_install("mujoco_lite", storage_dir=tmp_path / "storage")
    assert provisioner._thread is not None
    provisioner._thread.join(timeout=5.0)
    assert provisioner.snapshot()["status"] == "succeeded"
    assert forbidden_calls == []


def test_changing_registered_root_requires_explicit_consent(tmp_path):
    first = _make_interioragent_root(tmp_path / "old")
    second = _make_interioragent_root(tmp_path / "new")
    home = tmp_path / "home"
    import_local_asset("interioragent", first, home=home)
    with pytest.raises(AssetError, match="already points elsewhere"):
        import_local_asset("interioragent", second, home=home)
    jobs = AssetProvisioner(home=home)
    jobs.start_local_import("interioragent", second)
    assert jobs.wait(5)["status"] == "failed"
    assert Path(inspect_profiles(home=home)["items"]["interioragent"]["registered_path"]) == first
    jobs.start_local_import("interioragent", second, replace_existing=True)
    assert jobs.wait(5)["status"] == "succeeded"
    assert Path(inspect_profiles(home=home)["items"]["interioragent"]["registered_path"]) == second


def test_interrupted_snapshot_releases_staging(tmp_path, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace())
    monkeypatch.setattr(profiles, "download_snapshot", interrupt)
    with pytest.raises(KeyboardInterrupt):
        profiles.fetch_interioragent(tmp_path / "target")
    assert not list(tmp_path.iterdir())


def test_lfs_probe_is_bounded_and_releases_staging(tmp_path, monkeypatch):
    import subprocess

    def timeout(args, **kwargs):
        assert 0 < kwargs["timeout"] <= 10
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setattr(profiles.shutil, "which", lambda name: sys.executable)
    monkeypatch.setattr(profiles.subprocess, "run", timeout)
    with pytest.raises(profiles.AssetOperationError) as exc:
        profiles.fetch_interioragent(tmp_path / "target")
    assert isinstance(exc.value.__cause__, subprocess.TimeoutExpired)
    assert not list(tmp_path.iterdir())


def test_taskkill_path_rejects_relative_system_directory(tmp_path, monkeypatch):
    from jiuwensymbiosis.simulators.assets import downloads

    monkeypatch.setenv("SystemRoot", "relative")
    with pytest.raises(OSError, match="absolute"):
        downloads._taskkill_path()
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    assert downloads._taskkill_path() == tmp_path / "System32/taskkill.exe"


def test_reusing_jumper_rejects_modified_bundle_before_downloading_policies(tmp_path, monkeypatch):
    bundle = tmp_path / "jumper/out/bundle_example/jumper"
    bundle.mkdir(parents=True)
    (bundle / "bundle.json").write_text("{}")
    monkeypatch.setattr(profiles, "complete_policies", lambda *a, **kw: pytest.fail("started policy download"))
    with pytest.raises(profiles.AssetOperationError) as failure:
        profiles.install_item("jumper", storage_dir=tmp_path, home=tmp_path / "home")
    assert "bundle.json" in str(failure.value.__cause__)


@pytest.mark.parametrize("operation", ["import", "rebuild"])
def test_cancelling_a_scan_keeps_published_config_and_index(tmp_path, monkeypatch, operation):
    import threading

    from jiuwensymbiosis.simulators.assets import index

    home = tmp_path / "home"
    source = _make_interioragent_root(tmp_path / "old")
    info = import_local_asset("interioragent", source, home=home)
    config = load_config(info["config"])
    before = config.source.read_bytes(), config.index.read_bytes()
    started = threading.Event()
    release = threading.Event()

    def blocked_scan(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return scan_root(*args, **kwargs)

    monkeypatch.setattr(index, "scan_root", blocked_scan)
    jobs = AssetProvisioner(home=home)
    if operation == "import":
        jobs.start_local_import("interioragent", _make_interioragent_root(tmp_path / "new"), replace_existing=True)
    else:
        jobs.start_rebuild_index()
    try:
        assert started.wait(3)
        jobs.cancel()
    finally:
        release.set()
    assert jobs.wait(5)["status"] == "cancelled"
    assert (config.source.read_bytes(), config.index.read_bytes()) == before


@pytest.mark.parametrize("mode", ["item", "profile", "local"])
def test_conflict_before_any_scan_download_or_partial_registration(tmp_path, monkeypatch, mode):
    home, storage = tmp_path / "home", tmp_path / "new"
    registered = import_local_asset("interioragent", _make_interioragent_root(tmp_path / "old"), home=home)
    config = load_config(registered["config"])
    before = config.source.read_bytes(), config.index.read_bytes()

    def unexpected(*args, **kwargs):
        pytest.fail("started scanning or downloading before registration preflight")

    monkeypatch.setattr(profiles, "fetch_interioragent", unexpected)
    monkeypatch.setattr(profiles, "fetch_assets", unexpected)
    monkeypatch.setattr(profiles, "scan_root", unexpected)
    with pytest.raises(AssetError, match="already points elsewhere"):
        if mode == "profile":
            install_profile("genesis_nyx", storage_dir=storage, home=home, include_optional=True)
        elif mode == "item":
            profiles.install_item("interioragent", storage_dir=storage, home=home)
        else:
            import_local_asset("interioragent", tmp_path, home=home)
    assert not storage.exists()
    assert (config.source.read_bytes(), config.index.read_bytes()) == before


@pytest.mark.parametrize("command, target", [("install-item", "interioragent"), ("install-profile", "genesis_nyx")])
@pytest.mark.parametrize("replace", [False, True])
def test_download_cli_forwards_explicit_replacement(command, target, replace, monkeypatch, capsys):
    def capture(item, **kwargs):
        return {"replace": kwargs["replace_existing"]}

    monkeypatch.setattr(assets_cli, command.replace("-", "_"), capture)
    assert assets_cli.main([command, target] + (["--replace"] if replace else [])) == 0
    assert json.loads(capsys.readouterr().out)["replace"] is replace
