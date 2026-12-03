"""Unit tests for simulation environment preflight, Galbot One Golf, and profile provisioning."""

from __future__ import annotations

import hashlib
import json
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


@pytest.fixture
def dataset_space(monkeypatch):
    # Transfers in this suite use tiny offline fixtures.
    monkeypatch.setattr(profiles.shutil, "disk_usage", lambda _: types.SimpleNamespace(free=32_000_000_000))


def test_dataset_disk_space_checked_before_transfer(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles.shutil, "disk_usage", lambda _: types.SimpleNamespace(free=1))
    with pytest.raises(AssetError, match="14 GB"):
        profiles.fetch_interioragent(tmp_path / "dataset")
    assert list(tmp_path.iterdir()) == []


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
    executable = str(tmp_path / "bin" / "git")
    revision = robot_assets.REVISIONS["galbot_one_golf"][1]
    fixture = _make_galbot_checkout(tmp_path / "template")
    digests = {
        rel: hashlib.sha256((fixture / rel).read_bytes()).hexdigest()
        for rel in ("LICENSE", "urdf/galbot_one_golf.urdf")
    }
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[1] == "init":
            _make_galbot_checkout(Path(command[2]))

    def fake_head(command, **kwargs):
        return revision + "\n"

    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: executable)
    monkeypatch.setattr(robot_assets.subprocess, "run", fake_run)
    monkeypatch.setattr(robot_assets.subprocess, "check_output", fake_head)
    monkeypatch.setattr(robot_assets, "GALBOT_ONE_GOLF_DIGESTS", digests)

    dest = tmp_path / "fetched"
    robot_assets.fetch_assets("galbot_one_golf", dest)
    assert len(commands) == 5
    assert commands[3][-1] == revision
    assert (dest / "urdf/galbot_one_golf.urdf").is_file()
    monkeypatch.setitem(digests, "LICENSE", "0" * 64)
    with pytest.raises(AssetError, match="SHA256"):
        robot_assets.fetch_assets("galbot_one_golf", tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_preflight_reports_commands_without_importing_heavy_sdks(monkeypatch):
    sdk_names = {"genesis", "gs_nyx", "gs_nyx_plugin", "cv2"}
    previously_loaded = sdk_names.intersection(sys.modules)
    monkeypatch.setattr(
        preflight,
        "_probe_nvidia_gpu",
        lambda: preflight.GpuInfo(available=True, name="RTX 5090", driver_version="595.0", memory="24 GiB"),
    )
    monkeypatch.setenv("JIUWEN_MUJOCO_PYTHON", "/missing/test/interpreter")
    monkeypatch.setattr(preflight, "_dist_version", lambda name: {"usd-core": "25.11", "lerobot": "0.7.1"}.get(name))
    monkeypatch.setattr(preflight, "_has_module", lambda name: False)
    monkeypatch.setattr(preflight, "_check_git_lfs", lambda: False)
    monkeypatch.setattr(preflight.sys, "platform", "linux")

    report = check_environment()
    assert report.profiles["mujoco_lite"].status == "missing_deps"
    assert preflight.MUJOCO_INSTALL_CMD in report.profiles["mujoco_lite"].install_commands
    assert report.profiles["genesis_nyx"].status == "missing_deps"
    assert preflight.GENESIS_LINUX_INSTALL_CMD in report.profiles["genesis_nyx"].install_commands
    assert any("lerobot" in w for w in report.profiles["genesis_nyx"].warnings)
    assert any("huggingface-hub" in w for w in report.profiles["genesis_nyx"].warnings)
    assert sdk_names.intersection(sys.modules) == previously_loaded


def test_dataset_install_hint_selects_the_pinned_source_extra():
    import shlex
    import tomllib

    metadata = tomllib.loads((Path(__file__).resolve().parents[4] / "pyproject.toml").read_text())
    assert shlex.split(preflight.HF_HUB_INSTALL_CMD) == ["python", "-m", "pip", "install", "-e", ".[simulator-assets]"]
    assert metadata["project"]["optional-dependencies"]["simulator-assets"] == ["huggingface-hub==1.33.0"]


def test_preflight_marks_genesis_unsupported_on_macos(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight.sys, "platform", "darwin")
    monkeypatch.setattr(preflight, "_probe_nvidia_gpu", lambda: preflight.GpuInfo(available=False))
    monkeypatch.setenv("JIUWEN_MUJOCO_PYTHON", "/missing/test/interpreter")
    monkeypatch.setattr(preflight, "_dist_version", lambda name: None)
    report = check_environment()
    assert report.profiles["genesis_nyx"].status == "unsupported_platform"
    assert report.profiles["genesis_nyx"].platform_supported is False
    assert report.profiles["mujoco_lite"].platform_supported is True
    home = tmp_path / "home"
    assert inspect_profiles(home)["profiles"]["genesis_nyx"]["launch_preset"]["scene_id"] == "demo"
    import_local_asset("galbot_one_golf", _make_galbot_checkout(tmp_path / "galbot"), home=home)
    state = inspect_profiles(home)
    assert state["items"]["galbot_one_golf"]["installed"]
    assert state["profiles"]["genesis_nyx"]["launch_preset"] is None
    assert state["profiles"]["mujoco_lite"]["launch_preset"]["backend"] == "mujoco"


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


@pytest.mark.usefixtures("dataset_space")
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
    monkeypatch.setattr(sys, "platform", "linux")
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

    # Adding InteriorAgent + MOZ1 upgrades recommended launch preset to indoor + MOZ1.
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
    assert preset["robot_mode"] == "moz1_wheels"
    assert preset["robot_id"].startswith("library://spiritai/")
    assert preset["scene_id"].startswith("library://interioragent/")


def test_provisioner_runs_phased_background_job_and_reports_network_error(tmp_path, monkeypatch):
    home = tmp_path / "home"
    storage = tmp_path / "storage"
    prefs = tmp_path / "prefs.json"

    monkeypatch.setattr(
        profiles,
        "check_environment",
        lambda: types.SimpleNamespace(git_available=True),
    )
    monkeypatch.setattr(profiles, "fetch_assets", lambda body, dest, **kwargs: _make_galbot_checkout(dest))

    completed = []
    provisioner = AssetProvisioner(home=home, preferences_path=prefs, on_complete=completed.append)
    provisioner.start_profile_install("genesis_nyx", storage_dir=storage)
    snap = provisioner.wait(timeout=5)
    assert snap["status"] == "succeeded"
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


def test_assets_cli_doctor_and_profiles_json(tmp_path, capsys):
    home = tmp_path / "home"
    assert assets_cli.main(["doctor"]) == 0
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
        import_local_asset("interioragent", new, home=home)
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


def test_moz1_identity_survives_a_mixed_or_non_moz1_library(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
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


@pytest.mark.usefixtures("dataset_space")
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


@pytest.mark.usefixtures("dataset_space")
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


@pytest.mark.usefixtures("dataset_space")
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
