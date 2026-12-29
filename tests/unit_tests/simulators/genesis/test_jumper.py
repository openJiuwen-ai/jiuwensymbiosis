"""Jumper asset registration, bundle boundaries and shared motion capability."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from jiuwensymbiosis.simulators.adapters.jumper.policy import JumperPolicy
from jiuwensymbiosis.simulators.assets import AssetError, AssetLibrary, load_config
from jiuwensymbiosis.simulators.assets.config import RootSpec
from jiuwensymbiosis.simulators.assets.robot_assets import register_robot
from jiuwensymbiosis.simulators.assets.scanners import scan_root
from jiuwensymbiosis.simulators.common.camera import PreviewSettings


def checkout(root):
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
    source = checkout(tmp_path / "upstream")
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
        register_robot("jumper", checkout(tmp_path / "other"), home)
    assert load_config(Path(result["config"])).roots["jumper"] == source


def test_scan_refuses_missing_and_escaping_assets(tmp_path):
    spec = RootSpec(id="jumper", scanner="jumper", path=str(tmp_path))
    with pytest.raises(AssetError, match="缺失"):
        scan_root(spec, tmp_path)
    source = checkout(tmp_path)
    model = source / "assets/jumper/jumper.xml"
    model.unlink()
    model.symlink_to(Path(__file__).resolve())
    with pytest.raises(AssetError, match="离开根目录"):
        scan_root(spec, source)


def test_asset_cli_registers_without_examples_or_optional_sdks(tmp_path):
    source = checkout(tmp_path / "upstream")
    home = tmp_path / "home"
    directory = Path(__file__).parents[4] / "jiuwensymbiosis/simulators/assets"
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
        checkout(destination)

    monkeypatch.setattr(cli, "fetch_assets", fetch)
    assert (
        cli.main(["register-robot", "jumper", "--fetch", "--source", str(source), "--home", str(tmp_path / "home")])
        == 0
    )
    assert calls == [("jumper", source)]
    assert json.loads(capsys.readouterr().out)["robot_mode"] == "jumper"


def test_asset_cli_never_overwrites_an_existing_fetch_destination(tmp_path, capsys):
    from jiuwensymbiosis.simulators.assets import __main__ as cli

    source = checkout(tmp_path / "existing")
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


def _write_minimal_bundle(command, bundle_bytes: bytes) -> None:
    """`git init` 时铺一个空 bundle，让用例只验证 timeout 而能走完校验。"""
    if command[1] == "init":
        bundle = Path(command[2]) / "out" / "bundle_example" / "jumper"
        bundle.mkdir(parents=True)
        (bundle / "bundle.json").write_bytes(bundle_bytes)


def test_fetch_passes_default_timeout_to_every_git_call(tmp_path, monkeypatch):
    """默认 120 s 必须传到统一 run_download 的 6 条 git 命令。"""

    from jiuwensymbiosis.simulators.assets import downloads, robot_assets

    executable = str(tmp_path / "bin" / "git")
    bundle_bytes = json.dumps({"files": {}}).encode()
    monkeypatch.delenv(robot_assets.TIMEOUT_ENV, raising=False)
    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: executable)
    monkeypatch.setattr(robot_assets, "JUMPER_MANIFEST", hashlib.sha256(bundle_bytes).hexdigest())
    monkeypatch.setattr(robot_assets, "jumper_export_files", lambda: [])
    seen = []

    def run_dl(command, **kwargs):
        seen.append((command, kwargs.get("timeout")))
        _write_minimal_bundle(command, bundle_bytes)
        if command[-2:] == ["rev-parse", "HEAD"]:
            return robot_assets.REVISIONS["jumper"][1] + "\n"
        return ""

    monkeypatch.setattr(downloads, "run_download", run_dl)

    robot_assets.fetch_assets("jumper", tmp_path / "robot")
    assert len(seen) == 6
    assert {timeout for _, timeout in seen} == {120.0}


def test_fetch_override_timeout_is_applied(tmp_path, monkeypatch):
    from jiuwensymbiosis.simulators.assets import downloads, robot_assets

    executable = str(tmp_path / "bin" / "git")
    bundle_bytes = json.dumps({"files": {}}).encode()
    monkeypatch.setenv(robot_assets.TIMEOUT_ENV, "7.5")
    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: executable)
    monkeypatch.setattr(robot_assets, "JUMPER_MANIFEST", hashlib.sha256(bundle_bytes).hexdigest())
    monkeypatch.setattr(robot_assets, "jumper_export_files", lambda: [])
    seen_timeouts = []

    def run_dl(command, **kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        _write_minimal_bundle(command, bundle_bytes)
        if command[-2:] == ["rev-parse", "HEAD"]:
            return robot_assets.REVISIONS["jumper"][1] + "\n"
        return ""

    monkeypatch.setattr(downloads, "run_download", run_dl)

    robot_assets.fetch_assets("jumper", tmp_path / "robot")
    assert len(seen_timeouts) == 6 and set(seen_timeouts) == {7.5}
    assert robot_assets._asset_git_timeout() == 7.5


@pytest.mark.parametrize("raw", ["120s", "2m", "abc", "", "  ", "0", "-5", "nan", "inf"])
def test_fetch_rejects_invalid_git_timeout_before_creating_directories(tmp_path, monkeypatch, raw):
    """非法配置必须变成带变量名的 AssetError，且不留下空目录（important 1）。"""

    from jiuwensymbiosis.simulators.assets import downloads, robot_assets

    executable = str(tmp_path / "bin" / "git")
    monkeypatch.setenv(robot_assets.TIMEOUT_ENV, raw)
    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: executable)
    monkeypatch.setattr(downloads, "run_download", lambda *a, **k: pytest.fail("git must not run"))
    destination = tmp_path / "missing-parent" / "robot"
    with pytest.raises(AssetError, match=robot_assets.TIMEOUT_ENV):
        robot_assets.fetch_assets("jumper", destination)
    assert not destination.parent.exists()


def test_fetch_timeout_reaches_cli_json_contract(tmp_path, monkeypatch, capsys):
    """TimeoutExpired 必须收成 stderr JSON + 退出码 1，而不是 traceback（important 3）。"""

    from jiuwensymbiosis.simulators.assets import __main__ as cli
    from jiuwensymbiosis.simulators.assets import downloads, robot_assets

    executable = str(tmp_path / "bin" / "git")
    monkeypatch.delenv(robot_assets.TIMEOUT_ENV, raising=False)
    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: executable)

    def run_dl(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))

    monkeypatch.setattr(downloads, "run_download", run_dl)
    assert cli.main(["register-robot", "jumper", "--fetch", "--source", str(tmp_path / "robot")]) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    assert "timed out" in error and robot_assets.TIMEOUT_ENV in error


def test_fetch_called_process_error_reaches_cli_json_contract(tmp_path, monkeypatch, capsys):
    """CalledProcessError 同样必须收成 stderr JSON + 退出码 1。"""

    from jiuwensymbiosis.simulators.assets import __main__ as cli
    from jiuwensymbiosis.simulators.assets import downloads, robot_assets

    executable = str(tmp_path / "bin" / "git")
    monkeypatch.delenv(robot_assets.TIMEOUT_ENV, raising=False)
    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: executable)

    def run_dl(command, **kwargs):
        raise subprocess.CalledProcessError(128, command)

    monkeypatch.setattr(downloads, "run_download", run_dl)
    assert cli.main(["register-robot", "jumper", "--fetch", "--source", str(tmp_path / "robot")]) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    assert "failed with exit 128" in error


def _stub_git_phase(tmp_path, monkeypatch, rev_parse_handler):
    """让前 5 条 git 命令通过，把失败留给 rev-parse。"""
    from jiuwensymbiosis.simulators.assets import downloads, robot_assets

    executable = str(tmp_path / "bin" / "git")
    monkeypatch.delenv(robot_assets.TIMEOUT_ENV, raising=False)
    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: executable)

    def run_dl(command, **kwargs):
        if command[-2:] == ["rev-parse", "HEAD"]:
            return rev_parse_handler(command, **kwargs)
        return ""

    monkeypatch.setattr(downloads, "run_download", run_dl)
    return robot_assets


def test_fetch_rev_parse_timeout_reaches_cli_json_contract(tmp_path, monkeypatch, capsys):
    """rev-parse 超时同样要收成带变量名的 stderr JSON，且标签指向该子命令。"""

    from jiuwensymbiosis.simulators.assets import __main__ as cli

    def fail_timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))

    robot_assets = _stub_git_phase(tmp_path, monkeypatch, fail_timeout)
    assert cli.main(["register-robot", "jumper", "--fetch", "--source", str(tmp_path / "robot")]) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    assert "git rev-parse timed out after 120s" in error
    assert robot_assets.TIMEOUT_ENV in error
    assert str(tmp_path / "robot") not in error


def test_fetch_rev_parse_timeout_keeps_asset_error_as_cause(tmp_path, monkeypatch):
    """要让调用方能顺着 __cause__ 拿到原始 TimeoutExpired，而不是只剩一段文案。"""

    trigger = subprocess.TimeoutExpired(["git", "rev-parse"], 120)
    robot_assets = _stub_git_phase(tmp_path, monkeypatch, lambda cmd, **kw: (_ for _ in ()).throw(trigger))
    with pytest.raises(robot_assets.AssetError) as excinfo:
        robot_assets.fetch_assets("jumper", tmp_path / "robot")
    assert excinfo.value.__cause__ is trigger


def test_fetch_rev_parse_exit_reaches_cli_json_contract(tmp_path, monkeypatch, capsys):
    """rev-parse 非零退出要报出标签与退出码，不能退化成裸 traceback。"""

    from jiuwensymbiosis.simulators.assets import __main__ as cli

    _stub_git_phase(
        tmp_path,
        monkeypatch,
        lambda cmd, **kw: (_ for _ in ()).throw(subprocess.CalledProcessError(1, cmd)),
    )
    assert cli.main(["register-robot", "jumper", "--fetch", "--source", str(tmp_path / "robot")]) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    assert "git rev-parse failed with exit 1" in error


def test_asset_git_timeout_accepts_plain_and_fractional_seconds(monkeypatch):
    """正整数与带小数秒都要接受；空白要 trim 掉而不是当成非法值。"""

    from jiuwensymbiosis.simulators.assets import robot_assets

    monkeypatch.setenv(robot_assets.TIMEOUT_ENV, "  7.5  ")
    assert robot_assets._asset_git_timeout() == 7.5
    monkeypatch.setenv(robot_assets.TIMEOUT_ENV, "600")
    assert robot_assets._asset_git_timeout() == 600.0
    monkeypatch.delenv(robot_assets.TIMEOUT_ENV, raising=False)
    assert robot_assets._asset_git_timeout() == 120.0


def test_publish_directory_publishes_atomically_and_preserves_existing_destination(tmp_path, monkeypatch):
    """Atomic publish succeeds on fresh path, refuses existing destination, and cleans placeholder on replace failure."""

    from jiuwensymbiosis.simulators.assets.downloads import publish_directory

    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "marker.txt").write_text("payload", encoding="utf-8")
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "user-file.txt").write_text("important", encoding="utf-8")

    with pytest.raises(FileExistsError):
        publish_directory(staged, existing)
    assert (existing / "user-file.txt").read_text(encoding="utf-8") == "important"
    assert staged.is_dir()

    broken_dest = tmp_path / "broken"
    real_replace = Path.rename

    def fail_replace(self, target):
        if target == broken_dest:
            raise OSError("simulated rename failure")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "rename", fail_replace)
    with pytest.raises(OSError, match="simulated rename failure"):
        publish_directory(staged, broken_dest)
    assert not broken_dest.exists()

    monkeypatch.setattr(Path, "rename", real_replace)
    final_dest = tmp_path / "final"
    assert publish_directory(staged, final_dest) == final_dest
    assert (final_dest / "marker.txt").read_text(encoding="utf-8") == "payload"
    assert not staged.exists()


def test_publish_checkout_retries_after_windows_rename_refusal(tmp_path, monkeypatch):
    """Windows 的 rename 即使目标是空目录也报 WinError 183，必须删占位后重试一次。

    POSIX 上无论有没有这段回退 rename 都会成功，所以只断言「最终成功」没有判别力。
    这里让第一次 rename 抛出 Windows 形态的错误，断言回退真的删了空占位并重试成功。
    """

    from jiuwensymbiosis.simulators.assets import robot_assets

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "marker.txt").write_text("payload")
    destination = tmp_path / "destination"
    destination.mkdir()

    real_rename = Path.rename
    calls = {"count": 0}

    def flaky_rename(self, target):
        calls["count"] += 1
        if calls["count"] == 1:
            raise FileExistsError(17, "File exists") if os.name != "nt" else OSError(183, "WinError 183")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky_rename)
    monkeypatch.setattr(robot_assets.os, "name", "nt")

    robot_assets._publish_checkout(checkout, destination)

    assert calls["count"] == 2, "rename 应当重试一次"
    assert (destination / "marker.txt").read_text() == "payload"
    assert not checkout.exists()


def test_publish_checkout_refuses_to_delete_a_non_empty_destination(tmp_path, monkeypatch):
    """占位必须仍是空目录；目标被写入内容时只能报错，绝不替用户删文件。"""

    from jiuwensymbiosis.simulators.assets import robot_assets

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "marker.txt").write_text("payload")
    destination = tmp_path / "destination"
    destination.mkdir()
    (destination / "user-file.txt").write_text("important")

    def refuse(self, target):
        raise OSError(183, "WinError 183")

    monkeypatch.setattr(Path, "rename", refuse)
    monkeypatch.setattr(robot_assets.os, "name", "nt")

    with pytest.raises(robot_assets.AssetError, match="non-empty destination"):
        robot_assets._publish_checkout(checkout, destination)
    assert (destination / "user-file.txt").read_text() == "important"


def test_git_failure_maps_oserror_to_asset_error_naming_the_command():
    """git 在 which 与 Popen 之间消失/失权时，文案要点名是哪条命令，而不是裸 OS 错误。"""

    from jiuwensymbiosis.simulators.assets import robot_assets

    revision = robot_assets.REVISIONS["jumper"][1]
    error = robot_assets._git_failure(PermissionError(13, "Permission denied"), "git fetch", 120.0, "jumper", revision)
    assert isinstance(error, robot_assets.AssetError)
    assert "git fetch" in str(error)
    assert "Permission denied" in str(error)


def test_git_failure_does_not_leak_the_temporary_checkout_path():
    """无法归类时也不能原样拼接 cause，否则临时目录会进用户可见的报错。"""

    from jiuwensymbiosis.simulators.assets import robot_assets

    revision = robot_assets.REVISIONS["jumper"][1]
    secret = "/tmp/.robot-assets-deadbeef/checkout"

    class Bare(subprocess.SubprocessError):
        pass

    error = robot_assets._git_failure(Bare(f"boom {secret}"), "git init", 120.0, "jumper", revision)
    assert secret not in str(error)
    assert "git init" in str(error)


def test_fetch_pinned_git_repo_converts_oserror_and_reaps_process_group(tmp_path, monkeypatch):
    """Unified git runner maps OSError via error_mapper and runs in an isolated process group."""

    from jiuwensymbiosis.simulators.assets import downloads, robot_assets

    revision = robot_assets.REVISIONS["jumper"][1]
    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: "/missing/git")

    def boom(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(downloads.subprocess, "Popen", boom)
    with pytest.raises(robot_assets.AssetError, match="git init"):
        robot_assets.fetch_assets("jumper", tmp_path / "robot")
    assert not (tmp_path / "robot").exists()
    assert revision == robot_assets.REVISIONS["jumper"][1]


def test_fetch_uses_resolved_git_and_verifies_downloaded_bundle(tmp_path, monkeypatch):
    from jiuwensymbiosis.simulators.assets import downloads, robot_assets

    executable = str(tmp_path / "bin" / "git")
    revision = robot_assets.REVISIONS["jumper"][1]
    model = b"downloaded-model"
    rel = "tasks/jumper/dance_waist/out/example/actor.onnx"
    digest = hashlib.sha256(model).hexdigest()
    monkeypatch.setattr(robot_assets, "jumper_export_files", lambda: [("dance_waist", "actor.onnx", rel, digest)])
    manifest = json.dumps({"files": {"model.onnx": {"sha256": hashlib.sha256(model).hexdigest()}}}).encode()
    commands = []

    def run_dl(command, **kwargs):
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
        if command[-2:] == ["rev-parse", "HEAD"]:
            return revision + "\n"
        return ""

    monkeypatch.setattr(robot_assets.shutil, "which", lambda name: executable)
    monkeypatch.setattr(downloads, "run_download", run_dl)
    monkeypatch.setattr(robot_assets, "JUMPER_MANIFEST", hashlib.sha256(manifest).hexdigest())
    destination = tmp_path / "robot"
    robot_assets.fetch_assets("jumper", destination)
    assert len(commands) == 6 and commands[3][-1] == revision
    assert (destination / "out" / "bundle_example" / "jumper" / "model.onnx").read_bytes() == model
    assert (destination / rel).read_bytes() == model


def test_bundle_file_digest_and_path_boundary(tmp_path):
    policy = object.__new__(JumperPolicy)
    policy.root = tmp_path
    data = b"original-model"
    (tmp_path / "model.onnx").write_bytes(data)
    policy.manifest = {"files": {"model.onnx": {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}}
    assert policy.file("model.onnx") == tmp_path / "model.onnx"
    (tmp_path / "model.onnx").write_bytes(b"tampered-model")
    with pytest.raises(ValueError, match="digest"):
        policy.file("model.onnx")
    with pytest.raises(ValueError, match="outside"):
        policy.file("../outside")


def test_shared_agent_accepts_policy_locomotion_without_video(tmp_path, monkeypatch):
    import time

    from jiuwensymbiosis.simulators.common.agent import make_session
    from jiuwensymbiosis.simulators.common.preview import SimulationPreview
    from jiuwensymbiosis.tools.builder import list_tool_meta

    preview = SimulationPreview(state_dir=tmp_path)
    state = {
        "state": "ready",
        "measured_at": time.monotonic(),
        "scene": {"instance_id": "jumper"},
        "robot": {"control_mode": "policy_locomotion"},
    }
    monkeypatch.setattr(preview, "status", lambda: state)
    with make_session(preview) as session:
        assert {tool["name"] for tool in list_tool_meta(session.api, env=session.env)} >= {
            "navigate_relative",
            "rotate_base",
        }
        assert session.env.supports_lateral
        assert session.env.capabilities == {"motion.base"}
        assert preview._motion_owner
    assert preview._motion_owner is None


@pytest.mark.parametrize("enabled", [False, True])
def test_policy_actions_are_capability_gated_and_do_not_claim_payload(tmp_path, monkeypatch, enabled):
    import time

    from jiuwensymbiosis.api.actions import ACTIONS
    from jiuwensymbiosis.simulators.common.agent import make_session, simulation_tools
    from jiuwensymbiosis.simulators.common.preview import SimulationPreview
    from jiuwensymbiosis.tools.builder import list_tool_meta
    from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool

    preview = SimulationPreview(state_dir=tmp_path)
    state = {
        "state": "ready",
        "measured_at": time.monotonic(),
        "scene": {"instance_id": "jumper"},
        "robot": {"control_mode": "policy_locomotion", "policy_actions": ["jump", "set_gripper"]},
    }
    monkeypatch.setattr(preview, "status", lambda: state)
    with make_session(preview, actions_enabled=enabled) as session:
        names = {tool["name"] for tool in list_tool_meta(session.api, env=session.env)}
        extra_names = {tool.card.name for tool in simulation_tools(session.api)}
        assert ({"open_gripper", "close_gripper"} <= names) is enabled
        assert ("jump" in extra_names) is enabled
        assert {"jump", "set_gripper"}.isdisjoint(names)
        assert "jump" not in RobotControlTool(session.api, env=session.env).available_actions
    assert {"jump", "set_gripper"}.isdisjoint(ACTIONS)


@pytest.mark.parametrize(("action", "closed"), [("open_gripper", False), ("close_gripper", True)])
@pytest.mark.parametrize("side", [None, "left", "right"])
@pytest.mark.parametrize("ok", [False, True])
async def test_shared_gripper_dispatch_preserves_side_and_never_invents_payload(action, closed, side, ok):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.simulators.common.agent import JumperApi, JumperEnv
    from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool, read_grasp_confirmation

    driver = SimpleNamespace(
        actions_enabled=True,
        observation_mode="visual",
        policy_action=Mock(return_value={"ok": ok, "settled": ok, "grasp_verified": False}),
    )
    env = JumperEnv(driver)
    api = JumperApi(env)
    tool = RobotControlTool(api, env=env)
    assert "set_gripper" not in tool.available_actions
    meta = getattr(api, action).__tool_meta__
    assert meta.input_params["properties"]["effector"]["enum"] == ["left", "right"]
    assert meta.input_params["properties"]["effector"]["default"] is None
    # Width/force are accepted hints; no force/width controller is invented.
    params = {"width_mm": 42.0} if not closed else {"force_n": 5.0}
    if side is not None:
        params["effector"] = side
    result = await tool.invoke({"action": action, "params": params})
    assert result.success
    returned = result.data["result"]
    assert returned["ok"] is ok
    assert returned["state"] == (("closed" if closed else "open") if ok else "unconfirmed")
    driver.policy_action.assert_called_once_with("set_gripper", side=side or "left", closed=closed)
    assert "payload.held" not in api.memory.self_state
    if closed:
        assert read_grasp_confirmation(api, returned) is None
        assert not api.trust_command_grasp
    elif ok:
        assert (f"payload.clear:{side}" if side is not None else "payload.clear") in api.memory.self_state


@pytest.mark.parametrize("action", ["open_gripper", "close_gripper"])
@pytest.mark.parametrize("side", ["default", "middle", None])
def test_jumper_gripper_rejects_invalid_side_before_dispatch(action, side):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.simulators.common.agent import JumperApi, JumperEnv

    driver = SimpleNamespace(actions_enabled=True, observation_mode="visual", policy_action=Mock())
    api = JumperApi(JumperEnv(driver))
    with pytest.raises(ValueError, match="left/right"):
        getattr(api, action)(side=side)
    driver.policy_action.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "state"),
    [
        ("ground_truth", {"runtime_backend": "mujoco"}),
        ("perception", {"runtime_backend": "mujoco"}),
        ("perception", {"runtime_backend": "genesis_raster"}),
    ],
)
def test_unimplemented_observation_backends_fail_before_exposing_tools(tmp_path, monkeypatch, mode, state):
    from jiuwensymbiosis.simulators.common.agent import make_session
    from jiuwensymbiosis.simulators.common.preview import SimulationPreview

    preview = SimulationPreview(state_dir=tmp_path)
    monkeypatch.setattr(preview, "status", lambda: {"state": "ready", **state})
    with pytest.raises(ValueError, match="尚未接入"):
        make_session(preview, observation_mode=mode)
    assert preview._motion_owner is None


@pytest.fixture
def policy_motion(monkeypatch):
    import sys
    from collections import deque
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    import numpy as np

    from jiuwensymbiosis.simulators.adapters.jumper.motion import JumperMotion
    from jiuwensymbiosis.simulators.common import base_motion

    monkeypatch.setitem(sys.modules, "base_motion", base_motion)

    fsm = NS(mode="locomotion", running_policy=True)
    events = deque()
    policy = NS(
        fsm=fsm,
        wire=["LF_J4_joint", "RF_J4_joint"],
        dt=0.001,
        posture={},
        trigger_axes={},
        key_events=events,
        cancel_keys=events.clear,
        arm_pose=Mock(),
        operators=False,
        use_operators=Mock(),
        tap_mode=Mock(side_effect=lambda mode: events.extend([(mode, True), (mode, False)])),
    )
    policy.use_operators.side_effect = lambda enabled: setattr(policy, "operators", enabled)
    contact = NS(geom1=0, geom2=1)
    robot = NS(
        actions={"jump", "set_gripper"},
        policy=policy,
        stop=Mock(),
        model=NS(geom_bodyid=np.asarray([0, 1])),
        data=NS(qpos=np.asarray([0.0, 0.0, 0.105, 0.0, 0.0]), qvel=np.zeros(2), contact=[contact] * 3),
        qids=np.asarray([3, 4]),
        vids=np.asarray([0, 1]),
        targets=np.zeros(2),
    )
    robot.observe_base = lambda: {
        "position_m": robot.data.qpos[:3].tolist(),
        "linear_velocity_m_s": [0.0, 0.0, 0.0],
        "angular_velocity_rad_s": [0.0, 0.0, 0.0],
    }
    return JumperMotion(robot, NS(active=False)), robot


def jump_request(**changes):
    return {
        "id": "one",
        "scene_instance_id": "scene",
        "config_revision": 0,
        "lease_until": 10.0,
        "cancelled": False,
        "kind": "jump",
        **changes,
    }


def accept(motion, request):
    motion.accept_request(request, scene_id="scene", revision=0, now=1.0, step=0)


@pytest.mark.parametrize("changes", [{"cancelled": True}, {"lease_until": 0.0}, {"config_revision": 1}])
def test_expired_or_foreign_policy_request_never_triggers_controller(policy_motion, changes):
    motion, robot = policy_motion
    accept(motion, jump_request(**changes))
    motion.tick(0.01, 1)
    robot.policy.tap_mode.assert_not_called()
    assert not motion.active


def test_cancellation_before_native_tick_clears_queued_jump(policy_motion):
    motion, robot = policy_motion
    accept(motion, jump_request())
    motion.tick(0.01, 1)
    assert robot.policy.key_events
    accept(motion, jump_request(cancelled=True))
    assert not robot.policy.key_events
    for step in range(120):
        motion.tick(0.01, step)
    assert motion.result["settled"] and not motion.result["ok"]


def test_optional_mode_requires_its_installed_export(policy_motion):
    motion, robot = policy_motion
    accept(motion, jump_request(kind="dance_crab"))
    for step in range(120):
        motion.tick(0.01, step)
    robot.policy.tap_mode.assert_not_called()
    assert motion.result["reason"] == "policy_unavailable"


def test_cancelled_arm_pose_releases_held_modifier_in_five_foot_mode(policy_motion):
    from unittest.mock import Mock

    motion, robot = policy_motion
    robot.actions.add("claw_pose")
    motion.claw_side = "left"
    robot.policy.fsm.mode = "claw_left"
    robot.policy.arm_pose = Mock(side_effect=lambda *_: robot.policy.key_events.append(("key_left_alt", True)))
    request = jump_request(kind="claw_pose", params={"side": "left", "pose": "web_up"})
    accept(motion, request)
    motion.tick(0.01, 1)
    assert robot.policy.key_events
    accept(motion, {**request, "cancelled": True})
    assert not robot.policy.key_events
    for step in range(120):
        motion.tick(0.01, step)
    assert not motion.result["ok"] and motion.result["settled"]


def test_cancelled_unstarted_closure_does_not_leave_false_closed_state(policy_motion):
    from unittest.mock import Mock

    motion, robot = policy_motion
    robot.policy.claw = Mock(side_effect=lambda side, closed: robot.policy.key_events.append(("space", closed)))
    request = jump_request(kind="set_gripper", side="left", closed=True)
    accept(motion, request)
    motion.tick(0.01, 1)
    assert motion.claw_closed and robot.policy.key_events
    accept(motion, {**request, "cancelled": True})
    assert not robot.policy.key_events
    assert motion.claw_side is None and not motion.claw_closed
    for step in range(300):
        motion.tick(0.01, step)
    assert motion.result["settled"] and not robot.policy.operators


@pytest.mark.parametrize("flight", [False, True])
def test_jump_requires_measured_flight_and_landing_and_deduplicates(policy_motion, flight):
    motion, robot = policy_motion
    request = jump_request()
    accept(motion, request)
    motion.tick(0.01, 1)
    robot.policy.key_events.clear()
    robot.policy.fsm.mode = "jump"
    if flight:
        robot.data.qpos[2] = 0.22
        robot.data.contact = []
    for _ in range(100):
        motion.sample_physics()
    assert motion.active
    robot.data.qpos[2] = 0.105
    from types import SimpleNamespace

    robot.data.contact = [SimpleNamespace(geom1=0, geom2=1)] * 3
    robot.policy.fsm.mode = "locomotion"
    for step in range(120):
        motion.tick(0.01, step)
    assert motion.result["ok"] is flight
    assert motion.result["settled"]
    accept(motion, request)
    assert not motion.active
    robot.policy.tap_mode.assert_called_once_with("jump")


def test_closed_claw_blocks_jump_without_releasing_it(policy_motion):
    motion, robot = policy_motion
    motion.claw_side, motion.claw_closed = "left", True
    accept(motion, jump_request())
    for step in range(120):
        motion.tick(0.01, step)
    assert motion.result["reason"] == "gripper_requires_open" and not motion.result["ok"]
    assert motion.claw_closed
    robot.policy.tap_mode.assert_not_called()


def test_policy_feedback_keeps_physical_measurements_private():
    from jiuwensymbiosis.simulators.common.visual_policy import policy_feedback

    result = policy_feedback(
        {
            "kind": "jump",
            "ok": True,
            "settled": True,
            "flight_s": 0.2,
            "max_height_m": 123.456,
            "after": {"position_m": [1, 2, 3]},
        }
    )
    assert result["airborne"]
    assert "123.456" not in str(result) and "position_m" not in str(result)


@pytest.mark.parametrize(
    "state",
    [
        {"state": "stopped"},
        {"state": "starting"},
        {"state": "reconfiguring"},
        {"state": "ready", "settings": {"robot_mode": "jumper"}},
        {"state": "ready", "settings": {"robot_mode": "jumper"}, "robot": {"policy_actions": ["jump"]}},
    ],
)
def test_session_never_silently_drops_unconfirmed_policy_tools(state):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.simulators.common.agent import make_session

    preview = SimpleNamespace(status=lambda: state, acquire_motion=Mock())
    with pytest.raises(ValueError, match="后台"):
        make_session(preview)
    preview.acquire_motion.assert_not_called()


def test_missing_native_key_mapping_is_an_explicit_error():
    from collections import deque

    policy = JumperPolicy.__new__(JumperPolicy)
    policy.mode_keys = {"jump": "key_x"}
    policy.claw_keys = {"left": "space"}
    policy.key_events = deque()
    with pytest.raises(ValueError, match="mode key: claw_left"):
        policy.tap_mode("claw_left")
    with pytest.raises(ValueError, match="claw key: None"):
        policy.claw(None, False)
    assert not policy.key_events


@pytest.mark.parametrize("mode", ["safe", "jump", "gesture_hello"])
def test_claw_rejects_unsupported_native_start_without_handoff(policy_motion, mode):
    from unittest.mock import Mock

    motion, robot = policy_motion
    robot.policy.fsm.mode = mode
    robot.policy.claw = Mock()
    accept(motion, jump_request(kind="set_gripper", side="left", closed=True))
    for step in range(120):
        motion.tick(0.01, step)
    assert not motion.result["ok"]
    assert motion.result["reason"] in {"policy_state_invalid", "policy_safe"}
    robot.policy.use_operators.assert_not_called()
    robot.policy.claw.assert_not_called()


def test_unknown_claw_side_never_queues_a_release(policy_motion):
    from unittest.mock import Mock

    motion, robot = policy_motion
    robot.policy.fsm.mode = "claw_left"
    robot.policy.claw = Mock()
    accept(motion, jump_request())
    for step in range(120):
        motion.tick(0.01, step)
    assert motion.result["reason"] == "gripper_state_unknown"
    assert not motion.active
    robot.policy.claw.assert_not_called()
    robot.policy.tap_mode.assert_not_called()


@pytest.mark.parametrize("kind", ["jump", "set_gripper", "navigate"])
@pytest.mark.parametrize("error", [RuntimeError, KeyError])
def test_native_handoff_error_finishes_task_without_escaping_tick(policy_motion, kind, error):
    motion, robot = policy_motion
    robot.policy.use_operators.side_effect = error("controller mismatch")
    accept(motion, jump_request(kind=kind, side="left", closed=True, dx=0.1, dy=0.0, dyaw=0.0))
    for step in range(120):
        motion.tick(0.01, step)
    assert not motion.active
    assert motion.result["settled"] and not motion.result["ok"]
    assert motion.result["reason"] == "policy_transition_failed"
    assert not robot.policy.key_events


@pytest.mark.parametrize("side", ["left", "right", None])
@pytest.mark.parametrize("failure", ["close_gripper", "navigate_relative"])
async def test_jumper_failure_blocks_shared_recovery_before_any_release(side, failure):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.rails.recovery import RecoveryRail, recover_session
    from jiuwensymbiosis.simulators.common.agent import JumperApi, JumperEnv, SimulationDriver
    from jiuwensymbiosis.tools.dispatch import ActionDispatch, begin_dispatch, dispatch_scope
    from tests.helpers import FakeCtx

    gripper = {} if side is None else {"side": side, "closed_command": True}
    failed = {"ok": False, "settled": True, "reason": "gripper_requires_open"}
    preview = SimpleNamespace(
        status=lambda: {"state": "ready", "measured_at": time.monotonic(), "robot": {"gripper": gripper}},
        policy_action=Mock(return_value=failed),
        navigate_relative=Mock(return_value=failed),
    )
    driver = SimulationDriver(preview)
    driver.policy_actions = ("jump", "set_gripper")
    driver.owner = "test-owner"
    env = JumperEnv(driver)
    api = JumperApi(env)
    session = SimpleNamespace(api=api, env=env)
    assert env.holding_payload is None
    from jiuwensymbiosis.api.world_state import current_tokens

    assert "payload.held" not in current_tokens(session)
    if failure == "close_gripper":
        assert not api.close_gripper(effector=side or "left")["ok"]
    else:
        assert not api.navigate_relative(0.1)["ok"]
    assert driver.cancelled.is_set()
    preview.policy_action.reset_mock()
    preview.navigate_relative.reset_mock()
    assert recover_session(session, release=True, home=True, log_prefix="test") == (False, False)

    async def recover_failed_dispatch():
        ctx = FakeCtx(tool_name=failure, tool_args={})
        state = ActionDispatch(started=True, finished=True, failed=True)
        with dispatch_scope():
            begin_dispatch(ctx, state)
            await RecoveryRail(session).on_tool_exception(ctx)
        assert state.recovered

    await recover_failed_dispatch()
    preview.policy_action.assert_not_called()
    preview.navigate_relative.assert_not_called()

    # Control case: without the driver's cancellation gate the same rail
    # attempts to open the gripper on this mock preview.
    driver.cancelled.clear()
    await recover_failed_dispatch()
    preview.policy_action.assert_called_once()
    assert preview.policy_action.call_args.kwargs["closed"] is False


@pytest.mark.parametrize("closed", [False, True])
def test_claw_completion_survives_mode_exit_without_resetting_closed_fingers(policy_motion, closed):
    from unittest.mock import Mock

    motion, robot = policy_motion
    robot.policy.claw = Mock()
    accept(motion, jump_request(kind="set_gripper", side="left", closed=closed))
    motion.tick(0.01, 1)
    robot.policy.fsm.mode = "claw_left"
    robot.targets[0] = robot.data.qpos[3] = 0.1 if closed else -0.8
    # Observe completion in the official claw mode before the FSM hands back control.
    motion.tick(0.01, 2)
    robot.policy.fsm.mode = "locomotion"
    for step in range(3, 250):
        motion.tick(0.01, step)
    assert not motion.active
    assert motion.result["ok"] and motion.result["settled"]
    assert robot.policy.operators is closed


@pytest.mark.parametrize("side", ["left", "right"])
def test_other_claw_cannot_clear_global_payload_while_one_claw_is_closed(policy_motion, side):
    motion, robot = policy_motion
    motion.claw_side, motion.claw_closed = side, True
    other = "right" if side == "left" else "left"
    accept(motion, jump_request(kind="set_gripper", side=other, closed=False))
    for step in range(120):
        motion.tick(0.01, step)
    assert not motion.result["ok"] and motion.result["reason"] == "gripper_requires_open"
    assert motion.claw_closed and motion.claw_side == side


@pytest.mark.parametrize("closed", [None, True, False])
async def test_simulation_jump_tool_requires_open_claw_and_invalidates_sensing(closed):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.api.actions import ACTIONS
    from jiuwensymbiosis.env.base import KNOWN_CAPABILITIES
    from jiuwensymbiosis.simulators.common.agent import JumperApi, JumperEnv, SimulationDriver, simulation_tools

    gripper = {} if closed is None else {"closed_command": closed}
    result = {"ok": True, "settled": True, "kind": "jump", "flight_s": 0.12, "reason": "reached"}
    preview = SimpleNamespace(
        status=lambda: {"state": "ready", "measured_at": time.monotonic(), "robot": {"gripper": gripper}},
        policy_action=Mock(return_value=result),
    )
    driver = SimulationDriver(preview)
    driver.policy_actions = ("jump", "set_gripper")
    driver.owner = "test-owner"
    api = JumperApi(JumperEnv(driver))
    api.memory.record_location("box", "locate_target", {"ok": True})
    api.memory.self_state = frozenset({"body.home", "payload.clear"})
    api.last_detection = {"label": "box"}
    (tool,) = simulation_tools(api)
    assert tool.card.name == "jump" and "jump" not in ACTIONS
    assert "motion.jump" not in KNOWN_CAPABILITIES
    if closed is False:
        feedback = await tool.invoke({})
        assert feedback["ok"] and feedback["settled"] and feedback["airborne"]
        assert "flight_s" not in feedback
        assert not api.memory.locations and api.last_detection is None
        assert "body.home" not in api.memory.self_state
        assert "payload.held" not in api.memory.self_state
        preview.policy_action.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match="夹爪闭合或状态未知"):
            await tool.invoke({})
        preview.policy_action.assert_not_called()
    driver.cancelled.set()
    with pytest.raises(RuntimeError, match="任务已取消"):
        await tool.invoke({})
    driver.cancelled.clear()
    driver.actions_enabled = False
    assert not simulation_tools(api)
    with pytest.raises(RuntimeError, match="仿真控制已关闭"):
        await tool.invoke({})
