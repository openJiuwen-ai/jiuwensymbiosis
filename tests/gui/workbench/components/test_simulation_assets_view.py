# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Component tests for the WebUI simulation assets onboarding page and Layout bridge."""

from __future__ import annotations

import json
import shlex
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from nicegui import context, ui

from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.simulators.assets import AssetProvisioner, profiles
from jiuwensymbiosis.simulators.assets.preflight import (
    EnvironmentPreflight,
    GpuInfo,
    ProfilePreflight,
)
from jiuwensymbiosis_gui.workbench.pages.simulation_assets_view import SimulationAssetsView


def _fake_env(*, genesis_ready: bool = False) -> EnvironmentPreflight:
    return EnvironmentPreflight(
        platform="linux",
        machine="x86_64",
        python_version="3.12.3",
        python_executable="/usr/bin/python3",
        git_available=True,
        git_lfs_available=True,
        huggingface_hub_available=True,
        gpu=GpuInfo(available=True, name="RTX Test", driver_version="595.0", memory="24 GiB"),
        profiles={
            "mujoco_lite": ProfilePreflight(
                profile_id="mujoco_lite",
                title="Profile 1 · 轻量仿真（MuJoCo）",
                backend="mujoco",
                status="missing_deps",
                ready=False,
                platform_supported=True,
                summary="缺少 MuJoCo 依赖",
                missing=["mujoco-core"],
                install_commands=["python -m pip install -e '.[gui,mujoco,jumper,microduck]'"],
            ),
            "genesis_nyx": ProfilePreflight(
                profile_id="genesis_nyx",
                title="Profile 2 · 写实室内仿真（Genesis / Nyx）",
                backend="genesis",
                status="ready" if genesis_ready else "missing_deps",
                ready=genesis_ready,
                platform_supported=True,
                summary="Genesis 已就绪" if genesis_ready else "缺少 Genesis 依赖",
                missing=[] if genesis_ready else ["genesis-world"],
                install_commands=[] if genesis_ready else ["python -m pip install -e '.[gui,genesis]'"],
            ),
        },
    )


def _make_galbot(dest: Path) -> Path:
    (dest / "urdf/meshes/collision").mkdir(parents=True, exist_ok=True)
    (dest / "LICENSE").write_text("Apache-2.0", encoding="utf-8")
    (dest / "urdf/meshes/collision/base.stl").write_bytes(b"solid b\nendsolid b\n")
    (dest / "urdf/galbot_one_golf.urdf").write_text(
        '<robot name="g"><link name="base"><collision><geometry><mesh filename="meshes/collision/base.stl"/></geometry></collision></link></robot>',
        encoding="utf-8",
    )
    return dest


def _make_moz1(root: Path) -> Path:
    moz = root / "moz1"
    (moz / "urdf/meshes").mkdir(parents=True, exist_ok=True)
    (moz / "config.yaml").write_text("asset_path: moz1.usda\n", encoding="utf-8")
    (moz / "moz1.usda").write_text("#usda 1.0\n", encoding="utf-8")
    (moz / "urdf/meshes/b.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    (moz / "urdf/moz1.urdf").write_text(
        '<robot name="m"><link name="base"><visual><geometry><mesh filename="meshes/b.obj"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    (moz / "urdf/export_manifest.json").write_text(
        json.dumps({"source": "../moz1.usda", "urdf": "moz1.urdf"}), encoding="utf-8"
    )
    return root


@pytest.fixture
def page_slot():
    return context.client.content


def test_simulation_assets_view_install_confirm_storage_and_launch(tmp_path, monkeypatch, page_slot):
    home = tmp_path / "home"
    prefs = tmp_path / "prefs.json"
    storage = tmp_path / "assets_store"

    monkeypatch.setattr(profiles.shutil, "which", lambda cmd: "/usr/bin/git" if cmd == "git" else None)
    monkeypatch.setattr(profiles, "fetch_assets", lambda body, dest, **kwargs: _make_galbot(dest))

    launched: list[tuple[dict, str | None]] = []
    changed: list[bool] = []
    provisioner = AssetProvisioner(home=home, preferences_path=prefs)

    model = ModelSpec(model_name="", api_key="", api_base="")
    with page_slot:
        view = SimulationAssetsView(
            provisioner=provisioner,
            model=lambda: model,
            open_simulation=lambda preset, prompt: launched.append((preset, prompt)),
            open_models=lambda: None,
            on_assets_changed=lambda: changed.append(True),
            home=home,
            preferences_path=prefs,
            env_checker=lambda: _fake_env(genesis_ready=True),
        )

    assert "尚未配置" in view._model_status.text
    model = ModelSpec(model_name="review-model", api_key="test-key")
    view.refresh()
    assert "已配置" in view._model_status.text and "review-model" in view._model_status.text
    assert "test-key" not in view._model_status.text
    assert "0/1" in view._env_summary_badge.text
    assert "暂不能启动仿真" in view._launch_condition.text
    assert not view._env_details.value
    view._select_profile("genesis_nyx")
    assert "1/1" in view._env_summary_badge.text
    assert "1 个预设通过体检" in view._launch_condition.text
    assert not view._env_details.value
    view._confirm_item_install("interioragent")
    confirmation = " ".join(label.text for label in view._confirm_licenses.descendants() if isinstance(label, ui.label))
    assert "14 GB" in confirmation and "InteriorAgent Terms of Use" in confirmation
    view._confirm_dialog.close()
    assert provisioner.snapshot()["status"] == "idle"

    # Save custom storage directory
    view._storage_input.set_value(str(storage))
    view._save_storage()
    assert Path(view._storage_input.value) == storage.resolve()

    # Confirmation dialog opens before downloading Profile 2
    view._confirm_profile_install("genesis_nyx")
    assert view._confirm_dialog.value is True
    assert "Galbot One Golf" in view._confirm_title.text or "Profile 2" in view._confirm_title.text
    view._run_confirmed()
    snap = provisioner.wait(timeout=5)
    assert snap["status"] == "succeeded"

    # Polling finishes UI transition and fires on_assets_changed
    view._poll_job()
    assert changed == [True]
    assert view._catalog_data["items"]["galbot_one_golf"]["installed"] is True

    # Local MOZ1 import via dialog
    moz_root = _make_moz1(tmp_path / "SpiritAIAssets/Robots")
    view._open_import_dialog("moz1")
    assert view._import_dialog.value is True
    view._import_path_input.set_value(str(moz_root))
    view._submit_local_import()
    assert provisioner.wait(timeout=5)["status"] == "succeeded"
    view._poll_job()
    assert view._catalog_data["items"]["moz1"]["installed"] is True

    view._open_import_dialog("moz1")
    assert view._import_replace.visible and not view._import_replace.value
    assert str(moz_root) in view._import_replace.text
    view._import_replace.set_value(True)
    view._import_dialog.close()
    view._open_import_dialog("moz1")
    assert not view._import_replace.value
    view._import_dialog.close()

    # Launch preset passes through cleanly
    preset = view._catalog_data["profiles"]["genesis_nyx"]["launch_preset"]
    view._launch_preset("genesis_nyx")
    view._launch_preset(None, prompt="查询当前场景状态")
    assert launched == [(preset, None), (None, "查询当前场景状态")]


def test_layout_open_simulation_preset_switches_tab_and_posts_message(tmp_path, monkeypatch, page_slot):
    from jiuwensymbiosis_gui.workbench import registry
    from jiuwensymbiosis_gui.workbench.app_state import AppState
    from jiuwensymbiosis_gui.workbench.layout import Layout
    from jiuwensymbiosis_gui.workbench.model_preferences import ModelPreferences
    from jiuwensymbiosis_gui.workbench.pages import model_view
    from tests.gui.workbench.unit.test_model_preferences import MemoryKeyring

    monkeypatch.setattr(registry, "configs_dir", lambda: tmp_path)
    body_key = registry.list_bodies()[0].key
    body_dir = registry.get_body(body_key).config_path().parent
    body_dir.mkdir(parents=True, exist_ok=True)
    registry.get_body(body_key).config_path().write_text("env:\n  cfg: {}\n", encoding="utf-8")
    monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(model_view, "ModelPreferences", lambda: ModelPreferences(backend=MemoryKeyring()))

    js_calls: list[str] = []
    monkeypatch.setattr(ui, "run_javascript", js_calls.append)

    with page_slot:
        layout = Layout(AppState(workspace=str(tmp_path / "workspace")))

    preset = {
        "backend": "genesis",
        "scene_id": "library://galbot_one_golf/urdf/galbot_one_golf",
        "robot_mode": "inspection",
        "robot_id": "",
    }
    js_calls.clear()
    layout._open_simulation_preset(None)
    layout._open_simulation_preset(None, prompt="查询状态")
    assert not any("genesis-select-preset" in call for call in js_calls)
    layout._open_simulation_preset(preset)
    assert layout._tabs.value is layout._simulation_tab
    assert any("genesis-select-preset" in call and "galbot_one_golf" in call for call in js_calls)
    assert layout._genesis._input.value == "查询状态"


def test_multi_asset_preflight_selection_and_repair(tmp_path, monkeypatch, page_slot, capsys):
    from jiuwensymbiosis.simulators.assets import __main__ as assets_cli
    from jiuwensymbiosis.simulators.assets.robot_assets import register_robot
    from jiuwensymbiosis.simulators.common import worker_python
    from tests.unit_tests.simulators.assets.test_microduck import MODEL_DIR
    from tests.unit_tests.simulators.assets.test_microduck import checkout as duck_checkout
    from tests.unit_tests.simulators.genesis.test_jumper import checkout as jumper_checkout

    home = tmp_path / "home"
    duck = duck_checkout(tmp_path / "duck")
    for name in (
        "policies/velstand.onnx",
        "policies/manifest.json",
        "scripts/infer_policy.py",
        f"{MODEL_DIR}/scene.xml",
    ):
        path = duck / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    register_robot("jumper", jumper_checkout(tmp_path / "jumper"), home)
    register_robot("microduck", duck, home)
    repaired = False
    probes = []

    def probe(path, modules, env):
        probes.append(modules)
        return "缺少 bam" if "bam" in modules and not repaired else None

    monkeypatch.setattr(worker_python, "_probe_mujoco", probe)
    monkeypatch.delenv("JIUWEN_MUJOCO_PYTHON", raising=False)
    launches = []
    with page_slot:
        view = SimulationAssetsView(home=home, open_simulation=lambda preset, prompt: launches.append(preset))
    profile = view._catalog_data["profiles"]["mujoco_lite"]
    duck, jumper, demo = profile["candidate_presets"]
    assert [p["robot_mode"] for p in (duck, jumper, demo)] == ["microduck", "jumper", "inspection"]
    assert profile["launch_preset"] == duck
    assert not demo["prompts"] and all("头部" in prompt for prompt in duck["prompts"])
    modes = view._env_data["mujoco_modes"]
    assert modes["inspection"]["ready"] and modes["jumper"]["ready"]
    assert not modes["microduck"]["ready"]
    assert "缺少 bam" in modes["microduck"]["summary"] and "需要 mujoco-core" not in modes["microduck"]["summary"]
    assert modes["microduck"]["install_commands"]
    assert assets_cli.main(["doctor", "--home", str(home)]) == 0
    assert json.loads(capsys.readouterr().out)["mujoco_modes"] == modes
    view._launch_preset("mujoco_lite", preset=jumper)
    assert launches[-1] == jumper
    view._launch_preset("mujoco_lite")
    assert launches[-1]["launch_blocker"] == modes["microduck"]["summary"]
    repaired = True
    probes.clear()
    view._launch_preset("mujoco_lite")
    assert launches[-1] == duck and len(probes) == 1

    repaired = False
    view.refresh(recheck_env=True)
    repaired = True
    probes.clear()
    view.refresh()
    assert view.wait_for_rechecks(timeout=5.0)
    assert view._env_data["mujoco_modes"]["microduck"]["ready"] and len(probes) == 1


def test_genesis_health_cards_group_by_result_without_hiding_presets(tmp_path, page_slot):
    from dataclasses import replace

    from tests.unit_tests.simulators.assets.test_profiles_and_preflight import _make_interioragent_root

    home = tmp_path / "home"
    for item, root in (
        ("interioragent", _make_interioragent_root(tmp_path / "interior")),
        ("moz1", _make_moz1(tmp_path / "robots")),
        ("galbot_one_golf", _make_galbot(tmp_path / "galbot")),
    ):
        profiles.import_local_asset(item, root, home=home)
    report = _fake_env()
    with page_slot:
        view = SimulationAssetsView(home=home, env_checker=lambda: report)
    view._select_profile("genesis_nyx")
    assert sum(isinstance(el, ui.card) for el in view._guide_container.descendants()) == 5
    assert sum(isinstance(el, ui.card) for el in view._env_container.descendants()) == 1
    external = report.profiles["genesis_nyx"]
    report = replace(
        report,
        platform="darwin",
        machine="arm64",
        genesis_variants={
            "external": replace(external, status="unsupported_platform", platform_supported=False),
            "demo": replace(external, status="ready", ready=True, missing=[], install_commands=[]),
        },
    )
    view.refresh(recheck_env=True)
    assert sum(isinstance(el, ui.card) for el in view._env_container.descendants()) == 2
    cards = [el for el in view._guide_container.descendants() if isinstance(el, ui.card)]
    labels = [el.text for el in cards[0].descendants() if isinstance(el, ui.label)]
    assert "推荐" in labels and "动态物理演示" in labels
    assert not any(el.text == "推荐" for card in cards[1:] for el in card.descendants() if isinstance(el, ui.label))
    assert "1/5" in view._env_summary_badge.text
    assert "1 个预设可启动" in view._launch_condition.text
    assert not view._env_details.value


def test_asset_search_and_engine_navigation_do_not_launch_a_preset(tmp_path, page_slot):
    launches = []
    with page_slot:
        view = SimulationAssetsView(
            home=tmp_path,
            env_checker=lambda: _fake_env(genesis_ready=True),
            open_simulation=lambda *args: launches.append(args),
        )
    view.activate("genesis")
    assert view._selected_profile == "genesis_nyx"
    assert view._running_labels["genesis_nyx"].visible
    view._filter.set_value("environment")
    assert {k for k, card in view._asset_cards.items() if card.visible} == {"interioragent"}
    view._search.set_value("MOZ1")
    assert view._empty.visible
    view._filter.set_value("robot")
    assert {k for k, card in view._asset_cards.items() if card.visible} == {"moz1"}
    view._clear_filters()
    assert all(card.visible for card in view._asset_cards.values())
    view._select_profile("mujoco_lite")
    assert view._running_labels["genesis_nyx"].visible
    assert not launches


def test_generated_scene_visible_only_under_genesis(tmp_path, monkeypatch, page_slot):
    from jiuwensymbiosis.simulators.assets import generated

    identifier = generated.PREFIX + "a" * 64
    catalog = [{"id": identifier, "label": "已发布的客厅"}]
    monkeypatch.setattr(generated, "catalog", lambda: catalog)
    with page_slot:
        view = SimulationAssetsView(
            home=tmp_path,
            preferences_path=tmp_path / "prefs.json",
            env_checker=_fake_env,
            model=ModelSpec,
            open_simulation=lambda preset, prompt: None,
            open_mapping=lambda scene: None,
        )
        view.activate("mujoco")
        assert not view._generated.visible
        view.activate("genesis")
        assert view._generated.visible
        assert {e.text for e in view._generated.descendants() if isinstance(e, ui.button)} == {
            "前往仿真",
            "新建空间记忆",
        }
        catalog.clear()
        view.refresh()
        assert not view._generated.visible


def test_local_preview_validation_and_failed_job_clears_filter(tmp_path, page_slot):
    previews = tmp_path / "outputs/simulator-assets/previews"
    previews.mkdir(parents=True)
    valid_webp = b"RIFF\x12\x00\x00\x00WEBP" + b"\x00" * 10
    (previews / "jumper.webp").write_bytes(valid_webp)
    (previews / "microduck.webp").write_bytes(b"NOT_A_WEBP_HEADER")
    oversized = previews / "galbot_one_golf.webp"
    oversized.write_bytes(b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * (512 * 1024))
    linked_target = tmp_path / "outside.webp"
    linked_target.write_bytes(valid_webp)
    (previews / "moz1.webp").symlink_to(linked_target)

    with page_slot:
        view = SimulationAssetsView(home=tmp_path, env_checker=lambda: _fake_env(genesis_ready=True))
    jumper_imgs = [el.source for el in view._asset_cards["jumper"].descendants() if isinstance(el, ui.image)]
    assert any(src.startswith("data:image/webp;base64,") for src in jumper_imgs)
    duck_imgs = [el.source for el in view._asset_cards["microduck"].descendants() if isinstance(el, ui.image)]
    assert all(src.startswith("data:image/svg+xml;base64,") for src in duck_imgs)

    view._select_profile("genesis_nyx")
    moz_imgs = [el.source for el in view._asset_cards["moz1"].descendants() if isinstance(el, ui.image)]
    assert all(src.startswith("data:image/svg+xml;base64,") for src in moz_imgs)

    # Filter out the failing item, then emit a failed job snapshot; filter must clear so failure details stay visible.
    view._filter.set_value("environment")
    assert not view._asset_cards["galbot_one_golf"].visible
    failed_snap = {
        "job_id": "job-fail-1",
        "action": "install_item",
        "target_id": "galbot_one_golf",
        "title": "下载 Galbot",
        "status": "failed",
        "stage": "downloading",
        "stage_label": "下载失败",
        "progress": None,
        "steps": [],
        "logs": ["network timeout"],
        "error": "network timeout",
    }
    view._render_job(failed_snap, force=True)
    assert view._filter.value == "all"
    assert view._asset_cards["galbot_one_golf"].visible
    assert view._assets_group.value is True


def test_layout_nav_passes_active_backend_to_simulation_assets(tmp_path, monkeypatch, page_slot):
    from unittest.mock import Mock

    from jiuwensymbiosis_gui.workbench import registry
    from jiuwensymbiosis_gui.workbench.app_state import AppState
    from jiuwensymbiosis_gui.workbench.layout import Layout

    monkeypatch.setattr(registry, "configs_dir", lambda: tmp_path)
    body_key = registry.list_bodies()[0].key
    body_dir = registry.get_body(body_key).config_path().parent
    body_dir.mkdir(parents=True, exist_ok=True)
    registry.get_body(body_key).config_path().write_text(
        "env:\n  cfg:\n    low_level:\n      port: /dev/base\n", encoding="utf-8"
    )
    monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(ui, "run_javascript", Mock())
    with page_slot:
        page = Layout(AppState(workspace=str(tmp_path / "workspace")))
    activate = Mock()
    monkeypatch.setattr(page._genesis, "active_backend", lambda: "mujoco")
    assert page._simulation_assets is None
    monkeypatch.setattr(SimulationAssetsView, "activate", activate)
    page._on_nav(SimpleNamespace(value="仿真资产"))
    activate.assert_called_once_with("mujoco")


def test_tab_switch_async_recheck_stays_responsive_and_coalesces_identical_requests(tmp_path, monkeypatch, page_slot):
    from jiuwensymbiosis_gui.workbench.pages import simulation_assets_view as view_mod

    started = threading.Event()
    release = threading.Event()
    probe_calls: list[dict] = []

    def delayed_recheck(preset: dict) -> ProfilePreflight:
        probe_calls.append(dict(preset))
        started.set()
        assert release.wait(timeout=5.0)
        return ProfilePreflight(
            profile_id="mujoco_lite",
            title="Profile 1 · 轻量仿真（MuJoCo）",
            backend="mujoco",
            status="ready",
            ready=True,
            platform_supported=True,
            summary="MuJoCo 已就绪",
        )

    monkeypatch.setattr(view_mod, "recheck_preset", delayed_recheck)
    monkeypatch.setattr(view_mod, "check_catalog_environment", lambda _profiles: _fake_env(genesis_ready=False))

    with page_slot:
        view = SimulationAssetsView(home=tmp_path)

    # First tab switch schedules async preset recheck without blocking the UI thread.
    view.activate("mujoco")
    assert not release.is_set()
    assert started.wait(timeout=2.0)

    # Identical repeated tab switches / refreshes while in-flight coalesce to 1 probe.
    view.activate("mujoco")
    view.refresh()
    assert not view.wait_for_rechecks(timeout=0.01)
    assert len(probe_calls) == 1

    release.set()
    assert view.wait_for_rechecks(timeout=5.0)
    assert len(probe_calls) == 1
    assert view._env_data["mujoco_modes"]["inspection"]["ready"] is True
    assert "1/1" in view._env_summary_badge.text


def test_stale_delayed_probe_never_overwrites_newer_selected_preset_state(tmp_path, monkeypatch, page_slot):
    from jiuwensymbiosis.simulators.assets.robot_assets import register_robot
    from jiuwensymbiosis_gui.workbench.pages import simulation_assets_view as view_mod
    from tests.unit_tests.simulators.assets.test_microduck import MODEL_DIR
    from tests.unit_tests.simulators.assets.test_microduck import checkout as duck_checkout
    from tests.unit_tests.simulators.genesis.test_jumper import checkout as jumper_checkout

    home = tmp_path / "home"
    duck = duck_checkout(tmp_path / "duck")
    for name in (
        "policies/velstand.onnx",
        "policies/manifest.json",
        "scripts/infer_policy.py",
        f"{MODEL_DIR}/scene.xml",
    ):
        path = duck / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    register_robot("jumper", jumper_checkout(tmp_path / "jumper"), home)
    register_robot("microduck", duck, home)

    slow_started = threading.Event()
    release_slow = threading.Event()
    calls: list[tuple[str, str]] = []

    def delayed_recheck(preset: dict) -> ProfilePreflight:
        key = (preset["backend"], preset["robot_mode"])
        calls.append(key)
        if key == ("mujoco", "microduck"):
            slow_started.set()
            assert release_slow.wait(timeout=5.0)
            return ProfilePreflight(
                profile_id="mujoco_lite",
                title="MuJoCo",
                backend="mujoco",
                status="missing_deps",
                ready=False,
                platform_supported=True,
                summary="STALE_MICRODUCK_RESULT",
                missing=["stale-dep"],
                install_commands=["'/stale/worker/python' -m pip install -e '.[mujoco,microduck]'"],
                resolved_python="/stale/worker/python",
            )
        if key == ("genesis", "inspection"):
            return ProfilePreflight(
                profile_id="genesis_nyx",
                title="Genesis",
                backend="genesis",
                status="ready",
                ready=True,
                platform_supported=True,
                summary="FRESH_GENESIS_READY",
            )
        return ProfilePreflight(
            profile_id="mujoco_lite",
            title="MuJoCo",
            backend="mujoco",
            status="ready",
            ready=True,
            platform_supported=True,
            summary="FRESH_JUMPER_READY",
        )

    monkeypatch.setattr(view_mod, "recheck_preset", delayed_recheck)
    monkeypatch.setattr(view_mod, "check_catalog_environment", lambda _profiles: _fake_env(genesis_ready=False))

    with page_slot:
        view = SimulationAssetsView(home=home)

    # Part A: Cross-profile switch during slow MuJoCo probe.
    view.activate("mujoco")
    assert slow_started.wait(timeout=2.0)

    view._select_profile("genesis_nyx")
    assert not view.wait_for_rechecks(timeout=0.01, current_only=False)
    assert view.wait_for_rechecks(timeout=5.0, current_only=True)
    assert view._selected_profile == "genesis_nyx"
    assert view._env_data["genesis_variants"]["demo"]["ready"] is True
    assert "1/1" in view._env_summary_badge.text

    release_slow.set()
    assert view.wait_for_rechecks(timeout=5.0, current_only=False)
    # Stale MuJoCo probe must NOT overwrite either Genesis selection or MuJoCo state.
    assert view._selected_profile == "genesis_nyx"
    assert view._env_data["genesis_variants"]["demo"]["ready"] is True
    assert view._env_data["mujoco_modes"].get("microduck", {}).get("summary") != "STALE_MICRODUCK_RESULT"

    # Part B: Same-profile switch between distinct presets (microduck -> jumper).
    slow_started.clear()
    release_slow.clear()
    view._select_profile("mujoco_lite", schedule_recheck=False)
    duck_preset, jumper_preset, _ = view._catalog_data["profiles"]["mujoco_lite"]["candidate_presets"]
    assert view.schedule_preset_recheck("mujoco_lite", preset=duck_preset, force=True)
    assert slow_started.wait(timeout=2.0)

    # Identical preset recheck coalesces; switching to jumper supersedes slow microduck probe.
    before_calls = len(calls)
    assert not view.schedule_preset_recheck("mujoco_lite", preset=duck_preset, force=True)
    assert len(calls) == before_calls

    assert view.schedule_preset_recheck("mujoco_lite", preset=jumper_preset, force=True)
    assert view.wait_for_rechecks(timeout=5.0, current_only=True)
    assert view._env_data["mujoco_modes"]["jumper"]["summary"] == "FRESH_JUMPER_READY"

    release_slow.set()
    assert view.wait_for_rechecks(timeout=5.0, current_only=False)
    assert view._env_data["mujoco_modes"].get("microduck", {}).get("summary") != "STALE_MICRODUCK_RESULT"
    assert view._env_data["mujoco_modes"]["jumper"]["summary"] == "FRESH_JUMPER_READY"


def test_explicit_full_recheck_button_is_async_and_coalesces(tmp_path, monkeypatch, page_slot):
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def env_checker() -> EnvironmentPreflight:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _fake_env(genesis_ready=False)
        started.set()
        assert release.wait(timeout=5.0)
        return _fake_env(genesis_ready=True)

    with page_slot:
        view = SimulationAssetsView(home=tmp_path, env_checker=env_checker)

    view._select_profile("genesis_nyx", schedule_recheck=False)
    view._request_full_recheck()
    assert not view.wait_for_rechecks(timeout=0.01, current_only=False)
    assert view._env_summary_badge.text == "检测中…"
    assert started.wait(timeout=2.0)

    # Duplicate clicks while in-flight coalesce to 1 full check.
    view._request_full_recheck()
    assert calls == 2

    release.set()
    assert view.wait_for_rechecks(timeout=5.0)
    assert calls == 2
    assert view._env_data["profiles"]["genesis_nyx"]["ready"] is True
    assert "1/1" in view._env_summary_badge.text


def test_fix_install_commands_point_to_currently_selected_worker(tmp_path, monkeypatch, page_slot):
    from jiuwensymbiosis.simulators.assets import preflight
    from jiuwensymbiosis.simulators.common import worker_python

    worker_one = tmp_path / "worker_one" / "python"
    worker_two = tmp_path / "worker two" / "python"
    genesis_worker = tmp_path / "genesis worker" / "python"
    for exe in (worker_one, worker_two, genesis_worker):
        exe.parent.mkdir(parents=True)
        exe.touch()

    monkeypatch.setenv("JIUWEN_MUJOCO_PYTHON", str(worker_one))
    monkeypatch.setenv("JIUWEN_GENESIS_PYTHON", str(genesis_worker))
    monkeypatch.setattr(worker_python, "_probe_mujoco", lambda path, modules, env: "缺少 mujoco")
    monkeypatch.setattr(preflight, "_probe_nvidia_gpu", lambda: preflight.GpuInfo(available=True, name="RTX Test"))
    monkeypatch.setattr(
        preflight,
        "inspect_interpreter",
        lambda executable, environment, modules, packages: (["genesis"], {}),
    )
    monkeypatch.setattr(preflight.sys, "platform", "linux")
    monkeypatch.setattr(preflight.platform, "machine", lambda: "x86_64")

    with page_slot:
        view = SimulationAssetsView(home=tmp_path)

    def rendered_commands() -> list[str]:
        return [
            label.text
            for label in view._env_container.descendants()
            if isinstance(label, ui.label) and "-m pip install" in label.text
        ]

    cmds_one = rendered_commands()
    assert cmds_one == [f"{shlex.quote(str(worker_one))} -m pip install -e '.[mujoco]'"]
    assert shlex.split(cmds_one[0])[0] == str(worker_one)

    # Switch selected MuJoCo worker and recheck asynchronously; UI command updates to worker_two.
    monkeypatch.setenv("JIUWEN_MUJOCO_PYTHON", str(worker_two))
    view.activate("mujoco")
    assert view.wait_for_rechecks(timeout=5.0)
    cmds_two = rendered_commands()
    assert cmds_two == [f"{shlex.quote(str(worker_two))} -m pip install -e '.[mujoco]'"]
    assert shlex.split(cmds_two[0])[0] == str(worker_two)

    # Switch to Genesis profile; fix command points to the selected Genesis worker.
    view._select_profile("genesis_nyx")
    assert view.wait_for_rechecks(timeout=5.0)
    genesis_cmds = rendered_commands()
    assert len(genesis_cmds) == 1
    assert shlex.split(genesis_cmds[0])[0] == str(genesis_worker)
    assert ".[genesis]" in genesis_cmds[0]


def test_switch_during_initial_full_check_keeps_result(tmp_path, page_slot):
    started = threading.Event()
    release = threading.Event()

    def check():
        started.set()
        assert release.wait(5)
        return _fake_env(genesis_ready=True)

    with page_slot:
        view = SimulationAssetsView(home=tmp_path, env_checker=check, defer_initial_check=True)
        assert started.wait(2)
        view._select_profile("mujoco_lite")
        view._select_profile("genesis_nyx")
        release.set()
        assert view.wait_for_rechecks(timeout=5)
        assert view._env_data["profiles"]["genesis_nyx"]["ready"] is True
        assert view._env_target is not None


@pytest.mark.parametrize("profile", [True, False])
def test_replacement_consent_for_download_is_scoped_to_one_dialog(tmp_path, monkeypatch, page_slot, profile):
    from unittest.mock import Mock

    provisioner = AssetProvisioner(home=tmp_path)
    with page_slot:
        view = SimulationAssetsView(home=tmp_path, provisioner=provisioner, env_checker=_fake_env)
        view._catalog_data["items"]["jumper"]["registered_path"] = str(tmp_path / "old")
        start = Mock(return_value=provisioner.snapshot())
        monkeypatch.setattr(provisioner, "start_profile_install" if profile else "start_item_install", start)
        monkeypatch.setattr(view, "_show_started_job", Mock())
        confirm = view._confirm_profile_install if profile else view._confirm_item_install
        target = "mujoco_lite" if profile else "jumper"
        for consent in (True, False):
            confirm(target)
            assert view._confirm_replace.visible and not view._confirm_replace.value
            view._confirm_replace.set_value(consent)
            view._run_confirmed()
            assert start.call_args.kwargs["replace_existing"] is consent


@pytest.mark.parametrize("status", ["cancelled", "failed"])
def test_interrupted_profile_refreshes_the_scene_list_after_partial_install(tmp_path, page_slot, status):
    from unittest.mock import Mock

    changed = Mock()
    with page_slot:
        view = SimulationAssetsView(home=tmp_path, env_checker=_fake_env, on_assets_changed=changed)
        snap = dict(view._provisioner.snapshot(), job_id="demo", action="install_profile", target_id="genesis_nyx")
        view._render_job(dict(snap, status="running"))
        view._render_job(dict(snap, status=status))
        changed.assert_called_once_with()
