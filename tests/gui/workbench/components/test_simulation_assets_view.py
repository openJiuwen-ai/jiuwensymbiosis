# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Component tests for the WebUI simulation assets onboarding page and Layout bridge."""

from __future__ import annotations

import json
import sys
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


@pytest.mark.asyncio
async def test_simulation_assets_view_install_confirm_storage_and_launch(tmp_path, monkeypatch, page_slot):
    monkeypatch.setattr(sys, "platform", "linux")
    home = tmp_path / "home"
    prefs = tmp_path / "prefs.json"
    storage = tmp_path / "assets_store"

    monkeypatch.setattr(profiles, "check_environment", lambda: SimpleNamespace(git_available=True))
    monkeypatch.setattr(profiles, "fetch_assets", lambda body, dest, **kwargs: _make_galbot(dest))

    launched: list[tuple[dict, str | None]] = []
    changed: list[bool] = []
    provisioner = AssetProvisioner(home=home, preferences_path=prefs)

    import threading

    main_thread = threading.get_ident()

    def check_off_loop():
        assert threading.get_ident() != main_thread
        return _fake_env(genesis_ready=True)

    with page_slot:
        view = SimulationAssetsView(
            provisioner=provisioner,
            model=lambda: ModelSpec(),
            open_simulation=lambda preset, prompt: launched.append((preset, prompt)),
            open_models=lambda: None,
            on_assets_changed=lambda: changed.append(True),
            home=home,
            preferences_path=prefs,
            env_checker=check_off_loop,
        )

        assert not view._env_data and not view._catalog_data
        await view.refresh()
        assert "1/2" in view._env_summary_badge.text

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
        await view._poll_job()
        assert changed == [True]
        assert view._catalog_data["items"]["galbot_one_golf"]["installed"] is True

        # Local MOZ1 import via dialog
        moz_root = _make_moz1(tmp_path / "SpiritAIAssets/Robots")
        view._open_import_dialog("moz1")
        assert view._import_dialog.value is True
        view._import_path_input.set_value(str(moz_root))
        view._submit_local_import()
        assert provisioner.wait(timeout=5)["status"] == "succeeded"
        await view._poll_job()
        assert view._catalog_data["items"]["moz1"]["installed"] is True

        # Launch preset passes through cleanly
        preset = view._catalog_data["profiles"]["genesis_nyx"]["launch_preset"]
        view._launch_preset(preset, prompt="查询当前场景状态")
        assert launched == [(preset, "查询当前场景状态")]

        monkeypatch.setattr(sys, "platform", "darwin")
        view._env_data["profiles"]["genesis_nyx"]["platform_supported"] = False
        assert view._profile_preset("genesis_nyx") is None
        view._launch_preset(preset)
        assert len(launched) == 1
        demo = {"backend": "genesis", "scene_id": "demo"}
        view._launch_preset(demo)
        assert launched[-1] == (demo, None)


@pytest.mark.asyncio
async def test_refresh_failure_keeps_job_visible_and_retry_recovers(page_slot, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from jiuwensymbiosis_gui.workbench.pages import simulation_assets_view as page

    checker = Mock(side_effect=[OSError("probe unavailable"), _fake_env()])
    with page_slot:
        view = SimulationAssetsView(home=tmp_path, env_checker=checker)
        monkeypatch.setattr(view._provisioner, "snapshot", lambda: {"status": "running", "action": "install_item"})
        await view.refresh()
        assert view._refresh_error.visible and "probe unavailable" in view._refresh_error.text
        await view._poll_job()
        assert view._job_card.visible and view._job_cancel_btn.visible
        await view.refresh()
        assert not view._refresh_error.visible
        catalog = view._catalog_data
        with monkeypatch.context() as patch:
            patch.setattr(page, "inspect_profiles", Mock(side_effect=OSError("index unavailable")))
            await view.refresh()
            assert view._refresh_error.visible and "index unavailable" in view._refresh_error.text
            assert view._catalog_data is catalog
        await view.refresh()
        assert not view._refresh_error.visible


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
    layout._open_simulation_preset(preset, prompt="查询状态")
    assert layout._tabs.value is layout._simulation_tab
    assert any("genesis-select-preset" in call and "galbot_one_golf" in call for call in js_calls)
    assert layout._genesis._input.value == "查询状态"
