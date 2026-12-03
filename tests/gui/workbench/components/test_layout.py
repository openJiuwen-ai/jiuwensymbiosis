# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Workbench layout, dropped configurations and model selection recovery."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from nicegui import context, ui

from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis_gui.workbench import layout as layout_module
from jiuwensymbiosis_gui.workbench import model_preferences, registry
from jiuwensymbiosis_gui.workbench.app_state import AppState
from jiuwensymbiosis_gui.workbench.layout import Layout
from jiuwensymbiosis_gui.workbench.pages import model_view
from tests.gui.workbench.keyring_helper import MemoryKeyring

_BASE_YAML = "env:\n  cfg:\n    low_level:\n      port: /dev/base\n"
_DROPPED_YAML = "env:\n  cfg:\n    low_level:\n      port: /dev/dropped\n"


@pytest.fixture
def page_slot():
    return context.client.content


@pytest.fixture
async def layout(tmp_path, monkeypatch, page_slot):
    """把 ``configs/`` 引到临时目录后装配整页,免得用例写进仓库配置。"""
    monkeypatch.setattr(registry, "configs_dir", lambda: tmp_path)
    body_key = registry.list_bodies()[0].key
    body_dir = registry.get_body(body_key).config_path().parent
    body_dir.mkdir(parents=True, exist_ok=True)
    registry.get_body(body_key).config_path().write_text(_BASE_YAML, encoding="utf-8")
    monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(tmp_path / "locks"))
    from jiuwensymbiosis_gui.workbench.model_preferences import ModelPreferences

    store = ModelPreferences(backend=MemoryKeyring())
    monkeypatch.setattr(model_view, "ModelPreferences", lambda: store)

    async def call(function, *args):
        return function(*args)

    monkeypatch.setattr(model_view.run, "io_bound", call)
    with page_slot:
        page = Layout(AppState(workspace=str(tmp_path / "workspace")))
    await page._models._restore_model()
    return page


def _drop(layout: Layout, name: str, text: str) -> None:
    panels = next(element for element in layout._home._config_file.ancestors() if isinstance(element, ui.tab_panels))
    args = [json.dumps({"name": name, "text": text})]
    for listener in panels._event_listeners.values():
        if listener.type.split(".")[0] == "drop":
            panels.client.handle_event({"id": panels.id, "listener_id": listener.id, "args": args})


def test_leaving_simulation_releases_video_and_preserves_task_state(layout, monkeypatch):
    sent = []
    monkeypatch.setattr(ui, "run_javascript", sent.append)
    state = layout._state
    before = (state.current_body, state.current_task, state.engine)
    layout._on_nav(SimpleNamespace(value="仿真"))
    layout._on_nav(SimpleNamespace(value=layout._simulation_tab))
    assert sent == []
    layout._on_nav(SimpleNamespace(value="主页"))
    assert len(sent) == 1
    assert "genesis-disconnect" in sent[0]
    assert (state.current_body, state.current_task, state.engine) == before


def test_simulation_chat_uses_the_same_applied_model_as_runs(layout):
    original = layout._current_model_config().copy()
    layout._models._active = ModelSpec(
        api_base="https://model.example/v1", model_name="shared-model", api_key="test-only-key"
    )
    selected = layout._genesis._model()
    assert selected == layout._models.selected()
    assert selected.model_name == "shared-model"
    assert layout._current_model_config() == original


def test_external_launch_config_survives_save_refresh_but_not_body_change(tmp_path, monkeypatch):
    from jiuwensymbiosis_gui.workbench.pages.home_view import HomeView

    monkeypatch.setattr(registry, "configs_dir", lambda: tmp_path / "configs")
    source = tmp_path / "external.yaml"
    source.write_text(_BASE_YAML, encoding="utf-8")
    state = AppState(workspace=str(tmp_path / "workspace"))
    state.current_config_file = str(source)
    home = HomeView(state, on_run=lambda _: None, on_config=lambda _: None)
    source.write_text(_DROPPED_YAML, encoding="utf-8")
    home.reload_configs()
    assert state.current_config_file == str(source)
    assert home._config_file.value == str(source)
    home._on_body_change()
    assert state.current_config_file is None
    assert str(source) not in home._config_file.options


def test_restart_does_not_spawn_until_application_cleanup_is_confirmed(layout, monkeypatch):
    replacement = Mock()
    monkeypatch.setattr("jiuwensymbiosis_gui.workbench.app.spawn_replacement", replacement)
    monkeypatch.setattr(layout._state.host, "close", lambda: {"closed": False})
    layout._do_restart()
    replacement.assert_not_called()


def test_refreshed_client_can_request_shutdown_of_existing_maintenance(layout):
    tool = Mock()
    tool.is_running.return_value = True
    tool.can_dispose.return_value = False
    layout._state.host.start_tool(tool)
    layout._confirm_quit()
    assert layout._quit_dialog.value is True
    layout._do_quit()
    tool.stop.assert_called()
    assert layout._state.host.is_closing
    assert not layout._bye_dialog.value


def test_jumping_to_a_config_field_loads_the_form_first(layout):
    """切标签不会重建表单(``_on_nav`` 认标签名,``_goto`` 传的是 Tab 对象),
    不先 load 就会误报「表单里没有这个字段」—— 而字段没填正是跳过来的原因。"""
    layout._open_config_field("env.cfg.low_level.camera_serial")

    assert layout._tabs.value is layout._config_tab
    assert layout._config._form_tabs.value == "机器人参数"


def test_a_run_will_not_start_while_a_tool_still_holds_the_hardware(layout):
    """标定的自动采集中途停不下来:硬开跑会变成两边同时占相机、同时对机械臂下指令。"""
    layout._tools.release_hardware = lambda **_kw: False
    started: list[str] = []
    layout._run.attach = lambda engine: started.append("attached")

    layout._start_run(layout._state.current_task)

    assert started == []
    assert layout._state.engine is None


class TestReturnToStart:
    @staticmethod
    def _armed(layout) -> list[list[float]]:
        """给 layout 一份可用快照与一个记录回位请求的假引擎。"""
        layout._state.current_body = registry.list_bodies()[0].key
        layout._state.remember_start_pose(layout._state.current_body, [1.0, 2.0])
        returned: list[list[float]] = []
        layout._state.engine = SimpleNamespace(
            is_running=lambda: False,
            start_return_to=returned.append,
        )
        return returned

    def test_a_valid_snapshot_opens_the_confirmation(self, layout):
        self._armed(layout)

        layout._confirm_return_to_start()

        assert layout._return_dialog.value is True

    def test_switching_body_invalidates_the_snapshot(self, layout):
        self._armed(layout)
        layout._state.current_body = "some-other-body"

        layout._confirm_return_to_start()

        assert layout._return_dialog.value is False

    def test_a_running_task_blocks_the_confirmation(self, layout):
        self._armed(layout)
        layout._state.engine = SimpleNamespace(is_running=lambda: True)

        layout._confirm_return_to_start()

        assert layout._return_dialog.value is False

    def test_a_tool_holding_the_arm_blocks_the_move(self, layout):
        """回位是真机自主运动,和松力矩摆位抢机械臂会同时对它下指令。"""
        returned = self._armed(layout)
        layout._tools.release_hardware = lambda **_kw: False

        layout._do_return_to_start()

        assert returned == []

    def test_confirmed_move_targets_the_recorded_joints(self, layout):
        returned = self._armed(layout)
        layout._tools.release_hardware = lambda **_kw: True

        layout._do_return_to_start()

        assert returned == [[1.0, 2.0]]

    def test_a_snapshot_needs_a_body(self, layout):
        layout._state.current_body = None
        layout._remember_start_pose([1.0, 2.0])

        assert layout._state.start_pose_joints() is None


def test_drop_of_body_config_opens_dialog_defaulting_to_apply_only(layout):
    _drop(layout, "arm.local.yaml", _DROPPED_YAML)
    assert layout._drop_dialog.value is True
    assert layout._drop_name.text == "arm.local.yaml"
    assert layout._drop_choice.value == "apply"


def test_drop_of_non_body_yaml_is_rejected(layout):
    _drop(layout, "tasks.yaml", "tasks: []\n")
    assert layout._drop_dialog.value is False


def test_apply_only_updates_config_without_writing_file(layout):
    _drop(layout, "arm.local.yaml", _DROPPED_YAML)
    layout._confirm_drop()

    state = layout._state
    assert state.current_config().get("env.cfg.low_level.port") == "/dev/dropped"
    assert not registry.body_config_path(state.current_body, "arm.local").exists()


def test_saving_dropped_config_lands_in_body_dir_and_dropdown(layout):
    _drop(layout, "arm.local.yaml", _DROPPED_YAML)
    layout._drop_choice.set_value("save")
    layout._confirm_drop()

    state = layout._state
    saved = registry.body_config_path(state.current_body, "arm.local")
    assert saved.read_text(encoding="utf-8") == _DROPPED_YAML
    assert str(saved) in layout._home._config_file.options  # 主页下拉即刻多出这份配置
    assert state.current_config().get("env.cfg.low_level.port") == "/dev/dropped"


class TestRerunTakesTheCurrentConfig:
    """「重新执行」跑的是配置页此刻的配置,不是上次开跑时那份快照。"""

    def _finished_run(self, layout: Layout):
        """装出一次跑完的运行:引擎记着本体/任务,界面随后改了配置。"""
        layout._tools.release_hardware = lambda **_kw: True
        layout._run.attach = lambda engine: None
        layout._start_run(layout._state.current_task)
        return layout._state.engine

    def test_edits_made_after_the_run_reach_the_rerun(self, layout):
        engine = self._finished_run(layout)
        assert engine is not None
        layout._state.current_config().set("env.cfg.low_level.port", "/dev/edited")

        layout._rerun()

        fresh = layout._state.engine
        assert fresh is not engine
        assert fresh._config.get("env.cfg.low_level.port") == "/dev/edited"

    def test_the_rerun_keeps_the_body_and_task_that_ran(self, layout):
        engine = self._finished_run(layout)
        body_key, task_key = engine.body_key, engine.task_key
        # 界面切走本体后重跑:重跑的仍是刚才那个本体/任务。
        layout._state.current_body = "some-other-body"

        layout._rerun()

        fresh = layout._state.engine
        assert fresh.body_key == body_key and fresh.task_key == task_key

    def test_switching_config_keeps_new_snapshot_and_source_together(self, layout, tmp_path):
        from jiuwensymbiosis.runtime import prepare_binding

        previous = self._finished_run(layout)
        source = tmp_path / "new-config" / "robot.yaml"
        source.parent.mkdir()
        source.write_text("adapter: piper\ncan_port: can_new\ncalib_path: calibration.json\n", encoding="utf-8")
        layout._state.current_config_file = str(source)
        layout._rerun()

        fresh = layout._state.engine
        assert fresh.config_source == source
        assert fresh.config_source != previous.config_source
        binding = prepare_binding(fresh.config_source, config_snapshot=fresh._config.data, include_sidecars=False)
        assert binding.config_data()["calib_path"] == str(source.parent / "calibration.json")


def test_bad_selected_config_clears_stale_form_and_blocks_run(layout, tmp_path, monkeypatch):
    layout._sync_config_view()
    assert layout._config._controls
    source = tmp_path / "invalid.yaml"
    source.write_text(_BASE_YAML + "agent: [invalid]\n")
    layout._state.current_config_file = str(source)
    layout._sync_config_view()
    assert layout._config._controls == {}
    assert not layout._config._run_button.enabled
    assert str(source) in layout._config._warn.text
    release = Mock()
    attach = Mock()
    monkeypatch.setattr(layout._tools, "release_hardware", release)
    monkeypatch.setattr(layout._run, "attach", attach)
    layout._start_run(layout._state.current_task)
    release.assert_not_called()
    attach.assert_not_called()
    assert layout._state.engine is None


def test_dropped_valid_config_can_replace_a_source_that_failed_to_load(layout, tmp_path):
    source = tmp_path / "broken.yaml"
    source.write_text("agent: [invalid]\n")
    layout._state.current_config_file = str(source)
    _drop(layout, "fixed.yaml", _DROPPED_YAML)
    layout._confirm_drop()
    assert layout._state.current_config().get("env.cfg.low_level.port") == "/dev/dropped"


def test_model_connection_fixes_open_shared_model_page(layout):
    layout._open_config_field("model.api_key")
    assert layout._tabs.value is layout._model_tab


def test_model_restoration_blocks_runs_before_releasing_hardware(layout, monkeypatch):
    layout._models._restoring_model = True
    release = Mock()
    monkeypatch.setattr(layout._tools, "release_hardware", release)
    layout._start_run(layout._state.current_task)
    release.assert_not_called()
    assert layout._state.engine is None


async def test_runs_and_reruns_use_applied_model_without_modifying_yaml(layout):
    state = layout._state
    config = state.current_config()
    config.set("model.temperature", 0.7)
    config.set("model.max_tokens", 1234)
    original = config.to_yaml()
    panel = layout._models
    panel._preset.set_value("deepseek")
    panel._key.set_value("test-applied-key")
    await panel._save_model()
    layout._tools.release_hardware = lambda **kw: True
    layout._run.attach = lambda engine: None
    layout._start_run(state.current_task)
    first = state.engine
    assert first._real_session_config()["model"]["api_key"] == "test-applied-key"
    assert first._real_session_config()["model"]["temperature"] == 0.7
    assert first._real_session_config()["model"]["max_tokens"] == 1234
    panel._name.set_options(["next-model"], value="next-model")
    await panel._save_model()
    layout._rerun()
    assert state.engine._real_session_config()["model"]["model_name"] == "next-model"
    assert first._real_session_config()["model"]["model_name"] == "deepseek-flash"
    assert config.to_yaml() == original


def test_temporary_model_and_task_mode_reach_run_and_rerun_snapshots(layout):
    state = layout._state
    config = state.current_config()
    config.set("model.api_key", "task-test-key")
    config.set("model.model_name", "task-model")
    original = config.to_yaml()
    panel = layout._models
    panel._name.set_options(["temporary-model"], value="temporary-model")
    panel._key.set_value("temporary-test-key")
    panel._apply_model()
    layout._tools.release_hardware = lambda **kw: True
    layout._run.attach = lambda engine: None
    layout._start_run(state.current_task)
    first = state.engine
    assert first._real_session_config()["model"]["api_key"] == "temporary-test-key"
    panel._use_task_model()
    layout._rerun()
    assert state.engine._real_session_config()["model"]["model_name"] == "task-model"
    assert state.engine._real_session_config()["model"]["api_key"] == "task-test-key"
    assert first._real_session_config()["model"]["model_name"] == "temporary-model"
    assert panel._preferences.load(panel.selected()) is None
    assert config.to_yaml() == original


_VALID_YAML = "env:\n  cfg:\n    low_level:\n      port: /dev/test-only\n"


_NICEGUI_IO_BOUND = model_view.run.io_bound


@pytest.fixture
def recovery_page(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "configs_dir", lambda: tmp_path / "configs")
    monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(ui, "timer", Mock())
    monkeypatch.setattr(ui, "notify", Mock())
    store = model_preferences.ModelPreferences(backend=MemoryKeyring())
    monkeypatch.setattr(model_view, "ModelPreferences", lambda: store)

    async def immediate(function, *args):
        return function(*args)

    monkeypatch.setattr(model_view.run, "io_bound", immediate)
    slot = context.client.content

    def build(yaml_text=_VALID_YAML):
        body = registry.list_bodies()[0]
        path = body.config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml_text, encoding="utf-8")
        state = AppState(workspace=str(tmp_path / "workspace"))
        with slot:
            page = layout_module.Layout(state)
        return page, path

    return build


@pytest.mark.parametrize("invalid", ["agent: [invalid]\n", "model:\n  api_base: null\n"])
async def test_bad_prefill_keeps_drop_recovery_and_strict_start_validation(recovery_page, monkeypatch, invalid):
    original = _VALID_YAML + invalid
    page, source = recovery_page(original)
    await page._models._restore_model()
    assert page._models.ready
    assert "任务配置" in page._models._config_status.text
    assert page._models._active is None
    assert source.read_text(encoding="utf-8") == original
    engine = Mock()
    monkeypatch.setattr(layout_module, "RunEngine", engine)
    page._start_run(page._state.current_task)
    engine.assert_not_called()
    assert ui.notify.call_args.kwargs["type"] == "negative"

    finished = SimpleNamespace(
        body_key=page._state.current_body,
        task_key=page._state.current_task,
        is_running=lambda: False,
        rerun_with=Mock(),
    )
    page._state.engine = finished
    page._rerun()
    finished.rerun_with.assert_not_called()
    assert ui.notify.call_args.kwargs["type"] == "negative"
    page._state.engine = None

    _drop(page, "fixed.yaml", _VALID_YAML)
    assert page._drop_dialog.value
    page._confirm_drop()
    page._models._import_model()
    assert page._models._config_status.text == ""
    assert page._state.current_config().get("env.cfg.low_level.port") == "/dev/test-only"
    monkeypatch.setattr(page._tools, "release_hardware", lambda: True)
    monkeypatch.setattr(page._run, "attach", Mock())
    page._start_run(page._state.current_task)
    engine.assert_called_once()
    assert source.read_text(encoding="utf-8") == original


async def test_failed_manual_prefill_keeps_draft_and_active_model(recovery_page):
    page, _ = recovery_page()
    panel = page._models
    await panel._restore_model()
    panel._apply_model()
    previous = panel.selected()
    draft = panel._draft_model()
    page._state.current_config().data["model"] = {"api_base": None}
    panel._import_model()
    assert panel._draft_model() == draft
    assert panel.selected() == previous
    assert "任务配置" in panel._config_status.text


async def test_kwallet_auto_restore_skips_read_but_user_can_restore(recovery_page, monkeypatch):
    import keyring

    saved = replace(ModelSpec(), model_name="saved-wallet-model")
    memory = MemoryKeyring()
    model_preferences.ModelPreferences(backend=memory).save(saved)
    read = Mock(side_effect=memory.get_password)
    backend = type("Keyring", (), {"__module__": "keyring.backends.kwallet", "priority": 5, "get_password": read})()
    monkeypatch.setattr(keyring, "get_keyring", lambda: backend)
    page, _ = recovery_page()
    panel = page._models
    panel._preferences = model_preferences.ModelPreferences()
    await panel._restore_model()
    read.assert_not_called()
    assert panel.ready and panel._task_model_button.enabled and panel._apply_model_button.enabled
    panel._apply_model()
    assert panel._active is not None
    panel._use_task_model()
    assert panel._active is None
    assert panel._restore_model_button.enabled
    engine = Mock()
    monkeypatch.setattr(layout_module, "RunEngine", engine)
    monkeypatch.setattr(page._tools, "release_hardware", lambda: True)
    monkeypatch.setattr(page._run, "attach", Mock())
    page._start_run(page._state.current_task)
    engine.assert_called_once()
    finished = SimpleNamespace(
        body_key=page._state.current_body,
        task_key=page._state.current_task,
        is_running=lambda: False,
        rerun_with=Mock(),
    )
    page._state.engine = finished
    page._rerun()
    finished.rerun_with.assert_called_once()
    await panel._restore_model_interactively()
    read.assert_called_once()
    assert panel.selected().model_name == "saved-wallet-model"


async def test_timed_out_restore_cannot_overwrite_a_new_selection(recovery_page, monkeypatch):
    page, _ = recovery_page()
    panel = page._models
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def delayed_load(default):
        started.set()
        try:
            assert release.wait(5), "test failed to release credential reader"
            return replace(default, model_name="late-saved-model"), {}
        finally:
            finished.set()

    monkeypatch.setattr(panel._preferences, "load_profiles", delayed_load)
    monkeypatch.setattr(model_view.run, "io_bound", _NICEGUI_IO_BOUND)
    monkeypatch.setattr(model_view, "_AUTO_RESTORE_TIMEOUT_S", 0.05)
    try:
        await panel._restore_model()
        assert started.is_set()
        assert panel.ready and panel._apply_model_button.enabled
        assert "超时" in panel._memory_status.text
        panel._name.set_options(["user-model"], value="user-model")
        panel._apply_model()
        assert panel.selected().model_name == "user-model"
        release.set()
        assert await asyncio.to_thread(finished.wait, 1)
        await asyncio.sleep(0)
        assert panel.selected().model_name == "user-model"
        assert "未保存" in panel._memory_status.text
    finally:
        release.set()
