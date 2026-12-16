# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""layout:拖入 YAML 配置的判定、应用与「存为可选配置」。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from nicegui import context

from jiuwensymbiosis_gui.workbench import registry
from jiuwensymbiosis_gui.workbench.app_state import AppState
from jiuwensymbiosis_gui.workbench.layout import Layout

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
    from jiuwensymbiosis_gui.workbench.pages import model_view
    from tests.gui.workbench.unit.test_model_preferences import MemoryKeyring

    store = ModelPreferences(backend=MemoryKeyring())
    monkeypatch.setattr(model_view, "ModelPreferences", lambda: store)

    async def call(function, *args):
        return function(*args)

    monkeypatch.setattr(model_view.run, "io_bound", call)
    with page_slot:
        page = Layout(AppState(workspace=str(tmp_path / "workspace")))
    await page._models._restore_model()
    return page


def test_leaving_simulation_releases_video_and_preserves_task_state(layout, monkeypatch):
    from nicegui import ui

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
    from jiuwensymbiosis.agent.config import ModelSpec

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
    from unittest.mock import Mock

    replacement = Mock()
    monkeypatch.setattr("jiuwensymbiosis_gui.workbench.app.spawn_replacement", replacement)
    monkeypatch.setattr(layout._state.host, "close", lambda: {"closed": False})
    layout._do_restart()
    replacement.assert_not_called()


def test_refreshed_client_can_request_shutdown_of_existing_maintenance(layout):
    from unittest.mock import Mock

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


def test_drop_of_body_config_opens_dialog_defaulting_to_apply_only(layout, drop_yaml):
    drop_yaml(layout, "arm.local.yaml", _DROPPED_YAML)
    assert layout._drop_dialog.value is True
    assert layout._drop_name.text == "arm.local.yaml"
    assert layout._drop_choice.value == "apply"


def test_drop_of_non_body_yaml_is_rejected(layout, drop_yaml):
    drop_yaml(layout, "tasks.yaml", "tasks: []\n")
    assert layout._drop_dialog.value is False


def test_apply_only_updates_config_without_writing_file(layout, drop_yaml):
    drop_yaml(layout, "arm.local.yaml", _DROPPED_YAML)
    layout._confirm_drop()

    state = layout._state
    assert state.current_config().get("env.cfg.low_level.port") == "/dev/dropped"
    assert not registry.body_config_path(state.current_body, "arm.local").exists()


def test_saving_dropped_config_lands_in_body_dir_and_dropdown(layout, drop_yaml):
    drop_yaml(layout, "arm.local.yaml", _DROPPED_YAML)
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
    from unittest.mock import Mock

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


def test_dropped_valid_config_can_replace_a_source_that_failed_to_load(layout, tmp_path, drop_yaml):
    source = tmp_path / "broken.yaml"
    source.write_text("agent: [invalid]\n")
    layout._state.current_config_file = str(source)
    drop_yaml(layout, "fixed.yaml", _DROPPED_YAML)
    layout._confirm_drop()
    assert layout._state.current_config().get("env.cfg.low_level.port") == "/dev/dropped"


def test_model_connection_fixes_open_shared_model_page(layout):
    layout._open_config_field("model.api_key")
    assert layout._tabs.value is layout._model_tab


def test_model_restoration_blocks_runs_before_releasing_hardware(layout, monkeypatch):
    from unittest.mock import Mock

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


class _HostChat:
    """The host-owned conversation as the layout sees it: running, idle or mid-turn, and stoppable."""

    def __init__(self, *, turn_active: bool = False, running: bool = True) -> None:
        self.running = running
        self.turn_active = turn_active
        self.viewer = None
        self.shutdowns: list[bool] = []
        self.asked: list[str] = []

    def is_running(self):
        return self.running

    def is_turn_active(self):
        return self.turn_active

    def is_ready(self):
        return self.running

    def accepts_text(self):
        return self.running and not self.turn_active

    def can_dispose(self):
        return not self.running

    def shutdown(self, *, wait=True):
        self.shutdowns.append(wait)
        if wait:
            self.running = False
        return not self.running

    def request_stop(self):
        self.shutdowns.append(False)

    def ask(self, text):
        self.asked.append(text)
        return True

    def drain(self):
        return []


def _select_task(state) -> None:
    state.current_body = registry.list_bodies()[0].key
    state.current_task = registry.list_tasks()[0].key


class TestChatPage:
    """对话页与运行页共用一道硬件门:谁在动都能看见,谁闲着就让位。"""

    def test_the_chat_tab_is_part_of_the_layout(self, layout):
        assert layout._tabs.value is layout._home_tab
        assert type(layout._chat).__name__ == "ChatView"
        # 页面上必须能找到入口,否则功能等于不存在。
        assert layout._home._chat_btn is not None

    def test_a_busy_chat_turn_blocks_starting_a_run(self, layout):
        """一轮正在跑时机械臂可能在动,只能由看得见它的人去停。"""
        state = layout._state
        _select_task(state)
        chat = state.host._chat = _HostChat(turn_active=True)
        started: list[str] = []
        layout._run.attach = lambda engine: started.append("attached")

        layout._start_run(state.current_task)

        assert started == [] and state.engine is None
        assert chat.shutdowns == []

    def test_an_idle_chat_is_released_before_a_run(self, layout):
        """闲着只是连着等下一句话,没有"跑完"可等,直接结束即可 —— 结束的是宿主手里那一段。

        这一页从没显示过这段对话(页面早于对话打开):让位不能依赖本页记着哪个引擎。
        """
        state = layout._state
        _select_task(state)
        chat = state.host._chat = _HostChat()
        layout._tools.release_hardware = lambda **kw: True
        layout._run.attach = lambda engine: None

        layout._start_run(state.current_task)

        assert chat.shutdowns == [True]
        assert state.engine is not None and state.chat is None

    def test_leaving_the_chat_tab_lets_go_of_the_arm(self, layout, monkeypatch):
        """对话只属于显示它的页面:离开对话页,没人看着就不该继续攥着机械臂。"""
        from nicegui import ui

        monkeypatch.setattr(ui, "run_javascript", lambda *a, **k: None)  # leaving also disconnects the sim video
        chat = layout._state.host._chat = _HostChat()
        layout._chat.resume(chat)
        layout._on_nav(SimpleNamespace(value="对话"))

        layout._on_nav(SimpleNamespace(value="主页"))

        assert chat.shutdowns == [False]

    def test_tab_changes_elsewhere_do_not_end_the_conversation(self, layout, monkeypatch):
        """只有离开对话页才算:在别的页之间切换,或别的页面切标签,都不结束对话。"""
        from nicegui import ui

        monkeypatch.setattr(ui, "run_javascript", lambda *a, **k: None)
        chat = layout._state.host._chat = _HostChat()
        layout._chat.resume(chat)  # this page shows it but sits on Home (a reload lands there)
        layout._on_nav(SimpleNamespace(value="配置"))
        layout._on_nav(SimpleNamespace(value="历史"))
        assert chat.shutdowns == []

        chat.viewer = object()  # another page took it over
        layout._on_nav(SimpleNamespace(value="对话"))
        layout._on_nav(SimpleNamespace(value="主页"))
        assert chat.shutdowns == []

    def test_starting_a_chat_while_a_run_is_active_is_refused(self, layout):
        state = layout._state
        state.current_body = registry.list_bodies()[0].key
        state.current_task = registry.list_tasks()[0].key
        state.host.is_busy = lambda: True
        attached: list[object] = []
        layout._chat.attach = attached.append

        layout._start_chat()

        assert attached == []
        assert state.chat is None

    @staticmethod
    def _chat_start_recorder(layout) -> list[object]:
        """Select a body/task and stub everything after the preflight; return the started engines."""
        state = layout._state
        state.current_body = registry.list_bodies()[0].key
        state.current_task = registry.list_tasks()[0].key
        started: list[object] = []
        layout._tools.release_hardware = lambda **_kw: True
        state.prime_detector_models = lambda *_a: []
        state.host.start_chat = lambda engine, start=None: started.append(engine)
        return started

    def test_a_fastagent_task_with_explicit_visual_feedback_can_start_a_chat(self, layout):
        """The preflight judges what the conversation runs (stepagent), not the task's fastagent mode."""
        started = self._chat_start_recorder(layout)
        state = layout._state
        model = state.config_for(state.current_body, state.current_task)
        model.set("agent.execution.mode", "fastagent")
        model.set("agent.modules.visual_feedback.enabled", True)

        layout._start_chat()

        assert len(started) == 1

    def test_a_bad_chat_step_limit_is_reported_before_any_hardware_is_touched(self, layout, monkeypatch):
        from nicegui import ui

        started = self._chat_start_recorder(layout)
        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
        state = layout._state
        state.config_for(state.current_body, state.current_task).set("gui.chat_max_step_mm", -5)

        layout._start_chat()

        assert started == []
        assert any("chat_max_step_mm" in note for note in notes)

    def test_assistant_reply_html_is_escaped_not_rendered(self, layout):
        """答话可能转述工具/感知里的文本:其中的 HTML 只能当字面显示,Markdown 排版照常。"""
        from nicegui import ui

        view = layout._chat
        view._autoscroll = lambda: None
        view._on_assistant("**好了** <img src=x onerror=alert(1)>")

        reply = [e for e in view._stream.descendants() if isinstance(e, ui.html)][-1]
        assert "<strong>好了</strong>" in reply.content
        assert "&lt;img" in reply.content and "<img" not in reply.content

    def test_an_idle_chat_whose_lease_makes_the_host_busy_still_yields_to_a_run(self, layout):
        """对话租约本身就让宿主显示为忙:先判忙就永远轮不到"空闲对话自动让位"。"""
        state = layout._state
        _select_task(state)
        chat = state.host._chat = _HostChat()
        state.host.is_busy = lambda: chat.running  # only the chat's lease keeps the host busy
        layout._tools.release_hardware = lambda **kw: True
        layout._run.attach = lambda engine: None

        layout._start_run(state.current_task)

        assert chat.shutdowns == [True] and state.engine is not None

    def test_an_invalid_run_config_does_not_end_an_idle_chat(self, layout):
        """让位有代价(对话记忆、连接时钉住的 home):运行自己的条件不满足时不该白白结束对话。"""
        state = layout._state
        _select_task(state)
        chat = state.host._chat = _HostChat()
        state.config_for(state.current_body, state.current_task).set("agent.execution.mode", "nonsense")

        layout._start_run(state.current_task)

        assert chat.shutdowns == [] and state.engine is None

    def test_return_to_start_ends_an_idle_chat_only_after_confirmation(self, layout, monkeypatch):
        state = layout._state
        _select_task(state)
        chat = state.host._chat = _HostChat()
        returned: list[list[float]] = []
        state.engine = SimpleNamespace(is_running=lambda: False, start_return_to=returned.append)
        monkeypatch.setattr(state, "start_pose_joints", lambda: [0.0] * 6)
        layout._tools.release_hardware = lambda **kw: True

        layout._confirm_return_to_start()
        assert layout._return_dialog.value is True and chat.shutdowns == []  # the user may still cancel

        layout._do_return_to_start()
        assert chat.shutdowns == [True] and returned == [[0.0] * 6]

    def test_a_dropped_browser_connection_keeps_the_conversation(self, layout):
        """浏览器断开不释放硬件(GUI 插件契约):本页只是不再显示它,对话由应用宿主继续持有。"""
        from nicegui import context

        released: list[bool] = []
        layout._chat.release_hardware = lambda **kw: (released.append(kw.get("wait")), True)[1]
        engine = SimpleNamespace(viewer=layout._chat)
        layout._chat._engine = engine
        ours = [h for h in context.client.disconnect_handlers if getattr(h, "__self__", None) is layout._chat]
        assert len(ours) == 1
        ours[0]()
        assert released == [] and engine.viewer is None

    def test_a_reloaded_page_attaches_to_the_conversation_the_host_still_owns(self, layout, tmp_path):
        from nicegui import context

        engine = SimpleNamespace(
            is_running=lambda: True,
            is_turn_active=lambda: False,
            is_ready=lambda: True,
            accepts_text=lambda: True,
            can_dispose=lambda: False,
            viewer=None,
        )
        layout._state.host._chat = engine
        with context.client.content:
            reloaded = Layout(AppState(workspace=str(tmp_path / "workspace"), host=layout._state.host))

        assert reloaded._chat._engine is engine and engine.viewer is reloaded._chat

    def test_a_started_chat_is_owned_by_the_application_host(self, layout, monkeypatch):
        """应用宿主持有对话引擎:退出程序时会停下它并等它放开硬件,页面重开也能找回它。"""
        state = layout._state
        state.current_body = registry.list_bodies()[0].key
        state.current_task = registry.list_tasks()[0].key
        layout._tools.release_hardware = lambda **kw: True
        monkeypatch.setattr(state, "prime_detector_models", lambda *_a: [])
        attached: list[object] = []
        layout._chat.attach = attached.append
        owned: list[object] = []
        monkeypatch.setattr(state.host, "start_tool", lambda tool, start=None: (owned.append(tool), start()))

        layout._start_chat()

        assert len(owned) == 1 and attached == owned
        assert state.host._chat is owned[0]

    def test_an_idle_chat_yields_to_a_rerun_too(self, layout):
        """「重新执行」与「运行」同一道门:空闲对话的租约不能让重跑静默失效。"""
        state = layout._state
        _select_task(state)
        layout._tools.release_hardware = lambda **kw: True
        layout._run.attach = lambda engine: None
        layout._start_run(state.current_task)
        finished = state.engine
        chat = state.host._chat = _HostChat()
        state.host.is_busy = lambda: chat.running  # only the chat's lease keeps the host busy

        layout._rerun()

        assert chat.shutdowns == [True]
        assert state.engine is not finished  # the rerun actually started

    @staticmethod
    def _thought_headers(view):
        from nicegui import ui

        return [e.text for e in view._stream.descendants() if isinstance(e, ui.label) and e.text.startswith("⌄ 思考")]

    def test_a_thought_that_arrives_whole_does_not_claim_the_queue_time(self, layout):
        """整段一次性到达的推理量不出思考时长:不能把排队等待读成"想了 80 秒"。"""
        view = layout._chat
        view._autoscroll = lambda: None
        view._on_turn_started({"text": "右臂在哪"})
        view._pending_t0 -= 80.0  # the request sat in the server's queue for 80 s

        view._on_thinking("整段推理")

        assert self._thought_headers(view) == ["⌄ 思考"]

    def test_a_streamed_thought_reports_only_its_streaming_time(self, layout):
        view = layout._chat
        view._autoscroll = lambda: None
        view._on_turn_started({"text": "右臂在哪"})
        view._pending_t0 -= 80.0
        view._on_thinking_delta("想")
        view._think_t0 -= 3.0  # the first fragment came 3 s before the last one

        view._on_thinking("想完了")

        assert self._thought_headers(view) == ["⌄ 思考 3s"]

    def test_a_step_keeps_its_post_action_frame_and_its_overlay_wins(self, layout):
        """step_finished 先于动作后的画面到达:该步应绑定随后的那一帧,检测叠加图优先。"""
        view = layout._chat
        view._autoscroll = lambda: None
        view._on_frame("before")
        view._on_step_started({"index": 1, "label": "移动"})
        view._on_step_finished({"index": 1, "ok": True, "label": "移动"})
        view._on_frame("after")
        assert view._step_frames[1] == "after"

        view._on_step_started({"index": 2, "label": "检测"})
        view._on_step_finished({"index": 2, "ok": True, "label": "检测"})
        view._on_step_frame({"index": 2, "uri": "overlay"})
        view._on_frame("later")
        assert view._step_frames[2] == "overlay"

    def test_a_page_whose_conversation_was_taken_over_stops_offering_input(self, layout):
        """另一页接回了对话:这一页不再显示它,也不能再从这里发话。"""
        view = layout._chat
        chat = _HostChat()
        view.resume(chat)
        assert view._send_btn.enabled
        chat.viewer = object()  # a newer page resumed it

        view._drain()  # the next poll notices before anyone types
        assert not view._send_btn.enabled and not view._stop_btn.enabled and view._start_btn.enabled

    def test_a_sentence_typed_just_after_a_takeover_is_not_sent(self, layout):
        view = layout._chat
        chat = _HostChat()
        view.resume(chat)
        chat.viewer = object()  # taken over between two polls

        view._input.set_value("往左 5mm")
        view._send()

        assert chat.asked == [] and not view._send_btn.enabled

    def test_a_finished_but_unreleased_conversation_is_not_shown_as_running(self, layout):
        view = layout._chat
        chat = _HostChat(running=False)

        view.resume(chat)

        assert chat.viewer is None and view._engine is None
        assert not view._stop_btn.enabled and not view._send_btn.enabled
        assert "未确认放开" in view._narration.text

    def test_a_streamed_thought_followed_by_a_streamed_answer_is_shown_once(self, layout):
        view = layout._chat
        view._autoscroll = lambda: None
        view._on_turn_started({"text": "右臂在哪"})
        view._on_thinking_delta("想")
        view._on_answer_delta("在")

        view._on_thinking("想完了")

        assert len(self._thought_headers(view)) == 1

    def test_a_turn_that_ends_while_stopping_keeps_the_input_off(self, layout):
        view = layout._chat
        view._autoscroll = lambda: None
        chat = _HostChat()
        view.resume(chat)
        chat.running = False  # the stop has been requested; the engine no longer accepts text

        view._on_turn_finished({"ok": True, "result": {"output": "好了"}})

        assert not view._send_btn.enabled

    def test_an_image_in_a_reply_is_not_fetched_by_the_browser(self, layout):
        from nicegui import ui

        view = layout._chat
        view._autoscroll = lambda: None
        view._on_assistant("看这里 ![x](http://203.0.113.9/leak?q=secret)")

        reply = [e for e in view._stream.descendants() if isinstance(e, ui.html)][-1]
        assert "<img" not in reply.content and "203.0.113.9" not in reply.content

    def test_one_bad_event_does_not_drop_the_rest(self, layout):
        view = layout._chat
        view._autoscroll = lambda: None
        chat = _HostChat()
        view.resume(chat)
        chat.turn_active = True
        view._set_input_enabled(False)
        chat.turn_active = False
        chat.drain = lambda: [("narration", {"not": "text"}), ("turn_finished", {"ok": True, "result": {}})]
        view._dispatch["narration"] = lambda _payload: (_ for _ in ()).throw(RuntimeError("bad payload"))

        view._drain()

        assert view._send_btn.enabled  # turn_finished was still applied

    def test_the_same_page_reconnecting_keeps_its_conversation(self, layout):
        """A drop clears the viewer; when this very page comes back it is not "taken over elsewhere"."""
        view = layout._chat
        chat = _HostChat()
        view.resume(chat)
        view._detach()  # the browser connection dropped
        assert chat.viewer is None

        view._drain()  # the page is back and polls again
        assert chat.viewer is view
        assert view._send_btn.enabled and view._stop_btn.enabled

        view._input.set_value("再抬高 5 毫米")
        view._send()
        assert chat.asked == ["再抬高 5 毫米"]

    def test_a_gap_resyncs_the_input_with_the_engine(self, layout):
        view = layout._chat
        chat = _HostChat()
        view.resume(chat)
        view._set_input_enabled(False)  # the chat_ready / turn_finished that would reopen it was dropped

        view._on_gap({"dropped": 3})

        assert view._send_btn.enabled
        assert "3" in "\n".join(line.text for line in view._log.descendants())

    def test_waiting_for_a_hardware_call_is_named_on_the_page(self, layout):
        view = layout._chat
        view._on_cleanup_wait({"pending_work": ["detector.infer"]})
        assert "detector.infer" in view._narration.text

    def test_an_idle_chat_is_not_ended_when_something_else_holds_the_hardware(self, layout):
        """对话以外还有占用时不让位:否则对话白白结束,运行照样被拒。"""
        from unittest.mock import Mock

        state = layout._state
        _select_task(state)
        chat = state.host._chat = _HostChat()
        other = Mock()
        other.can_dispose.return_value = False
        state.host._tools.append(other)  # e.g. a calibration still winding down
        layout._tools.release_hardware = lambda **kw: True
        layout._run.attach = lambda engine: None

        layout._start_run(state.current_task)
        layout._confirm_return_to_start()

        assert chat.shutdowns == [] and state.engine is None
        assert not layout._return_dialog.value

    def test_a_closing_application_refuses_a_new_chat_with_a_message(self, layout, monkeypatch):
        from nicegui import ui

        state = layout._state
        _select_task(state)
        layout._tools.release_hardware = lambda **kw: True
        monkeypatch.setattr(state, "prime_detector_models", lambda *_a: [])
        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))

        def closing(_workspace):
            raise RuntimeError("application is closing")

        monkeypatch.setattr(state.host, "runtime", closing)

        layout._start_chat()

        assert any("application is closing" in note for note in notes)
        assert state.chat is None
