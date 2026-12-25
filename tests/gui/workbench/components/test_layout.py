# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""layout:拖入 YAML 配置的判定、应用与「存为可选配置」。"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from nicegui import context, ui

from jiuwensymbiosis.runtime import RuntimeClosedError
from jiuwensymbiosis_gui.workbench import registry
from jiuwensymbiosis_gui.workbench.app_state import AppState
from jiuwensymbiosis_gui.workbench.layout import Layout
from tests.gui.workbench.host_chat import HostChat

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


def test_a_tool_winding_down_is_waited_for_before_the_run_is_judged(layout, monkeypatch):
    """Leaving the 「工具」 page only asks its tool to stop. 「运行」 waits for the release first and only then asks
    the gate, which would otherwise refuse with "上一个操作仍在收尾" a tool that lets go once waited for."""
    state = layout._state
    _select_task(state)
    released: list[bool] = []
    state.host._tools.append(SimpleNamespace(can_dispose=lambda: bool(released)))  # held until the page lets go

    def release_hardware(**_kw):
        released.append(True)
        return True

    layout._tools.release_hardware = release_hardware
    started: list[object] = []
    layout._run.attach = started.append
    notes: list[str] = []
    monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))

    layout._start_run(state.current_task)

    assert released and notes == [] and len(started) == 1 and state.engine is started[0]


def _a_tool_still_running(layout, monkeypatch) -> list[bool]:
    """A 「工具」 page tool running on while the operator is on another page, owned by the host; returns the ``wait`` of
    every release the 「工具」 page is asked for.

    Every entry point that prepares is on another page, and leaving the 「工具」 page has already asked its tool to
    stop, so the tool still running then is one that cannot be interrupted on request (calibration's automatic
    capture); its double ignores ``stop``. A tab change runs ``_on_nav`` as in production (it asks the 「工具」 page to
    let go without waiting) once ``ui.run_javascript``, which it calls first to stop the simulation video, works.
    """
    tool = SimpleNamespace(
        is_running=lambda: True, stop=lambda: None, join=lambda timeout=None: None, can_dispose=lambda: False
    )
    layout._tools._engine = tool
    layout._state.host._tools.append(tool)  # as AppHost.start_tool owns it
    releases: list[bool] = []
    release = layout._tools.release_hardware

    def recording_release(*, wait: bool = True) -> bool:
        releases.append(wait)
        return release(wait=wait)

    layout._tools.release_hardware = recording_release
    monkeypatch.setattr(ui, "run_javascript", lambda *_a, **_kw: None)
    return releases


@pytest.mark.parametrize("owner", ["chat", "tool"])
def test_invalid_outcome_preserves_chat_and_tools(layout, monkeypatch, owner):
    state = layout._state
    _select_task(state)
    monkeypatch.setattr(ui, "run_javascript", lambda *a, **kw: None)
    chat = HostChat()
    if owner == "chat":
        state.host._chat = chat
        layout._chat.resume(chat)
        layout._tabs.value = "对话"
    releases = _a_tool_still_running(layout, monkeypatch) if owner == "tool" else []
    shown = layout._tabs.value
    notes = []
    monkeypatch.setattr(ui, "notify", lambda message, **kw: notes.append(str(message)))
    monkeypatch.setattr(layout._run, "attach", lambda engine: pytest.fail("invalid task attached"))
    layout._start_run(state.current_task, outcome={"sequence_ok": True})
    assert notes and state.engine is None and layout._tabs.value == shown
    if owner == "chat":
        assert state.chat is chat and chat.shutdowns == []
    else:
        assert releases == [] and layout._tools.is_previewing()


def test_start_run_passes_only_explicit_goal(layout, monkeypatch):
    state = layout._state
    _select_task(state)
    started = []
    monkeypatch.setattr(ui, "run_javascript", lambda *a, **kw: None)
    monkeypatch.setattr(layout._run, "attach", started.append)
    layout._start_run(state.current_task, outcome={"requires": ["body.home"]})
    assert started[-1]._outcome["requires"] == ["body.home"]
    layout._rerun()
    assert started[-1]._outcome["requires"] == ["body.home"]
    layout._start_run(state.current_task)
    assert started[-1]._outcome is None


@pytest.mark.parametrize("failure", ["lacking local models", "unbindable", "closing"])
def test_a_run_whose_preparation_fails_leaves_the_tools_page_s_tool_running(layout, monkeypatch, failure):
    """Every preparation that touches nothing comes before the 「工具」 page is asked to let go: one that fails says
    why, the page never asks for the waited release that hands the hardware over, and the tool there keeps running.
    Showing the reason on the run page navigates there, which asks the 「工具」 page to let go without waiting, as
    leaving it for any page does."""
    state = layout._state
    _select_task(state)
    releases = _a_tool_still_running(layout, monkeypatch)
    helped: list[list[str]] = []
    layout._run.show_model_help = helped.append
    attached: list = []
    layout._run.attach = attached.append
    notes: list[str] = []
    monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
    if failure == "lacking local models":
        monkeypatch.setattr(state, "prime_detector_models", lambda *_a: ["GroundingDINO"])
    elif failure == "unbindable":

        def unbindable(*_args, **_kwargs):
            raise ValueError("adapter 配置无法解析")

        monkeypatch.setattr(state.host.runtime(state.workspace), "prepare_binding", unbindable)
    else:

        def closing(_workspace):
            raise RuntimeError("application is closing")

        monkeypatch.setattr(state.host, "runtime", closing)

    layout._start_run(state.current_task)

    assert layout._tools.is_previewing() and state.chat is None
    if failure == "lacking local models":
        assert helped == [["GroundingDINO"]] and attached == [] and notes == [] and releases == [False]
    elif failure == "unbindable":  # the run page shows why, as for any run that could not start
        engine = attached[0]
        engine.start()
        [(kind, data)] = engine.drain()
        assert kind == "run_finished" and "adapter 配置无法解析" in data["error"] and notes == []
        assert releases == [False]
    else:
        assert attached == [] and len(notes) == 1 and "application is closing" in notes[0] and releases == []


@pytest.mark.parametrize("failure", ["lacking local models", "unbindable", "closing"])
def test_a_chat_whose_preparation_fails_leaves_the_tools_page_s_tool_running(layout, monkeypatch, failure):
    """「开始对话」 too prepares (local models, its engine and its frozen binding) before the 「工具」 page is asked to
    let go: a failure says why, the page never asks for the waited release, and the tool there keeps running. One
    whose binding cannot be frozen leaves the current page and run as they are."""
    from jiuwensymbiosis.runtime import bindings

    state = layout._state
    _select_task(state)
    releases = _a_tool_still_running(layout, monkeypatch)
    helped: list[list[str]] = []
    layout._run.show_model_help = helped.append
    notes: list[str] = []
    monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
    if failure == "lacking local models":
        monkeypatch.setattr(state, "prime_detector_models", lambda *_a: ["GroundingDINO"])
    elif failure == "unbindable":

        def unbindable(*_args, **_kwargs):
            raise ValueError("adapter 配置无法解析")

        monkeypatch.setattr(bindings, "prepare_binding", unbindable)
    else:

        def closing(_workspace):
            raise RuntimeError("application is closing")

        monkeypatch.setattr(state.host, "runtime", closing)
    shown = (layout._tabs.value, state.engine)

    layout._start_chat()

    assert layout._tools.is_previewing() and state.chat is None
    if failure == "lacking local models":
        assert helped == [["GroundingDINO"]] and notes == [] and releases == [False]
    elif failure == "unbindable":
        assert helped == [] and notes == ["无法开始对话：ValueError: adapter 配置无法解析"] and releases == []
        assert (layout._tabs.value, state.engine) == shown
    else:
        assert helped == [] and notes == ["无法开始对话：application is closing"] and releases == []


@pytest.mark.parametrize("entry", ["run", "rerun"])
def test_an_unbindable_run_while_the_application_closes_is_refused_and_keeps_the_finished_run(
    layout, monkeypatch, entry
):
    """A closing application starts nothing: a run whose binding cannot be frozen is refused as closing, like one
    that could start, instead of replacing the finished run on the run page with a failure."""
    state = layout._state
    _select_task(state)
    layout._tools.release_hardware = lambda **kw: True
    attached: list = []
    layout._run.attach = attached.append
    layout._start_run(state.current_task)
    finished = state.engine

    def unbindable(*_args, **_kwargs):
        raise ValueError("adapter 配置无法解析")

    monkeypatch.setattr(state.host.runtime(state.workspace), "prepare_binding", unbindable)
    notes: list[str] = []
    monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
    state.host.close(timeout=0)

    if entry == "rerun":
        layout._rerun()
    else:
        layout._start_run(state.current_task)

    assert state.engine is finished and state.host.current_engine is finished and attached == [finished]
    assert notes == [f"程序正在退出或重启，暂时不能{'重新执行' if entry == 'rerun' else '运行'}。"]


def test_a_rerun_while_the_application_closes_is_refused_and_keeps_the_finished_run(layout, monkeypatch):
    """The rerun's engine reuses its run's Runtime, so a closing host raises nothing while it is built: the gate
    refuses the rerun as closing, and the finished run stays the current one."""
    state = layout._state
    _select_task(state)
    layout._tools.release_hardware = lambda **kw: True
    attached: list = []
    layout._run.attach = attached.append
    layout._start_run(state.current_task)
    finished = state.host.current_engine
    notes: list[str] = []
    monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
    state.host.close(timeout=0)

    layout._rerun()

    assert state.host.current_engine is finished and attached == [finished]
    assert notes == ["程序正在退出或重启，暂时不能重新执行。"]


class TestReturnToStart:
    @staticmethod
    def _armed(layout) -> list[list[float]]:
        """给 layout 一份可用快照与一个记录回位请求的假引擎。"""
        layout._state.current_body = registry.list_bodies()[0].key
        layout._state.remember_start_pose(layout._state.current_body, [1.0, 2.0])
        returned: list[list[float]] = []
        layout._state.engine = SimpleNamespace(
            is_running=lambda: False,
            return_refusal=lambda _joints: None,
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


def _select_task(state) -> None:
    state.current_body = registry.list_bodies()[0].key
    state.current_task = registry.list_tasks()[0].key


def _chat_rows(view) -> list[tuple[str, str]]:
    """What the conversation stream shows, top to bottom: who said or did what."""
    from nicegui import ui

    rows = []
    for child in view._stream.default_slot.children:
        if isinstance(child, ui.html):
            rows.append(("answer", re.sub(r"<[^>]+>", "", child.content).strip()))
            continue
        labels = [e.text for e in child.descendants(include_self=True) if isinstance(e, ui.label)]
        head = labels[0] if labels else ""
        if head.startswith(("⌄ 思考", "⌃ 思考")):
            rows.append(("thought", labels[1]))
        elif head.startswith(("✓", "✕", "⊙")):
            rows.append(("step", head[0]))
        elif isinstance(child, ui.row):
            rows.append(("operator", head))
        else:
            rows.append(("other", head))
    return rows


_SECRET = "do-not-show-this-credential"


def _published_unconfirmed_ending(tmp_path, outcome: dict | None) -> dict:
    """``chat_finished`` as the engine publishes an ending whose release is not confirmed, every text redacted.

    ``outcome`` is what the conversation ended with (``None``: a stop, nothing failed). The cleanup's reason names a
    serial port and a refused connection; it and the log tail read after the release attempt quote ``_SECRET``, the
    configured model key.
    """
    from jiuwensymbiosis.agent.lifecycle import CleanupReport
    from jiuwensymbiosis_gui.workbench.chat_engine import ChatEngine

    engine = ChatEngine("piper", {"model": {"api_key": _SECRET}}, workspace=str(tmp_path))
    engine._outcome = outcome
    reason = f"session teardown failed: RuntimeError: serial port /dev/ttyUSB0 connection refused by {_SECRET}"
    log_tail = (
        "INFO jiuwensymbiosis.test: connected\n"
        f"WARNING jiuwensymbiosis.test: releasing with {_SECRET}: still clamped\n"
        f"WARNING jiuwensymbiosis_gui.workbench.chat_engine: 机械臂未确认放开：{reason}"
    )
    engine._events_finished(False, CleanupReport(errors=(reason,), connected=True), log_tail)
    return next(data for tag, data in engine.drain() if tag == "chat_finished")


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
        chat = state.host._chat = HostChat(turn_active=True)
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
        chat = state.host._chat = HostChat()
        layout._tools.release_hardware = lambda **kw: True
        layout._run.attach = lambda engine: None

        layout._start_run(state.current_task)

        assert chat.shutdowns == [True]
        assert state.engine is not None and state.chat is None

    def test_leaving_the_chat_tab_lets_go_of_the_arm(self, layout, monkeypatch):
        """对话只属于显示它的页面:离开对话页,没人看着就不该继续攥着机械臂。"""
        from nicegui import ui

        monkeypatch.setattr(ui, "run_javascript", lambda *a, **k: None)  # leaving also disconnects the sim video
        chat = layout._state.host._chat = HostChat()
        layout._chat.resume(chat)
        layout._on_nav(SimpleNamespace(value="对话"))

        layout._on_nav(SimpleNamespace(value="主页"))

        assert chat.shutdowns == [False]

    def test_tab_changes_elsewhere_do_not_end_the_conversation(self, layout, monkeypatch):
        """只有离开对话页才算:在别的页之间切换,或别的页面切标签,都不结束对话。"""
        from nicegui import ui

        monkeypatch.setattr(ui, "run_javascript", lambda *a, **k: None)
        chat = layout._state.host._chat = HostChat()
        layout._chat.resume(chat)  # this page shows it but sits on Home (a reload lands there)
        layout._on_nav(SimpleNamespace(value="配置"))
        layout._on_nav(SimpleNamespace(value="历史"))
        assert chat.shutdowns == []

        chat.viewer = object()  # another page took it over
        layout._on_nav(SimpleNamespace(value="对话"))
        layout._on_nav(SimpleNamespace(value="主页"))
        assert chat.shutdowns == []

    def test_starting_a_chat_while_something_holds_the_hardware_is_refused_naming_it(self, layout, monkeypatch):
        from nicegui import ui

        from jiuwensymbiosis.agent.lifecycle import CleanupReport

        state = layout._state
        state.current_body = registry.list_bodies()[0].key
        state.current_task = registry.list_tasks()[0].key
        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
        attached: list[object] = []
        layout._chat.attach = attached.append
        runtime = state.host.runtime(state.workspace)
        lease = runtime.acquire_maintenance(SimpleNamespace(resources=("device:arm",)), "calibration_capture")
        try:
            layout._start_chat()
        finally:
            runtime.finish_maintenance(lease, CleanupReport())

        assert attached == [] and state.chat is None
        assert len(notes) == 1 and "「工具」页的手眼标定" in notes[0]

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
        chat = state.host._chat = HostChat()
        state.host._tools.append(chat)  # its lease makes the host busy, as AppHost.start_chat does
        layout._tools.release_hardware = lambda **kw: True
        layout._run.attach = lambda engine: None

        layout._start_run(state.current_task)

        assert chat.shutdowns == [True] and state.engine is not None

    def test_an_invalid_run_config_does_not_end_an_idle_chat(self, layout):
        """让位有代价(对话记忆、连接时钉住的 home):运行自己的条件不满足时不该白白结束对话。"""
        state = layout._state
        _select_task(state)
        chat = state.host._chat = HostChat()
        state.config_for(state.current_body, state.current_task).set("agent.execution.mode", "nonsense")

        layout._start_run(state.current_task)

        assert chat.shutdowns == [] and state.engine is None

    @pytest.mark.parametrize("entry", ["run", "rerun"])
    @pytest.mark.parametrize(
        "path, value",
        [("agent.workspace", None), ("env.cfg.prompt", "   "), ("env.cfg.prompt", False), ("env.cfg.prompt", ["go"])],
    )
    def test_local_submission_errors_leave_the_chat_and_tools_alone(self, layout, entry, path, value):
        state = layout._state
        _select_task(state)
        started = []
        layout._run.attach = started.append
        layout._tools.release_hardware = lambda: True
        if entry == "rerun":
            layout._start_run(state.current_task)
            assert state.engine is not None
        started.clear()
        chat = state.host._chat = HostChat()
        state.config_for(state.current_body, state.current_task).set(path, value)
        layout._tools.release_hardware = lambda: pytest.fail("the run failed preflight")

        if entry == "run":
            layout._start_run(state.current_task)
        else:
            layout._rerun()

        assert chat.shutdowns == [] and chat.is_ready()
        if path == "agent.workspace":
            assert not started  # The configuration form rejects host-owned fields before making an engine.
        else:
            # The run page shows why the prepared engine cannot start.
            assert len(started) == 1 and not started[0].prepare()

    def test_a_tool_that_will_not_let_go_does_not_end_an_idle_chat_for_a_run(self, layout):
        """The tools page is released before the conversation yields: the run would not start anyway."""
        state = layout._state
        _select_task(state)
        chat = state.host._chat = HostChat()
        layout._tools.release_hardware = lambda **kw: False
        started: list[object] = []
        layout._run.attach = started.append

        layout._start_run(state.current_task)

        assert chat.shutdowns == [] and chat.is_ready() and started == [] and state.engine is None

    def test_a_run_engine_that_cannot_be_built_does_not_end_an_idle_chat(self, layout, monkeypatch):
        from nicegui import ui

        state = layout._state
        _select_task(state)
        chat = state.host._chat = HostChat()
        layout._tools.release_hardware = lambda **kw: True
        started: list[object] = []
        layout._run.attach = started.append
        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))

        def closing(_workspace):
            raise RuntimeError("application is closing")

        monkeypatch.setattr(state.host, "runtime", closing)

        layout._start_run(state.current_task)

        assert chat.shutdowns == [] and chat.is_ready() and started == [] and state.engine is None
        assert len(notes) == 1 and "application is closing" in notes[0]

    @pytest.mark.parametrize("entry", ["run", "rerun"])
    @pytest.mark.parametrize("failure", ["binding", "storage"])
    def test_runtime_or_binding_error_preserves_idle_chat(self, layout, monkeypatch, entry, failure):
        """Check the Runtime and binding before the conversation yields or a tool releases hardware."""
        state = layout._state
        _select_task(state)
        layout._tools.release_hardware = lambda **kw: True
        started: list = []
        layout._run.attach = started.append
        if entry == "rerun":
            layout._start_run(state.current_task)
        chat = state.host._chat = HostChat()

        def unbindable(*_args, **_kwargs):
            raise ValueError("adapter 配置无法解析")

        runtime = state.host.runtime(state.workspace)
        if failure == "storage":
            runtime.storage_failed(OSError("disk full"))
        else:
            monkeypatch.setattr(runtime, "prepare_binding", unbindable)
        layout._tools.release_hardware = lambda: pytest.fail("the run failed preflight")

        if entry == "run":
            layout._start_run(state.current_task)
        else:
            layout._rerun()

        assert chat.shutdowns == [] and chat.is_ready()
        engine = started[-1]
        assert state.engine is engine
        engine.start()
        [(kind, data)] = engine.drain()
        assert kind == "run_finished" and not data["ok"]
        assert ("disk full" if failure == "storage" else "adapter 配置无法解析") in data["error"]

    def test_a_rerun_that_cannot_be_prepared_does_not_end_an_idle_chat(self, layout, monkeypatch):
        state = layout._state
        _select_task(state)
        layout._tools.release_hardware = lambda **kw: True
        layout._run.attach = lambda engine: None
        layout._start_run(state.current_task)
        finished = state.engine
        chat = state.host._chat = HostChat()

        def unpreparable(*_args, **_kwargs):
            raise ValueError("配置无法装载")

        monkeypatch.setattr(finished, "rerun_with", unpreparable)

        with pytest.raises(ValueError, match="配置无法装载"):
            layout._rerun()

        assert chat.shutdowns == [] and chat.is_ready() and state.engine is finished

    def test_a_tool_that_will_not_let_go_does_not_end_an_idle_chat_for_a_return(self, layout, monkeypatch):
        state = layout._state
        _select_task(state)
        chat = state.host._chat = HostChat()
        returned: list[list[float]] = []
        state.engine = SimpleNamespace(
            is_running=lambda: False, return_refusal=lambda _joints: None, start_return_to=returned.append
        )
        monkeypatch.setattr(state, "start_pose_joints", lambda: [0.0] * 6)
        layout._tools.release_hardware = lambda **kw: False

        layout._do_return_to_start()

        assert chat.shutdowns == [] and chat.is_ready() and returned == []

    def test_a_return_its_run_refuses_does_not_end_an_idle_chat(self, layout, monkeypatch):
        """The start pose no longer belongs to the run: said before the conversation yields, nothing started."""
        from nicegui import ui

        state = layout._state
        _select_task(state)
        chat = state.host._chat = HostChat()
        returned: list[list[float]] = []
        refusal = "记下的起始姿态与上次运行对不上了，重新运行一次即可。"
        state.engine = SimpleNamespace(
            is_running=lambda: False, return_refusal=lambda _joints: refusal, start_return_to=returned.append
        )
        monkeypatch.setattr(state, "start_pose_joints", lambda: [0.0] * 6)
        released: list[bool] = []
        layout._tools.release_hardware = lambda **kw: released.append(True) or True
        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))

        layout._do_return_to_start()

        assert chat.shutdowns == [] and chat.is_ready() and returned == [] and released == []
        assert notes == [f"未能回到起始位：{refusal}"]

    def test_return_to_start_ends_an_idle_chat_only_after_confirmation(self, layout, monkeypatch):
        state = layout._state
        _select_task(state)
        chat = state.host._chat = HostChat()
        returned: list[list[float]] = []
        state.engine = SimpleNamespace(
            is_running=lambda: False, return_refusal=lambda _joints: None, start_return_to=returned.append
        )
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

        engine = layout._state.host._chat = HostChat()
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

    def test_live_steps_keep_the_motion_status_and_do_not_wait_for_a_model(self, layout):
        view = layout._chat
        view._on_live_status({"text": "正在看桌面…"})
        info = {"index": 1, "tool": "locate_inventory", "label": "观察", "live": True}
        view._on_step_started(info)
        view._on_step_finished({**info, "ok": True})
        assert view._pending is None
        assert view._narration.text != "思考中…"
        view._dispatch["live_done"]({})
        assert view._narration.text == "已完成，等待指令"

    def test_an_idle_chat_yields_to_a_rerun_too(self, layout):
        """「重新执行」与「运行」同一道门:空闲对话的租约不能让重跑静默失效。"""
        state = layout._state
        _select_task(state)
        layout._tools.release_hardware = lambda **kw: True
        layout._run.attach = lambda engine: None
        layout._start_run(state.current_task)
        finished = state.engine
        chat = state.host._chat = HostChat()
        state.host._tools.append(chat)  # its lease makes the host busy, as AppHost.start_chat does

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

    def test_a_page_whose_conversation_was_taken_over_stops_offering_input_but_can_still_end_it(self, layout):
        """另一页接回了对话:这一页不再显示它、不能再从这里发话,但「■ 结束对话」仍结束宿主的那段。"""
        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        view.resume(chat)
        assert view._send_btn.enabled
        chat.viewer = object()  # a newer page resumed it

        view._drain()  # the next poll notices before anyone types
        assert not view._send_btn.enabled and view._stop_btn.enabled and not view._start_btn.enabled

        view._on_stop_clicked()
        assert chat.shutdowns == [False]  # the host's conversation was asked to end

        chat.end()  # it has ended and let go
        view._drain()
        assert not view._stop_btn.enabled and view._start_btn.enabled
        assert view._badge.text == "已停止" and "已放开" in view._narration.text

    def test_a_page_that_never_showed_the_conversation_can_end_it(self, layout):
        """页面早于对话打开,对话在另一页显示:这一页同样能结束它,结束后还回「开始对话」。"""
        view = layout._chat
        assert not view._stop_btn.enabled
        chat = layout._state.host._chat = HostChat()
        chat.viewer = object()  # another page shows it

        view._drain()
        assert view._stop_btn.enabled and not view._start_btn.enabled and not view._send_btn.enabled
        view._on_stop_clicked()
        assert chat.shutdowns == [False]

        chat.end()
        view._drain()
        assert not view._stop_btn.enabled and view._start_btn.enabled

    def test_a_page_another_page_took_the_conversation_from_keeps_what_it_showed_and_can_still_end_it(self, layout):
        """另一页接回了这段对话:本页已显示的消息留着,但不再收新消息、不能发话;「■ 结束对话」仍结束它。"""
        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        view.resume(chat)
        chat.drain = lambda: [("turn_started", {"text": "往左 5 毫米"})]
        view._drain()
        chat.viewer = object()  # another page re-attached
        chat.drain = lambda: [("turn_started", {"text": "再往左 5 毫米"})]

        view._drain()

        said = [label.text for label in view._stream.descendants() if isinstance(label, ui.label)]
        assert said == ["往左 5 毫米"]
        assert not view._send_btn.enabled and view._stop_btn.enabled
        assert "不再接收" in view._narration.text and "不能在此发话" in view._narration.text
        view._on_stop_clicked()
        assert chat.shutdowns == [False]

    def test_a_page_whose_own_conversation_just_ended_keeps_its_outcome(self, layout):
        """结束事件先于线程退出到达:那一刻它还算"在跑",但它不是别处的对话,本页的结论不能被改写。"""
        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        view.resume(chat)
        chat.drain = lambda: [("chat_finished", {"ok": False, "error": "boom"})]  # the thread is still alive

        view._drain()
        view._drain()  # the next poll, still before the thread exits

        assert not view._stop_btn.enabled and view._start_btn.enabled
        assert view._badge.text == "失败" and "中途结束，机械臂已放开" in view._narration.text

    @pytest.mark.parametrize(
        "ending", ["preflight", "known error code", "fallback card", "ordinary failed turn", "stop only"]
    )
    def test_an_unconfirmed_release_joins_the_card_that_explains_the_ending(self, layout, tmp_path, ending):
        """The engine publishes the ending (every text redacted on the way). The card is the one for the failure's
        own text: a preflight's, one looked up by error code, one matched from the text or the fallback. An
        unconfirmed release joins it once: why the arm may still be held, the last log lines (the release attempt's
        among them), and a step to check it. A stop with only a cleanup error is an unconfirmed release, never a
        rule card the cleanup's words happen to match ("connection refused" reads as an unreachable model service)."""
        from jiuwensymbiosis_gui.workbench.chat_engine import _TURN_FAILED
        from jiuwensymbiosis_gui.workbench.diagnostics import _FALLBACK, Diagnosis, diagnose
        from jiuwensymbiosis_gui.workbench.pages.chat_view import _CHECK_RELEASE, _UNRELEASED_TITLE

        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        view.resume(chat)
        card = Diagnosis(title="相机没有画面", cause="相机连上了，但取不到画面。", steps=("检查相机连线。",))
        outcome = {
            "preflight": {"ok": False, "error": f"{card.title}:{card.cause}", "preflight": card},
            "known error code": {"ok": False, "error": "no frame", "error_code": "no_camera"},
            "fallback card": {"ok": False, "error": f"RuntimeError: nobody classified {_SECRET}"},
            "ordinary failed turn": {"ok": False, "error": f"{_TURN_FAILED}RuntimeError: page queue broke {_SECRET}"},
            "stop only": None,
        }[ending]
        info = _published_unconfirmed_ending(tmp_path, outcome)
        if ending == "stop only":
            card = Diagnosis(title=_UNRELEASED_TITLE, cause="")
            assert "error" not in info and diagnose(info["cleanup_reason"]).title != _UNRELEASED_TITLE
        elif ending != "preflight":
            card = diagnose(info["error"], info["log_tail"], code=info.get("error_code", ""))
            assert (card.title == _FALLBACK.title) == (ending in ("fallback card", "ordinary failed turn"))
        chat.drain = lambda: [("chat_finished", info)]

        view._drain()

        shown, steps = view._diag_cause.text, view._diag_steps.content
        before_the_log = shown.split("最近的日志：")[0]
        assert view._diag_title.text == f"❌ {card.title}" and shown.startswith(card.cause)
        assert before_the_log.count("机械臂未确认放开：") == 1
        assert f"机械臂未确认放开：{info['cleanup_reason']}" in before_the_log
        assert "connection refused by [redacted]" in info["cleanup_reason"]
        assert "releasing with [redacted]: still clamped" in shown
        assert _CHECK_RELEASE in steps and all(step in steps for step in card.steps)
        assert _SECRET not in shown + view._diag_title.text + steps

    @pytest.mark.parametrize("how", ["reopened", "ended on another page"])
    def test_a_page_not_showing_a_conversation_tells_why_its_release_is_not_confirmed(self, layout, tmp_path, how):
        """A page that reopens a conversation whose release is not confirmed, or one following a conversation another
        page showed and ended, shows the cleanup's reason and the last log lines too, not only that it is held."""
        from jiuwensymbiosis_gui.workbench.pages.chat_view import _CHECK_RELEASE, _UNRELEASED, _UNRELEASED_TITLE

        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        info = _published_unconfirmed_ending(tmp_path, None)
        if how == "reopened":
            chat.running, chat.released, chat.outcome = False, False, info
            view.resume(chat)
        else:
            chat.viewer = object()  # another page shows it
            view._drain()
            assert view._badge.text == "已在别处"
            chat.released = False
            chat.end()
            chat.outcome = info
            view._drain()

        shown = view._diag_cause.text
        assert view._badge.text == "失败" and view._narration.text == _UNRELEASED
        assert view._diag_title.text == f"❌ {_UNRELEASED_TITLE}"
        assert f"机械臂未确认放开：{info['cleanup_reason']}" in shown and "still clamped" in shown
        assert _CHECK_RELEASE in view._diag_steps.content and _SECRET not in shown

    def test_a_conversation_ended_from_another_page_stops_offering_input_and_end_here(self, layout):
        """Ended elsewhere (another page, a run taking the arm): this page says so before the end event."""
        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        view.resume(chat)
        assert view._send_btn.enabled and view._stop_btn.enabled

        chat.stopping = True
        view._drain()
        assert not view._send_btn.enabled and not view._stop_btn.enabled
        assert view._narration.text == "正在结束…"

        view._on_turn_finished({"ok": True, "result": {"output": "好了"}})
        view._on_narration("正在移动机械臂…")  # announced before the stop, drained after it
        assert view._narration.text == "正在结束…" and not view._send_btn.enabled

    def test_a_page_reattaching_to_an_ending_conversation_offers_nothing_to_do(self, layout):
        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        chat.stopping = True

        view.resume(chat)

        assert not view._send_btn.enabled and not view._stop_btn.enabled
        assert view._narration.text == "正在结束…"

    def test_a_ready_event_after_this_page_ended_the_conversation_keeps_saying_so(self, layout):
        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        chat.ready = False
        view.resume(chat)
        view._on_stop_clicked()
        chat.stopping = True

        view._on_chat_ready({"body": "piper"})
        assert view._narration.text == "正在结束…"

    @pytest.mark.parametrize(
        ("released", "ok", "badge", "words"),
        [(True, True, "已停止", "已放开"), (True, False, "失败", "出错"), (False, False, "失败", "未确认放开")],
    )
    def test_a_page_following_a_conversation_tells_how_it_ended(self, layout, released, ok, badge, words):
        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        chat.viewer = object()  # another page shows it
        view._drain()
        assert view._badge.text == "已在别处"

        chat.released = released
        chat.end(ok=ok)
        view._drain()

        assert view._badge.text == badge and words in view._narration.text
        assert not view._stop_btn.enabled and view._start_btn.enabled

    def test_a_conversation_resumed_right_after_the_followed_one_let_go_keeps_its_own_outcome(self, layout):
        view = layout._chat
        first = layout._state.host._chat = HostChat()
        first.viewer = object()
        view._drain()  # following it
        first.end()  # it let go; this page has not polled since
        own = layout._state.host._chat = HostChat()
        view.resume(own)
        own.drain = lambda: [("chat_finished", {"ok": False, "error": "boom"})]
        view._drain()
        own.end(ok=False)
        own.drain = list

        view._drain()  # the host no longer holds a conversation

        assert view._badge.text == "失败" and "中途结束" in view._narration.text

    def test_a_page_following_conversations_can_end_the_next_one_started_between_two_polls(self, layout):
        view = layout._chat
        first = layout._state.host._chat = HostChat()
        first.viewer = object()
        view._drain()
        view._on_stop_clicked()
        assert not view._stop_btn.enabled

        first.end()
        second = layout._state.host._chat = HostChat()
        second.viewer = object()
        view._drain()

        assert view._stop_btn.enabled and not view._start_btn.enabled and view._badge.text == "已在别处"
        view._on_stop_clicked()
        assert second.shutdowns == [False] and first.shutdowns == [False]

    def test_a_reply_cut_off_by_a_stop_is_marked_as_unfinished(self, layout):
        view = layout._chat
        view._autoscroll = lambda: None
        view.resume(HostChat())
        view._on_turn_started({"text": "说说看"})
        view._on_answer_delta("机械臂现在在")

        view._on_turn_finished({"ok": True, "stopped": True})

        assert _chat_rows(view)[-2:] == [("other", "机械臂现在在"), ("other", "（对话已结束，这段回答没有说完）")]

    def test_with_the_real_agent_each_answer_shows_once_and_each_thought_in_place(self, layout, tmp_path):
        """The rail runs in the agent's producer task while the fragments reach the page through the stream.

        Two channels let a whole answer overtake its own fragments (shown twice) and a thought land
        after the step it preceded; one ordered channel keeps every row where it happened.
        """
        from jiuwensymbiosis.agent.abstractions import AssistantMessageChunk as Chunk
        from jiuwensymbiosis.agent.abstractions import ToolCall
        from tests.gui.workbench.scripted_agent import script, scripted_chat, until
        from tests.helpers import make_mock_session

        read_pose = ToolCall(id="c1", type="function", name="get_pose", arguments="{}", index=0)
        script(
            [Chunk(content="", reasoning_content=t) for t in ("想", "一想")] + [Chunk(content=t) for t in "好了"],
            [Chunk(content="", reasoning_content=t) for t in ("先读", "位姿")]
            + [Chunk(content="", tool_calls=[read_pose])],
            [Chunk(content=t) for t in ("在原", "位")],
        )
        engine = scripted_chat(str(tmp_path / "chat"), make_mock_session())
        finished: list[object] = []
        drain = engine.drain

        def counting_drain():
            events = drain()
            finished.extend(data for kind, data in events if kind == "turn_finished")
            return events

        engine.drain = counting_drain
        view = layout._chat
        view._autoscroll = lambda: None
        engine.start()
        try:
            assert until(engine.is_ready)
            view.resume(engine)
            for turns, text in enumerate(("你好", "右臂在哪"), start=1):
                view._input.set_value(text)
                view._send()
                assert until(lambda n=turns: (view._drain(), len(finished) == n)[1])
        finally:
            engine.request_stop()
            engine.join(10)

        assert [item["ok"] for item in finished] == [True, True]
        assert _chat_rows(view) == [
            ("operator", "你好"),
            ("thought", "想一想"),
            ("answer", "好了"),
            ("operator", "右臂在哪"),
            ("thought", "先读位姿"),
            ("step", "✓"),
            ("answer", "在原位"),
        ]

    def test_a_ready_event_does_not_open_the_input_while_stopping(self, layout):
        """「结束对话」在连接期间按下:随后到达的 chat_ready 不能把输入框重新打开。"""
        view = layout._chat
        chat = HostChat()
        view.resume(chat)
        view._set_input_enabled(False)
        chat.stopping = True

        view._on_chat_ready({"body": "piper"})

        assert not view._send_btn.enabled

    def test_a_refused_sentence_shows_the_reason_the_engine_refused_it_with(self, layout, monkeypatch):
        """The reason is decided with the refusal; the state read a moment later may already say otherwise."""
        from nicegui import ui

        from jiuwensymbiosis_gui.workbench.chat_engine import Asked

        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
        view = layout._chat
        chat = HostChat(turn_active=True)
        view.resume(chat)

        def ask_while_the_turn_ends(_text):
            chat.turn_active, chat.stopping = False, True  # the turn ends and a stop lands right after
            return Asked(False, "引擎拒绝时给出的理由")

        chat.ask = ask_while_the_turn_ends
        view._input.set_value("往左 5mm")
        view._send()

        assert notes == ["引擎拒绝时给出的理由"]

    def test_a_sentence_typed_just_after_a_takeover_is_not_sent(self, layout):
        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        view.resume(chat)
        chat.viewer = object()  # taken over between two polls

        view._input.set_value("往左 5mm")
        view._send()

        assert chat.asked == [] and not view._send_btn.enabled
        assert view._badge.text == "已在别处" and view._stop_btn.enabled  # it can still be ended from here

    def test_a_finished_but_unreleased_conversation_is_not_shown_as_running(self, layout):
        view = layout._chat
        chat = HostChat(running=False)

        view.resume(chat)

        assert chat.viewer is None and view._engine is None
        assert not view._stop_btn.enabled and not view._send_btn.enabled
        assert "未确认放开" in view._narration.text

    def test_an_unreleased_conversation_does_not_suggest_the_restart_the_host_refuses(self, layout):
        state = layout._state
        chat = HostChat(running=False)
        chat.can_dispose = lambda: False  # its release was never confirmed
        state.host._tools.append(chat)
        state.host._chat = chat

        layout._chat.resume(chat)
        layout._chat._drain()

        assert "重启程序" not in layout._chat._narration.text
        closing = state.host.close(timeout=0)
        assert closing["closed"] is False and closing["errors"] == []  # refused only for the unconfirmed release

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
        chat = HostChat()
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
        chat = HostChat()
        view.resume(chat)
        chat.turn_active = True
        view._set_input_enabled(False)
        chat.turn_active = False
        chat.drain = lambda: [("narration", {"not": "text"}), ("turn_finished", {"ok": True, "result": {}})]
        view._dispatch["narration"] = lambda _payload: (_ for _ in ()).throw(RuntimeError("bad payload"))

        view._drain()

        assert view._send_btn.enabled  # turn_finished was still applied

    def test_the_same_page_reconnecting_keeps_its_conversation(self, layout):
        """A drop clears the viewer; when this very page comes back it is not "taken over elsewhere".

        NiceGUI 2.x deletes a page whose disconnect handler ran, but NiceGUI 3 runs it on every drop.
        """
        view = layout._chat
        chat = HostChat()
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
        chat = HostChat()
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
        chat = state.host._chat = HostChat()
        other = Mock()
        other.can_dispose.return_value = False
        state.host._tools.append(other)  # e.g. a calibration still winding down
        layout._tools.release_hardware = lambda **kw: True
        layout._run.attach = lambda engine: None

        layout._start_run(state.current_task)
        assert chat.shutdowns == [] and state.engine is None

    def test_return_to_start_is_refused_naming_whatever_else_holds_the_hardware(self, layout, monkeypatch):
        from nicegui import ui

        from jiuwensymbiosis.agent.lifecycle import CleanupReport

        state = layout._state
        _select_task(state)
        chat = state.host._chat = HostChat()
        runtime = state.host.runtime(state.workspace)
        lease = runtime.acquire_maintenance(SimpleNamespace(resources=("device:preview",)), "perception_preview")
        monkeypatch.setattr(state, "start_pose_joints", lambda: [0.0] * 6)  # a return would otherwise be offered
        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
        try:
            layout._confirm_return_to_start()
        finally:
            runtime.finish_maintenance(lease, CleanupReport())

        assert not layout._return_dialog.value and chat.shutdowns == []
        assert len(notes) == 1 and "「工具」页的感知测试" in notes[0] and "回位" in notes[0]

    def test_the_conversation_s_own_lease_does_not_count_as_busy(self, layout):
        """The chat's Runtime lease keeps the host busy; the gate must look past exactly that lease."""
        from jiuwensymbiosis.agent.lifecycle import CleanupReport

        state = layout._state
        _select_task(state)
        runtime = state.host.runtime(state.workspace)
        lease = runtime.acquire_maintenance(SimpleNamespace(resources=("device:chat-arm",)), "chat_session")
        try:
            chat = state.host._chat = HostChat()
            chat.operation_id = lease.operation_id
            assert state.host.is_busy() and not state.host.busy_besides(chat)

            # One process holds one maintenance lease, so another holder of this process is a second runtime's.
            record = {"operation_id": "op-calibration", "operation": "calibration_capture", "state": "reserved"}
            resources = SimpleNamespace(records=lambda: [record], held_operation_ids=lambda: {"op-calibration"})
            state.host._runtimes["elsewhere"] = SimpleNamespace(resources=resources)
            assert state.host.busy_besides(chat)
            layout._tools.release_hardware = lambda **kw: True
            layout._run.attach = lambda engine: None
            layout._start_run(state.current_task)
            assert chat.shutdowns == [] and state.engine is None  # another lease: refused, chat kept
        finally:
            state.host._runtimes.pop("elsewhere", None)
            runtime.finish_maintenance(lease, CleanupReport())
        assert not state.host.busy_besides(chat)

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

    def test_starting_a_chat_while_the_last_one_is_ending_says_it_is_ending(self, layout, monkeypatch):
        """Home's 「开始对话」 right after ending one: that conversation is letting go, not going on."""
        from nicegui import ui

        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
        _select_task(layout._state)  # the gate judges a chat that is ready to start
        chat = layout._state.host._chat = HostChat()
        chat.stopping = True
        attached: list[object] = []
        layout._chat.attach = attached.append

        layout._start_chat_from_home()

        assert attached == [] and chat.shutdowns == [] and len(notes) == 1
        assert "已经在对话中" not in notes[0] and "结束" in notes[0]

    def test_an_idle_chat_is_not_ended_for_a_run_that_lacks_its_local_models(self, layout):
        state = layout._state
        _select_task(state)
        chat = state.host._chat = HostChat()
        layout._tools.release_hardware = lambda **kw: True
        state.prime_detector_models = lambda *_a: ["GroundingDINO"]
        shown: list[list[str]] = []
        layout._run.show_model_help = shown.append

        layout._start_run(state.current_task)

        assert shown == [["GroundingDINO"]] and chat.shutdowns == [] and state.engine is None

    def test_a_page_following_an_ending_conversation_offers_no_second_end(self, layout):
        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        chat.viewer = object()  # another page shows it
        chat.stopping = True

        view._drain()

        assert not view._stop_btn.enabled and not view._start_btn.enabled and not view._send_btn.enabled

    def test_ending_a_conversation_shown_elsewhere_says_so_at_once(self, layout):
        view = layout._chat
        chat = layout._state.host._chat = HostChat()
        chat.viewer = object()
        view._drain()
        following = view._narration.text

        view._on_stop_clicked()
        said = view._narration.text
        view._drain()  # the conversation is now ending elsewhere, and the page follows it

        assert said != following and view._narration.text == said
        assert chat.shutdowns == [False] and not view._stop_btn.enabled

    def test_an_ending_conversation_is_not_shown_waiting_on_the_model(self, layout):
        """A step that finished after the stop: no model request follows, so nothing may say it is thinking."""
        view = layout._chat
        view._autoscroll = lambda: None
        chat = HostChat()
        view.resume(chat)
        chat.stopping = True
        view._drain()
        ending = view._narration.text

        view._on_step_started({"index": 1, "label": "移动"})
        view._on_step_finished({"index": 1, "ok": True, "label": "移动"})

        assert view._pending is None and view._narration.text == ending

    def test_a_stopped_turn_without_a_streamed_reply_gets_no_unfinished_marker(self, layout):
        view = layout._chat
        view._autoscroll = lambda: None
        view.resume(HostChat())
        view._on_turn_started({"text": "说说看"})

        view._on_turn_finished({"ok": True, "stopped": True})

        assert _chat_rows(view) == [("operator", "说说看")]  # the wait line is gone and nothing was cut off

    def test_a_refused_rerun_leaves_the_button_usable(self, layout):
        state = layout._state
        _select_task(state)
        layout._tools.release_hardware = lambda **kw: True
        layout._run.attach = lambda engine: None
        layout._start_run(state.current_task)
        layout._run._on_run_finished({"ok": True, "result": {"output": "完成"}})
        assert layout._run._rerun_btn.enabled
        state.host._chat = HostChat(turn_active=True)  # the arm may be moving: the rerun is refused

        layout._run._on_rerun_clicked()

        assert layout._run._rerun_btn.enabled

    @pytest.mark.parametrize("outcome", ["refused", "cancelled"])
    def test_a_return_that_did_not_start_leaves_the_button_usable(self, layout, monkeypatch, outcome):
        state = layout._state
        _select_task(state)
        monkeypatch.setattr(state, "start_pose_joints", lambda: [0.0] * 6)
        state.engine = SimpleNamespace(
            is_running=lambda: False,
            return_refusal=lambda _joints: None,
            start_return_to=lambda joints: None,
            body_key=state.current_body,
            config_source=None,
        )
        view = layout._run
        view._on_start_pose_event({"joints": [0.0] * 6})
        view._on_run_finished({"ok": True, "result": {"output": "完成"}})
        if outcome == "refused":
            state.host._chat = HostChat(turn_active=True)

        view._on_return_clicked()
        if outcome == "cancelled":
            assert layout._return_dialog.value is True
            layout._return_dialog.close()

        assert view._return_btn.enabled


class TestARunningTaskKeepsTheRunPage:
    """While a task runs, another run, rerun or chat is refused through the gate, whatever else keeps it from
    starting: the running task stays the current run, its page keeps showing it, and every 「停止」 reaches it."""

    @pytest.mark.parametrize(
        "entry,cause",
        [
            ("run", "unbindable"),
            ("run", "lacking local models"),
            ("rerun", "unbindable"),
            ("rerun", "fine"),
            ("chat", "lacking local models"),
        ],
    )
    async def test_another_client_s_run_leaves_the_running_task_current_and_stoppable(
        self, layout, page_slot, monkeypatch, tmp_path, entry, cause
    ):
        from nicegui import ui

        from jiuwensymbiosis_gui.workbench.run_engine import RunEngine

        _select_task(layout._state)
        layout._tools.release_hardware = lambda **kw: True
        layout._run.attach = lambda engine: None
        layout._start_run(layout._state.current_task)
        host = layout._state.host
        running = host.current_engine._request_id  # copied into every page's subscription of that run
        stops: list[str] = []
        monkeypatch.setattr(RunEngine, "is_running", lambda engine: engine._request_id == running)
        monkeypatch.setattr(RunEngine, "request_stop", lambda engine: stops.append(engine._request_id))
        with page_slot:  # another browser client of the same workbench
            other = Layout(AppState(workspace=str(tmp_path / "workspace"), host=host))
        await other._models._restore_model()
        state = other._state
        _select_task(state)
        other._tools.release_hardware = lambda **kw: True
        attached: list = []
        helped: list = []
        notes: list[str] = []
        other._run.attach = attached.append
        other._run.show_model_help = helped.append
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
        if cause == "unbindable":

            def unbindable(*_args, **_kwargs):
                raise ValueError("adapter 配置无法解析")

            monkeypatch.setattr(host.runtime(state.workspace), "prepare_binding", unbindable)
        elif cause == "lacking local models":
            monkeypatch.setattr(state, "prime_detector_models", lambda *_a: ["GroundingDINO"])

        if entry == "run":
            other._start_run(state.current_task)
        elif entry == "chat":
            other._start_chat()
        else:
            other._rerun()  # its run page follows the running task: 「↻ 重新执行」 there

        assert attached == [] and helped == [] and state.chat is None
        assert host.current_engine._request_id == running
        assert len(notes) == 1 and "有任务正在运行" in notes[0]
        other._stop_run()
        layout._stop_run()
        assert stops == [running, running]


class TestAnotherProgramHoldsTheDevice:
    """The gate counts only this workbench's holders; another program's device is refused by the Runtime's
    per-device admission, and every entry point says which device instead of showing a Python error."""

    @staticmethod
    def _shown(*texts: str) -> str:
        return "\n".join(texts)

    @pytest.mark.parametrize("entry", ["run", "rerun"])
    def test_a_run_says_which_device_is_held(self, layout, other_program, entry):
        state = layout._state
        _select_task(state)
        layout._tools.release_hardware = lambda **_kw: True
        if entry == "rerun":
            attach = layout._run.attach
            layout._run.attach = lambda engine: None
            layout._start_run(state.current_task)
            layout._run.attach = attach
            layout._rerun()
        else:
            layout._start_run(state.current_task)
        layout._run._drain()

        view = layout._run
        shown = self._shown(view._diag_title.text, view._diag_cause.text)
        assert other_program.held and other_program.held[0] in shown
        assert "Error" not in shown and view._badge.text == "失败"

    def test_a_return_to_start_says_which_device_is_held(self, layout, other_program, monkeypatch):
        from nicegui import ui

        state = layout._state
        _select_task(state)
        runtime = state.host.runtime(state.workspace)
        binding = SimpleNamespace(resources=("can:arm",), build_session=lambda: None)
        state.engine = SimpleNamespace(  # starts the return as RunEngine.start_return_to does
            is_running=lambda: False,
            return_refusal=lambda _joints: None,
            start_return_to=lambda joints: state.host.return_to(runtime, binding, joints, lambda *_a: None),
        )
        monkeypatch.setattr(state, "start_pose_joints", lambda: [0.0] * 6)
        layout._tools.release_hardware = lambda **_kw: True
        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))

        layout._do_return_to_start()

        assert other_program.held == ["can:arm"] and len(notes) == 1
        assert "can:arm" in notes[0] and "Error" not in notes[0]

    def test_a_chat_says_which_device_is_held(self, layout, other_program, monkeypatch):
        from tests.gui.workbench.scripted_agent import until

        state = layout._state
        _select_task(state)
        layout._tools.release_hardware = lambda **_kw: True
        monkeypatch.setattr(state, "prime_detector_models", lambda *_a: [])

        layout._start_chat()
        view = layout._chat
        assert until(lambda: (view._drain(), not view._running)[1], timeout=10)

        shown = self._shown(view._diag_title.text, view._diag_cause.text)
        assert other_program.held and other_program.held[0] in shown
        assert "Error" not in shown and view._badge.text == "失败"


class TestAnotherOperationOfThisWorkbench:
    """Another page's operation took the hardware slot after the gate let this one through: the refusal says
    it is this workbench's own, not another program's."""

    @staticmethod
    def _held_here(text: str) -> bool:
        return "本程序的另一个操作" in text and "命令行" not in text

    @pytest.mark.parametrize("entry", ["run", "rerun"])
    def test_a_run_says_this_workbench_holds_the_hardware(self, layout, another_operation_here, entry):
        state = layout._state
        _select_task(state)
        layout._tools.release_hardware = lambda **_kw: True
        if entry == "rerun":
            attach = layout._run.attach
            layout._run.attach = lambda engine: None
            layout._start_run(state.current_task)
            layout._run.attach = attach
            another_operation_here.end()  # the first run met it; the rerun passes the gate and meets the next one
            layout._rerun()
        else:
            layout._start_run(state.current_task)
        layout._run._drain()

        view = layout._run
        assert self._held_here(view._diag_cause.text) and view._badge.text == "失败"

    def test_a_return_to_start_says_this_workbench_holds_the_hardware(
        self, layout, another_operation_here, monkeypatch
    ):
        from nicegui import ui

        state = layout._state
        _select_task(state)
        runtime = state.host.runtime(state.workspace)
        binding = SimpleNamespace(resources=("can:arm",), build_session=lambda: None)
        state.engine = SimpleNamespace(
            is_running=lambda: False,
            return_refusal=lambda _joints: None,
            start_return_to=lambda joints: state.host.return_to(runtime, binding, joints, lambda *_a: None),
        )
        monkeypatch.setattr(state, "start_pose_joints", lambda: [0.0] * 6)
        layout._tools.release_hardware = lambda **_kw: True
        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))

        layout._do_return_to_start()

        assert len(notes) == 1 and self._held_here(notes[0])

    def test_a_chat_says_this_workbench_holds_the_hardware(self, layout, another_operation_here, monkeypatch):
        from tests.gui.workbench.scripted_agent import until

        state = layout._state
        _select_task(state)
        layout._tools.release_hardware = lambda **_kw: True
        monkeypatch.setattr(state, "prime_detector_models", lambda *_a: [])

        layout._start_chat()
        view = layout._chat
        assert until(lambda: (view._drain(), not view._running)[1], timeout=10)

        assert self._held_here(view._diag_cause.text) and view._badge.text == "失败"


class TestAReturnThatCannotStart:
    """Failures other than the admission's are told in the operator's words, without a Python class name."""

    @pytest.fixture
    def notes(self, layout, monkeypatch):
        from nicegui import ui

        state = layout._state
        _select_task(state)
        monkeypatch.setattr(state, "start_pose_joints", lambda: [0.0] * 6)
        layout._tools.release_hardware = lambda **_kw: True
        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
        return notes

    @staticmethod
    def _engine(error):
        def start_return_to(_joints):
            raise error

        return SimpleNamespace(
            is_running=lambda: False, return_refusal=lambda _joints: None, start_return_to=start_return_to
        )

    @pytest.mark.parametrize(
        ("error", "said"),
        [
            (ValueError("记下的起始姿态与上次运行对不上了，重新运行一次即可。"), "起始姿态"),
            (RuntimeClosedError("runtime is closing"), "退出或重启"),
            (RuntimeError("can't start new thread"), "原因见日志"),
        ],
        ids=["start-pose-mismatch", "runtime-closing", "anything-else"],
    )
    def test_the_reason_is_in_the_operator_s_words(self, layout, notes, error, said):
        state = layout._state
        state.engine = self._engine(error)

        layout._do_return_to_start()

        assert len(notes) == 1 and said in notes[0] and "Error" not in notes[0]
