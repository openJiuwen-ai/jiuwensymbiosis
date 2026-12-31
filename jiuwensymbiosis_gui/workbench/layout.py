# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""主界面装配(NiceGUI 版):顶部导航 + 五个页面 + 编排。

取代 Qt 版的 ``QMainWindow`` + ``QStackedWidget`` + 菜单栏。持有跨页共享状态
(``AppState``:当前任务、配置缓存、工作区、正在运行的引擎),把各页动作接到运行链路。
同一时刻只允许一个运行(检测 sidecar 端口/日志是进程级单例)。

页面区(标签面板)整体接受拖入的 YAML:文件在浏览器侧读成文本送回,是本体配置就弹框问
「只应用」还是「同时存为可选配置」。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from nicegui import app, ui

from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.runtime import ResourceBusyError, RuntimeClosedError
from jiuwensymbiosis.utils.logging import get_logger
from jiuwensymbiosis_gui.workbench import ABOUT_TEXT, APP_NAME, registry
from jiuwensymbiosis_gui.workbench.app_state import AppState, ConfigLoadError
from jiuwensymbiosis_gui.workbench.chat_engine import ChatEngine, chat_agent_config
from jiuwensymbiosis_gui.workbench.config_model import ConfigModel, chat_step_limit
from jiuwensymbiosis_gui.workbench.maintenance import MaintenanceOwner, failure_reason
from jiuwensymbiosis_gui.workbench.pages.chat_view import ChatView
from jiuwensymbiosis_gui.workbench.pages.config_view import ConfigView
from jiuwensymbiosis_gui.workbench.pages.genesis_view import GenesisView
from jiuwensymbiosis_gui.workbench.pages.history_view import HistoryView
from jiuwensymbiosis_gui.workbench.pages.home_view import HomeView
from jiuwensymbiosis_gui.workbench.pages.model_view import ModelView
from jiuwensymbiosis_gui.workbench.pages.run_view import RunView
from jiuwensymbiosis_gui.workbench.pages.settings_view import SettingsView
from jiuwensymbiosis_gui.workbench.pages.simulation_assets_view import SimulationAssetsView
from jiuwensymbiosis_gui.workbench.pages.tools_view import ToolsView
from jiuwensymbiosis_gui.workbench.run_engine import RunEngine

logger = get_logger(__name__)

__all__ = ["build_layout", "Layout"]

_HISTORY = "历史"
_CONFIG = "配置"
_TOOLS = "工具"
_SIMULATION_ASSETS = "仿真资产"
_SIMULATION = "仿真"
_CHAT = "对话"

_APPLY_ONLY = "apply"
_APPLY_AND_SAVE = "save"

# 拖放:只收第一个 .yaml/.yml 文件,浏览器侧读成文本后回传(超过 2MB 的当作误拖忽略)。
_DROP_JS = (
    "async (e) => { const f = e.dataTransfer?.files?.[0];"
    " if (!f || !/\\.ya?ml$/i.test(f.name) || f.size > 2000000) return;"
    " emit({name: f.name, text: await f.text()}); }"
)


class Layout:
    """一个客户端连接的整页布局。"""

    def __init__(
        self, state: AppState, *, genesis_status: Callable[[], dict[str, Any]] | None = None, genesis_preview=None
    ) -> None:
        self._state = state
        self._genesis_status = genesis_status or (lambda: {"state": "unavailable"})
        self._genesis_preview = genesis_preview
        self._build()

    def _build(self) -> None:
        about = self._build_about_dialog()
        self._quit_dialog = self._build_quit_dialog()
        self._restart_dialog = self._build_restart_dialog()
        self._return_dialog = self._build_return_dialog()
        self._bye_dialog = self._build_bye_dialog()
        self._restarting_dialog = self._build_restarting_dialog()
        with ui.header().classes("items-center justify-between"):
            ui.label(APP_NAME).classes("text-lg font-bold")
            with ui.row().classes("items-center gap-1"):
                ui.button("关于", on_click=about.open).props("flat color=white")
                ui.button("重启", on_click=self._confirm_restart).props("flat color=white")
                ui.button("退出", on_click=self._confirm_quit).props("flat color=white")

        with ui.tabs().classes("w-full") as self._tabs:
            self._home_tab = ui.tab("主页")
            self._config_tab = ui.tab("配置")
            self._run_tab = ui.tab("运行")
            self._chat_tab = ui.tab(_CHAT)
            self._simulation_tab = ui.tab(_SIMULATION)
            self._simulation_assets_tab = ui.tab(_SIMULATION_ASSETS)
            self._tools_tab = ui.tab(_TOOLS)
            self._history_tab = ui.tab(_HISTORY)
            self._model_tab = ui.tab("模型")
            self._settings_tab = ui.tab("设置")

        self._on_chat_tab = False  # leaving the chat tab (not any tab change) is what ends a conversation
        with ui.tab_panels(self._tabs, value=self._home_tab, on_change=self._on_nav).classes("w-full grow") as panels:
            with ui.tab_panel(self._home_tab):
                self._home = HomeView(
                    self._state,
                    on_run=self._start_run,
                    on_config=self._open_config,
                    on_chat=self._start_chat_from_home,
                )
            with ui.tab_panel(self._config_tab):
                self._config = ConfigView(
                    on_run=self._run_current_config,
                    on_back=lambda: self._goto(self._home_tab),
                    on_config_saved=self._home.reload_configs,
                )
            with ui.tab_panel(self._run_tab):
                self._run = RunView(
                    on_stop=self._stop_run,
                    on_fix=self._state.apply_fix,
                    on_rerun=self._rerun,
                    on_start_pose=self._remember_start_pose,
                    on_return_to_start=self._confirm_return_to_start,
                )
            with ui.tab_panel(self._chat_tab):
                self._chat = ChatView(
                    on_start=self._start_chat,
                    on_start_live=lambda: self._start_chat(live=True),
                    on_stop=self._stop_chat,
                    host_chat=lambda: self._state.chat,
                )
                owned = self._state.chat
                if owned is not None:  # a reload re-attaches to the conversation the host still owns
                    self._chat.resume(owned)
            with ui.tab_panel(self._tools_tab):
                self._tools = ToolsView(self._state, on_open_config=self._open_config_field)
            with ui.tab_panel(self._simulation_tab):
                self._genesis = GenesisView(
                    status=self._genesis_status,
                    model=lambda: self._models.selected(),
                    open_models=lambda: self._goto(self._model_tab),
                    preview=self._genesis_preview,
                )
            with ui.tab_panel(self._model_tab):
                self._models = ModelView(model_config=self._current_model_config)
            self._assets_panel = ui.tab_panel(self._simulation_assets_tab)
            self._simulation_assets: SimulationAssetsView | None = None
            with ui.tab_panel(self._history_tab):
                self._history = HistoryView(self._state.workspace)
            with ui.tab_panel(self._settings_tab):
                self._settings = SettingsView(self._state.workspace, on_workspace_change=self._set_workspace)

        self._dropped: tuple[str, str] | None = None
        self._drop_dialog, self._drop_name, self._drop_choice = self._build_drop_dialog()
        panels.on("dragover.prevent", js_handler="() => {}")  # 不 preventDefault 浏览器就不允许放下
        panels.on("drop.prevent", self._on_yaml_dropped, js_handler=_DROP_JS)
        ui.timer(0.2, self._sync_shared_run)

    def _current_model_config(self) -> dict[str, Any]:
        cfg = self._state.current_config()
        return (cfg.data.get("model") or {}) if cfg else {}

    def _sync_shared_run(self) -> None:
        engine = self._state.engine
        if engine is not None and engine is not self._run.engine:
            self._run.attach(engine)

    # ------------------------------------------------------------------ 拖入配置
    def _build_drop_dialog(self) -> tuple[ui.dialog, Any, Any]:
        with ui.dialog() as dialog, ui.card().classes("w-[34rem]"):
            name = ui.label("").classes("text-lg font-bold")
            choice = ui.radio({_APPLY_ONLY: "只应用", _APPLY_AND_SAVE: "应用并存储"}, value=_APPLY_ONLY)
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("取消", on_click=dialog.close).props("flat")
                ui.button("确认", on_click=self._confirm_drop).props("color=primary")
        return dialog, name, choice

    def _on_yaml_dropped(self, e: Any) -> None:
        """浏览器侧读好的 YAML 文本到达:是本体配置才弹框,否则一句提示。"""
        payload = e.args[0] if isinstance(e.args, list) and e.args else e.args
        if not isinstance(payload, dict):
            return
        name, text = str(payload.get("name", "")), str(payload.get("text", ""))
        if not registry.is_body_config_text(text):
            ui.notify(f"{name} 不是可用的本体配置(需包含 env.cfg.low_level)。", type="negative")
            return
        self._dropped = (name, text)
        self._drop_name.set_text(name)
        self._drop_choice.set_value(_APPLY_ONLY)
        self._drop_dialog.open()

    def _confirm_drop(self) -> None:
        """应用拖入的配置(可选同时存进本体配置目录)。"""
        if self._dropped is None:
            return
        name, text = self._dropped
        body_key = self._state.current_body
        task_key = self._state.current_task
        if task_key is None or body_key is None:
            ui.notify("请先在主页选择一个本体与任务。", type="warning")
            return
        try:
            model = ConfigModel.from_yaml_text(text)
        except ValueError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._state.set_config(body_key, task_key, model)
        self._drop_dialog.close()
        self._dropped = None
        self._sync_config_view()
        if self._drop_choice.value != _APPLY_AND_SAVE:
            ui.notify(f"已应用 {name}", type="positive", timeout=2000)
            return
        try:
            path = registry.save_body_config(body_key, name, text)
        except (ValueError, OSError) as exc:
            ui.notify(f"已应用 {name}，但保存失败:{exc}", type="negative")
            return
        self._home.reload_configs()
        ui.notify(f"已应用并保存:{path}", type="positive", timeout=2500)

    def _build_quit_dialog(self) -> ui.dialog:
        """确认后关停整个应用(NiceGUI 服务器随之退出;重开请再点桌面图标/启动脚本)。"""
        return self._confirm_dialog(
            title="退出 Jiuwen Symbiosis？",
            body="将请求停止当前任务和工具，确认硬件收尾后关闭应用。清理未完成时会保留页面和占用。",
            confirm_label="退出",
            confirm_props="color=negative",
            on_confirm=self._do_quit,
        )

    def _build_restart_dialog(self) -> ui.dialog:
        """确认后重启整个应用:关停当前服务器并拉起一个新的(硬件/检测服务一并重连)。"""
        return self._confirm_dialog(
            title="重启 Jiuwen Symbiosis？",
            body="将请求停止当前任务和工具，确认硬件收尾后重新启动。清理未完成时不会启动新实例。",
            confirm_label="重启",
            confirm_props="color=primary",
            on_confirm=self._do_restart,
        )

    def _build_return_dialog(self) -> ui.dialog:
        """确认后机械臂自主运动回到本次运行开跑时的姿态。"""
        return self._confirm_dialog(
            title="回到起始位？",
            body="机械臂会自动运动回到本次运行开始时的姿态，请先离开工作区。",
            confirm_label="回到起始位",
            confirm_props="color=negative",
            on_confirm=self._do_return_to_start,
        )

    def _confirm_quit(self) -> None:
        """应用关闭负责停止所有客户端的操作,包括刷新前启动的维护工具。"""
        self._quit_dialog.open()

    def _confirm_restart(self) -> None:
        """确认只请求关闭;真正重启仍由硬件清理结果决定。"""
        self._restart_dialog.open()

    def _ready_to_close(self, action: str) -> bool:
        host = self._state.host
        if not host.drain_asset_jobs():
            ui.notify(f"资产任务正在取消，暂时不能{action}。任务结束后请重试。", type="warning")
            return False
        report = host.close()
        if not report.get("assets_closed", True):
            ui.notify(f"资产任务仍在收尾，暂时不能{action}。请稍后重试。", type="warning")
        elif not report["closed"]:
            ui.notify(f"硬件仍在收尾，暂时不能{action}。请等待或核对占用记录后重试。", type="warning")
        return bool(report["closed"])

    def _do_restart(self) -> None:
        """确认重启:拉起接替进程(它等本进程让出端口后自己起服务器),亮「正在重启」再延时关停本进程。

        接替进程不开浏览器:本页面的 socket 断开后会一直重连,连上新服务器时握手失败(clientId
        对不上),NiceGUI 前端据此自行 reload——于是同一个标签页被复用,重启多少次都不多开页面。
        """
        from jiuwensymbiosis_gui.workbench.app import spawn_replacement

        # 释放对话、相机与 CAN(``host.close`` 停下它们并报告是否放开),免得接替进程重连硬件时被占用。
        if not self._ready_to_close("重启"):
            return
        self._restart_dialog.close()
        self._restarting_dialog.open()
        spawn_replacement()
        ui.timer(0.8, app.shutdown, once=True)

    def _do_quit(self) -> None:
        """确认退出:先关确认框、亮「已关闭」、尝试关标签页,延时后再停服务器。

        ``app.shutdown()`` 会立刻断开与浏览器的连接,之后任何 UI 更新都送不到;所以先把
        「已关闭」提示 + ``window.close()`` 发出去,再用 ``ui.timer`` 延时停服务器。标签页能
        否真关取决于浏览器(手动打开的标签多数会拦脚本关闭,拦了就靠「已关闭」提示)。
        """
        from jiuwensymbiosis_gui.workbench.app import clear_instance_marker

        if not self._ready_to_close("退出"):
            return

        # 先撤「健康实例」标记:关停期间(app.shutdown 前的过渡期)端口仍在监听,新启动的进程据此
        # 判定旧实例在退、自己接手重开,而不是把浏览器指到这个马上要死的服务器上。
        clear_instance_marker()
        self._quit_dialog.close()
        self._bye_dialog.open()
        ui.run_javascript("window.close()")
        ui.timer(0.6, app.shutdown, once=True)

    # ------------------------------------------------------------------ 导航
    def _goto(self, tab: object) -> None:
        self._tabs.set_value(tab)

    def _open_simulation_preset(self, preset: dict[str, Any] | None, prompt: str | None = None) -> None:
        self._goto(self._simulation_tab)
        if prompt:
            self._genesis.prefill_prompt(prompt)
        elif preset is not None:
            self._genesis.apply_preset(preset)

    def _on_nav(self, e: object) -> None:
        val = getattr(e, "value", None)
        if val not in (_SIMULATION, self._simulation_tab):
            self._genesis.deactivate()
        if val in (_SIMULATION_ASSETS, self._simulation_assets_tab):
            if self._simulation_assets is None:
                try:
                    provisioner = self._state.host.asset_provisioner
                except RuntimeError:
                    ui.notify("工作台正在关闭，暂时无法打开仿真资产页。", type="warning")
                    return
                with self._assets_panel:
                    self._simulation_assets = SimulationAssetsView(
                        provisioner=provisioner,
                        defer_initial_check=True,
                        model=lambda: self._models.selected(),
                        open_simulation=self._open_simulation_preset,
                        open_models=lambda: self._goto(self._model_tab),
                        on_assets_changed=self._genesis.refresh_scenes,
                    )
            self._simulation_assets.activate(self._genesis.active_backend())
        if val != _TOOLS:
            # 离开工具页即请求停掉相机预览,释放 RealSense/CAN,免得正常运行时相机被占用。
            self._tools.release_hardware(wait=False)
        left_chat = self._on_chat_tab and val not in (_CHAT, self._chat_tab)
        self._on_chat_tab = val in (_CHAT, self._chat_tab)
        engine = self._state.chat
        if left_chat and engine is not None and self._chat.is_showing(engine):
            # 离开对话页同样放开机械臂:没人看着的对话不该继续攥着。只有正显示它的那一页离开才算,
            # 别的页面切标签不会结束另一页上的对话。
            engine.shutdown(wait=False)
        if val == _HISTORY:
            self._history.set_workspace(self._state.workspace)
        elif val == _CONFIG:
            # 切标签进配置页也按当前选中任务重建(与点卡片进入行为一致):主页改了选中任务后,
            # 配置页据此更新。
            self._sync_config_view()
        elif val == _TOOLS:
            # 进工具页按当前选中任务/配置重算前置校验(主页改动后据此更新引导)。
            self._tools.refresh()

    # ------------------------------------------------------------------ 配置 / 运行
    def _open_config(self, task_key: str) -> None:
        self._state.current_task = task_key
        self._sync_config_view()
        self._goto(self._config_tab)

    def _open_config_field(self, path: str) -> None:
        """跳到「配置」页并停在某个字段上(工具页「这项没填」类提示的落点)。

        必须自己先 ``_sync_config_view()``:``_on_nav`` 认的是浏览器传回的标签**名**,而
        ``_goto`` 传的是 Tab 对象,那几条分支都不会命中,表单不会被重建。定位放在切标签
        之后,这样 ``_on_nav`` 日后改成认得 Tab 对象了也不会把落点冲掉。
        """
        if path in {"model.provider", "model.api_base", "model.api_key", "model.model_name", "model.verify_ssl"}:
            self._goto(self._model_tab)
            return
        if self._state.current_body is None or self._state.current_task is None:
            ui.notify("请先在主页选择一个本体与任务,再去改配置。", type="warning")
            self._goto(self._home_tab)
            return
        self._sync_config_view()
        self._goto(self._config_tab)
        if not self._config.reveal_field(path):
            ui.notify(f"「配置」页的表单里没有 {path},请在「原始 YAML」里改。", type="warning")

    def _sync_config_view(self) -> None:
        """按当前选中本体+任务重建配置表单。无选中本体/任务则不动。"""
        task_key = self._state.current_task
        body_key = self._state.current_body
        if task_key is None or body_key is None:
            return
        task = registry.get_task(task_key)
        try:
            model = self._state.config_for(body_key, task_key)
        except ConfigLoadError as exc:
            self._config.show_load_error(exc)
            return
        self._config.load(task.display_name, model, body_key=body_key)

    def _run_current_config(self) -> None:
        if self._state.current_task is None:
            ui.notify("请先在主页点选一个任务(点一下任务卡片即可)。", type="warning")
            self._goto(self._home_tab)
            return
        self._start_run(self._state.current_task)

    def _start_run(self, task_key: str) -> None:
        if not self._models.ready:
            ui.notify("正在恢复统一模型设置，请稍后再试。", type="warning")
            return
        body_key = self._state.current_body
        if body_key is None:
            ui.notify("请先在主页选择一个本体。", type="warning")
            self._goto(self._home_tab)
            return
        try:
            model = self._state.config_for(body_key, task_key)
            model.validate_agent()
            selected_model = self._models.selected(ModelSpec(**(model.data.get("model") or {})))
        except (TypeError, ValueError) as exc:
            ui.notify(str(exc), type="negative")
            return
        # Every check and preparation that touches nothing comes first (configuration, local models, the engine
        # and its frozen binding): one that fails says why and leaves the 「工具」 page's tool and an idle
        # conversation as they are.
        # 真机运行前先把已下好的本地视觉模型喂给检测器(避免它去 huggingface.co 联网下载
        # 933MB 卡住);找不到就直接展示「错误诊断」引导用户定位/换镜像,而非空跑到超时。
        missing = self._state.prime_detector_models(body_key, task_key)
        if missing:
            if not self._run_page_kept("运行"):
                self._goto(self._run_tab)
                self._run.show_model_help(missing)
            return
        engine = self._new_run_engine(task_key, body_key, model.data, selected_model)
        if engine is None:
            return
        # 准备好了才要工具页放开相机与机械臂(阻塞等待)。放不开就不开跑:标定的
        # 自动采集阶段中途停不下来,硬上会变成两边同时占相机、同时对机械臂下指令。
        if engine.prepare() and not self._tools.release_hardware():
            ui.notify("「工具」页还在占用相机与机械臂，等它结束后再运行。", type="negative")
            return
        # Then the gate: only now may an idle conversation yield, for a run that can start.
        if not self._admit_run(engine, "运行"):
            return
        self._state.current_task = task_key
        self._state.engine = engine
        self._goto(self._run_tab)
        # Only the Runtime's admission can still refuse now (a device another program holds); the run page says so.
        self._run.attach(engine)

    def _new_run_engine(
        self, task_key: str, body_key: str, config_data: dict[str, Any], model_spec: ModelSpec
    ) -> RunEngine | None:
        """The run's engine, not started yet; ``None`` (told on the page) when the application is closing."""
        try:
            return RunEngine(
                registry.get_task(task_key),
                config_data,
                workspace=self._state.workspace,
                body_key=body_key,
                config_source=self._state.current_config_file,
                host=self._state.host,
                model_spec=model_spec,
            )
        except RuntimeError as exc:  # the application is closing: its host refuses a new Runtime
            ui.notify(f"无法运行：{exc}", type="negative")
            return None

    def _admit_run(self, engine: RunEngine, who: str) -> bool:
        """Whether ``engine`` may become the current run: only once the hardware gate admitted it.

        A prepared engine claims the hardware, so an idle conversation yields only for a run that can start.
        One whose binding could not be frozen touches no hardware and becomes the current run, so that the run
        page shows why; an idle conversation and the 「工具」 page are left alone. A running task, or a closing
        application, keeps the run page (:meth:`_run_page_kept`): then the click is refused with the gate's
        message, and the current run stays, a running task's 「停止」 still reaching it.
        """
        if engine.prepare():
            return self._state.claim_hardware(who, ui.notify)
        return not self._run_page_kept(who)

    def _run_page_kept(self, who: str) -> bool:
        """Whether the run page keeps what it shows; if so the gate's refusal says why.

        Asked before a failed preparation is shown there, which would replace that display. A running task (or its
        return to start) keeps it, and so does a closing application, which starts nothing: the refusal names that
        task, or says the application is closing.
        """
        engine = self._state.engine
        running = engine is not None and engine.is_running()
        if not running and not self._state.host.is_closing:
            return False
        self._hardware_held(who)  # the refusal names the task, or the closing application
        return True

    def _hardware_held(self, who: str) -> bool:
        """Whether a holder other than an idle conversation keeps the hardware; if so the page names it.

        Only checks: an idle conversation yields at :meth:`AppState.claim_hardware`, once ``who`` can start.
        """
        refusal = self._state.hardware_refusal(who)
        if refusal is not None:
            ui.notify(refusal, type="warning")
        return refusal is not None

    def _stop_run(self) -> None:
        if self._state.engine is not None:
            self._state.engine.request_stop()

    def _rerun(self) -> None:
        """重跑同一本体、同一任务,带上配置页此刻的配置。

        本体/任务取自引擎(界面此后可能已切走),配置现取,所以「改完配置点重新执行」跑的就是
        改后的那份——与配置页的「用当前配置运行」一致。
        """
        engine = self._state.engine
        if engine is None:
            return
        if not self._models.ready:
            ui.notify("正在恢复统一模型设置，请稍后再试。", type="warning")
            return
        try:
            model = self._state.config_for(engine.body_key, engine.task_key)
            model.validate_agent()
            selected_model = self._models.selected(ModelSpec(**(model.data.get("model") or {})))
        except (TypeError, ValueError) as exc:
            ui.notify(str(exc), type="negative")
            return
        source = self._state.current_config_file or registry.get_body(engine.body_key).config_path()
        fresh = engine.rerun_with(
            model.data,
            config_source=source,
            model_spec=selected_model,
        )
        # Everything the rerun needs is ready, its binding included: only now may an idle conversation yield. A
        # binding that cannot be frozen touches no hardware; the run page shows why, as for a first run.
        if not self._admit_run(fresh, "重新执行"):
            return
        self._state.engine = fresh
        self._goto(self._run_tab)
        # Only the Runtime's admission can still refuse now (a device another program holds); the run page says so.
        self._run.attach(fresh)

    # ------------------------------------------------------------------ 对话
    def _start_chat_from_home(self) -> None:
        """主页「开始对话」:切到对话页并开跑,走的是对话页那颗按钮同一条路径。"""
        self._goto(self._chat_tab)
        self._start_chat()

    def _start_chat(self, *, live: bool = False) -> None:
        """开始一段对话:先建好引擎,再要回硬件、过门、交给对话页开跑。"""
        if self._state.chat_holding():
            ui.notify("已经在对话中了。", type="warning")
            return
        if not self._models.ready:
            ui.notify("正在恢复统一模型设置，请稍后再试。", type="warning")
            return
        body_key = self._state.current_body
        task_key = self._state.current_task
        if body_key is None or task_key is None:
            ui.notify("请先在主页选择一个本体与任务(对话用它那份配置)。", type="warning")
            self._goto(self._home_tab)
            return
        body = registry.get_body(body_key)
        try:
            model = self._state.config_for(body_key, task_key)
            if live and body.adapter != "piper":
                raise ValueError("实时指令需要 Piper 本体。")
            if live and (model.detector_mode() == "disabled" or model.get("gui.disable_vision")):
                raise ValueError("实时指令需要腕部相机和已配置的检测服务。")
            selected_model = self._models.selected(ModelSpec(**(model.data.get("model") or {})))
            # Check what the conversation will run with, not the task's own mode and defaults.
            chat_agent_config(model.data, body_key=body_key, workspace=self._state.workspace, model_spec=selected_model)
            chat_step_limit(model.data)
        except (TypeError, ValueError) as exc:
            ui.notify(str(exc), type="negative")
            return
        # Every check and preparation that touches nothing comes first, as for a run (configuration, local models,
        # the engine and its frozen binding): one that fails says why and leaves the 「工具」 page's tool and the
        # hardware as they are.
        # 与「运行」同样先把已下好的本地视觉模型交给检测器,缺了就给同一份指引,不让对话卡在联网下载上。
        missing = self._state.prime_detector_models(body_key, task_key)
        if missing:
            if not self._run_page_kept("开始对话"):
                self._goto(self._run_tab)
                self._run.show_model_help(missing)
            return
        config_source = Path(self._state.current_config_file) if self._state.current_config_file else body.config_path()
        try:
            engine_type = ChatEngine
            if live:
                from jiuwensymbiosis_gui.workbench.live_chat_engine import LiveChatEngine

                engine_type = LiveChatEngine
            engine = engine_type(
                body_key,
                model.data,
                workspace=self._state.workspace,
                model_spec=selected_model,
                admission=MaintenanceOwner(
                    self._state.host.runtime(self._state.workspace),
                    config_source,
                    self._state.workspace,
                    adapter=body.adapter,
                ),
                disable_vision=bool(model.get("gui.disable_vision")),
            )
        except (RuntimeError, ValueError) as exc:
            ui.notify(f"无法开始对话：{exc}", type="negative")
            return
        try:
            engine.prepare()  # its binding, frozen without touching the hardware, as a run's is
        except Exception as exc:  # the configuration cannot be bound (adapter, device identities): nothing yields
            ui.notify(f"无法开始对话：{failure_reason(exc)}", type="negative")
            return
        # Only now does the 「工具」 page let go (waited for), and then the gate judges whoever else holds the hardware.
        if not self._tools.release_hardware():
            ui.notify("「工具」页还在占用相机与机械臂，等它结束后再开始对话。", type="negative")
            return
        refusal = self._state.hardware_refusal("开始对话")
        if refusal is not None:
            ui.notify(refusal, type="warning")
            return
        self._goto(self._chat_tab)
        # The application host owns it: a page reload re-attaches; quitting stops it and reports its release.
        try:
            self._state.host.start_chat(engine, lambda: self._chat.attach(engine))
        except RuntimeError as exc:  # the application is closing: its host refuses a new tool
            ui.notify(f"无法开始对话：{exc}", type="negative")

    def _stop_chat(self) -> None:
        engine = self._state.chat
        if engine is not None:
            engine.request_stop()

    # ------------------------------------------------------------------ 回到起始位
    def _remember_start_pose(self, joints: list[float]) -> None:
        """起始姿态归属于原任务配置,不随查看页面的选择改变。"""
        engine = self._state.engine
        if engine is not None and joints:
            self._state.remember_start_pose(engine.body_key, joints, config_source=engine.config_source)

    def _confirm_return_to_start(self) -> None:
        """点「回到起始位」:先把拦不住的情况说清楚,能走再弹确认框。

        这里只判断、不让位:用户可能在确认框里点取消,空闲对话要到确认之后才结束。
        """
        refusal = self._state.hardware_refusal("回位")
        if refusal is not None:
            ui.notify(refusal, type="warning")
            return
        if self._state.start_pose_joints() is None:
            ui.notify("换过本体或配置文件后，上次的起始姿态就不适用了；重新跑一次即可。", type="warning")
            return
        self._return_dialog.open()

    def _do_return_to_start(self) -> None:
        """确认回位:先要回硬件,再借运行引擎跑一次纯关节运动。"""
        self._return_dialog.close()
        joints = self._state.start_pose_joints()
        engine = self._state.engine
        if joints is None or engine is None:
            return
        # 回位自己的前提(起始姿态仍属于这次运行、运行已结束)先查,不满足就不必让对话让位。
        refusal = engine.return_refusal(joints)
        if refusal is not None:
            ui.notify(f"未能回到起始位：{refusal}", type="warning")
            return
        # 与开跑同一道门:回位同样要独占机械臂。工具页先放开,放不开就不必让对话让位。
        if not self._tools.release_hardware():
            ui.notify("「工具」页还在占用机械臂，等它结束后再回位。", type="negative")
            return
        # 确认框开着的这段时间里别处可能开了对话或任务:真正动之前再过一次同一道门。
        if not self._state.claim_hardware("回位", ui.notify):
            return
        # 沿用刚跑完那个引擎实例,而不是 clone():运行页的事件轮询盯的就是它,换一个
        # 实例回位进度就送不到界面上了。回位线程不看运行留下的停止标志与取消 token。
        self._goto(self._run_tab)
        try:
            # The Runtime admission is taken only here, so it can still refuse a device another program
            # holds after the claim; the reason is told below.
            engine.start_return_to(joints)
        except Exception as exc:  # admission refused the devices, or the target no longer matches the run
            logger.warning("回到起始位未能开始: %s: %s", type(exc).__name__, exc)
            ui.notify(f"未能回到起始位：{self._return_failure(exc)}", type="negative")

    def _return_failure(self, exc: Exception) -> str:
        """Why the return did not start, in the operator's words; the exception itself goes to the log."""
        if isinstance(exc, ResourceBusyError):  # the Runtime admission refused the devices
            return failure_reason(exc)
        if isinstance(exc, ValueError):  # the engine's refusal (checked before the claim, so the run changed since)
            return str(exc)
        if self._state.host.is_closing or isinstance(exc, RuntimeClosedError):
            return "程序正在退出或重启，暂时不能回位。"
        return "回位没能开始，原因见日志。"

    def _set_workspace(self, workspace: str) -> None:
        self._state.workspace = workspace
        self._history.set_workspace(workspace)

    # ------------------------------------------------------------------ 弹窗构建
    @staticmethod
    def _build_about_dialog() -> ui.dialog:
        """居中矩形「关于」弹窗(替代底部滑出的通知条)。"""
        with ui.dialog() as dialog, ui.card().classes("max-w-md gap-3"):
            ui.label(APP_NAME).classes("text-lg font-bold")
            ui.label(ABOUT_TEXT).classes("text-sm leading-relaxed whitespace-pre-wrap")
            ui.button("了解", on_click=dialog.close).props("flat").classes("self-end")
        return dialog

    @staticmethod
    def _build_bye_dialog() -> ui.dialog:
        """退出后的「已关闭」提示。"""
        return Layout._notice_dialog("Jiuwen Symbiosis 已关闭", "可以关闭此标签页了。")

    @staticmethod
    def _build_restarting_dialog() -> ui.dialog:
        """重启中提示;接替进程起来后本页面自行重连刷新(勿关标签页)。"""
        return Layout._notice_dialog("正在重启 Jiuwen Symbiosis…", "本页面会在服务就绪后自动刷新,请勿关闭。")

    @staticmethod
    def _confirm_dialog(
        *,
        title: str,
        body: str,
        confirm_label: str,
        confirm_props: str,
        on_confirm: Callable[[], None],
    ) -> ui.dialog:
        """确认框:标题 + 说明 + 「取消 / <确认>」两个按钮。"""
        with ui.dialog() as dialog, ui.card().classes("gap-3"):
            ui.label(title).classes("text-base font-bold")
            ui.label(body).classes("text-sm")
            with ui.row().classes("self-end gap-2"):
                ui.button("取消", on_click=dialog.close).props("flat")
                ui.button(confirm_label, on_click=on_confirm).props(confirm_props)
        return dialog

    @staticmethod
    def _notice_dialog(title: str, body: str) -> ui.dialog:
        """persistent 提示框:shutdown 会立即断连,先亮标题+一句说明,避免页面看起来像卡死。"""
        with ui.dialog().props("persistent") as dialog, ui.card().classes("items-center gap-2"):
            ui.label(title).classes("text-lg font-bold")
            ui.label(body).classes("text-sm text-gray-600")
        return dialog


def build_layout(
    state: AppState, *, genesis_status: Callable[[], dict[str, Any]] | None = None, genesis_preview=None
) -> Layout:
    """在当前客户端页面里构建整页布局。"""
    return Layout(state, genesis_status=genesis_status, genesis_preview=genesis_preview)
