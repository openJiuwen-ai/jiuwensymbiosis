# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Workbench simulation assets configuration page (thin UI shell over simulators.assets)."""

from __future__ import annotations

import base64
import queue
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from mimetypes import guess_type
from os.path import expanduser
from pathlib import Path
from typing import Any, Literal

from nicegui import ui

from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.simulators.assets import (
    ASSET_ITEMS,
    PROFILES,
    AssetError,
    AssetProvisioner,
    default_storage_dir,
    inspect_profiles,
    save_storage_dir,
)
from jiuwensymbiosis.simulators.assets.preflight import check_catalog_environment, recheck_preset
from jiuwensymbiosis.utils.logging import get_logger

__all__ = ["SimulationAssetsView"]

logger = get_logger(__name__)

_STATUS_BADGE = {
    "checking": ("检测中", "grey-7"),
    "ready": ("已就绪", "positive"),
    "missing_deps": ("缺少依赖", "warning"),
    "unsupported_platform": ("平台受限", "negative"),
    "not_installed": ("未配置", "grey-7"),
    "missing_files": ("目录缺失", "negative"),
    "incomplete": ("待补齐/重建", "warning"),
}

_STEP_ICON = {
    "pending": ("radio_button_unchecked", "text-grey-5"),
    "in_progress": ("sync", "text-primary"),
    "done": ("check_circle", "text-positive"),
    "failed": ("error", "text-negative"),
    "skipped": ("cancel", "text-grey-6"),
}


@cache
def _thumbnail_uri(filename: str) -> str:
    image = Path(__file__).resolve().parents[1] / "assets" / filename
    return f"data:{guess_type(filename)[0]};base64," + base64.b64encode(image.read_bytes()).decode("ascii")


def _short_path(value: str) -> str:
    path = Path(value)
    return str(Path("~") / path.relative_to(Path.home())) if path.is_relative_to(Path.home()) else value


@dataclass(frozen=True)
class _RecheckResult:
    kind: Literal["preset", "full"]
    generation: int
    profile_id: str | None
    target: tuple[tuple[str, ...], bool]
    updates: tuple[tuple[str, str, dict[str, Any]], ...] = ()
    full_env: dict[str, Any] | None = None


class SimulationAssetsView:
    """Profile-driven simulation environment doctor, asset downloader, and launch guide."""

    def __init__(
        self,
        *,
        provisioner: AssetProvisioner | None = None,
        model: Callable[[], ModelSpec] | None = None,
        open_simulation: Callable[[dict[str, Any] | None, str | None], None] | None = None,
        open_models: Callable[[], None] | None = None,
        on_assets_changed: Callable[[], None] | None = None,
        open_mapping: Callable[[str], None] | None = None,
        home: Path | None = None,
        preferences_path: Path | None = None,
        env_checker: Callable[[], Any] | None = None,
        defer_initial_check: bool = False,
    ) -> None:
        self._home = home
        self._preferences_path = preferences_path
        self._provisioner = provisioner or AssetProvisioner(home=home, preferences_path=preferences_path)
        self._model = model
        self._open_simulation = open_simulation
        self._open_mapping = open_mapping
        self._open_models = open_models
        self._on_assets_changed = on_assets_changed
        self._env_checker = env_checker

        self._rendered_running = False
        self._env_target: tuple[tuple[str, ...], bool] | None = None
        self._env_data: dict[str, Any] = {}
        self._catalog_data: dict[str, Any] = {}
        self._last_job_key: tuple[Any, ...] | None = None
        self._pending_confirm_action: Callable[[], None] | None = None
        self._import_target_id: str | None = None
        self._recheck_lock = threading.Lock()
        self._recheck_generation = 0
        self._inflight_rechecks: dict[tuple[Any, ...], tuple[int, threading.Thread]] = {}
        self._recheck_threads: list[tuple[int, threading.Thread]] = []
        self._completed_rechecks: queue.SimpleQueue[_RecheckResult] = queue.SimpleQueue()

        self._dismissed_job: str | None = None
        self._model_status: ui.label | None = None
        self._versions: dict[str, ui.label] = {}
        self._running_labels: dict[str, ui.label] = {}
        self._asset_cards: dict[str, ui.card] = {}
        self._profile_buttons: dict[str, ui.element] = {}
        self._job_hosts: dict[str, ui.element] = {}
        self._build_dialogs()
        self._build_page()
        if defer_initial_check:
            # Interpreter discovery can take seconds. Keep the first tab visit responsive.
            self._env_data = {
                "platform": sys.platform,
                "profiles": {
                    key: {
                        "status": "checking",
                        "ready": False,
                        "summary": "正在检查运行环境",
                        "checks": [],
                        "missing": [],
                        "platform_supported": True,
                    }
                    for key in PROFILES
                },
                "genesis_variants": {},
                "mujoco_modes": {},
            }
        self.refresh(recheck_env=not defer_initial_check)
        ui.timer(0.1, self._drain_rechecks)
        ui.timer(0.6, self._poll_job)

    # ------------------------------------------------------------------ 弹窗
    def _build_dialogs(self) -> None:
        with (
            ui.dialog() as self._confirm_dialog,
            ui.card().classes("simulation-assets-dialog w-[38rem] max-w-[92vw] gap-3"),
        ):
            self._confirm_title = ui.label("").classes("text-lg font-semibold")
            ui.label("将下载").classes("font-semibold")
            self._confirm_replace = ui.checkbox("允许更改下列资产的登记路径（原文件保留）")
            self._confirm_licenses = ui.column().classes("w-full gap-1 bg-grey-1 rounded p-3 text-xs")
            ui.label("保存到").classes("font-semibold")
            self._confirm_path = ui.label("").classes("font-mono text-sm")
            ui.label("后台说明").classes("font-semibold")
            ui.label("下载后将校验资产、登记目录并重建索引。刷新页面可继续查看进度，失败会保留已有完整目录。").classes(
                "text-sm"
            )
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("取消", on_click=self._confirm_dialog.close).props("flat")
                self._confirm_ok = ui.button("确认并开始下载", on_click=self._run_confirmed).props("color=primary")

        with (
            ui.dialog() as self._import_dialog,
            ui.card().classes("simulation-assets-dialog w-[38rem] max-w-[92vw] gap-3"),
        ):
            self._import_title = ui.label("导入已有本地资产目录").classes("text-lg font-semibold")
            self._import_hint = ui.label("").classes("text-xs text-grey-7 whitespace-pre-line")
            self._import_source = ui.link("官方资源参考", new_tab=True)
            self._import_replace = ui.checkbox()
            self._import_path_input = ui.input(
                label="本地目录绝对路径（支持 ~ 开头）",
                placeholder="/path/to/assets",
            ).classes("w-full")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("取消", on_click=self._import_dialog.close).props("flat")
                ui.button("校验并登记", on_click=self._submit_local_import).props("color=primary")

    # ------------------------------------------------------------------ 主体结构
    def _build_page(self) -> None:
        with ui.column().classes("simulation-assets genesis-workspace w-full gap-3 pb-8"):
            with ui.row().classes("w-full genesis-heading"):
                with ui.row().classes("items-center gap-3"):
                    ui.icon("inventory_2").classes("genesis-mark")
                    ui.label("仿真资产").classes("genesis-title")
                if self._open_simulation is not None:
                    ui.button("前往仿真页", icon="view_in_ar", on_click=lambda: self._launch_preset(None)).props(
                        "flat dense no-caps"
                    )

            target = self._provisioner.snapshot().get("target_id")
            selected = ASSET_ITEMS[target].profile_id if target in ASSET_ITEMS else target
            self._selected_profile = selected if selected in PROFILES else next(iter(PROFILES))
            with ui.element("div").classes("asset-profile-choice").props('role="group" aria-label="选择仿真环境"'):
                for spec in PROFILES.values():
                    button = ui.element("button").props("type=button").classes("asset-profile-option")
                    self._profile_buttons[spec.id] = button
                    button.on("click", lambda pid=spec.id: self._select_profile(pid))
                    with button:
                        brand, icon = {
                            "mujoco": ("MuJoCo", "precision_manufacturing"),
                            "genesis": ("Genesis", "view_in_ar"),
                        }[spec.backend]
                        ui.icon(icon, size="2rem").classes("shrink-0")
                        with ui.element("span").classes("min-w-0"):
                            with ui.row().classes("items-center gap-2"):
                                ui.label(brand).classes("text-sm font-semibold")
                                self._versions[spec.id] = ui.label("").classes("text-xs text-grey-7")
                                self._running_labels[spec.id] = ui.label("运行中").classes("asset-live")
                                self._running_labels[spec.id].set_visibility(False)
                            ui.label(spec.subtitle).classes("text-xs text-grey-8")
                        ui.icon("check_circle").classes("asset-check")

            # Keep the current job visible independently of asset filters.
            self._job_card = ui.card().classes("asset-job w-full gap-2")
            self._job_card.set_visibility(False)
            with self._job_card:
                with ui.row().classes("w-full items-center justify-between"):
                    with ui.row().classes("items-center gap-2"):
                        self._job_title = ui.label("").classes("text-base font-semibold")
                        self._job_status_badge = ui.badge("").props("outline")
                    with ui.row().classes("items-center gap-2"):
                        ui.button("查看任务详情", on_click=self._show_job_details).props("flat dense")
                        self._job_cancel_btn = ui.button("取消任务", icon="cancel", on_click=self._cancel_job).props(
                            "flat color=negative dense"
                        )
                        self._job_close = (
                            ui.button(icon="close", on_click=self._dismiss_job)
                            .props('flat round dense aria-label="关闭任务提示"')
                            .tooltip("关闭任务提示")
                        )
                self._job_next = ui.row().classes("items-center gap-2")
                self._job_failure_summary = ui.label("").classes("text-sm text-negative line-clamp-2")
                self._job_details = ui.column().classes("w-full gap-2 asset-job-details")
            with self._job_details:
                self._job_stage_label = ui.label("").classes("text-sm text-grey-8")
                self._job_progress = ui.linear_progress(value=0.0, show_value=False).classes("w-full")
                self._job_steps_box = ui.row().classes("w-full gap-3 flex-wrap")
                self._job_error_banner = ui.label("").classes(
                    "w-full text-sm text-negative bg-red-1 rounded p-3 whitespace-pre-line"
                )
                self._job_error_banner.set_visibility(False)
                self._job_retry = ui.button("重试", icon="refresh", on_click=self._retry_job).props("outline dense")
                self._job_log_panel = ui.expansion("查看阶段日志").classes("w-full text-xs")
                with self._job_log_panel:
                    self._job_logs = ui.log(max_lines=40).classes("w-full h-28 text-xs")

            with ui.expansion("环境体检", icon="fact_check").classes("asset-group") as self._env_details:
                with (
                    self._env_details.add_slot("header"),
                    ui.row().classes("asset-environment items-center gap-x-3 gap-y-1"),
                ):
                    ui.icon("fact_check")
                    ui.label("环境体检").classes("font-semibold")
                    self._asset_count = ui.label("").classes("text-sm text-grey-8")
                    self._launch_condition = ui.label("").classes("text-sm")
                    self._blocked_condition = ui.label("").classes("text-sm text-red-9")
                with ui.row().classes("w-full items-center justify-between"):
                    self._import_condition = ui.label("").classes("text-sm")
                    self._env_summary_badge = ui.badge("检测中…").props("outline color=teal-8")
                    ui.button("重新体检", icon="refresh", on_click=self._request_full_recheck).props("flat dense")
                self._env_container = ui.column().classes("w-full gap-2")

            self._generated = ui.column().classes("asset-generated w-full gap-2")
            self._guide_container = ui.column().classes("w-full gap-2")
            with ui.expansion("资产库", icon="inventory_2", value=True).classes(
                "asset-group asset-library"
            ) as self._assets_group:
                with ui.row().classes("asset-filters w-full items-center justify-between gap-2"):
                    self._filter = ui.toggle(
                        {
                            "all": "全部",
                            "robot": "机器人",
                            "environment": "场景",
                            "ready": "已就绪",
                            "download": "可下载",
                        },
                        value="all",
                        on_change=lambda: self._filter_assets(),
                    ).props("flat dense no-caps toggle-color=teal-8")
                    self._search = (
                        ui.input(placeholder="搜索资产", on_change=lambda: self._filter_assets())
                        .props("clearable dense outlined aria-label=搜索资产")
                        .classes("asset-search")
                    )
                    with self._search.add_slot("prepend"):
                        ui.icon("search")
                self._profiles_grid = ui.column().classes("w-full gap-3")
                with ui.row().classes("items-center w-full gap-2 justify-center py-4") as self._empty:
                    ui.label("未找到匹配的资产").classes("text-grey-7")
                    ui.button("清除筛选", on_click=self._clear_filters).props("flat dense")
                with (
                    ui.expansion("存储与索引", icon="folder").classes("w-full") as self._storage_group,
                    ui.column().classes("w-full gap-1.5 pt-1") as self._storage_details,
                ):
                    with ui.row().classes("w-full items-center gap-2"):
                        self._storage_input = ui.input(label="下载存储目录").classes("grow min-w-0")
                        ui.button("保存路径", on_click=self._save_storage).props("outline dense")
                        ui.button("恢复默认", on_click=self._reset_storage).props("flat dense")
                    self._index_info = ui.label("").classes("text-xs")
                    self._index_paths = ui.column().classes("w-full gap-1")
                    self._rebuild = ui.button("重建索引", icon="build", on_click=self._start_rebuild_index).props(
                        "flat dense"
                    )

    def activate(self, backend: str | None) -> None:
        """Reflect the running engine on entry without changing the shared simulation."""
        for pid, spec in PROFILES.items():
            self._running_labels[pid].set_visibility(spec.backend == backend)
            if spec.backend == backend and not self._provisioner.is_running():
                self._select_profile(pid, schedule_recheck=False)
        self.refresh()

    def _clear_filters(self) -> None:
        self._filter.set_value("all")
        self._search.set_value("")

    def _filter_assets(self) -> None:
        query = (self._search.value or "").strip().casefold()
        category = self._filter.value
        for key, card in self._asset_cards.items():
            item = self._catalog_data["items"][key]
            matches = (
                category in ("all", item["kind"])
                or (category == "ready" and item["installed"])
                or (category == "download" and not item["installed"] and item["source_type"] != "local_import")
            )
            card.set_visibility(matches and query in (item["title"] + " " + item["description"]).casefold())
        self._empty.set_visibility(not any(card.visible for card in self._asset_cards.values()))

    # ------------------------------------------------------------------ 刷新渲染
    def refresh(self, *, recheck_env: bool = False) -> None:
        self._refresh_profiles(recheck_env=recheck_env)
        self._sync_model_status()
        self._storage_input.set_value(self._catalog_data["storage_dir"])
        self._render_job(self._provisioner.snapshot(), force=True)

    def _refresh_profiles(self, *, recheck_env: bool = False, force_render: bool = False) -> None:
        previous_catalog = self._catalog_data
        self._catalog_data = inspect_profiles(home=self._home, preferences_path=self._preferences_path)
        profiles = self._catalog_data["profiles"]
        target = (
            tuple(p["robot_mode"] for p in profiles["mujoco_lite"]["candidate_presets"]),
            profiles["genesis_nyx"]["launch_preset"]["scene_id"] == "demo",
        )
        if recheck_env or not self._env_data:
            self._bump_recheck_generation()
            report = self._env_checker() if self._env_checker else check_catalog_environment(profiles)
            self._env_data = report.to_dict()
            self._env_target = target
        elif target != self._env_target:
            self._schedule_full_recheck(profiles_snapshot=profiles, target=target)
        else:
            self.schedule_preset_recheck(self._selected_profile)
            if (
                not force_render
                and previous_catalog == self._catalog_data
                and self._rendered_running == self._provisioner.is_running()
            ):
                self._render_generated()
                return
        index_note = (
            f"当前已索引 {self._catalog_data['index_total']} 项资产"
            if self._catalog_data["index_ready"]
            else "索引尚未建立（安装任一资产后自动生成）"
        )
        if self._catalog_data.get("index_error"):
            index_note = f"索引异常：{self._catalog_data['index_error']}"
        self._index_info.set_text(index_note)
        self._index_paths.clear()
        with self._index_paths:
            for label, key in (("配置文件", "config_path"), ("索引文件", "index_path")):
                ui.label(label).classes("text-xs")
                self._copyable_text(self._catalog_data[key], "路径")
        self._render_selection()

    def _select_profile(self, profile_id: str, *, schedule_recheck: bool = True) -> None:
        if profile_id != self._selected_profile:
            self._clear_filters()
            self._selected_profile = profile_id
            # The initial full check covers every profile and has no preset target yet.
            if self._env_target is not None:
                self._bump_recheck_generation()
            self._render_selection()
            if schedule_recheck:
                self.schedule_preset_recheck(profile_id)

    def _render_selection(self) -> None:
        for pid, button in self._profile_buttons.items():
            button.props(f"aria-pressed={str(pid == self._selected_profile).lower()}")
        self._render_generated()
        self._render_env()
        self._render_profiles()
        self._render_guide()

    def _render_generated(self) -> None:
        from jiuwensymbiosis.simulators.assets import generated

        scenes = generated.catalog() if PROFILES[self._selected_profile].backend == "genesis" else []
        self._generated.clear()
        self._generated.set_visibility(bool(scenes))
        if not scenes:
            return
        with self._generated:
            with ui.expansion(f"生成场景 · {len(scenes)}", icon="view_in_ar", value=True).classes("asset-group w-full"):
                for scene in scenes:
                    identifier = scene["id"]
                    preset = {
                        "backend": "genesis",
                        "scene_id": identifier,
                        "label": scene["label"],
                        "robot_mode": "inspection",
                    }
                    with ui.row().classes("w-full items-center gap-2 py-1"):
                        ui.icon("view_in_ar").classes("genesis-mark")
                        with ui.column().classes("grow min-w-0 gap-0"):
                            ui.label(scene["label"]).classes("text-sm font-semibold break-all")
                            ui.label(f"OpenUSD · {identifier[-8:]}").classes("text-xs text-grey-7")
                        if self._open_simulation:
                            ui.button(
                                "前往仿真", icon="play_arrow", on_click=partial(self._open_simulation, preset, None)
                            ).props("flat dense color=teal-8")
                        if self._open_mapping:
                            ui.button(
                                "新建空间记忆", icon="map", on_click=partial(self._open_mapping, identifier)
                            ).props("outline dense color=teal-8")

    @staticmethod
    def _copyable_text(value: str, kind: str) -> None:
        with ui.row().classes("asset-copy"):
            display = _short_path(value) if kind == "路径" else value
            label = ui.label(display).classes("asset-copy-value")
            if kind == "路径":
                label.props["data-copy"] = value
                label.props["title"] = value
            ui.button(icon="content_copy").props(f'flat dense aria-label="复制{kind}"').tooltip(f"复制{kind}").on(
                "click",
                js_handler="""async (event) => {
                    const code = event.currentTarget.closest('.asset-copy').querySelector('.asset-copy-value');
                    try {
                        await navigator.clipboard.writeText(code.dataset.copy ?? code.textContent);
                        Quasar.Notify.create({message: '已复制', type: 'positive'});
                    } catch {
                        if (code.dataset.copy) code.firstChild.textContent = code.dataset.copy;
                        const range = document.createRange();
                        range.selectNodeContents(code);
                        const selection = window.getSelection();
                        selection.removeAllRanges();
                        selection.addRange(range);
                        Quasar.Notify.create({message: '复制失败，已选中文字，请手动复制', type: 'warning'});
                    }
                }""",
            )

    def _render_env(self) -> None:
        env = self._env_data
        pid = self._selected_profile
        presets = self._catalog_data["profiles"][pid]["candidate_presets"]
        checks = [(p["label"], self._preset_health(pid, p)) for p in presets]
        ready_count = sum(info["ready"] for _, info in checks)
        self._env_summary_badge.set_text(f"{ready_count}/{len(checks)} 个预设通过环境体检")
        for profile_id, tip in self._versions.items():
            profile = env["profiles"][profile_id]
            version = profile.get("engine_version") or next(
                (c["version"] for c in profile.get("checks", []) if c["distribution"] == "genesis-world"), None
            )
            tip.set_text(version or "未检测到版本")
        installed = sum(item["installed"] for item in self._catalog_data["profiles"][pid]["items"])
        self._asset_count.set_text(f"{installed} 项资产已就绪" if installed else "内置演示无需下载")
        partially_ready = 0 < ready_count < len(checks)
        launch = (
            f"{ready_count} 个预设可启动"
            if partially_ready
            else f"{ready_count} 个预设通过体检"
            if ready_count
            else "暂不能启动仿真"
        )
        self._launch_condition.set_text(launch)
        self._launch_condition.classes(
            remove="text-red-9 text-green-9", add="text-green-9" if ready_count else "text-red-9"
        )
        blocked_count = len(checks) - ready_count
        self._blocked_condition.set_text(f"{blocked_count} 个预设暂不能启动" if partially_ready else "")
        self._blocked_condition.set_visibility(partially_ready)
        self._update_env_conclusion(self._provisioner.is_running())
        if pid == "genesis_nyx" and len(presets) > 1:
            variants = {self._health_key(p)[1]: info for p, (_, info) in zip(presets, checks, strict=True)}
            external, demo = variants["external"], variants["demo"]
            if external == demo:
                checks = [("Genesis · 适用于当前全部预设", external)]
            else:
                demo_title = "Genesis Rasterizer · 内置演示" if env["platform"] == "darwin" else "Genesis · 内置演示"
                checks = [("Genesis / Nyx · 外置资产", external), (demo_title, demo)]
        self._env_container.clear()
        with self._env_container:
            with ui.element("div").classes("asset-grid"):
                for preset_label, info in checks:
                    label, _ = _STATUS_BADGE.get(info.get("status", "missing_deps"), ("未知", "grey"))
                    color = "green-9" if info["ready"] else "red-9"
                    with ui.card().props("flat bordered").classes("asset-card gap-2 p-3"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(preset_label).classes("text-sm font-semibold")
                            ui.badge(label, color=color)
                        if not info["checks"] or not info["platform_supported"]:
                            reason = (
                                "、".join(info["missing"])
                                if info["missing"] and not info["checks"]
                                else info["summary"]
                            )
                            ui.label(reason).classes(f"text-xs text-{color}")
                        if info["checks"]:
                            with ui.row().classes("gap-x-3 gap-y-1"):
                                for check in info["checks"]:
                                    passed = check["ok"]
                                    detail = check["version"] if passed else check["detail"]
                                    ui.label(f"{'✓' if passed else '✗'} {check['name']} · {detail}").classes(
                                        "text-xs text-green-9" if passed else "text-xs text-red-9"
                                    )
                        for warn in info.get("warnings", []):
                            ui.label(f"提示：{warn}").classes("text-xs text-warning")
                        for cmd in info.get("install_commands", []):
                            self._copyable_text(cmd, "命令")

    def _update_env_conclusion(self, running: bool) -> None:
        importing = "当前任务结束后可以导入资产" if running else "可以导入本地资产"
        self._import_condition.set_text(importing)
        self._import_condition.classes(
            remove="text-red-9 text-green-9", add="text-red-9" if running else "text-green-9"
        )

    def _render_profiles(self) -> None:
        self._job_details.move(self._job_card)
        self._job_hosts.clear()
        self._job_hosts["index"] = self._storage_details
        self._profiles_grid.clear()
        running = self._provisioner.is_running()
        if self._rendered_running != running:
            self._update_env_conclusion(running)
        self._rendered_running = running
        self._rebuild.props["title"] = "已有任务进行中" if running else "重建资产索引"
        self._rebuild.set_enabled(not running)
        self._rebuild.update()
        profile_id = self._selected_profile
        prof = self._catalog_data["profiles"][profile_id]
        required = [item for item in prof["items"] if item["required"]]
        missing = [item for item in required if not item["installed"]]
        self._asset_cards.clear()
        with self._profiles_grid:
            self._job_hosts[profile_id] = self._profiles_grid
            with ui.element("div").classes("asset-grid"):
                for item in prof["items"]:
                    self._render_item_row(item, running=running)
            with ui.row().classes("items-center gap-2"):
                if len(missing) > 1:
                    names = "、".join(i["short_name"] for i in missing)
                    button = ui.button(
                        f"下载默认包 · {names}",
                        icon="download",
                        on_click=lambda: self._confirm_profile_install(profile_id),
                    )
                else:
                    button = ui.button(
                        "检查已导入文件", icon="fact_check", on_click=lambda: self._check_registered(profile_id)
                    )
                    button.set_visibility(prof["any_ready"])
                self._gate_job_button(button.props("flat dense color=teal-8"), running)
        self._filter_assets()
        self._place_job_details(self._provisioner.snapshot())

    def _place_job_details(self, snap: dict[str, Any]) -> None:
        host = self._job_hosts.get(snap.get("target_id", ""), self._job_card)
        self._job_details.set_visibility(host is not self._job_card and snap["job_id"] != self._dismissed_job)
        if self._job_details.parent_slot is not host.default_slot:
            self._job_details.move(host, 1 if host is self._profiles_grid else -1)

    def _thumbnail(self, key: str) -> None:
        # Licensed assets stay local. Only fixed, known catalogue keys are used here.
        preview = Path(self._catalog_data["home"]) / "outputs/simulator-assets/previews" / f"{key}.webp"
        source = None
        try:
            if preview.is_file() and not preview.is_symlink() and preview.stat().st_size <= 512 * 1024:
                data = preview.read_bytes()
                if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
                    source = "data:image/webp;base64," + base64.b64encode(data).decode("ascii")
        except OSError:
            logger.warning("Failed to read local asset preview %s", preview, exc_info=True)
            source = None
        if not source:
            if key == "interioragent-moz1":
                with ui.element("div").classes("preview-composite"):
                    ui.image(_thumbnail_uri("interioragent.svg")).props('fit=cover alt=""').classes("asset-thumbnail")
                    ui.image(_thumbnail_uri("moz1.svg")).props('fit=cover alt=""').classes("preview-inset")
                return
            filename = {
                "galbot_one_golf": "galbot-one-golf.webp",
                "genesis-demo": "genesis-demo.webp",
                "mujoco-demo": "mujoco-demo.webp",
            }.get(key, f"{key}.svg")
            try:
                source = _thumbnail_uri(filename)
            except OSError:
                logger.warning("Missing bundled asset thumbnail %s", filename, exc_info=True)
                ui.icon("view_in_ar", size="32px").classes("asset-thumbnail flex items-center justify-center")
                return
        ui.image(source).props('fit=cover alt=""').classes(f"asset-thumbnail preview-{key}")

    @staticmethod
    def _gate_job_button(button: ui.button, running: bool) -> None:
        button.set_enabled(not running)
        if running:
            button.props["title"] = "已有任务进行中"

    def _render_item_row(self, item: dict[str, Any], *, running: bool) -> None:
        item_id = item["id"]
        label, _ = _STATUS_BADGE.get(item["status"], ("未知", "grey"))
        with ui.card().props("flat bordered").classes("asset-card asset-item") as card:
            self._job_hosts[item_id] = self._asset_cards[item_id] = card
            with ui.row().classes("w-full items-center gap-3 no-wrap"):
                self._thumbnail(item_id)
                with ui.column().classes("gap-1 min-w-0"):
                    ui.label(item["title"].split("（")[0]).classes("text-sm font-semibold")
                    with ui.row().classes("items-center gap-2"):
                        ui.label(label).classes(f"asset-status status-{item['status']}")
                        ui.label(item["approx_size"].split("（")[0]).classes("text-xs text-grey-8")
                        if "非商业" in item["license_note"]:
                            ui.badge("仅限非商业用途").props("outline color=amber-9").tooltip(item["license_note"])
            with ui.row().classes("items-center gap-2"):
                if item["installed"]:
                    check = ui.button("检查文件", icon="fact_check", on_click=lambda: self._check_registered(item_id))
                    self._gate_job_button(check.props("outline dense color=teal-8"), running)
                elif item["source_type"] != "local_import":
                    download = ui.button("下载", icon="download", on_click=lambda: self._confirm_item_install(item_id))
                    self._gate_job_button(download.props("unelevated dense color=teal-8"), running)
                local = ui.button(
                    "导入已有目录", icon="folder_open", on_click=lambda: self._open_import_dialog(item_id)
                )
                self._gate_job_button(local.props("flat dense color=teal-8"), running)
            with ui.expansion("资产详情").props("dense").classes("w-full"), ui.column().classes("w-full gap-1.5 pt-1"):
                ui.label(item["description"]).classes("text-sm")
                ui.label(item["capabilities_note"]).classes("text-sm")
                ui.label(f"许可：{item['license_name']} · {item['license_note']}").classes("text-xs")
                ui.link("官方来源", item["upstream_url"], new_tab=True)
                ui.label(item["status_detail"]).classes("text-xs")
                if item["registered_path"]:
                    ui.label("登记路径").classes("text-xs")
                    self._copyable_text(item["registered_path"], "路径")
                if item["installed"] and item["source_type"] != "local_import":
                    download = ui.button(
                        "从官方来源下载或补齐", icon="download", on_click=lambda: self._confirm_item_install(item_id)
                    )
                    self._gate_job_button(download.props("flat dense"), running)

    def _render_guide(self) -> None:
        self._guide_container.clear()
        pid = self._selected_profile
        candidates = self._catalog_data["profiles"][pid]["candidate_presets"]
        ordered = sorted(candidates, key=lambda p: not self._preset_health(pid, p)["ready"])
        with self._guide_container:
            with ui.row().classes("w-full items-center justify-between gap-2"):
                ui.label("场景体验").classes("asset-section-title")
                with ui.row().classes("items-center gap-2"):
                    self._model_status = ui.label("").classes("asset-model")
                    self._sync_model_status()
                    if self._open_models is not None:
                        ui.button("模型设置", icon="tune", on_click=self._open_models).props("flat dense")
            with ui.element("div").classes("asset-grid asset-presets"):
                for index, preset in enumerate(ordered):
                    self._render_candidate(pid, preset, first=index == 0)

    def _sync_model_status(self) -> None:
        if self._model_status is None:
            return
        try:
            model_spec = self._model() if self._model else None
        except RuntimeError as exc:
            self._model_status.set_text(str(exc))
            return
        model_ready = bool(model_spec and model_spec.model_name and (model_spec.api_key or model_spec.api_base))
        if model_ready and model_spec:
            self._model_status.set_text(f"对话模型已配置 · {model_spec.model_name}")
            self._model_status.classes(add="text-grey-8")
        else:
            self._model_status.set_text("尚未配置对话模型。手动控制和状态检查仍可使用。")
            self._model_status.classes(add="text-grey-8", remove="text-positive")

    def _render_candidate(self, profile_id: str, preset: dict[str, Any], *, first: bool) -> None:
        info = self._preset_health(profile_id, preset)
        recommended = first and info["ready"]
        if preset["scene_id"] == "demo":
            key = preset.get("thumbnail_key") or f"{preset['backend']}-demo"
            title = preset.get("card_title") or "动态物理演示"
            subtitle = "内置场景 · 无需下载"
        else:
            items = self._catalog_data["profiles"][profile_id]["items"]
            item = next((i for i in items if i["sample_scene_id"] == preset["scene_id"]), None)
            key = preset.get("thumbnail_key") or (
                "interioragent-moz1" if preset["robot_id"] else (item["id"] if item else f"{preset['backend']}-demo")
            )
            title = preset.get("card_title") or preset["label"]
            subtitle = preset["label"]
        with ui.card().props("flat bordered").classes("asset-card preset-card"):
            with ui.element("div").classes("preset-cover"):
                self._thumbnail(key)
                if recommended:
                    ui.label("推荐").classes("asset-recommended")
            with ui.column().classes("preset-content"):
                ui.label(title).classes("preset-title")
                ui.label(subtitle).classes("preset-subtitle")
                with ui.row().classes("w-full items-center justify-between gap-1"):
                    if info["ready"]:
                        ui.label("环境就绪").classes("asset-status status-ready")
                    else:
                        ui.button(
                            "查看依赖", icon="warning_amber", on_click=lambda: self._show_conditions(profile_id)
                        ).props("flat dense color=orange-10").tooltip(info["summary"])
                    if self._open_simulation is not None:
                        button = ui.button(
                            "在仿真中打开" if info["ready"] else "仅预选",
                            icon="play_arrow",
                            on_click=lambda: self._launch_preset(profile_id, preset=preset),
                        )
                        button.props("color=teal-8 dense " + ("unelevated" if recommended else "outline"))

    def _render_job(self, snap: dict[str, Any], *, force: bool = False) -> None:
        key = (
            snap.get("job_id"),
            snap.get("status"),
            snap.get("stage"),
            snap.get("stage_label"),
            snap.get("progress"),
            tuple(snap.get("logs", [])),
        )
        if not force and key == self._last_job_key:
            return
        previous = self._last_job_key
        prev_status = previous[1] if previous else None
        self._last_job_key = key

        status = snap.get("status", "idle")
        if self._rendered_running != self._provisioner.is_running():
            self._render_profiles()
        self._place_job_details(snap)
        if status == "idle" or snap["job_id"] == self._dismissed_job:
            self._job_card.set_visibility(False)
            return

        self._job_card.props["data-job-id"] = snap.get("job_id")
        self._job_card.update()
        self._job_card.set_visibility(True)
        self._job_title.set_text(snap.get("title", "仿真资产任务"))
        status_map = {
            "running": ("执行中", "primary"),
            "succeeded": ("已完成", "positive"),
            "failed": ("失败", "negative"),
            "cancelled": ("已取消", "grey-7"),
        }
        badge_text, badge_color = status_map.get(status, (status, "grey"))
        self._job_status_badge.set_text(badge_text)
        self._job_status_badge.props(f"outline color={badge_color}")
        self._job_cancel_btn.set_visibility(status == "running")
        self._job_close.set_visibility(status != "running")
        self._job_failure_summary.set_visibility(status == "failed")
        if status == "failed":
            reason = snap.get("error") or snap["stage_label"]
            self._job_failure_summary.set_text(reason.rsplit("原始错误：", 1)[-1])
            if previous is None or previous[:2] != key[:2]:
                target_id = snap["target_id"]
                if target_id in self._job_hosts:
                    if target_id in self._asset_cards and not self._asset_cards[target_id].visible:
                        self._clear_filters()
                    self._assets_group.open()
                if target_id == "index":
                    self._storage_group.open()
        self._job_stage_label.set_text(snap.get("stage_label", ""))

        self._job_progress.props("indeterminate")
        self._job_progress.set_visibility(status == "running")

        self._job_steps_box.clear()
        with self._job_steps_box:
            for step in snap.get("steps", []):
                icon_name, icon_cls = _STEP_ICON.get(step.get("status", "pending"), ("help", "text-grey"))
                with ui.row().classes("items-center gap-1"):
                    ui.icon(icon_name).classes(f"text-base {icon_cls}")
                    ui.label(step.get("label", "")).classes("text-xs text-grey-8")

        error = snap.get("error")
        if status == "failed" and error:
            self._job_error_banner.set_text(error)
            self._job_error_banner.set_visibility(True)
        else:
            self._job_error_banner.set_visibility(False)

        self._job_retry.set_text("修改目录" if snap["action"] == "import_local" else "重试")
        self._job_retry.set_visibility(status == "failed")
        if previous is None or previous[:2] != key[:2]:
            self._job_log_panel.set_value(status == "failed")
        lines = key[-1]
        old = previous[-1] if previous and previous[0] == key[0] else ()
        if not previous or previous[0] != key[0] or old != lines[: len(old)]:
            self._job_logs.clear()
            old = ()
        start = len(old)
        for line in lines[start:]:
            self._job_logs.push(line)

        # 任务刚结束时刷新资产状态并通知仿真页刷新场景目录
        if prev_status == "running" and status in {"succeeded", "failed", "cancelled"}:
            self._refresh_profiles(force_render=True)
            if status == "succeeded":
                ui.notify(f"{snap.get('title', '资产任务')} 已完成。", type="positive")
            # A profile may have committed individual items before a later failure or cancellation.
            changed = status == "succeeded" or snap["action"] == "install_profile"
            if changed and self._on_assets_changed is not None:
                self._on_assets_changed()

        self._render_import_result(snap)

    def _render_import_result(self, snap: dict[str, Any]) -> None:
        self._job_next.clear()
        imported = snap["action"] == "import_local" and snap["status"] == "succeeded"
        self._job_next.set_visibility(imported and self._open_simulation is not None)
        if not imported:
            return
        item = ASSET_ITEMS[snap["target_id"]]
        self._job_title.set_text(f"{item.short_name} 已导入")
        candidates = self._catalog_data["profiles"][item.profile_id]["candidate_presets"]
        preset = next(
            (p for p in candidates if p["scene_id"] == snap["result"]["scene_id"] and not p["robot_id"]), None
        )
        if preset is None:
            self._job_next.set_visibility(False)
            return
        with self._job_next:
            ui.button(
                f"在仿真页预选 {item.short_name}",
                icon="play_arrow",
                on_click=lambda: self._launch_preset(item.profile_id, preset=preset),
            ).props("unelevated dense color=teal-8")
            if not self._preset_health(item.profile_id, preset)["ready"]:
                ui.button("查看启动条件", on_click=lambda: self._show_conditions(item.profile_id)).props("flat dense")

    def _show_conditions(self, profile_id: str) -> None:
        self._select_profile(profile_id)
        self._env_details.open()
        ui.run_javascript(f"document.getElementById('c{self._env_details.id}')?.scrollIntoView({{block:'center'}})")

    def _poll_job(self) -> None:
        self._render_job(self._provisioner.snapshot())

    # ------------------------------------------------------------------ 交互动作
    def _save_storage(self) -> None:
        try:
            saved = save_storage_dir(self._storage_input.value or "", self._preferences_path)
        except AssetError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._storage_input.set_value(str(saved))
        ui.notify(f"已更新默认下载目录：{saved}", type="positive")

    def _reset_storage(self) -> None:
        saved = save_storage_dir(default_storage_dir(), self._preferences_path)
        self._storage_input.set_value(str(saved))
        ui.notify(f"已恢复默认下载目录：{saved}", type="positive")

    def _set_confirm_path(self, storage: str) -> None:
        full_path = expanduser(storage)
        self._confirm_path.props["title"] = full_path
        self._confirm_path.set_text(_short_path(full_path))
        self._confirm_path.update()

    def _confirm_profile_install(self, profile_id: str) -> None:
        profile = PROFILES[profile_id]
        items = [ASSET_ITEMS[iid] for iid in profile.item_ids if ASSET_ITEMS[iid].required]
        missing = [item for item in items if not self._catalog_data["items"][item.id]["installed"]]
        if not missing:
            self._check_registered(profile_id)
            return
        if len(missing) == 1:
            self._confirm_item_install(missing[0].id)
            return
        storage = (self._storage_input.value or "").strip() or str(default_storage_dir())
        self._confirm_title.set_text("下载默认包")
        self._set_confirm_path(storage)
        self._confirm_licenses.clear()
        with self._confirm_licenses:
            for item in missing:
                ui.label(f"• {item.title}（{item.approx_size}）").classes("font-medium")
                ui.label(f"  来源：{item.upstream_url}").classes("text-grey-7")
                ui.label(f"  许可：{item.license_name} — {item.license_note}").classes("text-grey-7")
                registered = self._catalog_data["items"][item.id]["registered_path"]
                if registered:
                    ui.label(f"  当前登记路径：{registered}")
        self._confirm_replace.set_value(False)
        has_registration = any(self._catalog_data["items"][i.id]["registered_path"] for i in missing)
        self._confirm_replace.set_visibility(has_registration)
        self._pending_confirm_action = partial(
            self._start_profile_job, profile_id, storage, tuple(i.id for i in missing)
        )
        self._confirm_dialog.open()

    def _confirm_item_install(self, item_id: str) -> None:
        item = ASSET_ITEMS[item_id]
        storage = (self._storage_input.value or "").strip() or str(default_storage_dir())
        self._confirm_title.set_text(f"确认下载：{item.title}")
        self._set_confirm_path(storage)
        self._confirm_licenses.clear()
        with self._confirm_licenses:
            ui.label(f"• {item.title}（{item.approx_size}）").classes("font-medium")
            ui.label(f"  来源：{item.upstream_url}").classes("text-grey-7")
            ui.label(f"  许可：{item.license_name} — {item.license_note}").classes("text-grey-7")
            registered = self._catalog_data["items"][item_id]["registered_path"]
            if registered:
                ui.label(f"当前登记路径：{registered}").classes("text-grey-8")
        self._confirm_replace.set_value(False)
        self._confirm_replace.set_visibility(bool(registered))
        self._pending_confirm_action = partial(self._start_item_job, item_id, storage)
        self._confirm_dialog.open()

    def _run_confirmed(self) -> None:
        self._confirm_dialog.close()
        action = self._pending_confirm_action
        self._pending_confirm_action = None
        if action is not None:
            action()

    def _start_profile_job(self, profile_id: str, storage: str, item_ids: tuple[str, ...]) -> None:
        try:
            snap = self._provisioner.start_profile_install(
                profile_id, storage_dir=storage, item_ids=item_ids, replace_existing=self._confirm_replace.value
            )
        except AssetError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._show_started_job(snap)

    def _start_item_job(self, item_id: str, storage: str) -> None:
        try:
            snap = self._provisioner.start_item_install(
                item_id, storage_dir=storage, replace_existing=self._confirm_replace.value
            )
        except AssetError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._show_started_job(snap)

    def _check_registered(self, target_id: str) -> None:
        try:
            snap = self._provisioner.start_registered_check(target_id)
        except AssetError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._show_started_job(snap)

    def _open_import_dialog(self, item_id: str, source: str | None = None) -> None:
        item = ASSET_ITEMS[item_id]
        self._import_target_id = item_id
        self._import_title.set_text(f"导入 {item.short_name}")
        hint = item.import_hint or f"选择包含 {item.short_name} 资产文件的本地目录。"
        self._import_source.props["href"] = item.upstream_url
        self._import_source.update()
        self._import_hint.set_text(hint)
        existing = self._catalog_data.get("items", {}).get(item_id, {}).get("registered_path") or ""
        last = self._provisioner.snapshot()
        if last["action"] == "import_local" and last["target_id"] == item_id and last["status"] == "failed":
            source = source or last.get("source_path")
        self._import_replace.set_value(False)
        self._import_replace.set_text(f"允许更改当前登记路径（原文件保留）：{existing}")
        self._import_replace.set_visibility(bool(existing))
        self._import_path_input.set_value(source or existing)
        self._import_dialog.open()

    def _submit_local_import(self) -> None:
        item_id = self._import_target_id
        raw_path = (self._import_path_input.value or "").strip()
        if not item_id or not raw_path:
            ui.notify("请先输入有效的本地目录路径。", type="warning")
            return
        self._import_dialog.close()
        try:
            snap = self._provisioner.start_local_import(item_id, raw_path, replace_existing=self._import_replace.value)
        except AssetError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._show_started_job(snap)

    def _start_rebuild_index(self) -> None:
        try:
            snap = self._provisioner.start_rebuild_index()
        except AssetError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._show_started_job(snap)

    def _show_started_job(self, snap: dict[str, Any]) -> None:
        self._render_job(snap, force=True)
        if self._job_card.client.has_socket_connection:
            self._job_card.client.run_javascript(
                f"document.getElementById('c{self._job_card.id}')?.scrollIntoView({{block:'nearest'}})"
            )

    def _dismiss_job(self) -> None:
        if self._last_job_key and self._last_job_key[1] in {"failed", "succeeded", "cancelled"}:
            self._dismissed_job = self._last_job_key[0]
            self._job_card.set_visibility(False)
            self._job_details.set_visibility(False)

    def _show_job_details(self) -> None:
        target = self._provisioner.snapshot()["target_id"]
        if target == "index":
            self._storage_group.open()
        elif target in ASSET_ITEMS:
            self._select_profile(ASSET_ITEMS[target].profile_id)
        elif target in PROFILES:
            self._select_profile(target)
        self._clear_filters()
        self._assets_group.open()
        ui.run_javascript(f"document.getElementById('c{self._job_details.id}')?.scrollIntoView({{block:'center'}})")

    def _retry_job(self) -> None:
        if self._last_job_key is None:
            return
        last = self._provisioner.snapshot()
        if last["job_id"] == self._last_job_key[0] and last["status"] == "failed" and last["action"] == "import_local":
            self._open_import_dialog(last["target_id"], last.get("source_path"))
            return
        try:
            snap = self._provisioner.retry_failed(self._last_job_key[0])
        except AssetError as exc:
            ui.notify(str(exc), type="warning")
            return
        self._show_started_job(snap)

    def _cancel_job(self) -> None:
        snap = self._provisioner.cancel()
        self._render_job(snap, force=True)

    # ------------------------------------------------------------------ 异步环境体检
    def _bump_recheck_generation(self) -> int:
        with self._recheck_lock:
            self._recheck_generation += 1
            return self._recheck_generation

    def _request_full_recheck(self) -> None:
        self._catalog_data = inspect_profiles(home=self._home, preferences_path=self._preferences_path)
        profiles = self._catalog_data["profiles"]
        target = (
            tuple(p["robot_mode"] for p in profiles["mujoco_lite"]["candidate_presets"]),
            profiles["genesis_nyx"]["launch_preset"]["scene_id"] == "demo",
        )
        if self._schedule_full_recheck(profiles_snapshot=profiles, target=target):
            self._env_summary_badge.set_text("检测中…")

    def _schedule_full_recheck(
        self,
        *,
        profiles_snapshot: dict[str, Any],
        target: tuple[tuple[str, ...], bool],
    ) -> bool:
        request_key: tuple[Any, ...] = ("full", target)
        with self._recheck_lock:
            existing = self._inflight_rechecks.get(request_key)
            if existing is not None and existing[0] == self._recheck_generation:
                return False
            self._recheck_generation += 1
            generation = self._recheck_generation
            env_checker = self._env_checker
            thread = threading.Thread(
                target=self._run_full_recheck,
                args=(generation, request_key, profiles_snapshot, target, env_checker),
                name=f"asset-recheck-full-{generation}",
                daemon=True,
            )
            self._inflight_rechecks[request_key] = (generation, thread)
            self._recheck_threads = [(g, t) for g, t in self._recheck_threads if t.is_alive()]
            self._recheck_threads.append((generation, thread))
        thread.start()
        return True

    def _run_full_recheck(
        self,
        generation: int,
        request_key: tuple[Any, ...],
        profiles_snapshot: dict[str, Any],
        target: tuple[tuple[str, ...], bool],
        env_checker: Callable[[], Any] | None,
    ) -> None:
        full_env: dict[str, Any] | None = None
        try:
            report = env_checker() if env_checker is not None else check_catalog_environment(profiles_snapshot)
            full_env = report.to_dict()
        except Exception:
            logger.warning("Async full environment recheck failed", exc_info=True)
        finally:
            self._completed_rechecks.put(
                _RecheckResult(
                    kind="full",
                    generation=generation,
                    profile_id=None,
                    target=target,
                    full_env=full_env,
                )
            )
            current = threading.current_thread()
            with self._recheck_lock:
                if self._inflight_rechecks.get(request_key) == (generation, current):
                    del self._inflight_rechecks[request_key]

    def schedule_preset_recheck(
        self,
        profile_id: str,
        preset: dict[str, Any] | None = None,
        *,
        force: bool = False,
    ) -> bool:
        """Schedule a non-blocking preset recheck, coalescing identical in-flight requests."""
        profile = self._catalog_data.get("profiles", {}).get(profile_id)
        if profile is None or not self._env_data or self._env_target is None:
            return False
        candidates = [preset] if preset is not None else list(profile["candidate_presets"])
        to_check: list[tuple[tuple[str, str], dict[str, Any]]] = []
        seen: set[tuple[str, str]] = set()
        for candidate in candidates:
            hkey = self._health_key(candidate)
            if hkey in seen:
                continue
            seen.add(hkey)
            if force or not self._preset_health(profile_id, candidate)["ready"]:
                to_check.append((hkey, dict(candidate)))
        if not to_check:
            return False
        target = self._env_target
        request_key: tuple[Any, ...] = ("preset", profile_id, target, tuple(hkey for hkey, _ in to_check))
        with self._recheck_lock:
            existing = self._inflight_rechecks.get(request_key)
            if existing is not None and existing[0] == self._recheck_generation:
                return False
            self._recheck_generation += 1
            generation = self._recheck_generation
            env_checker = self._env_checker
            thread = threading.Thread(
                target=self._run_preset_recheck,
                args=(generation, request_key, profile_id, target, tuple(to_check), env_checker),
                name=f"asset-recheck-{profile_id}-{generation}",
                daemon=True,
            )
            self._inflight_rechecks[request_key] = (generation, thread)
            self._recheck_threads = [(g, t) for g, t in self._recheck_threads if t.is_alive()]
            self._recheck_threads.append((generation, thread))
        thread.start()
        return True

    def _run_preset_recheck(
        self,
        generation: int,
        request_key: tuple[Any, ...],
        profile_id: str,
        target: tuple[tuple[str, ...], bool],
        to_check: tuple[tuple[tuple[str, str], dict[str, Any]], ...],
        env_checker: Callable[[], Any] | None,
    ) -> None:
        try:
            updates: list[tuple[str, str, dict[str, Any]]] = []
            cached_report: dict[str, Any] | None = None
            for (field, mode), preset in to_check:
                with self._recheck_lock:
                    if generation != self._recheck_generation:
                        return
                if env_checker is not None:
                    if cached_report is None:
                        cached_report = env_checker().to_dict()
                    info = cached_report[field].get(mode, cached_report["profiles"][profile_id])
                else:
                    info = recheck_preset(preset).to_dict()
                updates.append((field, mode, info))
            self._completed_rechecks.put(
                _RecheckResult(
                    kind="preset",
                    generation=generation,
                    profile_id=profile_id,
                    target=target,
                    updates=tuple(updates),
                )
            )
        except Exception:
            logger.warning("Async preset recheck failed for %s", profile_id, exc_info=True)
        finally:
            current = threading.current_thread()
            with self._recheck_lock:
                if self._inflight_rechecks.get(request_key) == (generation, current):
                    del self._inflight_rechecks[request_key]

    def _drain_rechecks(self) -> int:
        applied = 0
        while True:
            try:
                result = self._completed_rechecks.get_nowait()
            except queue.Empty:
                break
            with self._recheck_lock:
                current_gen = self._recheck_generation
            if result.generation != current_gen:
                continue
            if result.kind == "full":
                if result.full_env is not None:
                    self._env_data = result.full_env
                    self._env_target = result.target
                elif self._env_target is None:
                    for info in self._env_data["profiles"].values():
                        info.update(status="missing_deps", summary="环境检测失败，请重新检测")
                self._render_selection()
                applied += 1
                continue
            profile_id = result.profile_id
            if profile_id is None or result.target != self._env_target or profile_id != self._selected_profile:
                continue
            if not self._env_data or profile_id not in self._catalog_data.get("profiles", {}):
                continue
            profiles_env: dict[str, dict[str, Any]] = self._env_data["profiles"]
            launch_key = self._health_key(self._catalog_data["profiles"][profile_id]["launch_preset"])
            changed = False
            for field, mode, info in result.updates:
                modes: dict[str, dict[str, Any]] = self._env_data[field]
                previous = modes.get(mode, profiles_env[profile_id])
                if info != previous:
                    changed = True
                modes[mode] = info
                if (field, mode) == launch_key:
                    profiles_env[profile_id] = info
            if changed:
                self._render_selection()
                applied += 1
        return applied

    def wait_for_rechecks(self, timeout: float = 5.0, *, current_only: bool = True) -> bool:
        """Wait for background recheck thread(s) and drain any non-stale results on the caller thread."""
        deadline = time.monotonic() + timeout
        while True:
            with self._recheck_lock:
                gen = self._recheck_generation
                threads = [t for g, t in self._recheck_threads if t.is_alive() and (not current_only or g == gen)]
            if not threads:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._drain_rechecks()
                return False
            threads[0].join(timeout=remaining)
        self._drain_rechecks()
        return True

    @staticmethod
    def _health_key(preset: dict[str, Any]) -> tuple[str, str]:
        if preset["backend"] == "mujoco":
            return "mujoco_modes", preset["robot_mode"]
        return "genesis_variants", "demo" if preset["scene_id"] == "demo" else "external"

    def _preset_health(self, profile_id: str, preset: dict[str, Any], *, retry: bool = False) -> dict[str, Any]:
        profiles: dict[str, dict[str, Any]] = self._env_data["profiles"]
        field, mode = self._health_key(preset)
        modes: dict[str, dict[str, Any]] = self._env_data[field]
        info = modes.get(mode, profiles[profile_id])
        if retry and not info["ready"] and info.get("status") != "checking":
            if self._env_checker:
                report = self._env_checker().to_dict()
                info = report[field].get(mode, report["profiles"][profile_id])
            else:
                info = recheck_preset(preset).to_dict()
            modes[mode] = info
            if (field, mode) == self._health_key(self._catalog_data["profiles"][profile_id]["launch_preset"]):
                profiles[profile_id] = info
        return info

    def _launch_preset(
        self, profile_id: str | None, *, prompt: str | None = None, preset: dict[str, Any] | None = None
    ) -> None:
        if self._open_simulation is None:
            return
        if profile_id is not None:
            preset = preset or self._catalog_data["profiles"][profile_id]["launch_preset"]
            previous = self._preset_health(profile_id, preset)
            info = self._preset_health(profile_id, preset, retry=True)
            if info != previous:
                self._bump_recheck_generation()
                self._render_env()
                self._render_profiles()
                self._render_guide()
            if not info["ready"]:
                preset = {**preset, "launch_blocker": info["summary"]}
        self._open_simulation(preset, prompt)
