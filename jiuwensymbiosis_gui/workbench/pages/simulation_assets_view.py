# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Workbench simulation assets configuration page (thin UI shell over simulators.assets)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from nicegui import ui

from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.simulators.assets import (
    ASSET_ITEMS,
    PROFILES,
    AssetError,
    AssetProvisioner,
    check_environment,
    default_storage_dir,
    inspect_profiles,
    save_storage_dir,
)
from jiuwensymbiosis.simulators.common.preview_backends import validate_backend

__all__ = ["SimulationAssetsView"]

_STATUS_BADGE = {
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


class SimulationAssetsView:
    """Profile-driven simulation environment doctor, asset downloader, and launch guide."""

    def __init__(
        self,
        *,
        provisioner: AssetProvisioner | None = None,
        model: Callable[[], ModelSpec] | None = None,
        open_simulation: Callable[[dict[str, Any], str | None], None] | None = None,
        open_models: Callable[[], None] | None = None,
        on_assets_changed: Callable[[], None] | None = None,
        home: Path | None = None,
        preferences_path: Path | None = None,
        env_checker: Callable[[], Any] = check_environment,
    ) -> None:
        self._home = home
        self._preferences_path = preferences_path
        self._provisioner = provisioner or AssetProvisioner(home=home, preferences_path=preferences_path)
        self._model = model
        self._open_simulation = open_simulation
        self._open_models = open_models
        self._on_assets_changed = on_assets_changed
        self._env_checker = env_checker

        self._env_data: dict[str, Any] = {}
        self._catalog_data: dict[str, Any] = {}
        self._last_job_key: tuple[Any, ...] | None = None
        self._pending_confirm_action: Callable[[], None] | None = None
        self._import_target_id: str | None = None

        self._build_dialogs()
        self._build_page()
        self._refresh_lock = asyncio.Lock()
        self._catalog_dirty = False
        ui.timer(0.6, self._poll_job)

    # ------------------------------------------------------------------ 弹窗
    def _build_dialogs(self) -> None:
        with ui.dialog() as self._confirm_dialog, ui.card().classes("w-[38rem] max-w-[92vw] gap-3"):
            self._confirm_title = ui.label("").classes("text-lg font-semibold")
            self._confirm_body = ui.label("").classes("text-sm text-grey-8 whitespace-pre-line")
            self._confirm_licenses = ui.column().classes("w-full gap-1 bg-grey-1 rounded p-3 text-xs")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("取消", on_click=self._confirm_dialog.close).props("flat")
                self._confirm_ok = ui.button("确认并开始下载", on_click=self._run_confirmed).props("color=primary")

        with ui.dialog() as self._import_dialog, ui.card().classes("w-[38rem] max-w-[92vw] gap-3"):
            self._import_title = ui.label("导入已有本地资产目录").classes("text-lg font-semibold")
            self._import_hint = ui.label("").classes("text-xs text-grey-7 whitespace-pre-line")
            self._replace_root = ui.checkbox("允许替换同一资产已登记的目录", value=False)
            self._import_path_input = ui.input(
                label="本地目录绝对路径（支持 ~ 开头）",
                placeholder="/path/to/assets",
            ).classes("w-full")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("取消", on_click=self._import_dialog.close).props("flat")
                ui.button("校验并登记", on_click=self._submit_local_import).props("color=primary")

    # ------------------------------------------------------------------ 主体结构
    def _build_page(self) -> None:
        with ui.column().classes("w-full max-w-[80rem] mx-auto gap-4 pb-8"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                with ui.column().classes("gap-0"):
                    ui.label("仿真资产配置").classes("text-2xl font-semibold")
                    ui.label(
                        "按 Profile 体检本机依赖、配置官方开源仿真资产或导入本地授权目录，完成后一键进入仿真闭环。"
                    ).classes("text-sm text-grey-7")
                with ui.row().classes("items-center gap-2"):
                    ui.button("重新体检", icon="refresh", on_click=lambda: self.refresh(recheck_env=True)).props(
                        "outline dense"
                    )
                    ui.button("重建索引", icon="build", on_click=self._start_rebuild_index).props("outline dense")
                    if self._open_simulation is not None:
                        ui.button(
                            "前往仿真页",
                            icon="view_in_ar",
                            on_click=lambda: self._launch_preset({"backend": "genesis", "scene_id": "demo"}),
                        ).props("flat dense")

            # 1. 环境体检面板
            with ui.card().classes("w-full gap-3"):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("1. 环境体检（仅检测并给出安装命令，不自动修改 Python 环境）").classes(
                        "text-base font-semibold"
                    )
                    self._env_summary_badge = ui.badge("检测中…").props("outline")
                self._env_container = ui.column().classes("w-full gap-2")

            # 2. 资产存储目录配置
            with ui.card().classes("w-full gap-2"):
                ui.label("2. 资产下载存储目录").classes("text-base font-semibold")
                with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                    self._storage_input = ui.input(
                        label="下载存储目录（新下载资产存放于此；已存在完整目录将自动复用）",
                    ).classes("grow min-w-[20rem]")
                    ui.button("保存路径", icon="save", on_click=self._save_storage).props("outline")
                    ui.button("恢复默认", on_click=self._reset_storage).props("flat")
                self._index_info = ui.label("").classes("text-xs text-grey-7")

            # 3. 分阶段后台任务进度面板
            self._job_card = ui.card().classes("w-full gap-2")
            self._job_card.set_visibility(False)
            with self._job_card:
                with ui.row().classes("w-full items-center justify-between"):
                    with ui.row().classes("items-center gap-2"):
                        self._job_title = ui.label("").classes("text-base font-semibold")
                        self._job_status_badge = ui.badge("").props("outline")
                    self._job_cancel_btn = ui.button("取消任务", icon="cancel", on_click=self._cancel_job).props(
                        "flat color=negative dense"
                    )
                self._job_stage_label = ui.label("").classes("text-sm text-grey-8")
                self._job_progress = ui.linear_progress(value=0.0, show_value=False).classes("w-full")
                self._job_steps_box = ui.row().classes("w-full gap-3 flex-wrap")
                self._job_error_banner = ui.label("").classes(
                    "w-full text-sm text-negative bg-red-1 rounded p-3 whitespace-pre-line"
                )
                self._job_error_banner.set_visibility(False)
                with ui.expansion("查看阶段日志").classes("w-full text-xs"):
                    self._job_logs = ui.code("", language="text").classes("w-full text-xs")

            self._refresh_error = ui.label().classes("text-negative")
            self._refresh_error.set_visibility(False)

            # 4. 两组 Profile 配置卡片
            ui.label("3. 选择仿真 Profile 与备选资产").classes("text-base font-semibold mt-1")
            self._profiles_grid = ui.row().classes("w-full gap-4 items-stretch flex-wrap")

            # 5. 下一步 · 最小闭环引导
            self._guide_card = ui.card().classes("w-full gap-3")
            with self._guide_card:
                ui.label("4. 下一步 · 快速跑通仿真闭环").classes("text-base font-semibold")
                self._guide_container = ui.column().classes("w-full gap-3")

    # ------------------------------------------------------------------ 刷新渲染
    async def refresh(self, *, recheck_env: bool = False) -> None:
        async with self._refresh_lock:
            try:
                env = self._env_data
                if recheck_env or not env:
                    env = (await asyncio.to_thread(self._env_checker)).to_dict()
                catalog = await asyncio.to_thread(
                    inspect_profiles, home=self._home, preferences_path=self._preferences_path
                )
            except Exception as exc:
                self._refresh_error.set_text(f"资产页刷新失败：{exc}。请点击“重新体检”重试。")
                self._refresh_error.set_visibility(True)
                if not self._env_data:
                    self._env_summary_badge.set_text("刷新失败")
                return
            self._env_data, self._catalog_data = env, catalog
            self._refresh_error.set_visibility(False)
            self._render_catalog()

    def _render_catalog(self) -> None:
        self._storage_input.set_value(self._catalog_data["storage_dir"])
        index_note = (
            f"当前已索引 {self._catalog_data['index_total']} 项资产"
            if self._catalog_data["index_ready"]
            else "索引尚未建立（安装任一资产后自动生成）"
        )
        if self._catalog_data.get("index_error"):
            index_note = f"索引异常：{self._catalog_data['index_error']}"
        self._index_info.set_text(
            f"配置文件：{self._catalog_data['config_path']} · 索引文件：{self._catalog_data['index_path']} · {index_note}"
        )
        self._render_env()
        self._render_profiles()
        self._render_guide()
        self._render_job(self._provisioner.snapshot(), force=True)

    @staticmethod
    def _copy_command(cmd: str) -> None:
        ui.run_javascript(f"navigator.clipboard?.writeText({json.dumps(cmd)})")
        ui.notify("已复制安装命令到剪贴板。", type="positive")

    def _render_env(self) -> None:
        env = self._env_data
        profiles = env.get("profiles", {})
        ready_count = sum(1 for item in profiles.values() if item.get("ready"))
        self._env_summary_badge.set_text(f"{ready_count}/{len(profiles)} 组后端环境就绪")
        self._env_container.clear()
        with self._env_container:
            gpu = env.get("gpu", {})
            gpu_text = (
                f"{gpu.get('name')}（驱动 {gpu.get('driver_version') or '未知'} / {gpu.get('memory') or '-'}）"
                if gpu.get("available")
                else gpu.get("detail") or "未检测到 NVIDIA GPU"
            )
            tools_text = (
                f"Git：{'可用' if env.get('git_available') else '缺失'} · "
                f"huggingface-hub：{'已安装' if env.get('huggingface_hub_available') else '未安装'} · "
                f"git-lfs：{'可用' if env.get('git_lfs_available') else '未安装'}"
            )
            ui.label(
                f"系统：{env.get('platform')} ({env.get('machine')}) · Python {env.get('python_version')} · GPU：{gpu_text}"
            ).classes("text-xs text-grey-8")
            ui.label(f"下载工具：{tools_text}").classes("text-xs text-grey-7")

            with ui.row().classes("w-full gap-3 flex-wrap mt-1"):
                for profile_id in ("mujoco_lite", "genesis_nyx"):
                    info = profiles.get(profile_id, {})
                    label, color = _STATUS_BADGE.get(info.get("status", "missing_deps"), ("未知", "grey"))
                    with ui.card().props("flat bordered").classes("flex-1 min-w-[20rem] gap-2 p-3"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(info.get("title", profile_id)).classes("text-sm font-semibold")
                            ui.badge(label, color=color)
                        ui.label(info.get("summary", "")).classes("text-xs text-grey-8")
                        for warn in info.get("warnings", []):
                            ui.label(f"提示：{warn}").classes("text-xs text-warning")
                        for cmd in info.get("install_commands", []):
                            with ui.row().classes("w-full items-center gap-2 bg-grey-2 rounded px-2 py-1"):
                                ui.label(cmd).classes("text-xs font-mono grow break-all")
                                ui.button(
                                    icon="content_copy",
                                    on_click=lambda c=cmd: self._copy_command(c),
                                ).props("flat dense size=sm").tooltip("复制安装命令")

    def _render_profiles(self) -> None:
        self._profiles_grid.clear()
        running = self._provisioner.is_running()
        env_profiles = self._env_data.get("profiles", {})
        if not self._catalog_data:
            return
        with self._profiles_grid:
            for profile_id in ("mujoco_lite", "genesis_nyx"):
                prof = self._catalog_data["profiles"][profile_id]
                env_info = env_profiles.get(profile_id, {})
                with ui.card().classes("flex-1 min-w-[24rem] gap-3"):
                    with ui.row().classes("w-full items-start justify-between gap-2"):
                        with ui.column().classes("gap-0"):
                            ui.label(prof["title"]).classes("text-lg font-semibold")
                            ui.label(prof["subtitle"]).classes("text-xs text-grey-7")
                        status_key = "ready" if prof["ready"] else "not_installed"
                        badge_text = "核心资产已就绪" if prof["ready"] else "待配置"
                        ui.badge(badge_text, color=_STATUS_BADGE[status_key][1])

                    ui.label(prof["description"]).classes("text-sm text-grey-8")
                    ui.label(f"硬件说明：{prof['hardware_summary']}").classes("text-xs text-grey-7")

                    if env_info and not env_info.get("platform_supported", True):
                        ui.label(f"当前机器平台受限：{env_info.get('summary', '')}").classes(
                            "w-full text-xs text-negative bg-red-1 rounded p-2"
                        )

                    # 一键安装 Profile 核心按钮
                    with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                        primary_label = (
                            "一键下载并配置 Profile 1（Jumper + Microduck）"
                            if profile_id == "mujoco_lite"
                            else "一键下载并配置 Profile 2（Galbot One Golf）"
                        )
                        btn = ui.button(
                            primary_label,
                            icon="download",
                            on_click=lambda pid=profile_id: self._confirm_profile_install(pid),
                        ).props("color=primary")
                        if running:
                            btn.disable()
                        preset = self._profile_preset(profile_id)
                        if prof["any_ready"] and preset and self._open_simulation is not None:
                            ui.button(
                                "使用推荐预设前往仿真",
                                icon="play_arrow",
                                on_click=lambda p=preset: self._launch_preset(p),
                            ).props("outline")

                    ui.separator()

                    # 子资产清单
                    for item in prof["items"]:
                        self._render_item_row(item, running=running)

    def _render_item_row(self, item: dict[str, Any], *, running: bool) -> None:
        item_id = item["id"]
        label, color = _STATUS_BADGE.get(item["status"], ("未知", "grey"))
        tag = "必选" if item["required"] else "备选"
        with ui.card().props("flat bordered").classes("w-full gap-1 p-3"):
            with ui.row().classes("w-full items-center justify-between gap-2"):
                with ui.row().classes("items-center gap-2"):
                    ui.label(item["title"]).classes("text-sm font-medium")
                    ui.badge(tag).props("outline color=primary")
                ui.badge(label, color=color)

            ui.label(f"{item['description']}（体量：{item['approx_size']}）").classes("text-xs text-grey-8")
            ui.label(f"能力边界：{item['capabilities_note']}").classes("text-xs text-grey-7")
            with ui.row().classes("items-center gap-2 flex-wrap text-xs text-grey-7"):
                ui.label(f"许可：{item['license_name']}")
                ui.link("官方来源", item["upstream_url"], new_tab=True).classes("text-primary")

            if item["registered_path"]:
                ui.label(f"当前登记路径：{item['registered_path']} · {item['status_detail']}").classes(
                    "text-xs text-grey-7 break-all"
                )
            else:
                ui.label(item["status_detail"]).classes("text-xs text-grey-6")

            with ui.row().classes("w-full items-center gap-2 flex-wrap mt-1"):
                if item["source_type"] != "local_import":
                    dl_label = (
                        "从 HF 官方完整下载（~14 GB）"
                        if item_id == "interioragent"
                        else "重新校验/补齐"
                        if item["installed"]
                        else "下载并登记"
                    )
                    dl_btn = ui.button(
                        dl_label,
                        icon="cloud_download",
                        on_click=lambda iid=item_id: self._confirm_item_install(iid),
                    ).props("outline dense size=sm")
                    if running:
                        dl_btn.disable()
                imp_label = "导入本地 MOZ1 目录" if item_id == "moz1" else "导入已有本地目录"
                imp_btn = ui.button(
                    imp_label,
                    icon="folder_open",
                    on_click=lambda iid=item_id: self._open_import_dialog(iid),
                ).props("flat dense size=sm")
                if running:
                    imp_btn.disable()

    def _profile_preset(self, profile_id: str) -> dict[str, Any] | None:
        if not self._env_data["profiles"][profile_id]["platform_supported"]:
            return None
        return self._catalog_data["profiles"][profile_id]["launch_preset"]

    def _render_guide(self) -> None:
        self._guide_container.clear()
        model_spec = self._model() if self._model else None
        model_ready = bool(model_spec and model_spec.model_name and (model_spec.api_key or model_spec.api_base))
        profiles = self._catalog_data.get("profiles", {})
        with self._guide_container:
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 bg-grey-1 rounded p-3"):
                if model_ready and model_spec is not None:
                    ui.label(
                        f"模型状态：已配置（{model_spec.provider} / {model_spec.model_name}），可在仿真页右侧直接开启 Agent 对话与控制。"
                    ).classes("text-sm text-positive")
                else:
                    ui.label(
                        "模型状态：尚未在「模型」页配置可用 API Key。你可以先前往模型页配置，或直接进入仿真页使用「手动控制 / 状态查询」免模型验收画面与物理。"
                    ).classes("text-sm text-grey-8")
                if self._open_models is not None:
                    ui.button("前往模型页", icon="tune", on_click=self._open_models).props("outline dense")

            with ui.row().classes("w-full gap-3 flex-wrap"):
                for profile_id in ("mujoco_lite", "genesis_nyx"):
                    prof = profiles[profile_id]
                    preset = self._profile_preset(profile_id)
                    if not preset:
                        continue
                    with ui.card().props("flat bordered").classes("flex-1 min-w-[20rem] gap-2 p-3"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(f"{prof['title']} · 推荐入口").classes("text-sm font-semibold")
                            ui.badge(preset["label"]).props("outline color=primary")
                        if self._open_simulation is not None:
                            ui.button(
                                f"前往仿真页并预选：{preset['label']}",
                                icon="rocket_launch",
                                on_click=lambda p=preset: self._launch_preset(p),
                            ).props("color=primary outline dense")
                        ui.label("点击下方示例指令可直接跳转到仿真页并填入对话框：").classes("text-xs text-grey-7")
                        with ui.row().classes("w-full gap-1 flex-wrap"):
                            for prompt in prof["default_prompts"]:
                                ui.button(
                                    prompt,
                                    on_click=lambda p=preset, q=prompt: self._launch_preset(p, prompt=q),
                                ).props("flat dense size=sm color=primary")

    def _render_job(self, snap: dict[str, Any], *, force: bool = False) -> None:
        key = (
            snap.get("job_id"),
            snap.get("status"),
            snap.get("stage"),
            snap.get("stage_label"),
            snap.get("progress"),
            len(snap.get("logs", [])),
        )
        if not force and key == self._last_job_key:
            return
        prev_status = self._last_job_key[1] if self._last_job_key else None
        self._last_job_key = key

        status = snap.get("status", "idle")
        if status == "idle":
            self._job_card.set_visibility(False)
            return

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
        self._job_cancel_btn.set_visibility(
            status == "running" and snap.get("action") in {"install_profile", "install_item"}
        )
        self._job_stage_label.set_text(snap.get("stage_label", ""))

        progress = snap.get("progress")
        if status == "running" and progress is None:
            self._job_progress.props("indeterminate")
        else:
            self._job_progress.props(remove="indeterminate")
            self._job_progress.set_value(float(progress or (1.0 if status == "succeeded" else 0.0)))

        self._job_steps_box.clear()
        with self._job_steps_box:
            for step in snap.get("steps", []):
                icon_name, icon_cls = _STEP_ICON.get(step.get("status", "pending"), ("help", "text-grey"))
                with ui.row().classes("items-center gap-1"):
                    ui.icon(icon_name).classes(f"text-base {icon_cls}")
                    ui.label(step.get("label", "")).classes("text-xs text-grey-8")

        error = snap.get("error")
        if status == "failed" and error:
            prefix = (
                "网络连接提示：当前失败可能是由于网络原因无法稳定访问 GitHub / HuggingFace，请检查网络后重试。\n"
                if snap.get("network_hint")
                else ""
            )
            self._job_error_banner.set_text(f"{prefix}{error}")
            self._job_error_banner.set_visibility(True)
        else:
            self._job_error_banner.set_visibility(False)

        self._job_logs.set_content("\n".join(snap.get("logs", [])))

        # 任务刚结束时刷新资产状态并通知仿真页刷新场景目录
        if prev_status == "running" and status in {"succeeded", "failed", "cancelled"}:
            self._catalog_dirty = True
            if status == "succeeded":
                ui.notify(f"{snap.get('title', '资产任务')} 已完成。", type="positive")
                if self._on_assets_changed is not None:
                    self._on_assets_changed()

    async def _poll_job(self) -> None:
        self._render_job(self._provisioner.snapshot())
        if self._catalog_dirty:
            self._catalog_dirty = False
            await self.refresh()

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
        try:
            saved = save_storage_dir(default_storage_dir(), self._preferences_path)
        except AssetError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._storage_input.set_value(str(saved))
        ui.notify(f"已恢复默认下载目录：{saved}", type="positive")

    def _confirm_profile_install(self, profile_id: str) -> None:
        profile = PROFILES[profile_id]
        items = [ASSET_ITEMS[iid] for iid in profile.item_ids if ASSET_ITEMS[iid].required]
        storage = (self._storage_input.value or "").strip() or str(default_storage_dir())
        self._confirm_title.set_text(f"确认下载并配置：{profile.title}")
        self._confirm_body.set_text(
            f"将从官方开源仓库拉取以下核心资产并自动校验、写入本机配置与重建索引：\n目标存储目录：{storage}\n"
            "下载过程在后台运行，刷新页面不会中断；若失败将提示网络或校验原因且不覆盖已有完整目录。"
        )
        self._confirm_licenses.clear()
        with self._confirm_licenses:
            for item in items:
                ui.label(f"• {item.title}（{item.approx_size}）").classes("font-medium")
                ui.label(f"  来源：{item.upstream_url}").classes("text-grey-7")
                ui.label(f"  许可：{item.license_name} — {item.license_note}").classes("text-grey-7")
        self._pending_confirm_action = partial(self._start_profile_job, profile_id, storage)
        self._confirm_dialog.open()

    def _confirm_item_install(self, item_id: str) -> None:
        item = ASSET_ITEMS[item_id]
        storage = (self._storage_input.value or "").strip() or str(default_storage_dir())
        self._confirm_title.set_text(f"确认下载：{item.title}")
        extra = (
            "\n注意：InteriorAgent 将从 HuggingFace 官方仓库完整下载（约 14 GB），耗时取决于当前网络速度。"
            if item_id == "interioragent"
            else ""
        )
        self._confirm_body.set_text(f"目标存储目录：{storage}{extra}")
        self._confirm_licenses.clear()
        with self._confirm_licenses:
            ui.label(f"• {item.title}（{item.approx_size}）").classes("font-medium")
            ui.label(f"  来源：{item.upstream_url}").classes("text-grey-7")
            ui.label(f"  许可：{item.license_name} — {item.license_note}").classes("text-grey-7")
        self._pending_confirm_action = partial(self._start_item_job, item_id, storage)
        self._confirm_dialog.open()

    def _run_confirmed(self) -> None:
        self._confirm_dialog.close()
        action = self._pending_confirm_action
        self._pending_confirm_action = None
        if action is not None:
            action()

    def _start_profile_job(self, profile_id: str, storage: str) -> None:
        try:
            snap = self._provisioner.start_profile_install(profile_id, storage_dir=storage)
        except AssetError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._render_job(snap, force=True)
        self._render_profiles()

    def _start_item_job(self, item_id: str, storage: str) -> None:
        try:
            snap = self._provisioner.start_item_install(item_id, storage_dir=storage)
        except AssetError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._render_job(snap, force=True)
        self._render_profiles()

    def _open_import_dialog(self, item_id: str) -> None:
        item = ASSET_ITEMS[item_id]
        self._replace_root.set_value(False)
        self._import_target_id = item_id
        self._import_title.set_text(f"导入本地目录：{item.title}")
        if item_id == "moz1":
            hint = (
                "请选择包含 moz1/config.yaml 且已导出 URDF（urdf/export_manifest.json 或同名 .urdf）的目录，\n"
                "例如 ~/projects/embodiment_asset/SpiritAIAssets/Robots（也可直接填 SpiritAIAssets 或 moz1 目录）。\n"
                f"官方资源参考：{item.upstream_url}"
            )
        elif item_id == "interioragent":
            hint = "请选择已下载的 InteriorAgent 根目录（目录内应包含 kujiale_XXXX 场景文件夹）。"
        else:
            hint = f"请选择已有的 {item.title} 本地根目录，校验通过后直接写入 assets.yaml 并重建索引。"
        self._import_hint.set_text(hint)
        existing = self._catalog_data.get("items", {}).get(item_id, {}).get("registered_path") or ""
        self._import_path_input.set_value(existing)
        self._import_dialog.open()

    def _submit_local_import(self) -> None:
        item_id = self._import_target_id
        raw_path = (self._import_path_input.value or "").strip()
        if not item_id or not raw_path:
            ui.notify("请先输入有效的本地目录路径。", type="warning")
            return
        self._import_dialog.close()
        try:
            snap = self._provisioner.start_local_import(item_id, raw_path, replace_existing=self._replace_root.value)
        except AssetError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._render_job(snap, force=True)
        self._render_profiles()

    def _start_rebuild_index(self) -> None:
        try:
            snap = self._provisioner.start_rebuild_index()
        except AssetError as exc:
            ui.notify(str(exc), type="negative")
            return
        self._render_job(snap, force=True)

    def _cancel_job(self) -> None:
        snap = self._provisioner.cancel()
        self._render_job(snap, force=True)

    def _launch_preset(self, preset: dict[str, Any], *, prompt: str | None = None) -> None:
        try:
            validate_backend(
                preset["backend"], preset.get("robot_mode", "inspection"), scene_id=preset.get("scene_id", "demo")
            )
        except ValueError as exc:
            ui.notify(str(exc), type="warning")
            return
        if self._open_simulation is not None:
            self._open_simulation(preset, prompt)
