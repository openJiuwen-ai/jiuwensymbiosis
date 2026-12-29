"""Background job orchestration for asset provisioning: progress, cancellation, and retry."""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

from . import profiles
from ._scan_control import scan_control
from .catalog import ASSET_ITEMS, PROFILES
from .downloads import DownloadCancelled, check_cancelled
from .models import AssetError
from .profiles import ErrorCategory

__all__ = ["AssetJobState", "AssetProvisioner", "JobStatus", "StepStatus"]

logger = logging.getLogger("jiuwensymbiosis.simulators.assets.jobs")

JobStatus = Literal["idle", "running", "succeeded", "failed", "cancelled"]
StepStatus = Literal["pending", "in_progress", "done", "failed", "skipped"]


@dataclass
class AssetJobState:
    job_id: str | None = None
    action: str | None = None
    target_id: str | None = None
    source_path: str | None = None
    title: str = ""
    status: JobStatus = "idle"
    stage: str = "idle"
    stage_label: str = "空闲"
    progress: float | None = None
    steps: list[dict[str, str]] = field(default_factory=list)
    message: str = ""
    error: str | None = None
    error_category: ErrorCategory | None = None
    network_hint: bool = False
    logs: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _initial_steps(action: str) -> list[dict[str, str]]:
    if action == "check_registered":
        return [{"key": "verifying", "label": "检查已登记的本地文件", "status": "pending"}]
    if action == "import_local":
        return [
            {"key": "verifying", "label": "校验本地目录结构与资产完整性", "status": "pending"},
            {"key": "registering", "label": "写入本机资产配置并重建索引", "status": "pending"},
        ]
    if action == "rebuild_index":
        return [{"key": "registering", "label": "扫描配置根目录并原子重建索引", "status": "pending"}]
    return [
        {"key": "preflight", "label": "检查本机环境与存储目录", "status": "pending"},
        {"key": "downloading", "label": "从官方仓库拉取资产", "status": "pending"},
        {"key": "verifying", "label": "校验文件完整性与摘要", "status": "pending"},
        {"key": "registering", "label": "写入 assets.yaml 并重建索引", "status": "pending"},
    ]


class AssetProvisioner:
    """Process-scoped background manager for asset downloads, imports, and index rebuilds."""

    def __init__(
        self,
        *,
        home: Path | None = None,
        preferences_path: Path | None = None,
        on_complete: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._home = home
        self._preferences_path = preferences_path
        self._on_complete = on_complete
        self._lock = threading.Lock()
        self._closed = False
        self._state = AssetJobState()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._retry: Callable[[str], dict[str, Any]] | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def is_running(self) -> bool:
        with self._lock:
            return self._state.status == "running"

    def wait(self, timeout: float | None = None) -> dict[str, Any]:
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.snapshot()

    def close(self, timeout: float | None = None) -> bool:
        """Reject new work, request cancellation and wait within the host's shutdown budget."""
        with self._lock:
            self._closed = True
            self._cancel.set()
            thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._state.status != "running":
                return self._state.to_dict()
            self._cancel.set()
            self._state.stage_label = "正在取消当前任务…"
            self._append_log_locked("收到取消请求，正在安全中止并清理临时文件。")
            return self._state.to_dict()

    def retry_failed(self, job_id: str) -> dict[str, Any]:
        """Repeat the displayed failed job with its original inputs."""
        with self._lock:
            retry = self._retry
        if retry is None:
            raise AssetError("当前没有可重试的失败任务。")
        return retry(job_id)

    def _append_log_locked(self, line: str) -> None:
        stamp = datetime.now(UTC).strftime("%H:%M:%S")
        self._state.logs.append(f"[{stamp}] {line}")
        if len(self._state.logs) > 40:
            self._state.logs = self._state.logs[-40:]

    def _update_stage(self, stage: str, label: str, progress: float | None = None) -> None:
        with self._lock:
            self._state.stage = stage
            self._state.stage_label = label
            self._state.message = label
            if progress is not None:
                self._state.progress = progress
            stage_order = [step["key"] for step in self._state.steps]
            if stage in stage_order:
                active_idx = stage_order.index(stage)
                for idx, step in enumerate(self._state.steps):
                    if idx < active_idx:
                        step["status"] = "done"
                    elif idx == active_idx:
                        step["status"] = "in_progress"
                    else:
                        step["status"] = "pending"
            self._append_log_locked(label)

    def _start_job(
        self,
        *,
        action: str,
        target_id: str,
        title: str,
        worker: Callable[[Callable[[str, str, float | None], None], threading.Event], dict[str, Any]],
        retry_id: str | None = None,
        source_path: str | None = None,
    ) -> dict[str, Any]:
        def _run() -> None:
            try:
                with scan_control(partial(check_cancelled, cancel_event)):
                    check_cancelled(cancel_event)
                    result = worker(self._update_stage, cancel_event)
                with self._lock:
                    for step in self._state.steps:
                        step["status"] = "done"
                    self._state.status = "succeeded"
                    self._state.stage = "completed"
                    self._state.stage_label = f"已完成：{title}"
                    self._state.message = f"已完成：{title}"
                    self._state.progress = 1.0
                    self._state.result = result
                    self._state.finished_at = datetime.now(UTC).isoformat()
                    self._append_log_locked(f"任务成功完成：{title}")
                    snap = self._state.to_dict()
                if self._on_complete:
                    self._on_complete(snap)
            except DownloadCancelled as exc:
                classified = profiles.classify_error_detail(exc)
                logger.info("Asset job %s (%s) cancelled: %s", action, target_id, classified.root_cause)
                with self._lock:
                    for step in self._state.steps:
                        if step["status"] == "in_progress":
                            step["status"] = "skipped"
                    self._state.status = "cancelled"
                    self._state.stage = "cancelled"
                    self._state.stage_label = str(exc)
                    self._state.message = str(exc)
                    self._state.error_category = classified.category
                    self._state.finished_at = datetime.now(UTC).isoformat()
                    self._append_log_locked(f"已取消 [{classified.category}]：{classified.root_cause}")
            except Exception as exc:
                classified = profiles.classify_error_detail(exc)
                logger.warning(
                    "Asset job %s (%s) failed [%s]: %s",
                    action,
                    target_id,
                    classified.category,
                    classified.root_cause,
                    exc_info=exc,
                )
                with self._lock:
                    for step in self._state.steps:
                        if step["status"] == "in_progress":
                            step["status"] = "failed"
                    self._state.status = "failed"
                    self._state.stage = "failed"
                    self._state.stage_label = "操作失败"
                    self._state.message = classified.message
                    self._state.error = classified.message
                    self._state.error_category = classified.category
                    self._state.network_hint = classified.is_network
                    self._state.finished_at = datetime.now(UTC).isoformat()
                    self._append_log_locked(f"失败 [{classified.category}]：{classified.message}")
                    if classified.root_cause and classified.root_cause not in classified.message:
                        self._append_log_locked(f"根因：{classified.root_cause}")

        with self._lock:
            if self._closed:
                raise AssetError("资产任务管理器已关闭。")
            if retry_id is not None and (self._state.job_id != retry_id or self._state.status != "failed"):
                raise AssetError("任务状态已变化，请查看当前任务。")
            if self._state.status == "running":
                raise AssetError("已有资产任务正在运行，请等待完成或先取消当前任务。")
            self._cancel = threading.Event()
            self._state = AssetJobState(
                job_id=uuid.uuid4().hex[:12],
                action=action,
                target_id=target_id,
                source_path=source_path,
                title=title,
                status="running",
                stage="preflight"
                if action not in {"import_local", "rebuild_index", "check_registered"}
                else "verifying",
                stage_label=f"开始执行：{title}",
                progress=0.05,
                steps=_initial_steps(action),
                message=f"开始执行：{title}",
                started_at=datetime.now(UTC).isoformat(),
            )
            self._append_log_locked(f"启动任务：{title}")
            cancel_event = self._cancel
            started = self._state.to_dict()

            def retry(job_id: str) -> dict[str, Any]:
                return self._start_job(
                    action=action,
                    target_id=target_id,
                    title=title,
                    worker=worker,
                    retry_id=job_id,
                    source_path=source_path,
                )

            self._retry = retry

            thread = threading.Thread(target=_run, name=f"asset-job-{action}-{target_id}", daemon=True)
            self._thread = thread
            thread.start()
        return started

    def start_profile_install(
        self,
        profile_id: str,
        *,
        storage_dir: Path | str | None = None,
        replace_existing: bool = False,
        include_optional: bool = False,
        item_ids: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        targets = profiles.profile_install_targets(profile_id, include_optional=include_optional, item_ids=item_ids)
        profile = PROFILES[profile_id]

        def _worker(progress: Callable[[str, str, float | None], None], cancel: threading.Event) -> dict[str, Any]:
            progress("preflight", "正在检查存储目录与下载工具…", 0.08)
            base_storage = profiles.resolve_storage_dir(storage_dir, self._preferences_path)
            profiles.check_install_targets(targets, base_storage, self._home, replace_existing=replace_existing)
            pending = [item for item in targets if not (base_storage / item.default_folder).exists()]
            profiles.ensure_source_tools(pending)
            resolved_dir = (
                profiles.save_storage_dir(storage_dir, self._preferences_path) if storage_dir else base_storage
            )
            return profiles.install_profile(
                profile_id,
                storage_dir=resolved_dir,
                home=self._home,
                include_optional=include_optional,
                item_ids=item_ids,
                on_progress=progress,
                cancel_event=cancel,
                replace_existing=replace_existing,
            )

        return self._start_job(
            action="install_profile",
            target_id=profile_id,
            title=f"配置 {profile.title}",
            worker=_worker,
        )

    def start_item_install(
        self,
        item_id: str,
        *,
        storage_dir: Path | str | None = None,
        replace_existing: bool = False,
    ) -> dict[str, Any]:
        if item_id not in ASSET_ITEMS:
            raise AssetError(f"未知的资产项：{item_id}")
        spec = ASSET_ITEMS[item_id]

        def _worker(progress: Callable[[str, str, float | None], None], cancel: threading.Event) -> dict[str, Any]:
            progress("preflight", "正在检查存储目录与下载工具…", 0.08)
            if spec.source_type == "local_import":
                raise AssetError(f"{spec.title} 不支持公开在线下载，请使用本地目录导入功能。")
            base_storage = profiles.resolve_storage_dir(storage_dir, self._preferences_path)
            profiles.check_install_targets((spec,), base_storage, self._home, replace_existing=replace_existing)
            if not (base_storage / spec.default_folder).exists():
                profiles.ensure_source_tools((spec,))
            resolved_dir = (
                profiles.save_storage_dir(storage_dir, self._preferences_path) if storage_dir else base_storage
            )
            return profiles.install_item(
                item_id,
                storage_dir=resolved_dir,
                home=self._home,
                on_progress=progress,
                cancel_event=cancel,
                replace_existing=replace_existing,
            )

        return self._start_job(
            action="install_item",
            target_id=item_id,
            title=f"下载并配置 {spec.title}",
            worker=_worker,
        )

    def start_registered_check(self, target_id: str) -> dict[str, Any]:
        """Check the files at the registered roots without downloading or changing the index."""
        if target_id not in PROFILES and target_id not in ASSET_ITEMS:
            raise KeyError(target_id)

        def _worker(progress: Callable[[str, str, float | None], None], cancel: threading.Event) -> dict[str, Any]:
            return profiles.check_registered_assets(
                target_id,
                home=self._home,
                on_progress=progress,
                cancel_event=cancel,
            )

        return self._start_job(action="check_registered", target_id=target_id, title="检查已导入文件", worker=_worker)

    def start_local_import(self, item_id: str, source: Path | str, *, replace_existing: bool = False) -> dict[str, Any]:
        if item_id not in ASSET_ITEMS:
            raise AssetError(f"未知的资产项：{item_id}")
        spec = ASSET_ITEMS[item_id]

        def _worker(progress: Callable[[str, str, float | None], None], cancel: threading.Event) -> dict[str, Any]:
            check_cancelled(cancel)
            progress("verifying", f"正在扫描并校验本地 {spec.title} 目录…", 0.35)
            result = profiles.import_local_asset(item_id, source, home=self._home, replace_existing=replace_existing)
            progress("registering", "已完成配置写入与索引重建。", 0.95)
            return result

        return self._start_job(
            action="import_local",
            source_path=str(source),
            target_id=item_id,
            title=f"导入本地 {spec.title}",
            worker=_worker,
        )

    def start_rebuild_index(self) -> dict[str, Any]:
        def _worker(progress: Callable[[str, str, float | None], None], cancel: threading.Event) -> dict[str, Any]:
            check_cancelled(cancel)
            progress("registering", "正在重新扫描资产目录并重建 SQLite 索引…", 0.4)
            return profiles.rebuild_asset_index(self._home)

        return self._start_job(
            action="rebuild_index",
            target_id="index",
            title="重建仿真资产索引",
            worker=_worker,
        )
