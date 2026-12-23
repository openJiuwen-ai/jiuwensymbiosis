# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""界面跨页共享状态(框架无关,无 Qt / 无 nicegui)。

持有工作区、各任务的 ``ConfigModel`` 缓存、当前任务与正在运行的 ``RunEngine``。
配置装载/默认值填充逻辑与框架无关,可独立单测。同一时刻只允许一个运行。
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jiuwensymbiosis.utils.logging import get_logger
from jiuwensymbiosis_gui.workbench import local_models, operations, registry
from jiuwensymbiosis_gui.workbench.app_host import AppHost
from jiuwensymbiosis_gui.workbench.config_model import ConfigModel
from jiuwensymbiosis_gui.workbench.run_engine import RunEngine, default_workspace

if TYPE_CHECKING:  # chat_engine builds agents; this module stays light enough for every page
    from jiuwensymbiosis_gui.workbench.chat_engine import ChatEngine

logger = get_logger(__name__)

__all__ = ["AppState", "ConfigLoadError"]


class ConfigLoadError(ValueError):
    """A selected configuration could not be loaded; never substitute defaults."""

    def __init__(self, path: Path, cause: Exception) -> None:
        self.path = path
        super().__init__(f"配置加载失败 {path}: {cause}")


class AppState:
    """一个进程内单用户的界面状态容器。"""

    def __init__(self, workspace: str | None = None, *, host: AppHost | None = None) -> None:
        self.host = host or AppHost()
        self.workspace = workspace or default_workspace()
        self.current_task: str | None = None
        self.current_body: str | None = None
        # 主页「配置文件」下拉选中的本体配置绝对路径;None = 用本体的默认配置。
        self.current_config_file: str | None = None
        self._engine: RunEngine | None = None
        self._engine_template = None
        # 上次开跑时机械臂所在的关节角,连同它属于哪个 (本体, 配置文件) 一起记。
        # 供运行页「回到起始位」;换本体或换配置即失效——拿 A 配置的姿态喂 B 配置,
        # 关节数与限位都可能对不上。
        self._start_pose: dict[str, Any] | None = None
        # 配置属**本体**(与任务无关),按 (本体, 任务, 配置文件) 缓存:同一组合共享一份可编辑
        # 配置,换本体/换配置文件则各自独立(本体无关任务在不同本体下用各自本体的配置)。
        self._configs: dict[tuple[str, str, str], ConfigModel] = {}

    def config_for(self, body_key: str, task_key: str) -> ConfigModel:
        """取(本体, 任务)在当前所选配置文件下的配置模型。

        优先缓存,否则从**本体**配置 YAML 载入,套上任务的 agent 默认与默认指令。
        加载失败时保留错误及源路径,不生成或缓存替代配置。
        """
        cache_key = self._cache_key(body_key, task_key)
        if cache_key in self._configs:
            return self._configs[cache_key]
        body = registry.get_body(body_key)
        task = registry.get_task(task_key)
        config_path = Path(self.current_config_file) if self.current_config_file else body.config_path()
        try:
            model = ConfigModel.from_yaml_text(
                config_path.read_text(encoding="utf-8"), agent_defaults=task.agent_defaults
            )
        except (OSError, TypeError, ValueError) as exc:
            raise ConfigLoadError(config_path, exc) from exc
        # 任务指令:本体配置不含 prompt(与任务无关),用任务默认指令预填「配置 → 任务指令」框
        # (用户可改;不改就用它)。
        if model.get("env.cfg.prompt") in (None, ""):
            model.set("env.cfg.prompt", task.default_query)
        self._configs[cache_key] = model
        return model

    def set_config(self, body_key: str, task_key: str, model: ConfigModel) -> None:
        self._configs[self._cache_key(body_key, task_key)] = model

    def _cache_key(self, body_key: str, task_key: str) -> tuple[str, str, str]:
        return (body_key, task_key, self.current_config_file or "")

    def current_config(self) -> ConfigModel | None:
        """当前(选中本体, 选中任务)的配置模型;任一未选则 None。"""
        if self.current_body is None or self.current_task is None:
            return None
        return self.config_for(self.current_body, self.current_task)

    def apply_fix(self, patch: dict[str, Any]) -> None:
        """把运行页的一键修复(本地模型 / 镜像)沉淀进当前配置,便于导出/另存。"""
        model = self.current_config()
        if model is None or not isinstance(patch, dict):
            return
        model.patch_detector(**patch)

    # ------------------------------------------------------------------ 对话
    @property
    def chat(self) -> ChatEngine | None:
        """这个进程唯一的对话:由应用宿主持有,刷新页面也还在;放开硬件后为 None。"""
        engine: ChatEngine | None = self.host.chat  # AppHost holds tools untyped
        return engine

    def chat_holding(self) -> bool:
        """是否有一段对话还连着本体、且没在结束。"""
        engine = self.chat  # read once: the host drops it as soon as it has let go
        return engine is not None and engine.is_running() and not engine.is_stopping()

    def hardware_refusal(self, who: str) -> str | None:
        """Why ``who`` cannot have the hardware now, naming the holder and where to end it; ``None`` if it can.

        Only checks, and only holders in this workbench process: its conversation, tools, task runs and
        return-to-start. Another program's lease is left to the Runtime admission, which refuses per device
        and says which device it is (``maintenance.failure_reason``). An idle conversation is no reason: it
        yields (:meth:`claim_hardware`). A conversation that is ending or running a turn is, and so is any
        other holder, which then leaves the conversation alone. The conversation's own lease also makes the
        host busy, so while one runs only holders besides it count.
        """
        chat = self.chat
        if chat is not None and not chat.is_running() and not chat.can_dispose():
            return f"上一段对话已结束，但机械臂未确认放开，资源仍被保留；请核对占用记录后再{who}。"
        if chat is not None and not chat.is_running():
            chat = None  # it let go between the two reads
        if chat is not None and chat.is_stopping():
            return f"「对话」正在结束并放开机械臂，请稍候再{who}。"
        if chat is not None and chat.is_turn_active():  # the arm may be moving: only someone who sees it stops it
            return f"「对话」页正在执行一轮指令，请先到那一页点「■ 结束对话」再{who}。"
        engine = self.engine
        task_running = engine is not None and engine.is_running()
        busy = self.host.busy_besides(chat) if chat is not None else self.host.is_busy()
        return self._occupied(who, besides=chat) if busy or task_running else None

    def claim_hardware(self, who: str, notify: Callable[..., Any]) -> bool:
        """The one gate for taking the hardware: run, rerun, return-to-start and the 「工具」 page's tools.

        An idle conversation is ended first and its release awaited. A conversation that has ended counts
        two ways: one that let go is no holder (the host no longer lists it), one whose release is
        unconfirmed refuses, named as such — whether it ended before the click or was ended by it. A refusal
        goes through ``notify`` (``ui.notify``'s signature), naming the holder, and leaves a conversation that
        still runs as it was. It is decided at the click, so no start button needs disabling in advance
        because of a holder.
        """
        refusal = self.hardware_refusal(who)
        chat = self.chat
        if refusal is None and chat is not None:
            if chat.shutdown():
                notify("已结束对话并放开机械臂。", type="info", timeout=2000)
            # Asked again either way: a conversation still letting go, or ended without a confirmed release,
            # refuses; one that let go just after the wait does not.
            refusal = self.hardware_refusal(who)
        if refusal is not None:
            notify(refusal, type="warning")
            return False
        return True

    def _occupied(self, who: str, *, besides: Any = None) -> str:
        """Name what in this process holds the hardware besides ``besides``.

        Closing first, then a lease record of this process (it names the operation), then a task run without
        one, else an operation still winding down after its lease. No tool is seen started without its lease:
        each takes it inside its ``start``, under the host's lock (``AppHost.start_tool``); the conversation,
        which takes its own on its thread, is the holder ``besides`` names.
        """
        if self.host.is_closing:
            return f"程序正在退出或重启，暂时不能{who}。"
        for record in self.host.operations(besides=besides):
            holder = _holder(str(record.get("operation") or ""))
            if record.get("state") != "reserved":
                return f"{holder}的硬件释放未确认，资源仍被保留；请核对占用记录后再{who}。"
            return f"{holder}还占着硬件（正在进行就到那里结束它，正在收尾就稍等），之后再{who}。"
        engine = self.engine
        if engine is not None and engine.is_running():
            return f"有任务正在运行，请先到「运行」页停止，再{who}。"
        return f"上一个操作仍在收尾，请稍后再{who}。"

    @property
    def engine(self):
        current = self.host.current_engine
        if current is not self._engine_template:
            self._engine = current.subscribe() if current is not None else None
            self._engine_template = current
        return self._engine

    @engine.setter
    def engine(self, engine):
        self.host.current_engine = engine
        self._engine_template = engine
        self._engine = engine

    def remember_start_pose(self, body_key: str, joints: list[float], *, config_source=None) -> None:
        """记下某次运行开跑时的关节角(引擎的 ``start_pose`` 事件调用)。"""
        self._start_pose = {
            "body": body_key,
            "config_file": self._config_source(body_key, config_source or self.current_config_file),
            "joints": [float(v) for v in joints],
        }

    def start_pose_joints(self) -> list[float] | None:
        """当前 (本体, 配置文件) 下可用的开跑姿态;换了本体/配置即返回 None。"""
        snapshot = self._start_pose
        if snapshot is None or self.current_body is None:
            return None
        if snapshot["body"] != self.current_body:
            return None
        if snapshot["config_file"] != self._config_source(self.current_body, self.current_config_file):
            return None
        return list(snapshot["joints"])

    @staticmethod
    def _config_source(body_key, path):
        source = Path(path) if path else registry.get_body(body_key).config_path()
        return str(source.expanduser().resolve())

    def prime_detector_models(self, body_key: str, task_key: str) -> list[str]:
        """真机运行前把已下好的本地视觉模型目录写进检测器配置项,返回仍缺失的模型名。

        找到本地快照目录后写入检测器配置的 ``gdino_model_id`` / ``sam2_model_id``
        (指向本地目录即可离线加载,绕过「联网下载 / 已缓存却仍在线校验」的卡顿),而非设进程级
        环境变量。新配置只在未指定模型时接收环境路径并写入配置;旧配置保留环境变量优先级。
        显式非默认模型不探测缓存;任务不含本地检测器、或「禁用视觉服务」开关打开时直接跳过。
        """
        config = self.config_for(body_key, task_key)
        if config.get("gui.disable_vision"):
            return []
        detector = config.local_detector()
        if detector is None:
            return []  # 该任务不使用视觉检测器
        canonical = isinstance(config.data.get("detector"), dict)
        needed = [
            (
                "gdino_model_id",
                "GroundingDINO",
                "GDINO_MODEL_ID",
                local_models.GDINO_REPO,
                local_models.looks_like_gdino_dir,
            ),
        ]
        if detector.get("use_sam2", True):
            needed.append(
                (
                    "sam2_model_id",
                    "SAM2",
                    "SAM2_MODEL_ID",
                    local_models.SAM2_REPO,
                    local_models.looks_like_sam2_dir,
                )
            )
        missing: list[str] = []
        for field, name, env_var, repo_id, validator in needed:
            current = detector.get(field)
            env_model = os.environ.get(env_var, "").strip()
            if env_model and not canonical:
                continue  # Legacy parsing applies the environment override itself.
            if env_model and field not in detector:
                # Canonical parsing is environment-independent; persist the
                # GUI's default choice so export and sidecar startup agree.
                detector[field] = env_model
                continue
            if current and current != repo_id:
                continue  # 配置里已显式指定非默认模型(本地路径/换了模型),尊重
            found = local_models.detect_local_model(repo_id, validator)
            if found is not None:
                detector[field] = str(found)  # 写进配置项,而非进程级环境变量
            else:
                missing.append(name)
        return missing


def _holder(operation: str) -> str:
    """Where the operator finds the holder of ``operation`` (:data:`operations.LABELS`), else its bare name."""
    return operations.LABELS.get(operation) or (f"操作「{operation}」" if operation else "本程序的另一个操作")
