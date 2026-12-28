# coding: utf-8
"""Workbench request adaptation and rendering of shared runtime facts."""

from __future__ import annotations

import copy
import logging
import queue
import traceback
import uuid
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.api.outcome_spec import outcome_data, parse_outcome
from jiuwensymbiosis.runtime import decode_frame
from jiuwensymbiosis.runtime import default_workspace as runtime_default_workspace
from jiuwensymbiosis.utils.logging import get_logger
from jiuwensymbiosis_gui.workbench import humanize, imaging
from jiuwensymbiosis_gui.workbench.app_host import AppHost
from jiuwensymbiosis_gui.workbench.config_model import ConfigModel, hardware_settings
from jiuwensymbiosis_gui.workbench.maintenance import failure_reason
from jiuwensymbiosis_gui.workbench.registry import TaskDef, get_body

logger = get_logger(__name__)

__all__ = ["RunEngine", "QueueLogHandler", "default_workspace", "execution_config"]

_EVENT_PAGE_SIZE = 500


def default_workspace() -> str:
    """GUI 默认工作区(轨迹/会话落盘处)。"""
    return str(runtime_default_workspace())


def strip_vision_services(config_data: dict[str, Any]) -> dict[str, Any]:
    """返回去掉全部视觉服务的配置副本(供「禁用视觉服务」开关用)。

    关闭检测器，并在原有配置层级显式禁用相机，避免环境变量重新启用相机。
    深拷贝,不改界面在用的那份配置。
    """
    data = copy.deepcopy(config_data)
    data.pop("api_servers", None)
    data["detector"] = {"mode": "disabled"}
    env = data.get("env")
    cfg = env.get("cfg") if isinstance(env, dict) else None
    if isinstance(cfg, dict):
        cfg.pop("api_servers", None)
        cfg.pop("detector", None)
    hardware = hardware_settings(data)
    data.pop("camera_serial", None)
    hardware["camera_serial"] = None
    camera = hardware.get("camera")
    if isinstance(camera, dict):
        camera.pop("serial", None)  # SO-101 also accepts camera.serial as an alias.
    return data


def execution_config(
    config_data: dict[str, Any], *, body_key: str, model_spec: ModelSpec | None, disable_vision: bool
) -> dict[str, Any]:
    """界面选择落成真正执行用的配置副本:按开关剥视觉服务、核对 adapter、换上统一选定的模型。

    「运行」与「对话」共用,两条路径对同一份配置得到同一个执行快照。
    """
    data = strip_vision_services(config_data) if disable_vision else copy.deepcopy(config_data)
    adapter = get_body(body_key).adapter
    if data.get("adapter", adapter) != adapter:
        raise ValueError("配置中的 adapter 与当前选择的本体不一致，请重新选择本体和配置。")
    data.setdefault("adapter", adapter)
    if model_spec is not None:
        data["model"] = asdict(model_spec)
    return data


class QueueLogHandler(logging.Handler):
    """把 ``jiuwensymbiosis`` 的日志记录塞进事件队列,并留一段尾缓冲供失败诊断。

    直接持有队列(而非引擎)以免跨对象访问受保护成员。
    """

    def __init__(self, events: queue.Queue, level: int = logging.INFO) -> None:
        """绑定事件队列;自带日志尾环形缓冲(默认 400 行)。"""
        super().__init__(level)
        self._events = events
        self._buffer: deque[str] = deque(maxlen=400)

    def emit(self, record: logging.LogRecord) -> None:
        """把一条日志转成 dict 入队并留档到缓冲(日志绝不因界面而抛异常)。"""
        try:
            msg = record.getMessage()
            if record.exc_info:
                # 带上 traceback,否则 GUI 的 log_tail / 诊断只看得到消息、看不到堆栈,
                # 异常就会退化成 KeyError('object') 这种"意义不明"的裸信息。
                msg = f"{msg}\n{''.join(traceback.format_exception(*record.exc_info)).rstrip()}"
            self._buffer.append(f"{record.levelname} {record.name}: {msg}")
            self._events.put(("log", {"level": record.levelname, "name": record.name, "msg": msg}))
        except Exception:  # 日志 handler 内不能再走日志系统(会递归),交给 logging 内建的错误处理
            self.handleError(record)

    def log_tail(self) -> str:
        """返回最近若干条日志(拼成文本),供 ``diagnose`` 精确判断失败原因。"""
        return "\n".join(self._buffer)


class RunEngine:
    """Per-client workbench adapter; Runtime owns task execution and cleanup."""

    def __init__(
        self,
        task: TaskDef,
        config_data: dict[str, Any],
        *,
        workspace=None,
        body_key: str,
        config_source=None,
        host=None,
        runtime=None,
        model_spec: ModelSpec | None = None,
        outcome: Mapping[str, object] | None = None,
    ):
        self._model_spec = copy.deepcopy(model_spec)
        self._outcome = outcome
        self._task = task
        self._body_key = body_key
        self._config = ConfigModel.from_dict(copy.deepcopy(config_data))
        self._workspace = workspace or default_workspace()
        self._source = Path(config_source) if config_source else get_body(body_key).config_path()
        self._host = host or AppHost()
        self._runtime = runtime or self._host.runtime(self._workspace)
        self._job_id = None
        self._started = False
        self._start_failure = None
        self._binding = None
        self._query = ""
        self._request_id = uuid.uuid4().hex
        self._return_operation = None
        self.reset_subscription()

    @property
    def body_key(self):
        return self._body_key

    @property
    def config_source(self):
        return self._source.expanduser().resolve()

    @property
    def task_key(self):
        return str(self._task.key)

    @property
    def job_id(self):
        return self._job_id

    def subscribe(self):
        """Another page gets its own cursor for the same accepted job."""
        subscriber: RunEngine = copy.copy(self)
        subscriber.reset_subscription()
        return subscriber

    def reset_subscription(self) -> None:
        """Give this (copied) engine a fresh cursor and queue for a new page."""
        self._cursor = 0
        self._finished = False
        self._pending_result = None
        self._local_events: queue.Queue = queue.Queue()
        if self._start_failure is not None:
            self._local_events.put(("run_finished", self._start_failure))

    def rerun_with(
        self, config_data: dict[str, Any], *, config_source: str | Path, model_spec: ModelSpec | None = None
    ) -> RunEngine:
        """重跑时一起替换配置及其来源，保持相对路径的解析基准一致。"""
        return RunEngine(
            self._task,
            copy.deepcopy(config_data),
            workspace=self._workspace,
            body_key=self._body_key,
            config_source=config_source,
            host=self._host,
            runtime=self._runtime,
            model_spec=model_spec,
            outcome=self._outcome,
        )

    def prepare(self):
        """Freeze the run's binding, which touches no hardware; whether it could (a failure is reported on start).

        A caller prepares before it takes the hardware, so a configuration that cannot run ends nothing.
        """
        if self._binding is None and self._start_failure is None:
            try:
                self._config.validate_agent()
                prompt = self._config.get("env.cfg.prompt")
                query = self._task.default_query if prompt in (None, "") else prompt
                if not isinstance(query, str) or not query.strip():
                    raise ValueError("请填写非空的文本任务指令。")
                self._query = query
                if self._outcome is not None:
                    self._outcome = outcome_data(parse_outcome(self._outcome))
                self._runtime.check_new_task()
                self._binding = self._runtime.prepare_binding(self._source, config_snapshot=self._real_session_config())
            except Exception as exc:
                self._start_failure = {"ok": False, "error": failure_reason(exc)}
        return self._start_failure is None

    def start(self):
        if self._started:
            return
        self._started = True
        if not self.prepare():
            self._local_events.put(("run_finished", self._start_failure))
            return
        try:
            options = {"outcome": copy.deepcopy(self._outcome)} if self._outcome is not None else {}
            job = self._runtime.submit_task(self._binding.binding_id, self._request_id, self._query, **options)
            self._job_id = job["job_id"]
        except Exception as exc:
            self._start_failure = {"ok": False, "error": failure_reason(exc)}
            self._local_events.put(("run_finished", self._start_failure))

    def request_stop(self):
        if self._job_id:
            self._runtime.cancel(self._job_id)

    def is_running(self):
        if self._return_operation and self._return_operation.is_running():
            return True
        return self._job_id is not None and not self._runtime.get_job(self._job_id).get("cleanup", {}).get(
            "released", False
        )

    def join(self, timeout=None):
        if self._job_id:
            self._runtime.wait_for_job(self._job_id, timeout)
        if self._return_operation:
            self._return_operation.join(timeout)

    def _real_session_config(self):
        return execution_config(
            self._config.data,
            body_key=self._body_key,
            model_spec=self._model_spec,
            disable_vision=bool(self._config.get("gui.disable_vision")),
        )

    def return_refusal(self, joints):
        """Why ``joints`` cannot be returned to now, in the operator's words; ``None`` when it can.

        The target must be the start pose this engine's run observed, with the run's own binding. A caller
        asks before taking the hardware; :meth:`start_return_to` asks again.
        """
        if self.is_running():
            return "运行或回位还没结束，结束后再回位。"
        if self._job_id is None:
            return "这次运行没有开始，没有可回到的起始姿态；重新运行一次即可。"
        pose = self._runtime.get_job(self._job_id).get("start_pose")
        if not pose or pose["binding_id"] != self._binding.binding_id or list(joints) != pose["joints"]:
            return "记下的起始姿态与上次运行对不上了，重新运行一次即可。"
        return None

    def start_return_to(self, joints):
        """Return to ``joints`` under a maintenance lease; ``ValueError`` (the refusal) when it cannot."""
        refusal = self.return_refusal(joints)
        if refusal is not None:
            raise ValueError(refusal)
        binding = self._binding.without_sidecars()
        self._return_operation = self._host.return_to(
            self._runtime, binding, joints, lambda kind, data: self._local_events.put((kind, data))
        )

    def drain(self):
        output = []
        while True:
            try:
                output.append(self._local_events.get_nowait())
            except queue.Empty:
                break
        if self._job_id is None or self._finished:
            return output
        batch = self._runtime.read_events(self._job_id, self._cursor, limit=_EVENT_PAGE_SIZE)
        self._cursor = batch["next_seq"]
        blocked = False
        if batch["gap"]:
            snapshot = self._runtime.get_job(self._job_id)
            output.append(
                ("log", {"level": "WARNING", "name": "runtime", "msg": "较早事件已超出保留窗口；当前任务状态已保留。"})
            )
            if snapshot.get("start_pose"):
                output.append(("start_pose", {**snapshot["start_pose"], "body": self._body_key}))
            if snapshot.get("cleanup", {}).get("released"):
                self._pending_result = snapshot.get("result")
            elif snapshot.get("phase") == "blocked":
                blocked = True
        for event in batch["events"]:
            kind, data = event["kind"], event["data"]
            if kind == "run_started":
                data = {**data, "task": self._task.display_name, "body": self._body_key}
                output.append(("narration", "等待云侧服务响应中…"))
            elif kind in {"step_started", "step_finished"}:
                data = {**data, "label": humanize.friendly_label(data.get("tool", ""), data.get("params", {}))}
                if kind == "step_started":
                    output.append(("narration", humanize.narration(data.get("tool", ""), data.get("params", {}))))
            elif kind in {"frame", "step_frame"}:
                reference = data if kind == "frame" else data.get("artifact")
                try:
                    uri = imaging.to_data_uri(decode_frame(self._runtime.read_artifact(reference)))
                except (OSError, ValueError) as exc:
                    logger.debug("preview unavailable: %s", exc)
                    continue
                data = uri if kind == "frame" else {"index": data.get("index"), "uri": uri}
            elif kind == "start_pose":
                data = {**data, "body": self._body_key}
            elif kind == "blocked":
                blocked = True
            elif kind == "run_finished":
                self._pending_result = data
                continue
            output.append((kind, data))
        # Only a short page confirms the end of the stream. Publish once, after
        # any remaining events, even if a snapshot already supplied the result.
        if self._pending_result is not None:
            if len(batch["events"]) < _EVENT_PAGE_SIZE:
                self._finished = True
                output.append(("run_finished", self._pending_result))
                self._pending_result = None
        elif blocked:
            output.append(("narration", "硬件收尾尚未确认；资源继续占用，请检查原始日志。"))
        return output
