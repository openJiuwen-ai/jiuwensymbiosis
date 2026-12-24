# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Host the live dialog under the workbench conversation's Runtime lease."""

from __future__ import annotations

from typing import Any

from jiuwensymbiosis.agent.config import RobotAgentConfig
from jiuwensymbiosis.agent.live import LiveConfig, LiveDialog
from jiuwensymbiosis.utils.logging import get_logger
from jiuwensymbiosis_gui.workbench import imaging
from jiuwensymbiosis_gui.workbench.chat_engine import Asked, ChatEngine
from jiuwensymbiosis_gui.workbench.humanize import friendly_label

logger = get_logger(__name__)


class LiveChatEngine(ChatEngine):
    """Accept new sentences during motion, using the same ownership and cleanup as stepagent chat."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._live_config = LiveConfig.from_dict(self._config_data.get("live"))
        self._dialog: LiveDialog | None = None

    def ask(self, text: str) -> Asked:
        if not text.strip():
            return Asked(False)
        with self._accept_lock:
            reason = self._refusal()
            if reason is not None or self._dialog is None:
                return Asked(False, reason or "实时对话正在连接")
            self._dialog.submit(text.strip())
            return Asked(True)

    def is_turn_active(self) -> bool:
        dialog = self._dialog
        return dialog is not None and dialog.busy

    def _serve(self, session: Any, agent_cfg: RobotAgentConfig) -> None:
        model = agent_cfg.model_spec
        if model is None:
            raise ValueError("实时指令需要一个支持图像输入的对话模型")
        dialog = LiveDialog(session, self._live_config, model, emit=self._emit_live, token=self._cancel)
        with self._accept_lock:
            self._dialog = dialog

        def ready() -> None:
            with self._accept_lock:
                self._cancel.raise_if_set()
                self._ready = True
                self.events.put(("chat_ready", {"body": self.body_key, "live": True}))

        try:
            dialog.run(on_ready=ready)
        finally:
            with self._accept_lock:
                self._ready = False
                self._dialog = None

    def _emit_live(self, tag: str, payload: Any) -> None:
        if self._cancel.is_set() and tag != "step_finished":
            return
        if tag == "frame":
            try:
                uri = imaging.to_data_uri(payload)
            except (OSError, TypeError, ValueError) as exc:
                logger.debug("实时对话预览编码失败: %s", exc)
                return
            if not self._cancel.is_set():
                self.events.put((tag, uri))
            return
        if tag in ("step_started", "step_finished"):
            payload = {
                **payload,
                "live": True,
                "label": friendly_label(payload.get("tool", ""), payload.get("params", {})),
            }
        self.events.put((tag, self._sanitize(payload)))
