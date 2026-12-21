# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The host-owned conversation as pages see it, without a thread or hardware."""

from __future__ import annotations

from typing import Any


class HostChat:
    """A conversation that is connecting, idle, mid-turn, stopping or ended, as a test sets it.

    ``shutdown(wait=True)`` lets go at once unless ``holds_on`` is set; every stop request is
    recorded in ``shutdowns`` (``False`` for a request that does not wait).
    """

    def __init__(self, *, turn_active: bool = False, running: bool = True) -> None:
        self.running = running
        self.turn_active = turn_active
        self.ready = True
        self.stopping = False
        self.released = True
        self.holds_on = False
        self.viewer: Any = None
        self.operation_id: str | None = None
        self.outcome: dict[str, Any] | None = None
        self.shutdowns: list[bool] = []
        self.asked: list[str] = []

    def is_running(self) -> bool:
        return self.running

    def is_turn_active(self) -> bool:
        return self.turn_active

    def is_ready(self) -> bool:
        return self.running and self.ready and not self.stopping

    def is_stopping(self) -> bool:
        return self.stopping

    def accepts_text(self) -> bool:
        return self.is_ready() and not self.turn_active

    def can_dispose(self) -> bool:
        return not self.running and self.released

    def shutdown(self, *, wait: bool = True) -> bool:
        self.shutdowns.append(wait)
        self.stopping = True
        if wait and not self.holds_on:
            self.end()
        return self.can_dispose()

    def request_stop(self) -> None:
        self.shutdowns.append(False)
        self.stopping = True

    def stop(self) -> None:
        self.request_stop()

    def join(self, timeout: float | None = None) -> None:
        del timeout

    def end(self, *, ok: bool = True) -> None:
        """The worker has finished: it no longer runs, and ``outcome`` says how it ended."""
        self.running = False
        self.outcome = {"ok": ok} if self.released else {"ok": False, "cleanup_blocked": True}

    def ask(self, text: str) -> Any:
        from jiuwensymbiosis_gui.workbench.chat_engine import Asked

        self.asked.append(text)
        return Asked(True)

    @staticmethod
    def drain() -> list:
        return []
