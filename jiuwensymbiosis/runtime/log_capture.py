# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Log capture shared by Runtime hosts: credentials redacted, records published, a bounded tail kept.

The runtime worker publishes captured records as job events; the workbench conversation
publishes them to its page. Both must redact the configured credentials the same way and
keep the same tail for failure diagnosis, so the capture lives here once.
"""

from __future__ import annotations

import logging
import math
import traceback
from collections import deque
from collections.abc import Callable
from typing import Any

__all__ = ["LogCapture", "Sanitizer"]

_PRIVATE_KEYS = {"api_key", "password", "secret", "token", "access_token", "authorization"}


class Sanitizer:
    """Bounded JSON facts with configured credentials removed before persistence."""

    def __init__(self, config):
        self.secrets = set()

        def collect(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if str(key).lower() in _PRIVATE_KEYS and isinstance(item, str) and item:
                        self.secrets.add(item)
                    else:
                        collect(item)
            elif isinstance(value, list):
                for item in value:
                    collect(item)

        collect(config)

    def __call__(self, value, depth=0):
        if depth > 12:
            return "[depth limit]"
        if isinstance(value, dict):
            return {
                str(k): "[redacted]" if str(k).lower() in _PRIVATE_KEYS else self(v, depth + 1)
                for k, v in list(value.items())[:1000]
            }
        if isinstance(value, (list, tuple)):
            return [self(v, depth + 1) for v in value[:1000]]
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float) and math.isfinite(value):
            return value
        text = value if isinstance(value, str) else repr(value)
        # Longest first: a secret that contains a shorter one must not be left half redacted.
        for secret in sorted(self.secrets, key=len, reverse=True):
            text = text.replace(secret, "[redacted]")
        return text[:16000]


class LogCapture(logging.Handler):
    """Capture records for one host: sanitize each, publish it, and keep a bounded text tail.

    ``publish`` receives ``{"level", "name", "msg"}`` after sanitizing. A failure while capturing
    goes to :meth:`logging.Handler.handleError` (a traceback on stderr, the standard handler
    contract) and never re-enters logging, which would recurse.
    """

    def __init__(
        self,
        publish: Callable[[dict[str, Any]], None],
        sanitize: Sanitizer,
        *,
        level: int = logging.INFO,
        tail_lines: int = 400,
    ) -> None:
        super().__init__(level)
        self._publish = publish
        self._sanitize = sanitize
        self.tail: deque[str] = deque(maxlen=tail_lines)
        self._accepting = True

    def emit(self, record: logging.LogRecord) -> None:
        if not self._accepting:
            return
        try:
            message = record.getMessage()
            if record.exc_info:
                message += "\n" + "".join(traceback.format_exception(*record.exc_info)).rstrip()
            data = self._sanitize({"level": record.levelname, "name": record.name, "msg": message})
            self.tail.append(f"{data['level']} {data['name']}: {data['msg']}")
            self._publish(data)
        except Exception:  # reported by the standard handler path, never through logging itself
            self.handleError(record)

    def log_tail(self) -> str:
        """Recent records as text, for failure diagnosis."""
        return "\n".join(self.tail)

    def close(self) -> None:
        # A logging call may already hold a reference when its logger detaches us.
        # Serialize with emit() and reject that late call after close.
        self.acquire()
        try:
            self._accepting = False
        finally:
            self.release()
        super().close()
