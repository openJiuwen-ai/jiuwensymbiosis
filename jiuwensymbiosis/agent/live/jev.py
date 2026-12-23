# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Client of an OpenJev-style ``/v1/systemone`` decision server.

One keep-alive connection (``HttpServiceClient``), typed ``choice`` / ``noul`` answers and an
idle heartbeat. A systemone request occupies the server's slots exclusively, so nothing that
generates text may share this server with the live critical path (design §2), and requests
are sent one at a time. Ending the run (``CancelToken``) cancels the request in flight.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.errors import InferenceServiceError
from jiuwensymbiosis.utils.logging import get_logger
from jiuwensymbiosis.utils.service_http import HttpEndpointConfig, HttpServiceClient

logger = get_logger(__name__)

__all__ = ["JevClient"]


class JevClient:
    """Typed systemone calls; thread-safe (concurrent callers wait their turn)."""

    def __init__(
        self,
        url: str,
        model: str,
        *,
        timeout_s: float = 2.0,
        cancel_token: CancelToken | None = None,
        transport: Any = None,
    ) -> None:
        """``transport`` is an httpx async transport for ``HttpServiceClient`` (tests); None is the network."""
        # A loopback service: HttpServiceClient never routes it through a host proxy.
        self._http = HttpServiceClient(
            HttpEndpointConfig(url=url, request_timeout_s=timeout_s),
            service="decision",
            cancel_token=cancel_token,
            transport=transport,
        )
        self._model = model
        self._lock = threading.Lock()
        # HttpServiceClient refuses a second request in flight as busy; the server serves one at a time anyway.
        self._send = threading.Lock()
        self._in_flight = 0
        self._last_request = 0.0

    def choice(self, state: str, instructions: str, criteria: dict[str, str]) -> tuple[str, dict[str, float]]:
        """Pick one option; returns ``(choice, probabilities)``."""
        answer = self._ask(state, {"type": "choice", "instructions": instructions, "criteria": criteria})
        probabilities = {str(k): float(v) for k, v in (answer.get("probabilities") or {}).items()}
        choice = str(answer.get("choice", ""))
        if choice not in criteria:
            raise InferenceServiceError(
                f"decision server chose an unknown option {choice!r}",
                code="inference_protocol_error",
                service="decision",
            )
        return choice, probabilities

    def noul(self, state: str, instructions: str) -> float:
        """Probability that the yes/no statement holds."""
        return float(self._ask(state, {"type": "noul", "instructions": instructions}).get("noul", 0.0))

    def ping(self, idle_s: float) -> None:
        """Keep the server warm; skipped while a real request is in flight or one ran recently."""
        with self._lock:
            if self._in_flight or time.monotonic() - self._last_request < idle_s:
                return
        try:
            self._ask("ping", {"type": "noul", "instructions": "Is this a ping?"})
        except (InferenceServiceError, RunCancelled) as exc:  # the run ending leaves nothing to keep warm
            logger.debug("[live] decision heartbeat failed: %s: %s", type(exc).__name__, exc)

    def close(self) -> None:
        self._http.close()

    def _ask(self, state: str, question: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._in_flight += 1
        try:
            with self._send:
                data = self._http.request_json(
                    "POST", "/v1/systemone", {"model": self._model, "state": state, "questions": {"q": question}}
                )
            try:
                return dict(data["answers"]["q"])
            except (KeyError, TypeError, ValueError) as exc:
                raise InferenceServiceError(
                    "decision server returned an unexpected body", code="inference_protocol_error", service="decision"
                ) from exc
        finally:
            with self._lock:
                self._in_flight -= 1
                self._last_request = time.monotonic()
