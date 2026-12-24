# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""OpenAI-compatible cloud model client for the live mode's background work.

Scene inventory (image in, JSON out) and the full-target-set review run here, off the
local decision GPU, so they never block the critical path. Built from the conversation's
``ModelSpec``; the API key is read at runtime and never logged.

``HttpServiceClient`` does not fit here: it sends no credentials and never exposes a failed
response's body, while this provider needs its key and its reason. Ending the run cancels a
request the way the planner's chat call does: the client is closed under the request and the
caller stops waiting (``cancellable_call``).
"""

from __future__ import annotations

import base64
import io
import posixpath
from functools import partial
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit, urlunsplit

import numpy as np

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled, cancellable_call
from jiuwensymbiosis.agent.config import NO_AUTH_PLACEHOLDER
from jiuwensymbiosis.errors import InferenceServiceError

if TYPE_CHECKING:
    import httpx

__all__ = ["CloudModel", "jpeg_data_uri"]


def jpeg_data_uri(rgb: np.ndarray, quality: int = 90) -> str:
    """Encode an RGB uint8 frame as a JPEG data URI."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class CloudModel:
    """One keep-alive chat-completions client (TLS set-up dominated our first latency numbers)."""

    def __init__(
        self,
        *,
        api_base: str,
        api_key: str,
        model_name: str,
        timeout_s: float,
        image_timeout_s: float | None = None,
        verify_ssl: bool = True,
        request_extra: dict[str, Any] | None = None,
        cancel_token: CancelToken | None = None,
    ) -> None:
        """``cancel_token``: the run's token; once it is set, a request in flight is abandoned (``RunCancelled``)."""
        import httpx  # the [remote] extra, as for every HTTP client

        endpoint = urlsplit(api_base)
        path = posixpath.join(endpoint.path.rstrip("/"), "chat/completions")
        self._url = urlunsplit((endpoint.scheme, endpoint.netloc, path, endpoint.query, endpoint.fragment))
        self._headers: dict[str, str] = {}
        if api_key and api_key != NO_AUTH_PLACEHOLDER:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._model = model_name
        self._extra = dict(request_extra or {})
        self._client = httpx.Client(timeout=timeout_s, verify=verify_ssl)
        self._image_timeout_s = image_timeout_s
        self._token = cancel_token

    def complete(self, prompt: str, *, image_uri: str | None = None, max_tokens: int = 600) -> str:
        """One reply's text; raises ``InferenceServiceError`` on transport or protocol failure."""
        import httpx

        content: Any = prompt
        if image_uri is not None:
            content = [{"type": "image_url", "image_url": {"url": image_uri}}, {"type": "text", "text": prompt}]
        body = {
            "model": self._model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": max_tokens,
            **self._extra,
        }
        try:
            timeout = self._image_timeout_s if image_uri is not None else None
            response = self._post(body, timeout_s=timeout)
        except httpx.HTTPError as exc:
            raise InferenceServiceError(f"cloud model unreachable: {type(exc).__name__}", service="cloud") from exc
        if response.status_code != 200:
            # The provider's own reason ("Service is too busy", "Insufficient Balance", …) is
            # what tells an overloaded service from a bad key; the status code alone does not.
            reason = _error_reason(response)
            raise InferenceServiceError(
                f"cloud model HTTP {response.status_code}" + (f": {reason}" if reason else ""),
                service="cloud",
                retryable=response.status_code == 429 or response.status_code >= 500,
            )
        try:
            choice = response.json()["choices"][0]
            text = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise InferenceServiceError(
                "cloud model returned an unexpected body", code="inference_protocol_error", service="cloud"
            ) from exc
        if not text and choice.get("finish_reason") == "length":
            raise InferenceServiceError(
                "cloud model ran out of tokens before answering", code="inference_truncated", service="cloud"
            )
        return str(text)

    def close(self) -> None:
        self._client.close()

    def _post(self, body: dict[str, Any], *, timeout_s: float | None = None) -> httpx.Response:
        """POST ``body``; with a token, its cancel closes the client and ends the wait at once."""
        post = partial(self._client.post, self._url, headers=self._headers, json=body)
        if timeout_s is not None:
            post = partial(post, timeout=timeout_s)
        token = self._token
        if token is None:
            return post()
        token.raise_if_set()
        unregister = token.on_cancel(self._client.close)
        try:
            return cast("httpx.Response", cancellable_call(post, token))
        except RunCancelled:
            raise
        except Exception:
            token.raise_if_set()  # a failure of the client the cancel closed is the cancel
            raise
        finally:
            unregister()


_MAX_REASON = 200


def _error_reason(response: httpx.Response) -> str:
    """The provider's error message (OpenAI-style ``error.message``), else the body's start."""
    try:
        error = response.json().get("error")
        message = error.get("message") if isinstance(error, dict) else error
    except (ValueError, AttributeError):
        message = response.text
    text = " ".join(str(message or "").split())
    return text if len(text) <= _MAX_REASON else text[:_MAX_REASON] + "…"
