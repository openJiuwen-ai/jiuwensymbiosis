# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""CloudModel: the provider's reason reaches the operator; request fields are the configured ones."""

from __future__ import annotations

import json
import threading

import httpx
import pytest

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.live import CloudModel
from jiuwensymbiosis.errors import InferenceServiceError

_BUSY = {
    "error": {
        "message": "Service is too busy. We advise users to temporarily switch to alternative LLM API "
        "service providers.",
        "type": "service_unavailable_error",
    }
}


def _cloud(handler):
    cloud = CloudModel(api_base="https://cloud.test", api_key="secret-key", model_name="m", timeout_s=1.0)
    cloud._client = httpx.Client(transport=httpx.MockTransport(handler))
    return cloud


def test_an_overloaded_provider_is_reported_with_its_own_reason_and_as_retryable():
    with pytest.raises(InferenceServiceError) as err:
        _cloud(lambda req: httpx.Response(503, json=_BUSY)).complete("hi")
    assert str(err.value).startswith("cloud model HTTP 503: Service is too busy.")
    assert err.value.retryable and err.value.code == "inference_unavailable"
    assert "secret-key" not in str(err.value)


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(401, json={"error": {"message": "Authentication Fails"}}), "Authentication Fails"),
        (httpx.Response(502, text="<html>\n Bad   Gateway </html>"), "<html> Bad Gateway </html>"),
    ],
)
def test_a_non_json_or_client_error_body_still_explains_itself(response, reason):
    with pytest.raises(InferenceServiceError) as err:
        _cloud(lambda req: response).complete("hi")
    assert str(err.value).endswith(reason)
    assert err.value.retryable is (response.status_code >= 500)


def test_provider_specific_request_fields_are_sent_only_when_configured():
    from jiuwensymbiosis.agent.live import LiveConfig

    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    for extra in (LiveConfig().cloud_request_extra, {"thinking": {"type": "disabled"}}):
        cloud = CloudModel(
            api_base="https://cloud.test", api_key="k", model_name="m", timeout_s=1.0, request_extra=extra
        )
        cloud._client = httpx.Client(transport=httpx.MockTransport(handler))
        assert cloud.complete("hi") == "ok"
    assert set(bodies[0]) == {"model", "messages", "temperature", "max_tokens"}
    assert bodies[1]["thinking"] == {"type": "disabled"}


class _SocketLike(httpx.BaseTransport):
    """Holds a request until the client is closed, then fails it as a closed connection does."""

    def __init__(self) -> None:
        self.entered, self.closed = threading.Event(), threading.Event()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.entered.set()
        self.closed.wait(10.0)
        raise httpx.ReadError("connection closed", request=request)

    def close(self) -> None:
        self.closed.set()


def test_ending_the_run_cancels_a_cloud_request_in_flight():
    token, transport, outcomes = CancelToken(), _SocketLike(), []
    cloud = CloudModel(api_base="https://cloud.test", api_key="k", model_name="m", timeout_s=30.0, cancel_token=token)
    cloud._client = httpx.Client(transport=transport)

    def ask():
        try:
            outcomes.append(cloud.complete("hi"))
        except Exception as exc:  # the outcome under test
            outcomes.append(exc)

    thread = threading.Thread(target=ask, daemon=True)
    thread.start()
    try:
        assert transport.entered.wait(2)
        token.set()
        thread.join(1.0)
        # The run's end, not a cloud failure; and the request was closed at its source, not left running.
        assert not thread.is_alive() and isinstance(outcomes[0], RunCancelled)
        assert token.wait_for_idle(1.0)
    finally:
        transport.closed.set()
