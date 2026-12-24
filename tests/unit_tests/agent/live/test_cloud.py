# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""CloudModel: the provider's reason reaches the operator; request fields are the configured ones."""

from __future__ import annotations

import json
import threading

import httpx
import pytest

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.config import NO_AUTH_PLACEHOLDER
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


@pytest.mark.parametrize(
    ("base", "credential", "expected_path", "expected_auth"),
    [
        ("https://cloud.test", "runtime-token", b"/chat/completions", "Bearer runtime-token"),
        ("https://cloud.test/gateway/v1", "", b"/gateway/v1/chat/completions", None),
        ("https://cloud.test/v1/?api-version=1", NO_AUTH_PLACEHOLDER, b"/v1/chat/completions?api-version=1", None),
    ],
)
def test_request_preserves_the_endpoint_path_and_uses_only_configured_credentials(
    base,
    credential,
    expected_path,
    expected_auth,
):
    def handler(request):
        assert request.url.raw_path == expected_path
        assert request.headers.get("Authorization") == expected_auth
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    cloud = CloudModel(api_base=base, api_key=credential, model_name="m", timeout_s=1.0)
    cloud.close()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        cloud._client = client
        assert cloud.complete("hi") == "ok"


def test_inventory_and_review_requests_use_separate_timeouts(monkeypatch):
    read_timeouts = []

    def handler(request):
        read_timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client_factory = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **options: client_factory(transport=httpx.MockTransport(handler), **options)
    )
    cloud = CloudModel(
        api_base="https://cloud.test",
        api_key="",
        model_name="m",
        timeout_s=8.0,
        image_timeout_s=3.0,
    )
    try:
        assert cloud.complete("review") == "ok"
        assert cloud.complete("inventory", image_uri="data:image/jpeg;base64,abc") == "ok"
    finally:
        cloud.close()
    assert read_timeouts == [8.0, 3.0]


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
