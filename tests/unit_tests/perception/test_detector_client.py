# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Detector deployment, service lifecycle and inference protocol."""

from __future__ import annotations

import base64
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.errors import DetectorStartError, InferenceServiceError
from jiuwensymbiosis.perception import detector_client
from jiuwensymbiosis.perception.config import DetectorConfig, DetectorServerConfig, parse_detector_config
from jiuwensymbiosis.perception.detector_client import (
    _encode_image,
    create_detector_client,
    decode_mask_png,
    encode_mask_png,
    init_detector,
)
from jiuwensymbiosis.perception.detector_sidecar import _port_open, detector_subprocess


def _segment_response(payload, detections):
    return {
        "schema_version": 1,
        "request_id": payload["request_id"],
        "result": {"frame_id": payload["frame_id"], "width": 10, "height": 10, "detections": detections},
    }


def test_png_preserves_binary_mask():
    mask = np.zeros((10, 12), dtype=bool)
    mask[2:7, 4:10] = True
    assert np.array_equal(decode_mask_png(encode_mask_png(mask), width=12, height=10), mask)


def test_required_backend_remains_lazy_for_maintenance_but_blocks_inference(monkeypatch):
    config = parse_detector_config({"detector": {"mode": "remote", "endpoint": {"url": "http://vision"}}})
    client = create_detector_client(config, required_backend="gdino_sam2")
    health = Mock(return_value={"backend": "gdino"})
    monkeypatch.setattr(client, "readiness", health)
    client.open(lazy=True)
    health.assert_not_called()
    try:
        with pytest.raises(InferenceServiceError) as exc:
            client(np.zeros((10, 10, 3), dtype=np.uint8), "chair")
        assert exc.value.code == "inference_backend_mismatch"
        health.assert_called_once()
    finally:
        client.close()


def test_empty_detection_and_service_failure_are_distinct():
    def response(method, path, payload, **kwargs):
        assert path == "/v1/segment"
        return _segment_response(payload, [])

    with init_detector() as client:
        client._http.request_json = Mock(side_effect=response)
        assert client(np.zeros((10, 10, 3), dtype=np.uint8), "box") == []
        client._http.request_json.side_effect = InferenceServiceError("unreachable")
        with pytest.raises(InferenceServiceError):
            client(np.zeros((10, 10, 3), dtype=np.uint8), "box")


@pytest.mark.parametrize("mode", ["init_detector", "local", "remote"])
def test_default_frame_age_does_not_shorten_request_timeout(monkeypatch, mode):
    if mode == "init_detector":
        client = init_detector(timeout_s=30)
    else:
        raw = {"mode": mode}
        if mode == "remote":
            raw["endpoint"] = {"url": "http://vision", "request_timeout_s": 30}
        client = create_detector_client(parse_detector_config({"detector": raw}))
    now = [100.0]
    monkeypatch.setattr(detector_client, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def response(method, path, payload, **kwargs):
        assert kwargs["timeout_s"] == 30
        now[0] += 12  # Healthy slow inference, within the original request timeout.
        assert path == "/v1/segment"
        return _segment_response(payload, [])

    client._http.request_json = response
    try:
        for prompt in ("table", "box"):
            assert client(np.zeros((10, 10, 3), dtype=np.uint8), prompt, captured_monotonic_s=100) == []
    finally:
        client.close()


def test_explicit_frame_age_caps_request_and_rejects_late_result(monkeypatch):
    client = init_detector(timeout_s=30, max_frame_age_s=10)
    now = [100.0]
    monkeypatch.setattr(detector_client, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def response(method, path, payload, **kwargs):
        assert kwargs["timeout_s"] == 10
        now[0] += 12
        return _segment_response(payload, [])

    client._http.request_json = response
    try:
        with pytest.raises(InferenceServiceError) as exc:
            client(np.zeros((10, 10, 3), dtype=np.uint8), "box")
        assert exc.value.code == "inference_result_stale"
    finally:
        client.close()


def test_disabled_frame_age_still_checks_cancellation_after_response():
    client = init_detector()
    token = CancelToken()
    client.bind_cancel_token(token)

    def response(method, path, payload, **kwargs):
        token.set()
        return _segment_response(payload, [])

    client._http.request_json = response
    try:
        with pytest.raises(RunCancelled):
            client(np.zeros((10, 10, 3), dtype=np.uint8), "box")
    finally:
        client.close()


def test_v1_matches_frame_and_returns_mask():
    client = create_detector_client(
        parse_detector_config({"detector": {"mode": "remote", "endpoint": {"url": "http://vision"}}})
    )
    mask = np.ones((10, 10), dtype=bool)

    def response(method, path, payload, **kwargs):
        assert path == "/v1/segment"
        return _segment_response(
            payload, [{"mask": encode_mask_png(mask), "box": [0, 0, 10, 10], "score": 0.8, "label": "box"}]
        )

    client._http.request_json = response
    assert np.array_equal(client(np.zeros((10, 10, 3), dtype=np.uint8), "box")[0]["mask"], mask)
    client.close()


@pytest.mark.parametrize("bad", ["frame", "mask", "box", "score", "box_overflow", "score_overflow", "request", "count"])
def test_v1_rejects_malformed_results(bad):
    client = create_detector_client(
        parse_detector_config({"detector": {"mode": "remote", "endpoint": {"url": "http://vision"}}})
    )

    def response(method, path, payload, **kwargs):
        item = {
            "mask": encode_mask_png(np.ones((10, 10), dtype=bool)),
            "box": [0, 0, 10, 10],
            "score": 0.9,
            "label": "box",
        }
        result = {"frame_id": payload["frame_id"], "width": 10, "height": 10, "detections": [item]}
        if bad == "frame":
            result["frame_id"] = "other"
        if bad == "mask":
            item["mask"] = encode_mask_png(np.ones((1, 1), dtype=bool))
        if bad == "box":
            item["box"][2] = 11
        if bad == "score":
            item["score"] = float("nan")
        if bad == "score_overflow":
            item["score"] = 10**400
        if bad == "box_overflow":
            item["box"][2] = 10**400
        if bad == "count":
            result["detections"] = [item] * 33
        return {
            "schema_version": 1,
            "request_id": "other" if bad == "request" else payload["request_id"],
            "result": result,
        }

    client._http.request_json = response
    with pytest.raises(InferenceServiceError) as exc:
        client(np.zeros((10, 10, 3), dtype=np.uint8), "box")
    assert exc.value.code == "inference_protocol_error"
    client.close()


def test_disabled_and_stale_do_not_issue_requests():
    with pytest.raises(InferenceServiceError):
        create_detector_client(DetectorConfig())(np.zeros((1, 1, 3), dtype=np.uint8), "box")
    client = init_detector(max_frame_age_s=10)
    client._http.request_json = Mock()
    with pytest.raises(InferenceServiceError) as exc:
        client(np.zeros((1, 1, 3), dtype=np.uint8), "box", captured_monotonic_s=time.monotonic() - 20)
    assert exc.value.code == "inference_result_stale"
    client._http.request_json.assert_not_called()
    client.close()


def test_encode_float_image():
    assert base64.b64decode(_encode_image(np.full((10, 10, 3), 128.0)))


def test_missing_detector_is_disabled(monkeypatch):
    monkeypatch.setenv("GDINO_MODEL_ID", "env-gdino")
    monkeypatch.setenv("SAM2_MODEL_ID", "env-sam2")
    config = parse_detector_config({"api_servers": []})
    assert config.mode == "disabled"
    assert config.url is None and config.local is None


def test_legacy_local_detector_prefers_model_environment(monkeypatch):
    monkeypatch.setenv("GDINO_MODEL_ID", "env-gdino")
    monkeypatch.setenv("SAM2_MODEL_ID", "env-sam2")
    server = {"_target_": "gdino", "gdino_model_id": "config-gdino", "sam2_model_id": "config-sam2"}
    config = parse_detector_config({"api_servers": [server]})
    assert config.mode == "local"
    assert config.gdino_model_id == "env-gdino"
    assert config.sam2_model_id == "env-sam2"


@pytest.mark.parametrize("mode", ["local", "remote"])
@pytest.mark.parametrize(
    "settings,expected", [({}, None), ({"max_frame_age_s": None}, None), ({"max_frame_age_s": 10}, 10)]
)
def test_frame_age_limit_is_optional(mode, settings, expected):
    raw = {"mode": mode, **settings}
    if mode == "remote":
        raw["endpoint"] = {"url": "http://vision"}
    assert parse_detector_config({"detector": raw}).max_frame_age_s == expected


@pytest.mark.parametrize("spawn", [False, True])
def test_legacy_frame_age_limit_defaults_off_and_can_be_selected(spawn):
    raw = {"_target_": "gdino", "spawn": spawn}
    assert parse_detector_config({"api_servers": [raw]}).max_frame_age_s is None
    assert DetectorServerConfig(spawn=spawn).max_frame_age_s is None
    assert parse_detector_config({"api_servers": [{**raw, "max_frame_age_s": 10}]}).max_frame_age_s == 10
    assert DetectorServerConfig(spawn=spawn, max_frame_age_s=10).max_frame_age_s == 10


def test_remote_ignores_local_model_environment(monkeypatch):
    monkeypatch.setenv("GDINO_MODEL_ID", "/missing/local/model")
    config = parse_detector_config({"detector": {"mode": "remote", "endpoint": {"url": "http://gpu:8114"}}})
    assert config.local is None
    assert not config.spawn
    assert config.url == "http://gpu:8114"


def test_nested_legacy_explicit_no_spawn_is_remote():
    config = parse_detector_config(
        {"env": {"cfg": {"api_servers": [{"_target_": "gdino", "host": "gpu", "port": 8114, "spawn": False}]}}}
    )
    assert config.mode == "remote"
    assert config.url == "http://gpu:8114"


@pytest.mark.parametrize(
    "detector",
    [
        {"mode": "remote", "endpoint": {"url": "http://gpu"}, "device": "cuda"},
        {"mode": "remote", "endpoint": {"url": "http://gpu"}, "local": {}},
        {"mode": "local", "endpoint": {"url": "http://gpu"}},
        {"mode": "local", "local": {"spwan": True}},
        {"mode": "local", "local": {"use_sam2": "false"}},
        {"mode": "local", "local": {"port": True}},
        {"mode": "disabled", "max_frame_age_s": float("inf")},
        {"mode": "disabled", "max_frame_age_s": 0},
        {"mode": "disabled", "max_frame_age_s": -1},
        {"mode": "disabled", "max_frame_age_s": float("nan")},
        {"mode": "disabled", "max_frame_age_s": True},
        {"mode": "disabled", "max_frame_age_s": "10"},
    ],
)
def test_invalid_deployment_fails_at_parse(detector):
    with pytest.raises(ValueError):
        parse_detector_config({"detector": detector})


def test_old_new_detector_conflict():
    with pytest.raises(ValueError, match="conflict"):
        parse_detector_config({"detector": {"mode": "disabled"}, "api_servers": [{"_target_": "gdino"}]})


def test_python_remote_compatibility_does_not_validate_local_bind():
    config = DetectorServerConfig(host="gpu", port=8114, spawn=False)
    assert config.url == "http://gpu:8114"
    assert config.local is None


def test_legacy_detector_ignores_unrelated_api_server():
    config = parse_detector_config({"api_servers": [{"_target_": "other_server", "host": "gpu", "port": 9999}]})
    assert config.mode == "disabled"
    assert config.url is None


@pytest.mark.parametrize(
    ("field_name", "expected"),
    [
        ("port", 8114),
        ("startup_timeout_s", 300.0),
        ("box_threshold", 0.35),
        ("text_threshold", 0.25),
        ("use_sam2", True),
    ],
)
def test_legacy_detector_null_uses_field_default(field_name, expected):
    servers = [{"_target_": "x.grounding_dino_sam2_server", field_name: None}]
    cfg = parse_detector_config({"api_servers": servers})
    assert getattr(cfg, field_name) == expected


@pytest.mark.parametrize("field_name", ["port", "startup_timeout_s", "box_threshold", "text_threshold"])
def test_legacy_detector_invalid_number_names_field(field_name):
    servers = [{"_target_": "x.grounding_dino_sam2_server", field_name: "bad"}]
    with pytest.raises(ValueError, match=rf"detector\.local\.{field_name}"):
        parse_detector_config({"api_servers": servers})


@pytest.mark.parametrize("field_name", ["port", "startup_timeout_s", "box_threshold", "text_threshold"])
@pytest.mark.parametrize("value", [True, False])
def test_legacy_detector_boolean_is_rejected_for_number(field_name, value):
    servers = [{"_target_": "x.grounding_dino_sam2_server", field_name: value}]
    with pytest.raises(ValueError, match=rf"detector\.local\.{field_name}"):
        parse_detector_config({"api_servers": servers})


def test_legacy_detector_invalid_boolean_names_field():
    servers = [{"_target_": "x.grounding_dino_sam2_server", "use_sam2": "false"}]
    with pytest.raises(ValueError, match=r"detector\.local\.use_sam2"):
        parse_detector_config({"api_servers": servers})


class TestPortOpen:
    def test_closed_port_returns_false(self):
        sock = MagicMock()
        sock.connect_ex.return_value = 111
        socket_context = MagicMock()
        socket_context.__enter__.return_value = sock

        with patch("jiuwensymbiosis.perception.detector_sidecar.socket.socket", return_value=socket_context):
            result = _port_open("127.0.0.1", 59999, timeout=0.5)

        assert result is False
        sock.settimeout.assert_called_once_with(0.5)
        sock.connect_ex.assert_called_once_with(("127.0.0.1", 59999))


def test_local_detector_port_conflict_never_attaches_or_spawns():
    with (
        patch("jiuwensymbiosis.perception.detector_sidecar._port_open", return_value=True),
        patch("jiuwensymbiosis.perception.detector_sidecar.subprocess.Popen") as spawn,
    ):
        owner = detector_subprocess()
        with pytest.raises(DetectorStartError, match="mode: remote"), owner:
            pass
        assert owner.cleanup_report().released
        spawn.assert_not_called()
