# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for jiuwensymbiosis.adapters._common.builder."""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from unittest.mock import Mock, NonCallableMagicMock

import pytest
import yaml

from jiuwensymbiosis.adapters._common.builder import make_builder
from jiuwensymbiosis.adapters.piper.config import PiperConfig
from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.session import RobotSession
from jiuwensymbiosis.env.mock import MockArmEnv
from tests.mocks.mock_api import MockApi


class _TestEnv(MockArmEnv):
    def __init__(self, cfg=None):
        super().__init__()


class _TestApi(MockApi):
    def __init__(self, env, **kwargs):
        super().__init__(env)


class TestMakeBuilder:
    def test_direct_call(self):
        builder = make_builder(PiperConfig, _TestEnv, _TestApi)
        cfg = PiperConfig()
        session = builder(cfg)
        assert isinstance(session, RobotSession)
        assert session._connected is False

    def test_from_dict(self):
        builder = make_builder(PiperConfig, _TestEnv, _TestApi)
        session = builder.from_dict({"can_port": "can_left"})
        assert isinstance(session, RobotSession)

    def test_from_yaml(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.dump({"can_port": "can_left"}), encoding="utf-8")
        builder = make_builder(PiperConfig, _TestEnv, _TestApi)
        session = builder.from_yaml(p)
        assert isinstance(session, RobotSession)

    @pytest.mark.parametrize("with_token", [False, True])
    def test_sidecar_instance_lifecycle(self, with_token):
        service = NonCallableMagicMock()
        builder = make_builder(PiperConfig, _TestEnv, _TestApi, sidecar_builders=[lambda cfg: service])
        session = builder(PiperConfig())
        session.cancel_token = CancelToken() if with_token else None
        with session:
            service.__enter__.assert_called_once()
            service.__exit__.assert_not_called()
        service.__exit__.assert_called_once()

    def test_token_aware_starter_cancels_before_next_sidecar(self):
        token = CancelToken()
        service = NonCallableMagicMock()
        next_starter = Mock()

        def start(received):
            assert received is token
            received.set()
            return service

        builder = make_builder(
            PiperConfig, _TestEnv, _TestApi, sidecar_builders=[lambda cfg: start, lambda cfg: next_starter]
        )
        session = builder(PiperConfig())
        session.cancel_token = token
        with pytest.raises(RunCancelled):
            session.connect()
        service.__exit__.assert_called_once()
        next_starter.assert_not_called()


class TestBuilderSignature:
    """A builder is a plain function carrying ``.from_yaml``/``.from_dict`` —
    not a class instance. This avoids both the ``@staticmethod __call__`` smell
    (an instance masquerading as a function) and the inverse linter warning
    (an instance method that ignores ``self``)."""

    def test_builder_is_a_function_not_a_class_instance(self):
        from types import FunctionType

        builder = make_builder(PiperConfig, _TestEnv, _TestApi)
        assert isinstance(builder, FunctionType)
        assert not isinstance(builder, type)

    def test_call_signature_inspectable(self):
        # A plain function's signature directly exposes ``cfg``.
        builder = make_builder(PiperConfig, _TestEnv, _TestApi)
        sig = inspect.signature(builder)
        assert "cfg" in sig.parameters

    def test_from_yaml_and_from_dict_are_attributes(self):
        builder = make_builder(PiperConfig, _TestEnv, _TestApi)
        assert callable(getattr(builder, "from_yaml", None))
        assert callable(getattr(builder, "from_dict", None))


class _RecordingApi(MockApi):
    """Captures the kwargs it was constructed with."""

    def __init__(self, env, **kwargs):
        super().__init__(env)
        self.received_kwargs = kwargs


def test_managed_detector_client_is_owned_per_session_and_never_spawns_on_maintenance(monkeypatch):
    from jiuwensymbiosis.perception import detector_client as module

    events = []

    class Client:
        def bind_cancel_token(self, token):
            self.token = token

        def open(self, *, lazy=False):
            assert lazy  # Maintenance only rearms; credentials and I/O remain deferred.
            return self

        def __enter__(self):
            events.append("client.open")
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            events.append("client.close")

    monkeypatch.setattr(module, "create_detector_client", lambda cfg: Client())

    @contextmanager
    def model_process():
        events.append("model.start")
        yield
        events.append("model.stop")

    builder = make_builder(
        PiperConfig,
        _TestEnv,
        _RecordingApi,
        managed_detector=True,
        sidecar_builders=[lambda cfg: model_process],
    )
    maintenance = builder(PiperConfig(), include_sidecars=False)
    normal = builder(PiperConfig())
    assert events == []
    assert maintenance.api.received_kwargs["detector_client"] is not normal.api.received_kwargs["detector_client"]
    with maintenance:
        assert events == []
    assert events == ["client.close"]
    events.clear()
    with normal:
        assert events == ["model.start", "client.open"]
    assert events == ["model.start", "client.open", "client.close", "model.stop"]


def test_managed_detector_client_closes_after_failed_hardware_connect(monkeypatch):
    from unittest.mock import MagicMock

    import pytest

    from jiuwensymbiosis.perception import detector_client as module

    client = MagicMock()
    client.__enter__.return_value = client
    monkeypatch.setattr(module, "create_detector_client", lambda cfg: client)

    class FailedEnv(_TestEnv):
        def connect(self):
            raise RuntimeError("hardware connection failed")

    session = make_builder(PiperConfig, FailedEnv, _RecordingApi, managed_detector=True)(PiperConfig())
    with pytest.raises(RuntimeError, match="hardware connection failed"):
        session.connect()
    client.__exit__.assert_called_once()


class _FlatConfig:
    """Minimal cfg with same-named fields and a renamed source field."""

    def __init__(self, a, b, deep_url):
        self.a = a
        self.b = b
        self.deep_url = deep_url
        self.name = "flat"


class TestApiKwargsFromCfgList:
    def test_same_name_passthrough(self):
        builder = make_builder(
            _FlatConfig,
            _TestEnv,
            _RecordingApi,
            api_kwargs_from_cfg=["a", "b"],
        )
        cfg = _FlatConfig(a=1, b="two", deep_url="x")
        session = builder(cfg)
        assert session.api.received_kwargs == {"a": 1, "b": "two"}

    def test_rename_mapping(self):
        # "cfg_attr:api_kwarg" maps cfg.deep_url → api_kwarg "url".
        builder = make_builder(
            _FlatConfig,
            _TestEnv,
            _RecordingApi,
            api_kwargs_from_cfg=["a", "deep_url:url"],
        )
        cfg = _FlatConfig(a=1, b="x", deep_url="http://d")
        session = builder(cfg)
        assert session.api.received_kwargs == {"a": 1, "url": "http://d"}

    def test_callable_form_still_works(self):
        # Backward compat: a function is still accepted.
        def _kw(cfg):
            return {"a": cfg.a, "b": cfg.b}

        builder = make_builder(
            _FlatConfig,
            _TestEnv,
            _RecordingApi,
            api_kwargs_from_cfg=_kw,
        )
        cfg = _FlatConfig(a=7, b="z", deep_url="x")
        session = builder(cfg)
        assert session.api.received_kwargs == {"a": 7, "b": "z"}


class TestMakeDetectorSidecar:
    def _cfg(self, spawn):
        from types import SimpleNamespace

        det = SimpleNamespace(
            spawn=spawn,
            host="127.0.0.1",
            port=8114,
            device="cpu",
            startup_timeout_s=1.0,
            gdino_model_id="m1",
            sam2_model_id="m2",
            box_threshold=0.3,
            text_threshold=0.2,
            use_sam2=True,
            url="http://127.0.0.1:8114",
        )
        return SimpleNamespace(detector=det, name="t")

    def test_returns_none_when_not_spawning(self, monkeypatch):
        from jiuwensymbiosis.adapters._common.builder import make_detector_sidecar

        builder = make_detector_sidecar()
        cfg = self._cfg(spawn=False)
        assert builder(cfg) is None

    def test_returns_callable_factory_when_spawning(self, monkeypatch):
        # Don't actually start a subprocess: stub detector_subprocess.
        import jiuwensymbiosis.perception.detector_sidecar as ds_mod

        called = {}

        class _FakeCM:
            def __enter__(self):
                called["entered"] = True
                return self

            def __exit__(self, *a):
                called["exited"] = True

        def _fake(**kwargs):
            called["kwargs"] = kwargs
            return _FakeCM()

        monkeypatch.setattr(ds_mod, "detector_subprocess", _fake)

        from jiuwensymbiosis.adapters._common.builder import make_detector_sidecar

        builder = make_detector_sidecar()
        cfg = self._cfg(spawn=True)
        starter = builder(cfg)
        assert callable(starter)
        cm = starter()
        with cm:
            pass
        assert called["kwargs"]["host"] == "127.0.0.1"
        assert called["kwargs"]["port"] == 8114
        assert called["entered"] is True
        assert called["exited"] is True
