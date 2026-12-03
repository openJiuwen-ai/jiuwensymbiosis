# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Agent configuration, model construction, and public framework types."""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, SupportsIndex

import pytest
import yaml

from jiuwensymbiosis.agent.config import (
    ROBOT_PROMPT_TEMPLATE,
    ModelSpec,
    ModulesConfig,
    RailConfig,
    RobotAgentConfig,
    _typed,
    build_model,
)
from jiuwensymbiosis.agent.execution_config import ServoConfig, TrackingConfig
from jiuwensymbiosis.agent.mock_model import MockModelClient, build_mock_model
from jiuwensymbiosis.runtime.worker import build_agent_config


class TestModelSpec:
    def test_defaults(self):
        spec = ModelSpec()
        assert spec.provider == "OpenAI"
        assert spec.model_name != ""
        assert spec.temperature == 0.3
        assert spec.max_tokens == 2048

    def test_custom(self):
        spec = ModelSpec(provider="TestProvider", api_base="http://localhost:1234")
        assert spec.provider == "TestProvider"
        assert spec.api_base == "http://localhost:1234"


class TestBuildModel:
    def test_threaded_callers_can_disable_shared_http_pool_without_changing_profile(self, monkeypatch):
        from unittest.mock import Mock

        factory = Mock()
        monkeypatch.setattr("jiuwensymbiosis.agent.config.Model", factory)
        spec = ModelSpec(model_name="shared-selection")
        build_model(spec, use_shared_http_client=False)
        config = factory.call_args.kwargs
        assert config["model_client_config"].use_shared_llm_http_client is False
        assert config["model_config"].model_name == spec.model_name
        build_model(spec)
        assert factory.call_args.kwargs["model_client_config"].use_shared_llm_http_client is True

    def test_returns_model(self):
        from jiuwensymbiosis.agent.abstractions import Model

        spec = ModelSpec(provider="OpenAI", api_base="http://127.0.0.1:8110/v1")
        m = build_model(spec)
        assert isinstance(m, Model)

    def test_default_spec(self):
        from jiuwensymbiosis.agent.abstractions import Model

        m = build_model()
        assert isinstance(m, Model)


class TestRailConfig:
    def test_basic(self):
        rc = RailConfig(
            rail_class_path="jiuwensymbiosis.rails.safety.SafetyRail",
            required_flags=["safety"],
        )
        assert rc.rail_class_path == "jiuwensymbiosis.rails.safety.SafetyRail"
        assert rc.required_flags == ["safety"]

    def test_empty_capabilities_normalized(self):
        rc = RailConfig(
            rail_class_path="x.Y",
            required_flags=[],
            required_capabilities=[],
            any_capabilities=[],
        )
        assert rc.required_capabilities is None
        assert rc.any_capabilities is None


class TestRobotAgentConfig:
    @pytest.mark.parametrize(
        "execution,modules",
        [
            ({"mode": "fastagent"}, {}),
            ({"mode": "stepagent", "stepagent": {"mode": "hybrid"}}, {}),
            ({"mode": "stepagent", "stepagent": {"mode": "tool"}}, {"skills": {"enabled": True}}),
        ],
    )
    def test_tool_allowlist_rejects_other_dispatch_paths(self, execution, modules):
        with pytest.raises(ValueError, match="tool_allowlist requires"):
            RobotAgentConfig(execution=execution, modules=modules, tool_allowlist=frozenset({"home"}))

    def test_tool_allowlist_is_python_only(self):
        with pytest.raises(TypeError, match="Python-only"):
            RobotAgentConfig.from_dict({"tool_allowlist": ["home"]})

    def test_defaults(self):
        cfg = RobotAgentConfig()
        assert cfg.execution.stepagent.mode == "hybrid"
        assert cfg.modules.visual_feedback.enabled is False
        assert cfg.modules.safety.enabled is True
        assert cfg.modules.recovery.enabled is True
        assert cfg.modules.skills.enabled is True
        assert cfg.execution.stepagent.max_iterations == 15

    def test_mode_literal(self):
        for mode in ("tool", "code", "hybrid"):
            cfg = RobotAgentConfig(execution={"stepagent": {"mode": mode}})
            assert cfg.execution.stepagent.mode == mode

    def test_strict_capabilities_default_false(self):
        cfg = RobotAgentConfig()
        assert cfg.strict_capabilities is False

    def test_strict_capabilities_settable(self):
        cfg = RobotAgentConfig(strict_capabilities=True)
        assert cfg.strict_capabilities is True

    def test_fast_special_ops_default_on(self):
        assert RobotAgentConfig().execution.fastagent.tracking.enabled is True

    def test_fast_special_ops_settable(self):
        assert (
            RobotAgentConfig(
                execution={"fastagent": {"tracking": {"enabled": False}}}
            ).execution.fastagent.tracking.enabled
            is False
        )

    def test_fast_special_ops_from_dict(self):
        assert (
            RobotAgentConfig.from_dict(
                {"execution": {"fastagent": {"tracking": {"enabled": False}}}}
            ).execution.fastagent.tracking.enabled
            is False
        )


class TestPromptTemplate:
    def test_contains_robot_name_placeholder(self):
        assert "{robot_name}" in ROBOT_PROMPT_TEMPLATE


class TestTracingAndLoggingConfig:
    def test_tracing_defaults_off(self):
        cfg = RobotAgentConfig()
        assert cfg.modules.tracing.enabled is False
        assert cfg.modules.tracing.max_entries == 200
        assert cfg.modules.tracing.max_frames == 50
        assert cfg.modules.tracing.save_frames is False
        assert cfg.modules.tracing.console is False
        assert cfg.modules.tracing.dir is None

    def test_trace_capture_loggers_default(self):
        cfg = RobotAgentConfig()
        assert cfg.modules.tracing.capture_loggers == ["jiuwensymbiosis"]

    def test_logging_defaults(self):
        cfg = RobotAgentConfig()
        assert cfg.logging.level == "INFO"
        assert cfg.logging.dir == "./logs"

    def test_tracing_fields_settable(self):
        cfg = RobotAgentConfig(
            modules={
                "tracing": {"enabled": True, "max_entries": 10, "save_frames": True, "console": True, "dir": "/tmp/x"}
            },
            logging={"level": "DEBUG", "dir": "/tmp/logs"},
        )
        assert cfg.modules.tracing.enabled is True
        assert cfg.modules.tracing.max_entries == 10
        assert cfg.modules.tracing.save_frames is True
        assert cfg.logging.level == "DEBUG"
        assert cfg.logging.dir == "/tmp/logs"

    def test_trace_capture_loggers_independent_default(self):
        # mutable default must not be shared across instances
        a = RobotAgentConfig()
        b = RobotAgentConfig()
        a.modules.tracing.capture_loggers.append("custom")
        assert b.modules.tracing.capture_loggers == ["jiuwensymbiosis"]


class TestRobotAgentConfigFromDict:
    """YAML ``agent:`` block → RobotAgentConfig.from_dict (mirrors ModelSpec/PiperConfig)."""

    def test_empty_or_none_returns_defaults(self):
        assert RobotAgentConfig.from_dict(None).modules.tracing.enabled is False
        assert RobotAgentConfig.from_dict({}).modules.tracing.enabled is False

    def test_applies_trace_and_logging_keys(self):
        cfg = RobotAgentConfig.from_dict(
            {
                "modules": {
                    "tracing": {
                        "enabled": True,
                        "save_frames": True,
                        "console": True,
                        "max_entries": 42,
                        "max_frames": 7,
                    }
                },
                "logging": {"level": "DEBUG", "dir": "/tmp/logs"},
            }
        )
        assert cfg.modules.tracing.enabled is True
        assert cfg.modules.tracing.save_frames is True
        assert cfg.modules.tracing.console is True
        assert cfg.modules.tracing.max_entries == 42
        assert cfg.modules.tracing.max_frames == 7
        assert cfg.logging.level == "DEBUG"
        assert cfg.logging.dir == "/tmp/logs"

    def test_python_model_dependencies_are_not_yaml_settings(self):
        import pytest

        for key in ("model", "model_spec"):
            with pytest.raises(TypeError, match="Python-only"):
                RobotAgentConfig.from_dict({key: {"model_name": "x"}})

    def test_unknown_key_raises_typeerror(self):
        # Catches unknown YAML fields at
        # load time instead of silently ignoring them.
        import pytest

        with pytest.raises(TypeError):
            RobotAgentConfig.from_dict({"enable_trace": True})


@pytest.mark.parametrize("allowed", [set(), ["home"], "home", frozenset({1})])
def test_invalid_tool_allowlist_is_rejected(allowed):
    with pytest.raises(ValueError, match="frozenset of tool names"):
        RobotAgentConfig(execution={"mode": "stepagent", "stepagent": {"mode": "tool"}}, tool_allowlist=allowed)


class CustomSetting:
    pass


class CustomStr(str):
    """Overrides conversion and slicing to exercise string normalization."""

    def __str__(self) -> str:
        return "CustomStr.MEMBER"

    def __getitem__(self, key: SupportsIndex | slice) -> str:
        return CustomStr(super().__getitem__(key))


@pytest.mark.parametrize(
    ("annotation", "value"),
    [
        (tuple[str, int], ["first", "second"]),
        (tuple[str, int], ["first", 2]),
        (tuple[str, int], []),
        (dict[str, int], {"count": 1}),
        (dict[str, int], "invalid"),
        (frozenset[str], frozenset({"item"})),
        (CustomSetting, CustomSetting()),
        (list, []),
        (tuple, ()),
    ],
)
def test_unsupported_annotations_fail_even_when_values_look_valid(annotation, value):
    with pytest.raises(TypeError) as error:
        _typed(value, annotation, "agent.extension.setting")
    assert "agent.extension.setting: unsupported configuration annotation" in str(error.value)
    assert repr(annotation) in str(error.value)


@pytest.mark.parametrize(
    ("annotation", "value", "expected"),
    [
        (bool, False, False),
        (int, 2, 2),
        (str, "item", "item"),
        (float, 2, 2.0),
        (list[str], ["first", "second"], ["first", "second"]),
        (tuple[str, ...], ["reject", "recover"], ("reject", "recover")),
        (tuple[str, ...], [], ()),
        (str | None, None, None),
    ],
)
def test_supported_annotations_keep_their_value_conversion(annotation, value, expected):
    parsed = _typed(value, annotation, "agent.setting")
    assert parsed == expected
    assert type(parsed) is type(expected)


@pytest.mark.parametrize(
    ("value", "annotation"),
    [(True, int), (False, int), (0, bool), (1, bool)],
)
def test_bool_and_int_are_not_interchangeable(value, annotation):
    with pytest.raises(TypeError, match=f"agent.setting must be {annotation.__name__}"):
        _typed(value, annotation, "agent.setting")


def test_string_subclass_is_normalized_to_builtin_type():
    parsed = _typed(CustomStr("raw"), str, "agent.setting")
    assert type(parsed) is str
    assert parsed == "raw"


def test_string_subclass_setting_survives_yaml_roundtrip():
    cfg = RobotAgentConfig(workspace=CustomStr("workspace"))
    text = yaml.safe_dump(cfg.to_dict())
    restored = RobotAgentConfig.from_dict(yaml.safe_load(text))
    assert restored.workspace == "workspace"
    assert restored.to_dict() == cfg.to_dict()


def test_any_is_the_explicit_escape_hatch():
    value = CustomSetting()
    assert _typed(value, Any, "agent.setting") is value


@pytest.mark.parametrize("annotation", [list[str], tuple[str, ...]])
def test_supported_collections_still_validate_each_element(annotation):
    with pytest.raises(TypeError, match="agent.setting must be str"):
        _typed(["valid", 2], annotation, "agent.setting")


def test_grouped_settings_round_trip_without_sharing_mutable_state():
    cfg = RobotAgentConfig(modules={"skills": {"enabled": False}, "tracing": {"max_frames": 7}})
    cfg.modules.tracing.max_frames = 9
    clone = RobotAgentConfig.from_dict(yaml.safe_load(yaml.safe_dump(cfg.to_dict())))
    assert clone.to_dict() == cfg.to_dict()
    clone.modules.skills.enabled = True
    assert not cfg.modules.skills.enabled
    assert copy.deepcopy(cfg).to_dict() == cfg.to_dict()


def test_tracking_has_one_type_and_tuning_does_not_change_enabled():
    cfg = RobotAgentConfig.from_dict(
        {"execution": {"fastagent": {"tracking": {"enabled": False, "servo": {"control_hz": 8}}}}}
    )
    tracking = cfg.execution.fastagent.tracking
    assert type(tracking) is TrackingConfig
    assert isinstance(tracking.servo, ServoConfig)
    tracking.servo.control_hz = 9
    cfg.validate()
    assert cfg.execution.fastagent.tracking.servo.control_hz == 9
    assert not cfg.execution.fastagent.tracking.enabled


def test_defaults_depend_on_selected_execution_not_entry_point():
    fast = RobotAgentConfig.from_dict({})
    assert RobotAgentConfig(modules=ModulesConfig()).to_dict() == fast.to_dict()
    step = RobotAgentConfig.from_dict({}, overrides={"execution": {"mode": "stepagent"}})
    assert fast.modules.skills.enabled and not fast.modules.visual_feedback.enabled
    assert not step.modules.skills.enabled and step.modules.visual_feedback.enabled
    fast.validate(for_execution=True)
    step.validate(for_execution=True)


def test_partial_overrides_preserve_other_settings():
    base = {
        "execution": {"stepagent": {"mode": "tool", "max_iterations": 8}},
        "modules": {"tracing": {"enabled": True, "max_frames": 12}},
    }
    original = copy.deepcopy(base)
    cfg = RobotAgentConfig.from_dict(
        base,
        overrides={"execution": {"stepagent": {"max_iterations": 3}}, "modules": {"tracing": {"console": True}}},
    )
    assert cfg.execution.stepagent.mode == "tool" and cfg.execution.stepagent.max_iterations == 3
    assert cfg.modules.tracing.max_frames == 12 and cfg.modules.tracing.enabled and cfg.modules.tracing.console
    assert base == original


@pytest.mark.parametrize("old", ["exec_config", "exec_mode", "enable_skill", "trace_console", "log_dir", "mode"])
def test_removed_fields_rejected_in_all_config_inputs(old):
    with pytest.raises(TypeError, match=old):
        RobotAgentConfig.from_dict({old: None})
    with pytest.raises(TypeError, match=old):
        RobotAgentConfig.from_dict({}, overrides={old: None})
    with pytest.raises(TypeError, match=old):
        RobotAgentConfig(**{old: None})
    cfg = RobotAgentConfig()
    with pytest.raises(AttributeError):
        setattr(cfg, old, None)
    with pytest.raises(AttributeError):
        getattr(cfg, old)


@pytest.mark.parametrize(
    "data",
    [
        {"execution": {"mode": "typo"}},
        {"modules": {"safety": {"enabled": "false"}}},
        {"execution": {"stepagent": {"max_iterations": -1}}},
        {"modules": {"skills": {"enabld": True}}},
        {"modules": {"spatial_memory": {"enabled": True}}},
        {"execution": {"fastagent": {"max_replans": True}}},
        {"execution": {"fastagent": {"tracking": {"detect_hz": float("nan")}}}},
        {"extra_rails": []},
        {"model": {}},
        {"model_spec": {}},
        {"modules": []},
        {"logging": {"level": "typo"}},
        {"logging": {"openjiuwen_level": "typo"}},
        {"logging": {"openjiuwen_level": 20}},
        {"logging": {"openjiuwen_console_level": "INFO"}},
    ],
)
def test_invalid_configuration_fails_before_execution(data):
    with pytest.raises((TypeError, ValueError)):
        RobotAgentConfig.from_dict(data)


def test_diagnosis_requires_tracing():
    with pytest.raises(ValueError, match="requires"):
        RobotAgentConfig(modules={"diagnosis": {"enabled": True}})


@pytest.mark.parametrize("module", ["visual_feedback", "diagnosis"])
def test_stepagent_module_requires_stepagent_for_execution(module):
    cfg = RobotAgentConfig.from_dict({"modules": {module: {"enabled": True}, "tracing": {"enabled": True}}})
    with pytest.raises(ValueError, match="only supported by stepagent"):
        cfg.validate(for_execution=True)

    cfg.execution.mode = "stepagent"
    cfg.validate(for_execution=True)


@pytest.mark.parametrize("skills", [False, True])
def test_fast_builder_keeps_dispatcher_without_loading_skill_documents(monkeypatch, tmp_path, skills):
    from jiuwensymbiosis.agent import builder
    from tests.helpers import make_mock_session

    monkeypatch.setattr(builder, "create_deep_agent", lambda **kw: kw)
    cfg = RobotAgentConfig(
        modules={"skills": {"enabled": skills}}, model=object(), workspace=str(tmp_path), logging={"dir": None}
    )
    fast = builder._build_fast_agent(make_mock_session(), cfg)
    assert "robot_control" in [tool.card.name for tool in fast["tools"]]
    assert not any(type(rail).__name__ == "SkillUseRail" for rail in fast["rails"])
    assert cfg.execution.mode == "fastagent"


def test_runtime_uses_same_defaults_and_deep_override():
    binding = SimpleNamespace(
        workspace=Path("/tmp/config-contract"),
        config_data=lambda: {"agent": {"modules": {"tracing": {"max_frames": 4}}}},
    )
    cfg = build_agent_config(binding, {"modules": {"tracing": {"enabled": True}}})
    assert cfg.modules.tracing.max_frames == 4 and cfg.modules.tracing.enabled
    assert cfg.execution.fastagent.tracking.servo == RobotAgentConfig().execution.fastagent.tracking.servo


def test_prepare_session_applies_connection_settings():
    cfg = RobotAgentConfig(strict_capabilities=True, logging={"motion_dir": "/tmp/motion-test"})
    session = SimpleNamespace()
    cfg.prepare_session(session)
    assert session.strict_capabilities is True
    assert session.motion_log_dir == "/tmp/motion-test"


def test_upstream_level_defaults_and_leaf_override():
    cfg = RobotAgentConfig.from_dict({"logging": {"level": "DEBUG"}})
    assert cfg.logging.openjiuwen_level is None
    override = RobotAgentConfig.from_dict(cfg.to_dict(), overrides={"logging": {"openjiuwen_level": "INFO"}})
    assert override.logging.level == "DEBUG"
    assert override.logging.openjiuwen_level == "INFO"
    assert RobotAgentConfig.from_dict(override.to_dict()).logging == override.logging
    cleared = RobotAgentConfig.from_dict(override.to_dict(), overrides={"logging": {"openjiuwen_level": None}})
    assert cleared.logging.openjiuwen_level is None
    assert cleared.logging.level == "DEBUG"
    assert RobotAgentConfig.from_dict(cleared.to_dict()).logging == cleared.logging


class TestBuildMockModel:
    def test_constructs_framework_model_and_mock_client(self):
        # The whole point: building a mock model must NOT trip _validate_config
        # on a placeholder api_key the way build_model() does.
        from jiuwensymbiosis.agent.abstractions import Model

        m = build_mock_model()
        assert isinstance(m, Model)
        assert isinstance(m._client, MockModelClient)

    def test_registered_as_llm_mock(self):
        # MockModelClient must auto-register so create_model_client's registry
        # fallback resolves client_provider="mock".
        from openjiuwen.core.common.clients import get_client_registry

        assert "llm_mock" in get_client_registry().list_clients()

    def test_invoke_returns_assistant_message(self):
        from openjiuwen.core.foundation.llm.schema.message import AssistantMessage

        m = build_mock_model()
        msg = asyncio.run(m.invoke("hello"))
        assert isinstance(msg, AssistantMessage)
        assert "mock" in msg.content


class TestMockModelClientValidateNoop:
    def test_validate_config_accepts_empty(self):
        # Mirrors how the mock is built: a client configured with placeholder
        # api_key/api_base must validate fine (real clients would raise here).
        from jiuwensymbiosis.agent.abstractions import ModelClientConfig, ModelRequestConfig

        client = MockModelClient(
            model_config=ModelRequestConfig(model_name="mock"),
            model_client_config=ModelClientConfig(client_provider="mock", api_key="mock", api_base="mock"),
        )
        assert client._validate_config() is None


class TestAbstractionsImportable:
    def test_symbol_types(self):
        import inspect

        from jiuwensymbiosis.agent.abstractions import (
            AgentRail,
            LocalFunction,
            Model,
            Tool,
            ToolCard,
            ToolOutput,
            create_deep_agent,
        )

        assert inspect.isclass(AgentRail)
        assert inspect.isclass(Tool)
        assert inspect.isclass(ToolCard)
        assert inspect.isclass(LocalFunction)
        assert inspect.isclass(ToolOutput)
        assert inspect.isclass(Model)
        assert callable(create_deep_agent)


@pytest.mark.parametrize("config_root", ["configs", "jiuwensymbiosis_gui/workbench/data/configs"])
@pytest.mark.parametrize("body, expected", [("so101", (20.0, 3.0)), ("piper", (10.0, 5.0))])
def test_shipped_body_servo_tuning_is_explicit_and_preserved_by_runtime(config_root, body, expected, tmp_path):
    root = Path(__file__).resolve().parents[3]
    data = yaml.safe_load((root / config_root / body / f"{body}.yaml").read_text())
    explicit = data["agent"]["execution"]["fastagent"]["tracking"]["servo"]
    assert (explicit["control_hz"], explicit["max_lin_step_mm"]) == expected
    binding = SimpleNamespace(workspace=tmp_path, config_data=lambda: data)
    runtime = build_agent_config(binding, {})
    parsed = RobotAgentConfig.from_dict(data["agent"])
    assert runtime.execution.fastagent.tracking.servo == parsed.execution.fastagent.tracking.servo
    overridden = build_agent_config(binding, {"execution": {"fastagent": {"tracking": {"servo": {"control_hz": 12}}}}})
    assert overridden.execution.fastagent.tracking.servo.control_hz == 12
    assert overridden.execution.fastagent.tracking.servo.max_lin_step_mm == expected[1]


@pytest.mark.parametrize("trajectory_hz", [None, 10.0, 100.0])
def test_body_profile_does_not_override_agent_servo_defaults(trajectory_hz):
    data = {
        "env": {
            "cfg": {"low_level": {"trajectory_hz": trajectory_hz, "motion_runtime": {"max_cartesian_vel_mm_s": 30}}}
        }
    }
    binding = SimpleNamespace(workspace=Path("/tmp/servo-config"), config_data=lambda: data)
    cfg = build_agent_config(binding, {})
    assert cfg.execution.fastagent.tracking.servo == RobotAgentConfig().execution.fastagent.tracking.servo


def test_partial_servo_override_preserves_yaml_tuning():
    data = {"agent": {"execution": {"fastagent": {"tracking": {"servo": {"control_hz": 10, "max_lin_step_mm": 3}}}}}}
    binding = SimpleNamespace(workspace=Path("/tmp/servo-config"), config_data=lambda: data)
    cfg = build_agent_config(binding, {"execution": {"fastagent": {"tracking": {"servo": {"control_hz": 12}}}}})
    assert cfg.execution.fastagent.tracking.servo.control_hz == 12
    assert cfg.execution.fastagent.tracking.servo.max_lin_step_mm == 3
