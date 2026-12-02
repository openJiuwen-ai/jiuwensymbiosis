# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Agent construction, workspace, model dispatch and rail wiring."""

from __future__ import annotations

import pytest

from jiuwensymbiosis.agent import builder
from jiuwensymbiosis.agent.builder import (
    _build_system_prompt,
    _format_tool_list,
    _RailRegistry,
    _resolve_workspace,
)
from jiuwensymbiosis.agent.config import LoggingConfig, RobotAgentConfig
from jiuwensymbiosis.agent.session import RobotSession
from jiuwensymbiosis.agent.trace import TraceRail
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.rails.diagnosis import DiagnosisRail
from tests.helpers import make_mock_session
from tests.mocks.mock_api import MockApi


class TestResolveWorkspace:
    def test_explicit_arg(self, mock_session, tmp_path):
        ws = _resolve_workspace(mock_session, str(tmp_path / "my_ws"))
        assert "my_ws" in ws

    def test_env_var(self, mock_session, tmp_path, monkeypatch):
        env_path = str(tmp_path / "env_ws")
        monkeypatch.setenv("JIUWENSYMBIOSIS_WORKSPACE", env_path)
        ws = _resolve_workspace(mock_session, None)
        assert "env_ws" in ws

    def test_default(self, mock_session, monkeypatch):
        monkeypatch.delenv("JIUWENSYMBIOSIS_WORKSPACE", raising=False)
        monkeypatch.delenv("JIUWENSYMBIOSIS_SETTINGS", raising=False)
        ws = _resolve_workspace(mock_session, None)
        assert "test_mock_workspace" in ws


class TestFormatToolList:
    def test_format(self, mock_api):
        result = _format_tool_list(mock_api)
        assert "home" in result
        assert "goto_xyzr" in result


class TestBuildSystemPrompt:
    def test_default_prompt(self, mock_session):
        prompt = _build_system_prompt(mock_session, None)
        assert "test_mock" in prompt or "robot" in prompt

    def test_custom_prompt(self, mock_session):
        prompt = _build_system_prompt(mock_session, "Custom prompt")
        assert prompt == "Custom prompt"

    def test_custom_prompt_skips_globals(self, mock_session):
        # A fully custom prompt is used verbatim — globals are not appended.
        mock_session.extra_globals = {"my_helper": object()}
        prompt = _build_system_prompt(mock_session, "Custom", mode="code")
        assert prompt == "Custom"

    def test_code_mode_lists_globals(self):
        env = MockArmEnv()
        api = MockApi(env)
        s = RobotSession(env=env, api=api, name="t", extra_globals={"my_helper": object()})
        prompt = _build_system_prompt(s, None, mode="code")
        # Built-in globals always present.
        for name in ("env", "api", "np"):
            assert name in prompt
        # extra_globals surfaced automatically.
        assert "my_helper" in prompt

    def test_tool_mode_omits_globals(self):
        env = MockArmEnv()
        api = MockApi(env)
        s = RobotSession(env=env, api=api, name="t", extra_globals={"my_helper": object()})
        prompt = _build_system_prompt(s, None, mode="tool")
        assert "my_helper" not in prompt

    def test_default_mode_is_hybrid_lists_globals(self):
        env = MockArmEnv()
        api = MockApi(env)
        s = RobotSession(env=env, api=api, name="t", extra_globals={"my_helper": object()})
        # Default mode (hybrid) includes the inproc code tool → globals listed.
        prompt = _build_system_prompt(s, None)
        assert "my_helper" in prompt


@pytest.mark.parametrize("subagent", [False, True])
@pytest.mark.parametrize("allowed", [frozenset(), frozenset({"home"}), frozenset({"extra"})])
def test_tool_allowlist_excludes_other_robot_tools(mock_session, tmp_path, monkeypatch, subagent, allowed):
    from types import SimpleNamespace

    config = RobotAgentConfig(
        model=object(),
        workspace=str(tmp_path),
        execution={"mode": "stepagent", "stepagent": {"mode": "tool"}},
        modules={"skills": {"enabled": False}},
        tool_allowlist=allowed,
        extra_tools=[SimpleNamespace(card=SimpleNamespace(name="extra"))],
    )
    monkeypatch.setattr(builder, "create_deep_agent", lambda **kwargs: SimpleNamespace(**kwargs))
    result = (
        builder.build_robot_agent_config(mock_session, config=config)
        if subagent
        else builder.build_robot_agent(mock_session, config=config)
    )
    assert {tool.card.name for tool in result.tools} == allowed


@pytest.mark.parametrize("supported", [True, False, None])
def test_mobile_constraints_reach_default_prompt(supported):
    from jiuwensymbiosis.adapters.cruzr.api import CruzrApi
    from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
    from jiuwensymbiosis.adapters.cruzr.env import CruzrEnv

    env = CruzrEnv(CruzrConfig())
    env.supports_lateral = supported
    session = RobotSession(env=env, api=CruzrApi(env), name="mobile")
    assert session.describe()["base_motion"] == {"supports_lateral": supported}
    import json

    prompt = _build_system_prompt(session, None, mode="tool")
    assert "Body motion constraints: " + json.dumps({"supports_lateral": supported}) in prompt


@pytest.fixture(params=["build_robot_agent", "build_robot_agent_config"])
def public_builder(request, monkeypatch, tmp_path):
    monkeypatch.setattr(builder, "create_deep_agent", lambda **kwargs: kwargs)
    monkeypatch.setattr(builder, "SubAgentConfig", lambda **kwargs: kwargs)
    monkeypatch.setattr(builder, "build_model", lambda _spec: object())
    monkeypatch.setattr(LoggingConfig, "configure", lambda self: None)
    monkeypatch.setattr(builder, "_resolve_workspace", lambda *_args: str(tmp_path))
    return getattr(builder, request.param)


@pytest.mark.parametrize("explicit", [False, True], ids=["omitted-config", "explicit-stepagent"])
def test_stepagent_defaults_are_the_same_with_or_without_explicit_config(public_builder, explicit):
    session = make_mock_session()
    if explicit:
        cfg = RobotAgentConfig(execution={"mode": "stepagent"})
        before = cfg.to_dict()
        built = public_builder(session, config=cfg)
        assert cfg.to_dict() == before
    else:
        built = public_builder(session)

    assert "robot_control" not in [tool.card.name for tool in built["tools"]]
    rail_names = {type(rail).__name__ for rail in built["rails"]}
    assert "SkillUseRail" not in rail_names
    assert "VisualFeedbackRail" in rail_names


@pytest.mark.parametrize("skills", [False, True])
def test_stepagent_preserves_explicit_module_switches(public_builder, skills):
    cfg = RobotAgentConfig(
        execution={"mode": "stepagent"},
        modules={"skills": {"enabled": skills}, "visual_feedback": {"enabled": False}},
    )
    before = cfg.to_dict()
    built = public_builder(make_mock_session(), config=cfg)
    assert cfg.to_dict() == before
    assert ("robot_control" in [tool.card.name for tool in built["tools"]]) is skills
    rail_names = {type(rail).__name__ for rail in built["rails"]}
    assert "VisualFeedbackRail" not in rail_names
    assert ("SkillUseRail" in rail_names) is (skills and public_builder is builder.build_robot_agent)


@pytest.mark.parametrize("explicit_mode", [False, True], ids=["default-config", "explicit-fastagent"])
def test_mode_mismatch_fails_before_build_side_effects(public_builder, monkeypatch, explicit_mode):
    cfg = RobotAgentConfig(execution={"mode": "fastagent"}) if explicit_mode else RobotAgentConfig()
    before = cfg.to_dict()
    session = make_mock_session(strict_capabilities=True)

    def unexpected(*_args, **_kwargs):
        pytest.fail("A mismatched profile must fail before constructing the agent or its dependencies")

    monkeypatch.setattr(LoggingConfig, "configure", unexpected)
    for name in (
        "build_model",
        "_build_tools",
        "_resolve_rails",
        "create_deep_agent",
        "SubAgentConfig",
    ):
        monkeypatch.setattr(builder, name, unexpected)

    with pytest.raises(ValueError, match="agent.execution.mode='stepagent'; got 'fastagent'") as error:
        public_builder(session, config=cfg)
    assert "run_robot_task" in str(error.value)
    assert cfg.to_dict() == before
    assert session.strict_capabilities is True


def _patch_create_deep_agent(monkeypatch):
    from jiuwensymbiosis.agent import builder as builder_mod

    captured: dict = {}

    def _fake_create_deep_agent(*args, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(builder_mod, "create_deep_agent", _fake_create_deep_agent)
    return builder_mod, captured


def _set_env_caps(monkeypatch, caps):
    monkeypatch.setattr(MockArmEnv, "capabilities", frozenset(caps))


class TestParallelToolCalls:
    """Parallel tool calls are blocked for robot motion/grasp and tracing."""

    def test_default_is_false(self):
        assert RobotAgentConfig().execution.stepagent.parallel_tool_calls is False

    @pytest.mark.parametrize(
        ("caps", "match"),
        [
            ({"motion.cartesian"}, "parallel_tool_calls=True is not allowed"),
            ({"grasp.parallel"}, "grasp"),
        ],
        ids=["motion", "grasp"],
    )
    def test_true_with_robot_caps_raises(self, mock_session, tmp_path, monkeypatch, caps, match):
        from jiuwensymbiosis.agent.builder import build_robot_agent

        _set_env_caps(monkeypatch, caps)
        cfg = RobotAgentConfig(
            workspace=str(tmp_path), execution={"mode": "stepagent", "stepagent": {"parallel_tool_calls": True}}
        )
        with pytest.raises(ValueError, match=match):
            build_robot_agent(mock_session, cfg)

    def test_builder_passes_true_when_vision_only_without_tracing(self, mock_session, tmp_path, monkeypatch):
        builder_mod, captured = _patch_create_deep_agent(monkeypatch)
        _set_env_caps(monkeypatch, {"vision.camera", "vision.detection"})
        cfg = RobotAgentConfig(
            workspace=str(tmp_path),
            execution={"mode": "stepagent", "stepagent": {"parallel_tool_calls": True}},
            modules={"tracing": {"enabled": False}},
        )
        builder_mod.build_robot_agent(mock_session, cfg)
        assert captured.get("parallel_tool_calls") is True

    def test_subagent_config_true_passes_through_when_vision_only(self, mock_session, monkeypatch):
        from jiuwensymbiosis.agent.builder import build_robot_agent_config

        _set_env_caps(monkeypatch, {"vision.camera"})
        cfg = RobotAgentConfig(execution={"mode": "stepagent", "stepagent": {"parallel_tool_calls": True}})
        sac = build_robot_agent_config(mock_session, config=cfg)
        assert sac.parallel_tool_calls is True

    def test_subagent_config_true_with_motion_raises(self, mock_session):
        from jiuwensymbiosis.agent.builder import build_robot_agent_config

        cfg = RobotAgentConfig(execution={"mode": "stepagent", "stepagent": {"parallel_tool_calls": True}})
        with pytest.raises(ValueError):
            build_robot_agent_config(mock_session, config=cfg)

    def test_both_paths_same_default(self, mock_session, tmp_path, monkeypatch):
        """Single-robot and SubAgent paths share the same default."""
        from jiuwensymbiosis.agent.builder import build_robot_agent_config

        builder_mod, captured = _patch_create_deep_agent(monkeypatch)
        builder_mod.build_robot_agent(
            mock_session, RobotAgentConfig(workspace=str(tmp_path), execution={"mode": "stepagent"})
        )
        sac = build_robot_agent_config(mock_session)
        assert captured["parallel_tool_calls"] is False
        assert sac.parallel_tool_calls is False

    @pytest.mark.parametrize("path", ["single", "subagent"])
    def test_parallel_with_tracing_raises_vision_only(self, mock_session, tmp_path, monkeypatch, path):
        """TraceRail keys current step via shared ctx.extra / entries[-1], which races under parallel dispatch."""
        from jiuwensymbiosis.agent.builder import build_robot_agent, build_robot_agent_config

        _set_env_caps(monkeypatch, {"vision.camera"})
        cfg = RobotAgentConfig(
            workspace=str(tmp_path),
            execution={"mode": "stepagent", "stepagent": {"parallel_tool_calls": True}},
            modules={"tracing": {"enabled": True}},
        )
        with pytest.raises(ValueError, match="modules.tracing.enabled=True is not supported"):
            if path == "single":
                build_robot_agent(mock_session, cfg)
            else:
                build_robot_agent_config(mock_session, config=cfg)


class TestRailRegistry:
    def test_declared_conditions(self):
        visual_feedback, safety, recovery = _RailRegistry._rails[:3]
        assert visual_feedback.required_flags == ["visual_feedback"]
        assert visual_feedback.required_capabilities == ["vision.camera"]
        assert safety.required_flags == ["safety"]
        assert safety.any_capabilities == [
            "motion.cartesian",
            "motion.joint",
            "motion.base",
            "motion.lift",
            "motion.waist",
        ]
        assert safety.required_capabilities is None
        assert recovery.required_flags == ["recovery"]
        assert recovery.any_capabilities == [
            "motion.cartesian",
            "motion.joint",
            "motion.base",
            "grasp.suction",
            "grasp.parallel",
            "motion.dual_arm",
        ]

    @pytest.mark.parametrize(
        ("rail_index", "flags", "caps", "expected"),
        [
            (0, {"visual_feedback": True, "safety": True}, {"vision.camera", "motion.cartesian"}, True),
            (0, {"visual_feedback": True, "safety": True}, {"motion.cartesian"}, False),
            (1, {"safety": True}, {"motion.cartesian"}, True),
            (1, {"safety": True}, {"motion.joint"}, True),
            (1, {"safety": True}, {"motion.base"}, True),
            (1, {"safety": True}, {"grasp.parallel"}, False),
            (2, {"recovery": True, "safety": True}, {"grasp.parallel"}, True),
        ],
        ids=[
            "visual-feedback-enabled",
            "visual-feedback-missing-camera",
            "safety-cartesian",
            "safety-joint-only",
            "safety-mobile-base-only",
            "safety-no-motion-cap",
            "recovery-any-cap",
        ],
    )
    def test_should_enable_conditions(self, rail_index, flags, caps, expected):
        cfg = _RailRegistry._rails[rail_index]
        assert _RailRegistry._should_enable(flags, caps, cfg) is expected


class TestTracingBuild:
    """build_robot_agent wiring of TraceRail + sinks."""

    def _build(self, mock_session, *, save_frames=False, **switches):
        from jiuwensymbiosis.agent.builder import _inject_trace_sinks, _resolve_rails

        cfg = RobotAgentConfig(
            modules={"tracing": {"enabled": True}, **{name: {"enabled": value} for name, value in switches.items()}}
        )
        rails = _resolve_rails(
            mock_session,
            cfg.modules,
            cfg.extra_rails,
        )
        trace_rail = TraceRail(mock_session, workspace="/tmp/trace_test", save_frames=save_frames)
        _inject_trace_sinks(rails, trace_rail)
        return trace_rail, rails

    def test_trace_rail_prepended_when_enabled(self, mock_session, tmp_path):
        from jiuwensymbiosis.agent.builder import build_robot_agent

        cfg = RobotAgentConfig(
            workspace=str(tmp_path), execution={"mode": "stepagent"}, modules={"tracing": {"enabled": True}}
        )
        build_robot_agent(mock_session, cfg)
        assert isinstance(mock_session._trace_rail, TraceRail)
        mock_session.disconnect()

    def test_trace_rail_priority_runs_before_default_rails(self):
        """openjiuwen sorts callbacks by priority descending."""
        from jiuwensymbiosis.agent.abstractions import AgentRail

        assert TraceRail.priority > AgentRail.priority

    def test_no_trace_rail_when_disabled(self, mock_session, tmp_path):
        from jiuwensymbiosis.agent.builder import build_robot_agent

        cfg = RobotAgentConfig(
            workspace=str(tmp_path), execution={"mode": "stepagent"}, modules={"tracing": {"enabled": False}}
        )
        build_robot_agent(mock_session, cfg)
        assert mock_session._trace_rail is None

    @pytest.mark.parametrize(
        ("rail_cls_path", "flag"),
        [
            ("jiuwensymbiosis.rails.safety.SafetyRail", "safety"),
            ("jiuwensymbiosis.rails.recovery.RecoveryRail", "recovery"),
        ],
        ids=["safety", "recovery"],
    )
    def test_motion_rails_get_trace_sink(self, mock_session, rail_cls_path, flag):
        import importlib

        module_name, cls_name = rail_cls_path.rsplit(".", 1)
        rail_cls = getattr(importlib.import_module(module_name), cls_name)
        trace_rail, rails = self._build(mock_session, **{flag: True})
        rail = next(r for r in rails if isinstance(r, rail_cls))
        assert rail.trace_sink is trace_rail

    def test_visual_feedback_rail_frame_sink_gated_by_save_frames(self, mock_session):
        """``frame_sink`` is installed only when ``trace_save_frames=True``."""
        from jiuwensymbiosis.rails.visual_feedback import VisualFeedbackRail

        trace_rail, rails = self._build(mock_session, visual_feedback=True)
        vf = next(r for r in rails if isinstance(r, VisualFeedbackRail))
        assert vf.trace_sink is trace_rail
        assert vf.frame_sink is None

        trace_rail, rails = self._build(mock_session, visual_feedback=True, save_frames=True)
        vf = next(r for r in rails if isinstance(r, VisualFeedbackRail))
        assert vf.trace_sink is trace_rail
        assert vf.frame_sink is not None

    def test_public_builder_clears_stale_sinks_when_tracing_disabled(self, mock_session, tmp_path, monkeypatch):
        """The public build path reconciles reused rails on tracing-on -> off."""
        from jiuwensymbiosis.agent import builder as builder_mod
        from jiuwensymbiosis.rails.visual_feedback import VisualFeedbackRail

        vf = VisualFeedbackRail(mock_session)
        monkeypatch.setattr(builder_mod, "create_deep_agent", lambda **kwargs: kwargs)
        common = {
            "model": object(),
            "execution": {"mode": "stepagent"},
            "workspace": str(tmp_path),
            "logging": {"dir": None},
            "extra_rails": [vf],
        }

        builder_mod.build_robot_agent(
            mock_session,
            RobotAgentConfig(modules={"tracing": {"enabled": True, "save_frames": True}}, **common),
        )
        assert vf.trace_sink is not None
        assert vf.frame_sink is not None
        assert mock_session._trace_rail is vf.trace_sink

        builder_mod.build_robot_agent(
            mock_session,
            RobotAgentConfig(modules={"tracing": {"enabled": False}}, **common),
        )
        assert vf.trace_sink is None
        assert vf.frame_sink is None
        assert mock_session._trace_rail is None

        custom_trace_sink = object()

        def custom_frame_sink(*_args):
            return None

        vf.trace_sink = custom_trace_sink
        vf.frame_sink = custom_frame_sink
        builder_mod.build_robot_agent(
            mock_session,
            RobotAgentConfig(modules={"tracing": {"enabled": False}}, **common),
        )
        assert vf.trace_sink is custom_trace_sink
        assert vf.frame_sink is custom_frame_sink


class TestDiagnosisBuilderWiring:
    def test_priority_below_trace_and_default(self):
        from jiuwensymbiosis.agent.abstractions import AgentRail

        assert DiagnosisRail.priority < TraceRail.priority
        assert DiagnosisRail.priority < AgentRail.priority

    def test_attached_via_build_capture(self, mock_session, tmp_path, monkeypatch):
        builder_mod, captured = _patch_create_deep_agent(monkeypatch)
        cfg = RobotAgentConfig(
            workspace=str(tmp_path),
            model=object(),
            execution={"mode": "stepagent"},
            modules={"tracing": {"enabled": True}, "diagnosis": {"enabled": True}},
            logging={"dir": None},
        )
        builder_mod.build_robot_agent(mock_session, cfg)
        rails = captured["rails"]
        assert any(isinstance(r, DiagnosisRail) for r in rails)
        assert any(isinstance(r, TraceRail) for r in rails)

    def test_rejected_when_tracing_off(self):
        with pytest.raises(ValueError, match="diagnosis.enabled requires modules.tracing.enabled"):
            RobotAgentConfig(modules={"tracing": {"enabled": False}, "diagnosis": {"enabled": True}})
