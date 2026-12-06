# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for build_robot_agent rail resolution and trace wiring."""

from __future__ import annotations

import pytest

from jiuwensymbiosis.agent.builder import _RailRegistry
from tests.helpers import make_mock_session


@pytest.fixture
def mock_session():
    return make_mock_session(name="test_mock")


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
            "manipulation.access",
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
            (2, {"recovery": True}, {"manipulation.access"}, True),
        ],
        ids=[
            "visual-feedback-enabled",
            "visual-feedback-missing-camera",
            "safety-cartesian",
            "safety-joint-only",
            "safety-mobile-base-only",
            "safety-no-motion-cap",
            "recovery-any-cap",
            "recovery-access-only",
        ],
    )
    def test_should_enable_conditions(self, rail_index, flags, caps, expected):
        cfg = _RailRegistry._rails[rail_index]
        assert _RailRegistry._should_enable(flags, caps, cfg) is expected


class TestTracingBuild:
    """build_robot_agent wiring of TraceRail + sinks."""

    def _build(self, mock_session, *, save_frames=False, **switches):
        from jiuwensymbiosis.agent.builder import _inject_trace_sinks, _resolve_rails
        from jiuwensymbiosis.agent.config import RobotAgentConfig
        from jiuwensymbiosis.agent.trace import TraceRail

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
        from jiuwensymbiosis.agent.config import RobotAgentConfig
        from jiuwensymbiosis.agent.trace import TraceRail

        cfg = RobotAgentConfig(
            workspace=str(tmp_path), execution={"mode": "stepagent"}, modules={"tracing": {"enabled": True}}
        )
        build_robot_agent(mock_session, cfg)
        assert isinstance(mock_session._trace_rail, TraceRail)
        mock_session.disconnect()

    def test_trace_rail_priority_runs_before_default_rails(self):
        """openjiuwen sorts callbacks by priority descending."""
        from jiuwensymbiosis.agent.abstractions import AgentRail
        from jiuwensymbiosis.agent.trace import TraceRail

        assert TraceRail.priority > AgentRail.priority

    def test_no_trace_rail_when_disabled(self, mock_session, tmp_path):
        from jiuwensymbiosis.agent.builder import build_robot_agent
        from jiuwensymbiosis.agent.config import RobotAgentConfig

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
        from jiuwensymbiosis.agent.config import RobotAgentConfig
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
