# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for build_robot_agent rail resolution and trace wiring."""

from __future__ import annotations

import asyncio
import logging
import sys
from unittest.mock import Mock

import pytest

from jiuwensymbiosis.agent.builder import _RailRegistry
from tests.helpers import make_mock_session


@pytest.fixture
def mock_session():
    return make_mock_session(name="test_mock")


class TestRailRegistry:
    def test_declared_conditions(self):
        visual_feedback, safety, recovery = _RailRegistry._rails[:3]
        assert [rail for rail in _RailRegistry._rails if rail.required] == [safety]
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

    @pytest.mark.parametrize("mode", ["fastagent", "stepagent"])
    @pytest.mark.parametrize("failure", ["import", "constructor"])
    def test_required_safety_rail_failure_blocks_task(self, tmp_path, monkeypatch, mode, failure):
        from jiuwensymbiosis.agent import ModelSpec, run_robot_task
        from tests.mocks.scripted_agent import MOVE, Script, counts, robot, stub_fast_plan

        config = Script(tmp_path, ("goto_xyzr", MOVE)).config
        if mode == "fastagent":
            config.execution.mode = mode
            config.model_spec = ModelSpec()
            stub_fast_plan(monkeypatch)

        if failure == "import":
            monkeypatch.setitem(sys.modules, "jiuwensymbiosis.rails.safety", None)
            expected = pytest.raises(ModuleNotFoundError, match="jiuwensymbiosis.rails.safety")
        else:
            error = AttributeError("SafetyRail init")
            monkeypatch.setattr("jiuwensymbiosis.rails.safety.SafetyRail", Mock(side_effect=error))
            expected = pytest.raises(AttributeError, match="SafetyRail init")

        with robot() as session, expected:
            run_robot_task(session, "move", config)
        assert counts(session) == (0, 0, 0)

    @pytest.mark.parametrize("stage", ["import", "construct"])
    def test_missing_visual_feedback_keeps_safety_checks(self, tmp_path, monkeypatch, caplog, stage):
        from tests.mocks.scripted_agent import MOVE, Script, counts, robot

        module = "jiuwensymbiosis.rails.visual_feedback"
        if stage == "import":
            monkeypatch.setitem(sys.modules, module, None)
        else:
            monkeypatch.setattr(f"{module}.VisualFeedbackRail", Mock(side_effect=AttributeError("init")))
        session = robot()
        script = Script(tmp_path, ("goto_xyzr", dict(MOVE, z=-1)), feedback=True)
        (entry,) = script.run(session)
        assert f"Failed to {stage} {module}.VisualFeedbackRail" in caplog.text
        assert not entry.success and "SafetyRail" in entry.error
        assert counts(session) == (0, 0, 0)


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
        monkeypatch.setattr(builder_mod, "create_agent", lambda **kwargs: kwargs)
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

    @pytest.mark.parametrize(
        ("stage", "cleanup_error"),
        [("attach", False), ("before_write", False), ("injection", False), ("injection", True), ("reconnect", False)],
    )
    def test_failed_rebuild_discards_retired_sinks(self, tmp_path, monkeypatch, stage, cleanup_error):
        from jiuwensymbiosis.agent import build_robot_agent
        from jiuwensymbiosis.agent.abstractions import AgentRail
        from tests.mocks.scripted_agent import Script, robot

        class ReadOnly(AgentRail):
            @property
            def trace_sink(self):
                # A computed property need not return the same object twice.
                return object()

        class PartialWrite(AgentRail):
            trace_sink = None
            _frame = None

            @property
            def frame_sink(self):
                return self._frame

            @frame_sink.setter
            def frame_sink(self, sink):
                if stage == "before_write" and sink is not None:
                    raise RuntimeError("before_write failed")
                if cleanup_error and sink is None and not self._frame.trace_rail.closed:
                    # The first restore fails before clearing the published sink.
                    raise OSError("frame reset failed")
                self._frame = sink
                if sink is not None:
                    raise RuntimeError("injection failed")

        before, after, caller, partial = AgentRail(), AgentRail(), AgentRail(), PartialWrite()
        before.trace_sink = before.frame_sink = after.trace_sink = after.frame_sink = None
        custom_trace = caller.trace_sink = object()
        custom_frame = caller.frame_sink = object()
        cfg = Script(tmp_path).config
        cfg.modules.tracing.save_frames = True
        cfg.modules.tracing.capture_loggers = ["trace.rebuild"]
        cfg.extra_rails = [before, after]
        with robot() as session:
            agent = build_robot_agent(session, cfg)
            try:
                prior = session._trace_rail
                assert before.trace_sink is after.trace_sink is prior
                assert before.frame_sink is after.frame_sink is not None
                saved_frame_sink = before.frame_sink
                if stage == "reconnect":
                    asyncio.run(agent.close())
                    session.disconnect()
                    session.connect()
                    stage = "injection"
                cfg.extra_rails = [before, caller, ReadOnly(), partial, after]
                if stage == "attach":
                    first = logging.getLogger("trace.first")
                    handlers = first.handlers.copy()
                    cfg.modules.tracing.capture_loggers = [first.name, "trace.rebuild"]
                    logger = logging.getLogger("trace.rebuild")
                    monkeypatch.setattr(logger, "addHandler", Mock(side_effect=RuntimeError("attach failed")))
                with pytest.raises(RuntimeError, match=f"{stage} failed") as caught:
                    build_robot_agent(session, cfg)
                notes = getattr(caught.value, "__notes__", ())
                if cleanup_error:
                    assert len(notes) == 1 and "frame reset failed" in notes[0]
                else:
                    assert not notes
                if stage == "attach":
                    assert first.handlers == handlers
                assert session._trace_rail is None and prior._log_handler is None
                assert before.trace_sink is after.trace_sink is partial.trace_sink is None
                assert before.frame_sink is after.frame_sink is partial.frame_sink is None
                assert caller.trace_sink is custom_trace and caller.frame_sink is custom_frame
                save = Mock()
                monkeypatch.setattr(prior, "_save_frame", save)
                assert saved_frame_sink(object(), "home") is None
                save.assert_not_called()
            finally:
                asyncio.run(agent.close())

    @pytest.mark.parametrize("recover", [False, True])
    def test_trace_save_failure_warns_and_detaches_without_failing_task(self, tmp_path, monkeypatch, caplog, recover):
        from jiuwensymbiosis.agent import run_robot_task, trace
        from tests.mocks.scripted_agent import MOVE, Script, counts, robot

        logger = logging.getLogger("trace.write")
        original_handlers = logger.handlers.copy()
        cfg = Script(tmp_path, ("goto_xyzr", MOVE)).config
        cfg.modules.tracing.capture_loggers = [logger.name]
        # The trace directory cannot be created over an existing file.
        blocked = tmp_path / "blocked"
        blocked.write_text("keep", encoding="utf-8")
        cfg.modules.tracing.dir = str(blocked)
        monkeypatch.setattr(trace.logger, "handlers", [*trace.logger.handlers, caplog.handler])
        with robot() as session:
            result = run_robot_task(session, "move", cfg)
            assert result["output"] == "done" and counts(session) == (1, 0, 0)
            assert logger.handlers == original_handlers
            assert session._trace_rail._log_handler is None
            assert any("finalize during close failed" in msg and "blocked" in msg for msg in caplog.messages)
            if recover:
                blocked.unlink()
        assert session._trace_rail is None
        assert not session.cleanup_report().errors
        if recover:
            assert len(list(blocked.glob("*.json"))) == 1
        else:
            assert blocked.read_text(encoding="utf-8") == "keep"
