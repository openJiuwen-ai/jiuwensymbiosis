# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for jiuwensymbiosis.rails.recovery."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled, bind_cancel_token, current_cancel_token
from jiuwensymbiosis.errors import PreDispatchRefusal
from jiuwensymbiosis.rails.recovery import RECOVERY_PERFORMED_KEY, RecoveryRail, recover_session
from jiuwensymbiosis.tools.dispatch import ActionDispatch, begin_dispatch
from tests.helpers import FakeCtx, RecordingRailSink, make_mock_session


def failed_call(**kwargs):
    ctx = FakeCtx(**kwargs)
    begin_dispatch(ctx, ActionDispatch(started=True, finished=True, failed=True))
    return ctx


@pytest.fixture
def mock_session():
    return make_mock_session()


@pytest.mark.parametrize("stop_at", ["before", "suction", "gripper", "release", "env"])
def test_cancel_stops_recovery_before_any_further_attempt(stop_at):
    token = CancelToken()
    calls = []

    def release(name):
        calls.append(name)
        if stop_at == name:
            token.set()
        return {"ok": name == "env"}

    api = SimpleNamespace(
        deactivate_suction=lambda: release("suction"),
        open_gripper=lambda: release("gripper"),
        release_effector=lambda: release("release"),
        home=lambda: calls.append("home"),
    )
    env = SimpleNamespace(set_end_effector=lambda _: release("env"))
    session = SimpleNamespace(api=api, env=env, cancel_token=token)
    if stop_at == "before":
        token.set()
    assert recover_session(session, release=True, home=True, log_prefix="test") == (stop_at == "env", False)
    attempts = ["before", "suction", "gripper", "release", "env"]
    assert calls == attempts[1 : attempts.index(stop_at) + 1]


def test_recovery_shares_the_driver_cancel_context_and_restores_the_caller():
    caller = CancelToken()
    caller.set()
    token = CancelToken()
    seen = []

    def record_token():
        seen.append(current_cancel_token())

    api = SimpleNamespace(open_gripper=record_token, home=record_token)
    session = SimpleNamespace(api=api, cancel_token=token)
    with bind_cancel_token(caller):
        assert recover_session(session, release=True, home=True, log_prefix="test") == (True, True)
        assert current_cancel_token() is caller
        session.cancel_token = None
        assert recover_session(session, release=True, home=True, log_prefix="test") == (False, False)
    assert seen == [token, token]


def test_release_cancellation_propagates_without_fallback(mock_session):
    def cancel():
        raise RunCancelled

    mock_session.api.deactivate_suction = cancel
    with pytest.raises(RunCancelled):
        recover_session(mock_session, release=True, home=True, log_prefix="test")
    assert mock_session.api._call_log == []


def test_pre_dispatch_refusal_only_skips_one_release_method(mock_session):
    def refuse():
        raise PreDispatchRefusal("method unavailable")

    mock_session.api.deactivate_suction = refuse
    assert recover_session(mock_session, release=True, home=True, log_prefix="test") == (True, True)
    assert mock_session.api._call_log == ["open_gripper", "home"]


class TestIsWatched:
    @pytest.mark.parametrize(
        "tool_name",
        ["home", "close_gripper", "open_access", "close_access"],
        ids=["motion", "grasp", "open-access", "close-access"],
    )
    def test_default_tags_watched(self, mock_session, tool_name):
        rail = RecoveryRail(mock_session)
        assert rail._is_watched(tool_name, tool_args=None) is True

    def test_other_tool_not_watched_without_tags(self, mock_session):
        rail = RecoveryRail(mock_session)
        assert rail._is_watched("get_pose", tool_args=None) is False

    @pytest.mark.parametrize(
        ("tool_args", "expected"),
        [
            ({"action": "goto_xyzr", "params": {}}, True),
            ({"action": "open_access", "params": {"object_name": "drawer"}}, True),
            ('{"action": "goto_xyzr", "params": {"x": 1}}', True),
            ('{"action": "get_pose", "params": {}}', False),
            ("not-json{", False),
            (None, False),
        ],
        ids=["dict", "open-access", "json-string", "json-string-other-action", "malformed-json", "none"],
    )
    def test_robot_control_json_string_args(self, mock_session, tool_args, expected):
        """openjiuwen passes ToolCall.arguments as a JSON string (issue #17)."""
        rail = RecoveryRail(mock_session)
        assert rail._is_watched("robot_control", tool_args=tool_args) is expected


class TestRecoveryRail:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tool_name", "tool_args", "expected_call"),
        [
            ("close_gripper", {}, "home"),
            ("goto_xyzr", {"x": 100, "y": 0, "z": 300, "r": 0}, "home"),
        ],
        ids=["grasp", "motion"],
    )
    async def test_recovery_on_watched_exception(self, mock_session, tool_name, tool_args, expected_call):
        rail = RecoveryRail(mock_session)
        ctx = failed_call(tool_name=tool_name, tool_args=tool_args)
        await rail.on_tool_exception(ctx)
        assert any(expected_call in c for c in mock_session.api._call_log)

    @pytest.mark.asyncio
    async def test_json_string_args_recover_the_dispatched_action(self, mock_session):
        """A robot_control failure arrives with a JSON-string tool_args (issue #17)."""
        rail = RecoveryRail(mock_session)
        ctx = failed_call(
            tool_name="robot_control",
            tool_args='{"action": "goto_xyzr", "params": {"x": 100, "y": 0, "z": 300}}',
            exception=RuntimeError("driver lost connection mid-move"),
        )
        await rail.on_tool_exception(ctx)
        assert any(call == "home" for call in mock_session.api._call_log)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_name", ["open_access", "close_access"])
    async def test_access_failure_releases_then_homes(self, mock_session, tool_name):
        """A manipulation tag is watched. It is not ``motion``, so a held payload is released."""
        mock_session.env.holding_payload = True
        rail = RecoveryRail(mock_session)
        ctx = failed_call(tool_name=tool_name, tool_args={"object_name": "drawer"})
        await rail.on_tool_exception(ctx)
        log = mock_session.api._call_log
        release_at = next(i for i, call in enumerate(log) if call in {"deactivate_suction", "open_gripper"})
        home_at = next(i for i, call in enumerate(log) if call == "home")
        assert release_at < home_at

    @pytest.mark.asyncio
    async def test_safety_violation_skips_recovery(self, mock_session):
        """A pre-dispatch refusal must not home/release the arm (issue #15)."""
        from jiuwensymbiosis.errors import SafetyViolationError

        rail = RecoveryRail(mock_session)
        ctx = failed_call(
            tool_name="robot_control",
            tool_args='{"action": "goto_xyzr", "params": {"x": 0, "y": 0, "z": -10}}',
            exception=SafetyViolationError("SafetyRail: refusing goto_xyzr: z=-10 below z_floor=0"),
        )
        await rail.on_tool_exception(ctx)
        assert mock_session.api._call_log == []

    @pytest.mark.asyncio
    async def test_typed_safe_failure_skips_recovery(self, mock_session):
        class SafeFailure(RuntimeError):
            skip_recovery = True

        rail = RecoveryRail(mock_session)
        ctx = failed_call(tool_name="goto_xyzr", exception=SafeFailure("not reached"))
        await rail.on_tool_exception(ctx)
        assert mock_session.api._call_log == []

    @pytest.mark.asyncio
    async def test_wrapped_typed_safe_failure_skips_recovery(self, mock_session):
        class SafeFailure(RuntimeError):
            skip_recovery = True

        original = SafeFailure("IK rejected before dispatch")
        wrapped = RuntimeError("AbilityExecutionError")
        wrapped.__cause__ = original
        wrapped.cause = original
        rail = RecoveryRail(mock_session)
        ctx = failed_call(
            tool_name="robot_control",
            tool_args={"action": "goto_xyzr", "params": {"x": 100, "y": 0, "z": 300}},
            exception=wrapped,
        )

        await rail.on_tool_exception(ctx)

        assert mock_session.api._call_log == []

    @pytest.mark.asyncio
    async def test_cancellation_skips_recovery(self, mock_session):
        """A user stop must not be followed by release/home (docs promise this)."""

        assert RunCancelled.skip_recovery is True

        rail = RecoveryRail(mock_session)
        ctx = failed_call(tool_name="goto_xyzr", exception=RunCancelled("user cancelled"))
        await rail.on_tool_exception(ctx)
        assert mock_session.api._call_log == []

    @pytest.mark.asyncio
    async def test_wrapped_cancellation_skips_recovery(self, mock_session):

        wrapped = RuntimeError("AbilityExecutionError")
        wrapped.__cause__ = RunCancelled("user cancelled")
        wrapped.cause = wrapped.__cause__
        rail = RecoveryRail(mock_session)
        ctx = failed_call(
            tool_name="robot_control",
            tool_args='{"action": "goto_xyzr", "params": {}}',
            exception=wrapped,
        )
        await rail.on_tool_exception(ctx)

        assert mock_session.api._call_log == []

    @pytest.mark.asyncio
    async def test_implicit_exception_context_does_not_skip_real_failure_recovery(self, mock_session):
        class SafeFailure(RuntimeError):
            skip_recovery = True

        real_failure = None
        try:
            try:
                raise SafeFailure("pre-dispatch request rejected")
            except SafeFailure:
                # Deliberately implicit: this regression test proves that a
                # prior safe error in __context__ cannot suppress recovery.
                raise RuntimeError("transport failed while handling rejection")  # noqa: B904
        except RuntimeError as exc:
            real_failure = exc
            assert isinstance(exc.__context__, SafeFailure)

        rail = RecoveryRail(mock_session)
        assert real_failure is not None
        ctx = failed_call(tool_name="goto_xyzr", exception=real_failure)
        await rail.on_tool_exception(ctx)

        assert any(call == "home" for call in mock_session.api._call_log)

    @pytest.mark.asyncio
    async def test_adapter_recovery_home_is_preferred(self, mock_session):
        mock_session.api.recovery_home = lambda: mock_session.api._call_log.append("recovery_home")
        rail = RecoveryRail(mock_session)
        ctx = failed_call(tool_name="goto_xyzr", tool_args={"x": 100, "y": 0, "z": 300})
        await rail.on_tool_exception(ctx)
        assert "recovery_home" in mock_session.api._call_log
        assert not any(call == "home" for call in mock_session.api._call_log)

    @pytest.mark.asyncio
    async def test_motion_failure_preserves_confirmed_payload_during_home(self, mock_session):
        mock_session.env.holding_payload = True
        rail = RecoveryRail(mock_session)
        ctx = failed_call(tool_name="goto_xyzr", tool_args={"x": 100, "y": 0, "z": 300})

        await rail.on_tool_exception(ctx)

        assert any(call == "home" for call in mock_session.api._call_log)
        assert not any(call in {"deactivate_suction", "open_gripper"} for call in mock_session.api._call_log)

    @pytest.mark.asyncio
    async def test_reported_empty_payload_still_releases_before_home(self, mock_session):
        mock_session.env.holding_payload = False
        rail = RecoveryRail(mock_session)
        ctx = failed_call(tool_name="goto_xyzr", tool_args={"x": 100, "y": 0, "z": 300})

        await rail.on_tool_exception(ctx)

        assert any(call == "home" for call in mock_session.api._call_log)
        assert any(call in {"deactivate_suction", "open_gripper"} for call in mock_session.api._call_log)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tool_name", "tool_args"),
        [
            ("home", {}),
            ("robot_control", {"action": "home", "params": {}}),
        ],
        ids=["direct", "robot-control"],
    )
    async def test_failed_home_releases_but_does_not_retry_home(self, mock_session, tool_name, tool_args):
        rail = RecoveryRail(mock_session)
        ctx = failed_call(tool_name=tool_name, tool_args=tool_args)

        await rail.on_tool_exception(ctx)

        assert any(call in {"deactivate_suction", "open_gripper"} for call in mock_session.api._call_log)
        assert not any(call == "home" for call in mock_session.api._call_log)


class TestReleaseEffectorHook:
    """A body whose end effector is neither suction nor a parallel gripper."""

    @staticmethod
    def _session(calls, *, release_effector):
        class _Api:
            def home(self):
                calls.append("home")

        class _Env:
            def set_end_effector(self, closed):
                calls.append(f"set_end_effector({closed})")

        api = _Api()
        if release_effector is not None:
            api.release_effector = release_effector
        return SimpleNamespace(api=api, env=_Env())

    def test_release_effector_is_tried_before_the_env_fallback(self):
        calls = []
        session = self._session(calls, release_effector=lambda: calls.append("release_effector"))

        released_ok, home_ok = recover_session(session, release=True, home=True, log_prefix="test")

        assert (released_ok, home_ok) == (True, True)
        assert calls == ["release_effector", "home"]

    def test_env_fallback_still_runs_when_release_effector_fails(self):
        calls = []

        def _boom():
            calls.append("release_effector")
            raise RuntimeError("paddle servo offline")

        session = self._session(calls, release_effector=_boom)

        released_ok, _ = recover_session(session, release=True, home=True, log_prefix="test")

        assert released_ok is True
        assert calls == ["release_effector", "set_end_effector(False)", "home"]


class TestRecoveryRailTraceSink:
    @pytest.mark.asyncio
    async def test_recover_notifies_sink_with_result(self, mock_session):
        sink = RecordingRailSink()
        rail = RecoveryRail(mock_session, trace_sink=sink)
        ctx = failed_call(tool_name="goto_xyzr", tool_args={"x": 1, "y": 2, "z": 3})
        await rail.on_tool_exception(ctx)
        assert sink.events
        detail = sink.events[0][2]
        assert "home_ok" in detail
        assert detail["holding_payload"] is None
        assert detail["payload_preserved"] is False
        assert sink.events[0][3] is True  # mock home succeeds


class TestCancelledRunSkipsRecovery:
    """The abandoned helper thread must not move the robot after a user stop."""

    @pytest.mark.asyncio
    async def test_after_tool_call_does_not_move_when_cancelled(self, mock_session):

        token = CancelToken()
        token.set()
        mock_session.cancel_token = token
        rail = RecoveryRail(mock_session)
        ctx = failed_call(
            tool_name="robot_control",
            tool_args='{"action": "goto_xyzr", "params": {}}',
            tool_result=SimpleNamespace(success=False, data={"action": "goto_xyzr", "dispatched": True}),
        )

        await rail.after_tool_call(ctx)

        assert mock_session.api._call_log == []
        assert RECOVERY_PERFORMED_KEY not in ctx.extra

    @pytest.mark.asyncio
    async def test_on_tool_exception_does_not_move_when_cancelled(self, mock_session):

        token = CancelToken()
        token.set()
        mock_session.cancel_token = token
        rail = RecoveryRail(mock_session)
        ctx = failed_call(tool_name="goto_xyzr", exception=RuntimeError("driver timed out"))

        await rail.on_tool_exception(ctx)

        assert mock_session.api._call_log == []

    @pytest.mark.asyncio
    async def test_cancellation_during_payload_read_skips_recovery(self, mock_session, monkeypatch):
        from jiuwensymbiosis.agent.cancel import CancelToken

        token = mock_session.cancel_token = CancelToken()

        def read_payload(_):
            token.set()
            return False

        monkeypatch.setattr(type(mock_session.env), "holding_payload", property(read_payload), raising=False)
        ctx = failed_call(tool_name="goto_xyzr", exception=RuntimeError("driver timed out"))

        await RecoveryRail(mock_session).on_tool_exception(ctx)

        assert not mock_session.api._call_log
        assert RECOVERY_PERFORMED_KEY not in ctx.extra

    @pytest.mark.asyncio
    @pytest.mark.parametrize("release_ok", [True, False])
    async def test_cancellation_during_release_skips_remaining_commands(self, mock_session, monkeypatch, release_ok):
        from jiuwensymbiosis.agent.cancel import CancelToken

        token = mock_session.cancel_token = CancelToken()

        def release():
            mock_session.api._call_log.append("deactivate_suction")
            token.set()
            return {"ok": release_ok}

        monkeypatch.setattr(mock_session.api, "deactivate_suction", release)
        ctx = failed_call(tool_name="goto_xyzr", exception=RuntimeError("driver timed out"))

        await RecoveryRail(mock_session).on_tool_exception(ctx)

        assert mock_session.api._call_log == ["deactivate_suction"]

    @pytest.mark.asyncio
    async def test_uncancelled_run_still_recovers(self, mock_session):

        mock_session.cancel_token = CancelToken()
        rail = RecoveryRail(mock_session)
        ctx = failed_call(tool_name="goto_xyzr", exception=RuntimeError("driver timed out"))

        await rail.on_tool_exception(ctx)

        assert any(call == "home" for call in mock_session.api._call_log)


class TestAfterToolCallRecovery:
    """RobotControlTool reports adapter failures as ``ToolOutput(success=False)``.

    No exception fires for those, so recovery has to happen at ``after_tool_call``
    (issue #16). The ``dispatched`` marker distinguishes a real mid-motion failure
    from a call rejected before the adapter ran.
    """

    @staticmethod
    def _output(*, success: bool, dispatched: bool | None = None):
        data = None if dispatched is None else {"action": "goto_xyzr", "dispatched": dispatched}
        return SimpleNamespace(success=success, data=data)

    @pytest.mark.asyncio
    async def test_single_gripper_recovers_only_after_driver_failure(self, mock_session):
        from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool

        api = mock_session.api
        api.deactivate_suction = None  # Only the gripper can release on this body.
        tool = RobotControlTool(api)
        rail = RecoveryRail(mock_session)

        async def open_gripper(**params):
            args = {"action": "open_gripper", "params": params}
            output = await tool.invoke(args)
            await rail.after_tool_call(FakeCtx(tool_name="robot_control", tool_args=args, tool_result=output))
            return output

        refused = await open_gripper(effector="left")
        assert not refused.success and "omit effector" in refused.error
        assert api._call_log == []
        assert refused.data["dispatched"] is False
        assert (await open_gripper()).success
        assert api._call_log == ["open_gripper"]

        send = mock_session.env.set_suction

        def fail_once_after_send(on):
            send(on)
            mock_session.env.set_suction = send
            raise ValueError("driver failed after sending the command")

        mock_session.env.set_suction = fail_once_after_send
        api._call_log.clear()
        failed = await open_gripper()
        assert not failed.success and failed.data["dispatched"] is True
        assert api._call_log == ["open_gripper", "open_gripper", "home"]

    @pytest.mark.asyncio
    async def test_dispatched_failure_recovers_and_marks_context(self, mock_session):
        rail = RecoveryRail(mock_session)
        ctx = FakeCtx(
            tool_name="robot_control",
            tool_args='{"action": "goto_xyzr", "params": {"x": 100, "y": 0, "z": 300}}',
            tool_result=self._output(success=False, dispatched=True),
        )
        await rail.after_tool_call(ctx)

        assert any(call == "home" for call in mock_session.api._call_log)
        assert ctx.extra[RECOVERY_PERFORMED_KEY] is True

    @pytest.mark.asyncio
    async def test_rejected_before_dispatch_does_not_move(self, mock_session):
        rail = RecoveryRail(mock_session)
        ctx = FakeCtx(
            tool_name="robot_control",
            tool_args='{"action": "goto_xyzr", "params": {"x": 100}}',
            tool_result=self._output(success=False, dispatched=False),
        )
        await rail.after_tool_call(ctx)

        assert mock_session.api._call_log == []
        assert RECOVERY_PERFORMED_KEY not in ctx.extra

    @pytest.mark.asyncio
    async def test_successful_call_does_not_move(self, mock_session):
        rail = RecoveryRail(mock_session)
        ctx = FakeCtx(
            tool_name="robot_control",
            tool_args='{"action": "goto_xyzr", "params": {"x": 100, "y": 0, "z": 300}}',
            tool_result=self._output(success=True),
        )
        await rail.after_tool_call(ctx)

        assert mock_session.api._call_log == []

    @pytest.mark.asyncio
    async def test_dict_shaped_failure_from_the_loop_recovers(self, mock_session):
        """Some loops deliver ``{"ok": False, "data": ...}`` instead of a ToolOutput."""
        rail = RecoveryRail(mock_session)
        ctx = FakeCtx(
            tool_name="robot_control",
            tool_args='{"action": "goto_xyzr", "params": {}}',
            tool_result={"ok": False, "data": {"action": "goto_xyzr", "dispatched": True}},
        )
        await rail.after_tool_call(ctx)

        assert any(call == "home" for call in mock_session.api._call_log)
        assert ctx.extra[RECOVERY_PERFORMED_KEY] is True

    @pytest.mark.asyncio
    async def test_unattributable_result_is_treated_as_success(self, mock_session):
        """A shape without success/ok must not trigger motion."""
        rail = RecoveryRail(mock_session)
        for tool_result in ("failed", {"reason": "unknown"}, SimpleNamespace()):
            ctx = FakeCtx(
                tool_name="robot_control",
                tool_args='{"action": "goto_xyzr", "params": {}}',
                tool_result=tool_result,
            )
            await rail.after_tool_call(ctx)

        assert mock_session.api._call_log == []

    @pytest.mark.asyncio
    async def test_unwatched_action_does_not_move(self, mock_session):
        rail = RecoveryRail(mock_session)
        ctx = FakeCtx(
            tool_name="robot_control",
            tool_args='{"action": "get_pose", "params": {}}',
            tool_result=self._output(success=False, dispatched=True),
        )
        await rail.after_tool_call(ctx)

        assert mock_session.api._call_log == []


class TestAfterToolCallChainContract:
    """The hook must fire through openjiuwen's real callback manager.

    Unit tests above feed ``FakeCtx``/``SimpleNamespace``; this one registers the
    rail on a real ``AgentCallbackManager``, drives the real ``AFTER_TOOL_CALL``
    event with a real ``RobotControlTool`` output, and asserts the full recovery
    (release + home). It proves registration/dispatch/input shape, not that the
    whole agent loop emits the event — the framework owns that.
    """

    @pytest.mark.asyncio
    async def test_real_callback_chain_recovers_after_dispatched_tool_failure(self, mock_session):
        import json

        from jiuwensymbiosis.agent.abstractions import (
            AgentCallbackContext,
            AgentCallbackEvent,
            AgentCallbackManager,
            ToolCallInputs,
        )
        from jiuwensymbiosis.api.actions import ACTIONS, implements
        from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool

        class DriverFailure(RuntimeError):
            pass

        class FailingApi:
            capabilities = frozenset({"motion.cartesian"})

            @implements(ACTIONS["goto_xyzr"])
            def goto_xyzr(self, x, y, z, r=0.0, orientation_policy=None):
                raise DriverFailure("driver lost connection mid-move")

        output = await RobotControlTool(FailingApi()).invoke(
            {"action": "goto_xyzr", "params": {"x": 100, "y": 0, "z": 300}}
        )
        assert output.success is False
        assert output.data["dispatched"] is True

        manager = AgentCallbackManager("recovery-after-tool-e2e")
        agent = SimpleNamespace(agent_callback_manager=manager)
        ctx = AgentCallbackContext(
            agent=agent,
            inputs=ToolCallInputs(
                tool_name="robot_control",
                tool_args=json.dumps({"action": "goto_xyzr", "params": {"x": 100, "y": 0, "z": 300}}),
                tool_result=output,
            ),
        )
        try:
            await manager.register_rail(RecoveryRail(mock_session), agent)
            await manager.execute(AgentCallbackEvent.AFTER_TOOL_CALL, ctx)
        finally:
            await manager.clear()

        assert any(call == "home" for call in mock_session.api._call_log)
        assert any("deactivate_suction" in call for call in mock_session.api._call_log)
        assert ctx.extra[RECOVERY_PERFORMED_KEY] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True])
async def test_unknown_stop_vetoes_recovery_even_after_dispatch(mock_session, wrapped):
    failure = {"ok": False, "dispatched": True, "stop_confirmation": "unknown"}
    result = SimpleNamespace(success=True, data={"result": failure}) if wrapped else failure
    ctx = failed_call(tool_name="goto_xyzr", tool_result=result)
    await RecoveryRail(mock_session).after_tool_call(ctx)
    assert mock_session.api._call_log == []


def test_unconfirmed_stop_blocks_direct_recovery_and_fallback(mock_session):
    mock_session.env._stop_unconfirmed = True
    assert recover_session(mock_session, release=True, home=True, log_prefix="test") == (False, False)
    assert mock_session.api._call_log == []


def test_unknown_stop_during_release_suppresses_alternate_release_and_home(mock_session, monkeypatch):
    def release():
        mock_session.api._call_log.append("release")
        return {"ok": False, "stop_confirmation": "unknown"}

    monkeypatch.setattr(mock_session.api, "deactivate_suction", release)
    assert recover_session(mock_session, release=True, home=True, log_prefix="test") == (False, False)
    assert mock_session.api._call_log == ["release"]


def test_disconnected_cruzr_property_does_not_break_stop_detection():
    from types import SimpleNamespace

    from jiuwensymbiosis.adapters.cruzr import CruzrConfig, CruzrEnv
    from jiuwensymbiosis.rails.recovery import _stop_unconfirmed

    env = CruzrEnv(CruzrConfig())
    session = SimpleNamespace(env=env)
    assert not _stop_unconfirmed(session)
    session.driver = SimpleNamespace(_stop_unconfirmed=True)
    assert _stop_unconfirmed(session)
