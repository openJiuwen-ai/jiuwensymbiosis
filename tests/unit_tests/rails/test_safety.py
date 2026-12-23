# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for jiuwensymbiosis.rails.safety."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from jiuwensymbiosis.agent.abstractions import AbortError
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.errors import SAFETY_ERROR_CODE_KEY, SafetyViolationError
from jiuwensymbiosis.rails.safety import SafetyRail
from tests.helpers import FakeCtx, RecordingRailSink, make_mock_session
from tests.mocks.mock_api import MockApi
from tests.mocks.mock_dual_arm import MockDualArmSession


@pytest.fixture
def mock_session():
    return make_mock_session()


GOTO_ARGS = {"x": 100, "y": 0, "z": 200, "r": 0}


class TestSafetyRailZFloor:
    def test_sync_validation_reuses_same_policy(self, mock_session):
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        with pytest.raises(ValueError, match="below z_floor"):
            rail.validate_motion("goto_pose", {"pose": {"x": 100, "y": 0, "z": 30}})

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tool_name", "tool_args"),
        [
            ("goto_xyzr", GOTO_ARGS),
            ("get_pose", {}),
        ],
        ids=["motion-above-floor", "non-motion"],
    )
    async def test_safe_calls_pass(self, mock_session, tool_name, tool_args):
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        ctx = FakeCtx(tool_name=tool_name, tool_args=tool_args)
        await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_z_below_floor_raises(self, mock_session):
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        ctx = FakeCtx(tool_name="goto_xyzr", tool_args={"x": 100, "y": 0, "z": 30, "r": 0})
        with pytest.raises(AbortError, match="below z_floor"):
            await rail.before_tool_call(ctx)

    def test_sync_validation_rejects_non_finite_coordinate(self, mock_session):
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        with pytest.raises(ValueError, match="non-finite"):
            rail.validate_motion("goto_pose", {"pose": {"x": 100, "y": 0, "z": float("nan")}})


class TestMoveDirectionPolicy:
    """Relative nudges are resolved to a tip target before the tool starts."""

    def test_watched_for_a_cartesian_body(self, mock_session):
        assert "move_direction" in SafetyRail(mock_session).watch_tools

    def test_move_direction_is_always_watched_without_cartesian_cap(self):
        session = SimpleNamespace(
            env=SimpleNamespace(capabilities=frozenset()), api=SimpleNamespace(capabilities=frozenset())
        )
        assert "move_direction" in SafetyRail(session).watch_tools

    def test_down_uses_the_live_tip_and_the_rail_floor(self, mock_session):
        # Mock home is z=250. down 220 mm lands at 30, under the rail floor and
        # still above the env floor of 0. The env check alone would allow it.
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        with pytest.raises(SafetyViolationError, match="below z_floor"):
            rail.validate_motion("move_direction", {"direction": "down", "distance_mm": 220})

    def test_in_bounds_relative_move_passes(self, mock_session):
        rail = SafetyRail(mock_session, z_floor_mm=50.0, xy_bounds_mm=(0, -300, 500, 300))
        rail.validate_motion("move_direction", {"direction": "left", "distance_mm": 20})

    @pytest.mark.asyncio
    async def test_independent_get_pose_does_not_choose_a_different_target(self):
        """An independent tip read must not change the target the rail approved."""
        from jiuwensymbiosis.api import defaults

        class _Env:
            z_min_safe = 0.0
            workspace_bounds = None
            tool_offset_mm = 0
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self):
                self.dispatched = []

            def get_flange_pose(self):
                return SimpleNamespace(x=0.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0)

            def move_to_flange(self, pose):
                self.dispatched.append(pose)

        class _Api:
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self, env):
                self.env = env

            def get_pose(self):
                # Would land at z=15, under a 20 mm floor, if the rail trusted it.
                return {"x": 0.0, "y": 0.0, "z": 30.0}

        env = _Env()
        api = _Api(env)
        rail = SafetyRail(SimpleNamespace(env=env, api=api), z_floor_mm=20.0)
        ctx = FakeCtx(tool_name="move_direction", tool_args={"direction": "down", "distance_mm": 15})
        await rail.before_tool_call(ctx)
        result = defaults.move_direction(api, "down", 15)
        await rail.after_tool_call(ctx)
        assert len(env.dispatched) == 1
        assert env.dispatched[0].z == 185.0
        assert result["pose"]["z"] == 185.0

    def test_unreadable_flange_pose_fails_closed(self):
        def _boom():
            raise RuntimeError("link down")

        session = SimpleNamespace(
            env=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                get_flange_pose=_boom,
            ),
            api=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                get_pose=lambda: {"x": 0.0, "y": 0.0, "z": 200.0},
            ),
        )
        rail = SafetyRail(session, z_floor_mm=0.0)
        with pytest.raises(SafetyViolationError, match="unreadable") as info:
            rail.validate_motion("move_direction", {"direction": "up", "distance_mm": 10})
        assert info.value.code == "pose_feedback_unavailable"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "pose", [None, {"z": 100}, {"x": 0, "y": 0, "z": float("nan")}, {"x": 0, "y": 0, "z": 100, "rz": None}]
    )
    async def test_bad_pose_reaches_executor_as_feedback_failure(self, mock_session, monkeypatch, pose):
        monkeypatch.setattr(mock_session.env, "get_flange_pose", lambda: pose)
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(
            tool_name="robot_control",
            tool_args={"action": "move_direction", "params": {"direction": "up", "distance_mm": 10}},
        )
        with pytest.raises(AbortError) as info:
            await rail.before_tool_call(ctx)
        assert isinstance(info.value.cause, SafetyViolationError)
        assert info.value.cause.code == ctx.extra[SAFETY_ERROR_CODE_KEY] == "pose_feedback_unavailable"
        assert not hasattr(mock_session.api, "_jw_approved_direction_target")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("missing", [True, False], ids=["missing", "read-error"])
    async def test_unavailable_session_env_cannot_borrow_another_pose(self, missing):
        class BrokenSession:
            @property
            def env(self):
                raise OSError("disconnected")

        session = SimpleNamespace() if missing else BrokenSession()
        session.api = SimpleNamespace(env=SimpleNamespace(get_flange_pose=lambda: pytest.fail("wrong environment")))
        rail = SafetyRail(session, watch_tools={"move_direction"})
        ctx = FakeCtx(tool_name="move_direction", tool_args={"direction": "up", "distance_mm": 10})
        with pytest.raises(AbortError) as info:
            await rail.before_tool_call(ctx)
        assert info.value.cause.code == ctx.extra[SAFETY_ERROR_CODE_KEY] == "pose_feedback_unavailable"
        assert not hasattr(session.api, "_jw_approved_direction_target")

    @pytest.mark.asyncio
    async def test_cancelled_pose_read_aborts_without_publishing_a_feedback_error(self, mock_session, monkeypatch):
        from jiuwensymbiosis.agent.cancel import RunCancelled

        def cancelled():
            raise RunCancelled("stopped")

        monkeypatch.setattr(mock_session.env, "get_flange_pose", cancelled)
        ctx = FakeCtx(tool_name="move_direction", tool_args={"direction": "up", "distance_mm": 10})
        with pytest.raises(AbortError) as info:
            await SafetyRail(mock_session).before_tool_call(ctx)
        assert isinstance(info.value.cause, RunCancelled)
        assert SAFETY_ERROR_CODE_KEY not in ctx.extra

    def test_get_pose_failure_is_ignored_when_the_flange_is_readable(self):
        def _boom():
            raise RuntimeError("link down")

        session = SimpleNamespace(
            env=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                get_flange_pose=lambda: SimpleNamespace(x=0.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0),
            ),
            api=SimpleNamespace(capabilities=frozenset({"motion.cartesian"}), get_pose=_boom),
        )
        rail = SafetyRail(session, z_floor_mm=0.0)
        rail.validate_motion("move_direction", {"direction": "up", "distance_mm": 10})

    def test_falls_back_to_flange_when_the_api_has_no_get_pose(self):
        session = SimpleNamespace(
            env=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                get_flange_pose=lambda: SimpleNamespace(x=0.0, y=0.0, z=10.0),
            ),
            api=SimpleNamespace(capabilities=frozenset({"motion.cartesian"})),
        )
        rail = SafetyRail(session, z_floor_mm=20.0)
        with pytest.raises(SafetyViolationError, match="below z_floor"):
            rail.validate_motion("move_direction", {"direction": "up", "distance_mm": 5})

    @pytest.mark.asyncio
    async def test_before_tool_call_aborts_and_skips_recovery(self, mock_session):
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        ctx = FakeCtx(tool_name="move_direction", tool_args={"direction": "down", "distance_mm": 220})
        with pytest.raises(AbortError, match="below z_floor") as info:
            await rail.before_tool_call(ctx)
        assert info.value.cause.skip_recovery is True

    def test_nonzero_offset_without_tip_pose_fails_closed(self):
        session = SimpleNamespace(
            env=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                tool_offset_mm=135.8,
                get_flange_pose=lambda: SimpleNamespace(x=0.0, y=0.0, z=200.0),
            ),
            api=SimpleNamespace(capabilities=frozenset({"motion.cartesian"})),
        )
        rail = SafetyRail(session, z_floor_mm=0.0)
        with pytest.raises(SafetyViolationError, match="tool_offset_mm"):
            rail.validate_motion("move_direction", {"direction": "up", "distance_mm": 5})

    def test_non_string_direction_is_a_marked_refusal(self, mock_session, monkeypatch):
        monkeypatch.setattr(mock_session.env, "get_flange_pose", lambda: pytest.fail("unexpected pose read"))
        rail = SafetyRail(mock_session, z_floor_mm=0.0)
        with pytest.raises(SafetyViolationError, match="unknown direction") as info:
            rail.validate_motion("move_direction", {"direction": 5, "distance_mm": 10})
        assert info.value.skip_recovery is True
        assert info.value.code == "safety_rejected"

    @pytest.mark.asyncio
    async def test_a_second_pose_sample_cannot_cross_the_rail_floor(self):
        """Rail z=120 / action z=105 must not command z=90 below a 100 mm floor."""
        from jiuwensymbiosis.api import defaults
        from tests.helpers import FakeCtx

        class _ShiftingEnv:
            z_min_safe = 0.0
            workspace_bounds = None
            tool_offset_mm = 0
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self):
                self.readings = [120.0, 105.0]
                self.dispatched = []

            def get_flange_pose(self):
                z = self.readings.pop(0) if self.readings else 105.0
                return SimpleNamespace(x=0.0, y=0.0, z=z, rx=180.0, ry=0.0, rz=0.0)

            def move_to_flange(self, pose):
                self.dispatched.append(pose)

        class _Api:
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self, env):
                self.env = env

            def get_pose(self):
                return defaults.pose_to_dict(self.env.get_flange_pose())

        env = _ShiftingEnv()
        api = _Api(env)
        session = SimpleNamespace(env=env, api=api)
        rail = SafetyRail(session, z_floor_mm=100.0)
        ctx = FakeCtx(tool_name="move_direction", tool_args={"direction": "down", "distance_mm": 15})
        await rail.before_tool_call(ctx)
        defaults.move_direction(api, "down", 15)
        await rail.after_tool_call(ctx)
        assert len(env.dispatched) == 1
        assert env.dispatched[0].z == 105.0
        assert env.dispatched[0].z >= 100.0
        assert env.readings == [105.0]

    @pytest.mark.asyncio
    async def test_action_pose_read_failure_skips_recovery(self):
        from jiuwensymbiosis.api import defaults
        from jiuwensymbiosis.api.actions import MOVE_DIRECTION, implements
        from jiuwensymbiosis.errors import PreDispatchRefusal, find_skip_recovery_exception
        from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool

        class _DeadEnv:
            z_min_safe = 0.0
            workspace_bounds = None
            capabilities = frozenset({"motion.cartesian"})
            homed = False
            released = False
            dispatched = []

            def get_flange_pose(self):
                raise RuntimeError("link down")

            def move_to_flange(self, pose):
                self.dispatched.append(pose)

            def home(self):
                self.homed = True

            def release_effector(self):
                self.released = True

        class _Api:
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self, env):
                self.env = env

            @implements(MOVE_DIRECTION)
            def move_direction(self, direction: str, distance_mm: float):
                return defaults.move_direction(self, direction, distance_mm)

        env = _DeadEnv()
        with pytest.raises(PreDispatchRefusal, match="unreadable") as info:
            defaults.move_direction(_Api(env), "down", 15)
        assert env.dispatched == []
        assert find_skip_recovery_exception(info.value) is info.value
        result = await RobotControlTool(_Api(env)).invoke(
            {"action": "move_direction", "params": {"direction": "down", "distance_mm": 15}}
        )
        assert result.success is False
        assert result.data["dispatched"] is False
        assert result.data["skip_recovery"] is True
        assert env.dispatched == []
        assert env.homed is False
        assert env.released is False

    def test_nonzero_offset_without_converter_fails_closed_even_with_get_pose(self):
        session = SimpleNamespace(
            env=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                tool_offset_mm=135.8,
                get_flange_pose=lambda: SimpleNamespace(x=0.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0),
            ),
            api=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                get_pose=lambda: {"x": 0.0, "y": 0.0, "z": 200.0},
            ),
        )
        rail = SafetyRail(session, z_floor_mm=0.0)
        with pytest.raises(SafetyViolationError, match="tool_offset_mm"):
            rail.validate_motion("move_direction", {"direction": "up", "distance_mm": 5})

    def test_non_numeric_tool_offset_is_refused(self):
        session = SimpleNamespace(
            env=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                tool_offset_mm="wide",
                get_flange_pose=lambda: SimpleNamespace(x=0.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0),
            ),
            api=SimpleNamespace(capabilities=frozenset({"motion.cartesian"})),
        )
        rail = SafetyRail(session, z_floor_mm=0.0)
        with pytest.raises(SafetyViolationError, match="tool_offset_mm"):
            rail.validate_motion("move_direction", {"direction": "up", "distance_mm": 5})

    def test_mapping_pose_is_resolved_and_checked(self):
        session = SimpleNamespace(
            env=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                tool_offset_mm=0,
                get_flange_pose=lambda: {"x": 0.0, "y": 0.0, "z": 30.0, "rx": 180.0, "ry": 0.0, "rz": 0.0},
            ),
            api=SimpleNamespace(capabilities=frozenset({"motion.cartesian"})),
        )
        rail = SafetyRail(session, z_floor_mm=20.0)
        with pytest.raises(SafetyViolationError, match="below z_floor"):
            rail.validate_motion("move_direction", {"direction": "down", "distance_mm": 15})

    def test_converter_error_fails_closed(self):
        def _boom(_flange):
            raise RuntimeError("bad calibration")

        session = SimpleNamespace(
            env=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                tool_offset_mm=0,
                get_flange_pose=lambda: SimpleNamespace(x=0.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0),
            ),
            api=SimpleNamespace(capabilities=frozenset({"motion.cartesian"}), flange_to_tip=_boom),
        )
        rail = SafetyRail(session, z_floor_mm=0.0)
        with pytest.raises(SafetyViolationError, match="unreadable") as info:
            rail.validate_motion("move_direction", {"direction": "up", "distance_mm": 5})
        assert info.value.skip_recovery is True
        assert info.value.code == "pose_feedback_unavailable"

    def test_converter_bad_shape_fails_closed(self):
        session = SimpleNamespace(
            env=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                tool_offset_mm=0,
                get_flange_pose=lambda: SimpleNamespace(x=0.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0),
            ),
            api=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                flange_to_tip=lambda _flange: {"xy": 1.0},
            ),
        )
        rail = SafetyRail(session, z_floor_mm=0.0)
        with pytest.raises(SafetyViolationError, match="unreadable") as info:
            rail.validate_motion("move_direction", {"direction": "up", "distance_mm": 5})
        assert info.value.skip_recovery is True

    @pytest.mark.asyncio
    async def test_explicitly_unwatched_move_direction_still_runs(self):
        """Excluding the tool means no envelope check and no rewritten target."""
        from jiuwensymbiosis.api import defaults

        class _Env:
            z_min_safe = 0.0
            workspace_bounds = None
            tool_offset_mm = 0
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self):
                self.dispatched = []

            def get_flange_pose(self):
                return SimpleNamespace(x=0.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0)

            def move_to_flange(self, pose):
                self.dispatched.append(pose)

        class _Api:
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self, env):
                self.env = env

        env = _Env()
        api = _Api(env)
        # A watched rail would reject down 160 mm under a 50 mm floor (200-160=40).
        rail = SafetyRail(SimpleNamespace(env=env, api=api), z_floor_mm=50.0, watch_tools={"goto_xyzr"})
        ctx = FakeCtx(tool_name="move_direction", tool_args={"direction": "down", "distance_mm": 160})
        await rail.before_tool_call(ctx)
        result = defaults.move_direction(api, "down", 160)
        await rail.after_tool_call(ctx)
        assert len(env.dispatched) == 1
        assert env.dispatched[0].z == 40.0
        assert result["pose"]["z"] == 40.0

    @pytest.mark.asyncio
    async def test_action_uses_the_stashed_target_even_if_the_getter_later_fails(self):
        """After the rail approves a target, the action must not need another pose read."""
        from jiuwensymbiosis.api import defaults

        class _Env:
            z_min_safe = 0.0
            workspace_bounds = None
            tool_offset_mm = 0
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self):
                self.dispatched = []

            def get_flange_pose(self):
                return SimpleNamespace(x=0.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0)

            def move_to_flange(self, pose):
                self.dispatched.append(pose)

        class _Api:
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self, env):
                self.env = env

        env = _Env()
        api = _Api(env)
        rail = SafetyRail(SimpleNamespace(env=env, api=api), z_floor_mm=0.0)
        ctx = FakeCtx(tool_name="move_direction", tool_args={"direction": "down", "distance_mm": 15})
        await rail.before_tool_call(ctx)
        assert getattr(api, "_jw_approved_direction_target", None) is not None

        def _boom():
            raise RuntimeError("link down after precheck")

        env.get_flange_pose = _boom
        result = defaults.move_direction(api, "down", 15)
        await rail.after_tool_call(ctx)
        assert len(env.dispatched) == 1
        assert env.dispatched[0].z == 185.0
        assert result["pose"]["z"] == 185.0
        assert getattr(api, "_jw_approved_direction_target", None) is None

    @pytest.mark.asyncio
    async def test_cancelled_before_after_does_not_reuse_a_stale_target(self):
        from jiuwensymbiosis.api import defaults

        class _Env:
            z_min_safe = 0.0
            workspace_bounds = None
            tool_offset_mm = 0
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self):
                self.z = 200.0
                self.dispatched = []

            def get_flange_pose(self):
                return SimpleNamespace(x=0.0, y=0.0, z=self.z, rx=180.0, ry=0.0, rz=0.0)

            def move_to_flange(self, pose):
                self.dispatched.append(pose)

        class _Api:
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self, env):
                self.env = env

        env = _Env()
        api = _Api(env)
        rail = SafetyRail(SimpleNamespace(env=env, api=api), z_floor_mm=0.0)
        first = FakeCtx(tool_name="move_direction", tool_args={"direction": "down", "distance_mm": 15})
        await rail.before_tool_call(first)
        # Simulate CancelledError skipping after_tool_call: a stash may still be present.
        env.z = 250.0
        second = FakeCtx(tool_name="move_direction", tool_args={"direction": "down", "distance_mm": 15})
        await rail.before_tool_call(second)
        defaults.move_direction(api, "down", 15)
        await rail.after_tool_call(second)
        assert len(env.dispatched) == 1
        assert env.dispatched[0].z == 235.0


class TestSafetyRailXYBounds:
    @pytest.mark.asyncio
    async def test_within_bounds_passes(self, mock_session):
        rail = SafetyRail(mock_session, xy_bounds_mm=(0, -300, 500, 300))
        ctx = FakeCtx(tool_name="goto_xyzr", tool_args={"x": 250, "y": 0, "z": 200, "r": 0})
        await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool_args",
        [
            {"x": 600, "y": 0, "z": 200, "r": 0},
            {"x": 250, "y": -400, "z": 200, "r": 0},
        ],
        ids=["x-out", "y-out"],
    )
    async def test_out_of_bounds_raises(self, mock_session, tool_args):
        rail = SafetyRail(mock_session, xy_bounds_mm=(0, -300, 500, 300))
        ctx = FakeCtx(tool_name="goto_xyzr", tool_args=tool_args)
        with pytest.raises(AbortError, match="out of bounds"):
            await rail.before_tool_call(ctx)


class TestSafetyRailXYFromEnv:
    """SafetyRail(session) with no xy_bounds_mm enforces XY from env.workspace_bounds."""

    @pytest.fixture
    def bounded_session(self):
        env = MockArmEnv(workspace_bounds=(0.0, -300.0, 500.0, 300.0))
        api = MockApi(env)
        return make_mock_session(name="bounded", env=env, api=api)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("rail_kwargs", "tool_args", "should_raise"),
        [
            ({}, {"x": 250, "y": 0, "z": 200, "r": 0}, False),
            ({}, {"x": 600, "y": 0, "z": 200, "r": 0}, True),
            ({"enforce_xy_from_env": False}, {"x": 600, "y": 0, "z": 200, "r": 0}, False),
            ({"xy_bounds_mm": (0, 0, 100, 100)}, {"x": 250, "y": 0, "z": 200, "r": 0}, True),
        ],
        ids=["within-env-bounds", "outside-env-bounds", "env-fallback-disabled", "explicit-bounds-precedence"],
    )
    async def test_env_bounds_policy(self, bounded_session, rail_kwargs, tool_args, should_raise):
        rail = SafetyRail(bounded_session, **rail_kwargs)
        ctx = FakeCtx(tool_name="goto_xyzr", tool_args=tool_args)
        if should_raise:
            with pytest.raises(AbortError, match="out of bounds"):
                await rail.before_tool_call(ctx)
        else:
            await rail.before_tool_call(ctx)

    def test_resolve_xy_bounds_reads_env(self, bounded_session):
        rail = SafetyRail(bounded_session)
        assert rail._resolve_xy_bounds("goto_xyzr") == (0.0, -300.0, 500.0, 300.0)


class TestSafetyRailRobotControlUnwrap:
    @pytest.mark.asyncio
    async def test_robot_control_unwrap(self, mock_session):
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        ctx = FakeCtx(
            tool_name="robot_control",
            tool_args={"action": "goto_xyzr", "params": {"x": 100, "y": 0, "z": 30, "r": 0}},
        )
        with pytest.raises(AbortError, match="below z_floor"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_resolve_z_floor_from_env(self, mock_session):
        rail = SafetyRail(mock_session)
        z = rail._resolve_z_floor("goto_xyzr")
        assert z == 0.0


class TestSafetyRailStringToolArgs:
    """openjiuwen delivers tool_args as a JSON *string* (ToolCall.arguments is
    typed str) — the dict only materialises inside the tool's invoke, *after*
    rails run. SafetyRail must parse the string itself or its z/XY checks
    silently no-op (the bug these tests pin down)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("rail_kwargs", "tool_name", "tool_args", "error_match"),
        [
            ({"z_floor_mm": 50.0}, "goto_xyzr", '{"x": 100, "y": 0, "z": 30, "r": 0}', "below z_floor"),
            (
                {"xy_bounds_mm": (0, -300, 500, 300)},
                "goto_xyzr",
                '{"x": 600, "y": 0, "z": 200, "r": 0}',
                "out of bounds",
            ),
            (
                {"z_floor_mm": 50.0},
                "robot_control",
                '{"action": "goto_xyzr", "params": {"x": 100, "y": 0, "z": 30, "r": 0}}',
                "below z_floor",
            ),
            (
                {"xy_bounds_mm": (0, -300, 500, 300)},
                "robot_control",
                '{"action": "goto_xyzr", "params": {"x": 600, "y": 0, "z": 200, "r": 0}}',
                "out of bounds",
            ),
            (
                {"z_floor_mm": 50.0, "xy_bounds_mm": (0, -300, 500, 300)},
                "goto_xyzr",
                '{"x": 250, "y": 0, "z": 200, "r": 0}',
                None,
            ),
            # SO-101 nested pose (goto_pose ships x/y/z inside a pose object);
            # SafetyRail must unpack it for Z/XY checks.
            (
                {"z_floor_mm": 50.0},
                "goto_pose",
                '{"pose": {"x": 100, "y": 0, "z": 30, "rx": 180, "ry": 0, "rz": 0}}',
                "below z_floor",
            ),
            (
                {"xy_bounds_mm": (0, -300, 500, 300)},
                "goto_pose",
                '{"pose": {"x": 600, "y": 0, "z": 200, "rx": 180, "ry": 0, "rz": 0}}',
                "out of bounds",
            ),
            (
                {"z_floor_mm": 50.0, "xy_bounds_mm": (0, -300, 500, 300)},
                "robot_control",
                '{"action": "goto_pose", "params": {"pose": {"x": 100, "y": 0, "z": 30, "rx": 180, "ry": 0, "rz": 0}}}',
                "below z_floor",
            ),
            (
                {"xy_bounds_mm": (0, -300, 500, 300)},
                "robot_control",
                '{"action": "goto_pose", "params": {"pose": {"x": 600, "y": 0, "z": 200, "rx": 180, "ry": 0, "rz": 0}}}',
                "out of bounds",
            ),
            (
                {"z_floor_mm": 50.0, "xy_bounds_mm": (0, -300, 500, 300)},
                "goto_pose",
                '{"pose": {"x": 250, "y": 0, "z": 200, "rx": 180, "ry": 0, "rz": 0}}',
                None,
            ),
            ({"z_floor_mm": 50.0}, "goto_xyzr", "not-json{", None),
            # Cut short: openjiuwen closes the open brackets and runs it, so it is judged repaired.
            (
                {"xy_bounds_mm": (0, -300, 500, 300)},
                "goto_xyzr",
                '{"x": 600, "y": 0, "z": 200, "r": 0',
                "out of bounds",
            ),
            (
                {"z_floor_mm": 50.0},
                "robot_control",
                '{"action": "goto_xyzr", "params": {"x": 100, "y": 0, "z": 30, "r": 0',
                "below z_floor",
            ),
        ],
        ids=[
            "direct-z-low",
            "direct-x-out",
            "robot-control-z-low",
            "robot-control-x-out",
            "safe",
            "nested-pose-z-low",
            "nested-pose-x-out",
            "robot-control-nested-pose-z-low",
            "robot-control-nested-pose-x-out",
            "nested-pose-safe",
            "malformed",
            "truncated-x-out",
            "truncated-robot-control-z-low",
        ],
    )
    async def test_string_args_policy(self, mock_session, rail_kwargs, tool_name, tool_args, error_match):
        rail = SafetyRail(mock_session, **rail_kwargs)
        ctx = FakeCtx(tool_name=tool_name, tool_args=tool_args)
        if error_match:
            with pytest.raises(AbortError, match=error_match):
                await rail.before_tool_call(ctx)
        else:
            await rail.before_tool_call(ctx)


class TestSafetyRailTraceSink:
    @pytest.mark.asyncio
    async def test_reject_notifies_sink(self, mock_session):
        sink = RecordingRailSink()
        rail = SafetyRail(mock_session, z_floor_mm=50.0, trace_sink=sink)
        ctx = FakeCtx(tool_name="goto_xyzr", tool_args={"x": 100, "y": 0, "z": 30})
        with pytest.raises(AbortError):
            await rail.before_tool_call(ctx)
        assert sink.events
        assert sink.events[0][0] == "SafetyRail"
        assert sink.events[0][3] is False


class TestSafetyRailJointLimits:
    LIMITS = {"J1": (-360.0, 360.0), "J2": (-135.0, 135.0), "J3": (-135.0, 135.0)}

    @pytest.mark.asyncio
    async def test_within_limits_passes(self, mock_session):
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": {"J1": 0.0, "J2": 0.0}})
        await rail.before_tool_call(ctx)  # no raise

    @pytest.mark.asyncio
    async def test_out_of_limits_raises_with_name_and_range(self, mock_session):
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": {"J2": -150.0}})
        with pytest.raises(AbortError, match=r"J2=-150\.0 out of limits \[-135\.0, 135\.0\]"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_a_partial_command_is_legal(self, mock_session):
        """Naming one joint is a whole command — the rest are held. The old vector form had a
        length check here; addressing by name removes the concept."""
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": {"J2": 10.0}})
        await rail.before_tool_call(ctx)  # no raise

    @pytest.mark.asyncio
    async def test_empty_targets_raises(self, mock_session):
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": {}})
        with pytest.raises(AbortError, match="name at least one joint"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")], ids=["nan", "inf", "-inf"])
    async def test_non_finite_raises(self, mock_session, bad):
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": {"J2": bad}})
        with pytest.raises(AbortError, match="non-finite"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_missing_targets_raises(self, mock_session):
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_joint", tool_args={})
        with pytest.raises(AbortError, match="missing required joint targets"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_wrong_type_targets_raises(self, mock_session):
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": [0.0, 0.0]})
        with pytest.raises(AbortError, match="targets must be a mapping"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_robot_control_unwrap_move_joint(self, mock_session):
        """move_joint dispatched via robot_control is unwrapped and checked."""
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(
            tool_name="robot_control",
            tool_args={"action": "move_joint", "params": {"targets": {"J2": -150.0}}},
        )
        with pytest.raises(AbortError, match="J2=-150.0 out of limits"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("params", [None, ""])
    async def test_robot_control_with_no_params_is_judged_as_its_action(self, mock_session, params):
        """RobotControlTool runs the named action with ``params or {}``: the rail must judge that action."""
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="robot_control", tool_args={"action": "move_joint", "params": params})
        with pytest.raises(AbortError, match="missing required joint targets"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_string_args_move_joint(self, mock_session):
        """tool_args arrives as a JSON string (openjiuwen contract)."""
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_joint", tool_args='{"targets": {"J2": -150.0}}')
        with pytest.raises(AbortError, match="J2=-150.0 out of limits"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_explicit_limits_precedence_over_env(self, mock_session):
        """Explicit joint_limits kwarg wins over env.joint_limits."""
        mock_session.env.joint_limits = self.LIMITS
        explicit = {"J1": (-10.0, 10.0), "J2": (-10.0, 10.0), "J3": (-10.0, 10.0)}
        rail = SafetyRail(mock_session, joint_limits=explicit)
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": {"J2": 50.0}})
        with pytest.raises(AbortError, match=r"J2=50\.0 out of limits \[-10\.0, 10\.0\]"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_no_limits_skips_range_check(self, mock_session):
        mock_session.env.joint_limits = None
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": {"anything": 0.0}})
        await rail.before_tool_call(ctx)  # no raise — no limits to check against

    @pytest.mark.asyncio
    async def test_no_limits_still_rejects_non_finite(self, mock_session):
        """Without limits, the universal finite-check still fires."""
        mock_session.env.joint_limits = None
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": {"J2": float("nan")}})
        with pytest.raises(AbortError, match="non-finite"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_reject_notifies_sink(self, mock_session):
        sink = RecordingRailSink()
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session, trace_sink=sink)
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": {"J2": -150.0}})
        with pytest.raises(AbortError):
            await rail.before_tool_call(ctx)
        assert sink.events
        assert sink.events[0][0] == "SafetyRail"
        assert sink.events[0][3] is False

    def test_resolve_joint_limits_reads_env(self, mock_session):
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        assert rail._resolve_joint_limits("move_joint") == self.LIMITS

    def test_resolve_joint_limits_none(self, mock_session):
        mock_session.env.joint_limits = None
        rail = SafetyRail(mock_session)
        assert rail._resolve_joint_limits("move_joint") is None

    @pytest.mark.asyncio
    async def test_malformed_env_joint_limits_reject_move_joint(self, mock_session):
        """A MalformedJointLimit from env.joint_limits must refuse the tool, not run it."""
        from jiuwensymbiosis.kinematics.urdf_chain import MalformedJointLimit

        inner = mock_session.env
        exc = MalformedJointLimit("robot.urdf: joint 'L_shoulder' has a one-sided <limit> (lower=0.0, upper=None)")

        class _EnvProxy:
            def __getattr__(self, name):
                if name == "joint_limits":
                    raise exc
                return getattr(inner, name)

        mock_session.env = _EnvProxy()
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": {"L_shoulder": 0.1}})
        with pytest.raises(AbortError, match="L_shoulder") as caught:
            await rail.before_tool_call(ctx)
        message = str(caught.value)
        assert "robot.urdf" in message
        assert "unreadable" in message
        cause = getattr(caught.value, "cause", None)
        assert isinstance(cause, SafetyViolationError)


class TestNamedJointIsWatchedToo:
    """``move_named_joint`` is how a plan says "raise the arm" — the one path to a single
    joint, so an angle the model invented must be checked like any other motion.

    Watched off ``motion.joint``, the same capability that gates the action itself, so the
    two can never disagree about whether the body has it.
    """

    LIMITS = {"J1": (-90.0, 90.0), "J2": (-120.0, 120.0)}

    @pytest.fixture
    def joint_session(self):
        env = MockArmEnv()
        env.capabilities = frozenset(env.capabilities | {"motion.joint"})
        return make_mock_session(name="jointed", env=env, api=MockApi(env))

    def test_it_is_watched_wherever_the_action_is_gated(self, joint_session, mock_session):
        assert "move_named_joint" in SafetyRail(joint_session).watch_tools
        # …and only there: a body without motion.joint never emits the action, so watching
        # it would be watching something that cannot be called.
        assert "move_named_joint" not in SafetyRail(mock_session).watch_tools

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [True, "0.1", None, pytest.param(10**400, id="overflow")])
    async def test_invalid_joint_positions_are_typed_refusals(self, joint_session, bad):
        rail = SafetyRail(joint_session)
        for action, params in (
            ("move_joint", {"targets": {"J1": bad}}),
            ("move_named_joint", {"joint_name": "J1", "position_rad": bad}),
        ):
            with pytest.raises(SafetyViolationError) as violation:
                rail.validate_motion(action, params)
            assert violation.value.skip_recovery
            ctx = FakeCtx(tool_name=action, tool_args=params)
            with pytest.raises(AbortError) as caught:
                await rail.before_tool_call(ctx)
            assert isinstance(caught.value.cause, SafetyViolationError)
            assert ctx.extra[SAFETY_ERROR_CODE_KEY] == violation.value.code

    @pytest.mark.asyncio
    async def test_out_of_range_is_refused(self, joint_session):
        mock_session = joint_session
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_named_joint", tool_args={"joint_name": "J1", "position_rad": 200.0})
        with pytest.raises(AbortError, match=r"J1=200.0 out of limits"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_in_range_passes(self, joint_session):
        mock_session = joint_session
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        await rail.before_tool_call(
            FakeCtx(tool_name="move_named_joint", tool_args={"joint_name": "J1", "position_rad": 45.0})
        )

    @pytest.mark.asyncio
    async def test_a_joint_with_no_stated_limit_is_passed_through(self, joint_session):
        """Same rule as everywhere else in this rail: no range stated → no range check.
        Inventing one would reject poses the hardware can reach."""
        mock_session = joint_session
        mock_session.env.joint_limits = self.LIMITS
        rail = SafetyRail(mock_session)
        await rail.before_tool_call(
            FakeCtx(tool_name="move_named_joint", tool_args={"joint_name": "J9", "position_rad": 999.0})
        )

    @pytest.mark.asyncio
    async def test_non_finite_is_refused_even_without_limits(self, joint_session):
        mock_session = joint_session
        mock_session.env.joint_limits = None
        rail = SafetyRail(mock_session)
        ctx = FakeCtx(tool_name="move_named_joint", tool_args={"joint_name": "J1", "position_rad": float("inf")})
        with pytest.raises(AbortError, match="non-finite"):
            await rail.before_tool_call(ctx)


class TestSafetyRailValidatePose:
    """The flat-key fast path ServoBinding.servo_to calls every servo tick.

    Pins parity with validate_motion (same _apply_xyz_policy core) and the
    servo-specific tool_name in any trace reject event. The tool path
    (before_tool_call → validate_motion) is covered above; these exercise the
    servo entry directly so a future refactor of one entry can't silently
    diverge from the other.
    """

    def test_within_bounds_passes(self, mock_session):
        rail = SafetyRail(mock_session, z_floor_mm=50.0, xy_bounds_mm=(0, -300, 500, 300))
        rail.validate_pose({"x": 250, "y": 0, "z": 200, "rz": 0})  # no raise

    def test_z_below_floor_raises(self, mock_session):
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        with pytest.raises(ValueError, match="below z_floor"):
            rail.validate_pose({"x": 100, "y": 0, "z": 30, "rz": 0})

    @pytest.mark.parametrize(
        "pose",
        [
            {"x": 600, "y": 0, "z": 200, "rz": 0},
            {"x": 250, "y": -400, "z": 200, "rz": 0},
        ],
        ids=["x-out", "y-out"],
    )
    def test_out_of_bounds_raises(self, mock_session, pose):
        rail = SafetyRail(mock_session, xy_bounds_mm=(0, -300, 500, 300))
        with pytest.raises(ValueError, match="out of bounds"):
            rail.validate_pose(pose)

    @pytest.mark.parametrize(
        ("bad", "match"),
        [
            ({"x": float("nan"), "y": 0, "z": 200, "rz": 0}, "non-finite"),
            ({"x": 100, "y": float("inf"), "z": 200, "rz": 0}, "non-finite"),
            ({"x": "not-a-number", "y": 0, "z": 200, "rz": 0}, "not a number"),
        ],
        ids=["nan-x", "inf-y", "non-numeric-x"],
    )
    def test_non_finite_or_non_numeric_raises(self, mock_session, bad, match):
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        with pytest.raises(ValueError, match=match):
            rail.validate_pose(bad)

    def test_missing_coords_skipped_not_rejected(self, mock_session):
        # Same "no param → no rejection" contract as the tool path: a pose
        # missing x/y/z skips that axis rather than raising (the servo caller
        # always supplies all three, but the core must not false-positive).
        rail = SafetyRail(mock_session, z_floor_mm=50.0, xy_bounds_mm=(0, -300, 500, 300))
        rail.validate_pose({"z": 200, "rz": 0})  # no x/y → no XY check, no raise

    @pytest.mark.parametrize(
        "pose",
        [
            {"x": 250, "y": 0, "z": 200, "rz": 0},
            {"x": 100, "y": 0, "z": 30, "rz": 0},  # below z_floor=50
            {"x": 600, "y": 0, "z": 200, "rz": 0},  # x out of bounds
            {"x": float("nan"), "y": 0, "z": 200, "rz": 0},  # non-finite
        ],
        ids=["pass", "z-below", "x-out", "nan"],
    )
    def test_validate_pose_matches_validate_motion(self, mock_session, pose):
        """Flat pose dict and the wrapped goto_pose form must agree on every case."""
        rail = SafetyRail(mock_session, z_floor_mm=50.0, xy_bounds_mm=(0, -300, 500, 300))
        motion_exc: ValueError | None = None
        try:
            rail.validate_motion("goto_pose", {"pose": pose})
        except ValueError as exc:
            motion_exc = exc
        pose_exc: ValueError | None = None
        try:
            rail.validate_pose(pose)
        except ValueError as exc:
            pose_exc = exc
        assert (motion_exc is None) == (pose_exc is None)

    def test_reject_notifies_sink_with_servo_tool_name(self, mock_session):
        sink = RecordingRailSink()
        rail = SafetyRail(mock_session, z_floor_mm=50.0, trace_sink=sink)
        with pytest.raises(ValueError, match="below z_floor"):
            rail.validate_pose({"x": 100, "y": 0, "z": 30, "rz": 0})
        assert sink.events
        rail_name, kind, detail, success = sink.events[0]
        assert rail_name == "SafetyRail"
        assert kind == "reject"
        assert success is False
        assert detail["tool_name"] == "servo_to_pose"


@pytest.fixture
def mobile_session():
    """A body that drives, lifts and turns its torso — none of which a fixed arm has."""
    return MockDualArmSession([])


class TestSafetyRailWatchDerivation:
    def test_mobile_body_watches_its_own_verbs(self, mobile_session):
        rail = SafetyRail(mobile_session)
        assert {"navigate_relative", "rotate_base", "drive_arc", "set_lift_pose", "turn_waist"} <= rail.watch_tools

    def test_fixed_arm_does_not_watch_mobile_verbs(self, mock_session):
        rail = SafetyRail(mock_session)
        assert not rail.watch_tools & {"navigate_relative", "rotate_base", "drive_arc", "set_lift_pose", "turn_waist"}

    def test_explicit_watch_tools_wins(self, mobile_session):
        rail = SafetyRail(mobile_session, watch_tools={"drive_arc"})
        assert rail.watch_tools == {"drive_arc"}

    def test_empty_watch_tools_watches_nothing(self, mobile_session):
        rail = SafetyRail(mobile_session, watch_tools=set())
        assert rail.watch_tools == set()


class TestSafetyRailBaseStep:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tool_name", "args"),
        [
            ("navigate_relative", {"dx_m": 0.4, "dy_m": 0.3, "dyaw_rad": 0.2}),
            ("rotate_base", {"dyaw_rad": -0.9}),
            ("drive_arc", {"radius_m": 1.0, "dyaw_rad": 0.4}),
        ],
        ids=["translate", "turn", "arc"],
    )
    async def test_within_limits_passes(self, mobile_session, tool_name, args):
        mobile_session.env.base_step_limits = (1.0, 1.0)
        rail = SafetyRail(mobile_session)
        await rail.before_tool_call(FakeCtx(tool_name=tool_name, tool_args=args))

    @pytest.mark.asyncio
    async def test_over_long_drive_rejected(self, mobile_session):
        mobile_session.env.base_step_limits = (1.0, 1.0)
        rail = SafetyRail(mobile_session)
        ctx = FakeCtx(tool_name="navigate_relative", tool_args={"dx_m": 50.0})
        with pytest.raises(AbortError, match=r"base step 50\.000m exceeds max 1\.0m"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_over_large_turn_rejected(self, mobile_session):
        mobile_session.env.base_step_limits = (1.0, 1.0)
        rail = SafetyRail(mobile_session)
        ctx = FakeCtx(tool_name="rotate_base", tool_args={"dyaw_rad": -3.0})
        with pytest.raises(AbortError, match=r"base turn 3\.000rad exceeds max 1\.0rad"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_arc_is_capped_by_its_arc_length_not_its_radius(self, mobile_session):
        # A 20 m radius is fine as long as the sliver actually driven is short.
        mobile_session.env.base_step_limits = (1.0, 1.0)
        rail = SafetyRail(mobile_session)
        await rail.before_tool_call(FakeCtx(tool_name="drive_arc", tool_args={"radius_m": 20.0, "dyaw_rad": 0.02}))
        ctx = FakeCtx(tool_name="drive_arc", tool_args={"radius_m": 20.0, "dyaw_rad": 0.5})
        with pytest.raises(AbortError, match="base step 10.000m exceeds max 1.0m"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_no_limits_skips_range_check_but_still_rejects_non_finite(self, mobile_session):
        rail = SafetyRail(mobile_session)
        assert mobile_session.env.base_step_limits is None
        await rail.before_tool_call(FakeCtx(tool_name="navigate_relative", tool_args={"dx_m": 500.0}))
        ctx = FakeCtx(tool_name="navigate_relative", tool_args={"dx_m": float("inf")})
        with pytest.raises(AbortError, match="non-finite"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_robot_control_unwrap(self, mobile_session):
        mobile_session.env.base_step_limits = (1.0, 1.0)
        rail = SafetyRail(mobile_session)
        ctx = FakeCtx(
            tool_name="robot_control",
            tool_args={"action": "navigate_relative", "params": {"dx_m": 50.0}},
        )
        with pytest.raises(AbortError, match="base step"):
            await rail.before_tool_call(ctx)

    def test_reject_notifies_sink(self, mobile_session):
        sink = RecordingRailSink()
        mobile_session.env.base_step_limits = (1.0, 1.0)
        rail = SafetyRail(mobile_session, trace_sink=sink)
        with pytest.raises(ValueError):
            rail.validate_motion("navigate_relative", {"dx_m": 50.0})
        assert sink.events[0][0] == "SafetyRail"
        assert sink.events[0][3] is False

    def test_lateral_motion_obeys_body_support_and_translation_limit(self, mobile_session):
        mobile_session.env.base_step_limits = (1.0, 1.0)
        mobile_session.env.supports_lateral = True
        rail = SafetyRail(mobile_session)
        rail.validate_motion("navigate_relative", {"dx_m": 0, "dy_m": 0.2})
        with pytest.raises(ValueError, match="exceeds"):
            rail.validate_motion("navigate_relative", {"dx_m": 0.8, "dy_m": 0.8})
        mobile_session.env.supports_lateral = False
        with pytest.raises(ValueError, match="lateral"):
            rail.validate_motion("navigate_relative", {"dx_m": 0, "dy_m": 0.2})
        rail.validate_motion("navigate_relative", {"dx_m": 0.2, "dy_m": 0})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wrapped", [False, True])
    async def test_strafe_rejection_applies_without_range_limits(self, mobile_session, wrapped):
        mobile_session.env.supports_lateral = False
        mobile_session.env.base_step_limits = None
        params = {"dx_m": 0, "dy_m": -0.2}
        ctx = FakeCtx(
            tool_name="robot_control" if wrapped else "navigate_relative",
            tool_args={"action": "navigate_relative", "params": params} if wrapped else params,
        )
        with pytest.raises(AbortError, match="lateral"):
            await SafetyRail(mobile_session).before_tool_call(ctx)


class TestSafetyRailLiftLimits:
    LIMITS = {"lifter_1": (0.0, 1.2), "lifter_2": (-0.5, 0.5)}

    @pytest.mark.asyncio
    async def test_within_limits_passes(self, mobile_session):
        mobile_session.env.lift_limits = self.LIMITS
        rail = SafetyRail(mobile_session)
        await rail.before_tool_call(FakeCtx(tool_name="set_lift_pose", tool_args={"q_lifter": {"lifter_1": 0.6}}))

    @pytest.mark.asyncio
    async def test_out_of_limits_raises_with_name_and_range(self, mobile_session):
        mobile_session.env.lift_limits = self.LIMITS
        rail = SafetyRail(mobile_session)
        ctx = FakeCtx(tool_name="set_lift_pose", tool_args={"q_lifter": {"lifter_1": 3.0}})
        with pytest.raises(AbortError, match=r"lifter_1=3\.0 out of limits \[0\.0, 1\.2\]"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_unknown_joint_raises(self, mobile_session):
        mobile_session.env.lift_limits = self.LIMITS
        rail = SafetyRail(mobile_session)
        ctx = FakeCtx(tool_name="set_lift_pose", tool_args={"q_lifter": {"elbow": 0.1}})
        with pytest.raises(AbortError, match="unknown lifter joint 'elbow'"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("args", "match"),
        [
            ({}, "missing required lifter joint map q_lifter"),
            ({"q_lifter": [0.6]}, "q_lifter must be a mapping, got list"),
            ({"q_lifter": {"lifter_1": float("nan")}}, "non-finite"),
            ({"q_lifter": {"lifter_1": "high"}}, "not a number"),
        ],
        ids=["missing", "wrong-type", "nan", "non-numeric"],
    )
    async def test_malformed_payload_raises(self, mobile_session, args, match):
        mobile_session.env.lift_limits = self.LIMITS
        rail = SafetyRail(mobile_session)
        with pytest.raises(AbortError, match=match):
            await rail.before_tool_call(FakeCtx(tool_name="set_lift_pose", tool_args=args))

    @pytest.mark.asyncio
    async def test_no_limits_skips_range_check(self, mobile_session):
        rail = SafetyRail(mobile_session)
        assert mobile_session.env.lift_limits is None
        await rail.before_tool_call(FakeCtx(tool_name="set_lift_pose", tool_args={"q_lifter": {"anything": 99.0}}))


class TestSafetyRailWaistStep:
    @pytest.mark.asyncio
    async def test_within_limit_passes(self, mobile_session):
        mobile_session.env.waist_step_limit_rad = 1.5
        rail = SafetyRail(mobile_session)
        await rail.before_tool_call(FakeCtx(tool_name="turn_waist", tool_args={"delta_rad": -1.2}))

    @pytest.mark.asyncio
    async def test_over_limit_raises(self, mobile_session):
        mobile_session.env.waist_step_limit_rad = 1.5
        rail = SafetyRail(mobile_session)
        ctx = FakeCtx(tool_name="turn_waist", tool_args={"delta_rad": 6.0})
        with pytest.raises(AbortError, match=r"waist turn 6\.000rad exceeds max 1\.5rad"):
            await rail.before_tool_call(ctx)

    @pytest.mark.asyncio
    async def test_no_limit_skips_check_but_still_rejects_non_finite(self, mobile_session):
        rail = SafetyRail(mobile_session)
        assert mobile_session.env.waist_step_limit_rad is None
        await rail.before_tool_call(FakeCtx(tool_name="turn_waist", tool_args={"delta_rad": 99.0}))
        ctx = FakeCtx(tool_name="turn_waist", tool_args={"delta_rad": float("nan")})
        with pytest.raises(AbortError, match="non-finite"):
            await rail.before_tool_call(ctx)


class TestSafetyAbortContract:
    """The rejection must survive openjiuwen's real callback chain (issue #15).

    The framework logs-and-continues on every exception a before-hook raises
    except ``AbortError``; a plain ``SafetyViolationError`` therefore let the
    rejected tool body run. These tests pin both halves: the wrapper carries the
    typed violation, and the real dispatcher skips the wrapped tool.
    """

    @pytest.mark.asyncio
    async def test_rejection_aborts_with_typed_cause(self, mock_session):
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        ctx = FakeCtx(tool_name="goto_xyzr", tool_args={"x": 100, "y": 0, "z": 30})
        with pytest.raises(AbortError) as info:
            await rail.before_tool_call(ctx)

        cause = info.value.cause
        assert isinstance(cause, SafetyViolationError)
        assert cause.code == "safety_rejected"
        assert cause.skip_recovery is True
        assert "below z_floor" in str(cause)
        # No ToolOutput exists for an aborted call; the fast executor reads the
        # code off the shared context instead.
        assert ctx.extra[SAFETY_ERROR_CODE_KEY] == "safety_rejected"

    @pytest.mark.asyncio
    async def test_rejection_without_a_mutable_extra_still_aborts(self, mock_session):
        # The code hand-off is best effort: a context that cannot carry it must
        # still abort the call instead of masking the rejection.
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        ctx = FakeCtx(tool_name="goto_xyzr", tool_args={"x": 100, "y": 0, "z": 30})
        ctx.extra = None
        with pytest.raises(AbortError) as info:
            await rail.before_tool_call(ctx)
        assert isinstance(info.value.cause, SafetyViolationError)

    @pytest.mark.asyncio
    async def test_before_tool_call_clears_a_code_left_by_an_earlier_call(self, mock_session):
        # ``ctx.extra`` lives for the whole invoke; a stale code would mislabel
        # an unrelated later abort that has no code of its own.
        rail = SafetyRail(mock_session, z_floor_mm=50.0)
        ctx = FakeCtx(tool_name="goto_xyzr", tool_args={"x": 100, "y": 0, "z": 200})
        ctx.extra[SAFETY_ERROR_CODE_KEY] = "safety_rejected"

        await rail.before_tool_call(ctx)

        assert SAFETY_ERROR_CODE_KEY not in ctx.extra

    @pytest.mark.asyncio
    async def test_real_callback_chain_skips_rejected_tool_body(self, mock_session):
        from jiuwensymbiosis.agent.abstractions import (
            AgentCallbackContext,
            AgentCallbackEvent,
            AgentCallbackManager,
            ToolCallInputs,
            rail,
        )

        manager = AgentCallbackManager("safety-abort-e2e")
        agent = SimpleNamespace(agent_callback_manager=manager)
        safety = SafetyRail(mock_session, z_floor_mm=50.0)
        await manager.register_rail(safety, agent)

        executed: list[str] = []

        class Body:
            @rail(
                before=AgentCallbackEvent.BEFORE_TOOL_CALL,
                after=AgentCallbackEvent.AFTER_TOOL_CALL,
                on_exception=AgentCallbackEvent.ON_TOOL_EXCEPTION,
            )
            async def run(self, ctx):
                executed.append("ran")
                return "moved"

        ctx = AgentCallbackContext(
            agent=agent,
            inputs=ToolCallInputs(
                tool_name="robot_control",
                tool_args=json.dumps({"action": "goto_xyzr", "params": {"x": 100, "y": 0, "z": 30}}),
            ),
        )
        try:
            with pytest.raises(SafetyViolationError, match="below z_floor"):
                await Body().run(ctx)
        finally:
            await manager.clear()
        assert executed == []


class TestMalformedEnvelopeAbortsBeforeDispatch:
    """A broken rail/env envelope must not skip the check and run the tool."""

    @pytest.mark.asyncio
    async def test_string_z_floor_aborts_before_dispatch(self, mock_session):
        rail = SafetyRail(mock_session, z_floor_mm="high")
        ctx = FakeCtx(tool_name="goto_xyzr", tool_args={"x": 100, "y": 0, "z": 200, "r": 0})
        with pytest.raises(AbortError, match="z_floor is not a number") as info:
            await rail.before_tool_call(ctx)
        assert isinstance(info.value.cause, SafetyViolationError)
        assert info.value.cause.skip_recovery is True

    @pytest.mark.asyncio
    async def test_malformed_joint_limits_aborts_before_dispatch(self, mock_session):
        rail = SafetyRail(mock_session, joint_limits={"J1": "wide"})
        ctx = FakeCtx(tool_name="move_joint", tool_args={"targets": {"J1": 0.0}})
        with pytest.raises(AbortError, match="joint_limits") as info:
            await rail.before_tool_call(ctx)
        assert isinstance(info.value.cause, SafetyViolationError)
        assert info.value.cause.skip_recovery is True

    @pytest.mark.asyncio
    async def test_sink_runtime_error_still_aborts(self, mock_session):
        class _BoomSink:
            def record_rail_event(self, *args, **kwargs):
                raise RuntimeError("sink down")

        rail = SafetyRail(mock_session, z_floor_mm=50.0, trace_sink=_BoomSink())
        ctx = FakeCtx(tool_name="goto_xyzr", tool_args={"x": 100, "y": 0, "z": 30, "r": 0})
        with pytest.raises(AbortError, match="below z_floor") as info:
            await rail.before_tool_call(ctx)
        assert isinstance(info.value.cause, SafetyViolationError)
        assert info.value.cause.skip_recovery is True
