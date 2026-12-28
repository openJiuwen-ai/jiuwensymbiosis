# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for jiuwensymbiosis.api.defaults — the reusable action implementations.

They are plain functions taking the api first, so they are tested directly: no body
has to be assembled to exercise the generic behaviour, which is the point of the shape.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from jiuwensymbiosis.agent.cancel import RunCancelled
from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.env.protocol import MotionSample


def _rec_env(**extra):
    calls: list[tuple] = []
    env = SimpleNamespace(
        navigate_relative=lambda dx, dy, dyaw: calls.append(("nav", dx, dy, dyaw)) or {"ok": True},
        navigate_arc=lambda r, dyaw: calls.append(("arc", r, dyaw)) or {"ok": True},
        set_lifter=lambda q: calls.append(("lift", q)) or {"ok": True},
        turn_waist=lambda d: calls.append(("waist", d)) or {"ok": True},
        set_end_effector=lambda on: calls.append(("ee", on)),
        move_joint=lambda q: calls.append(("joint", list(q))),
        home=lambda: calls.append(("home",)),
        **extra,
    )
    return SimpleNamespace(env=env), calls


class TestEnvDelegation:
    """Each generic action is exactly one Env verb — that is why it needs no adapter code."""

    def test_base_motion(self):
        api, calls = _rec_env()
        defaults.navigate_relative(api, 0.3, 0.0, 0.1)
        defaults.rotate_base(api, 0.2)
        assert ("nav", 0.3, 0.0, 0.1) in calls
        assert ("nav", 0.0, 0.0, 0.2) in calls  # rotate_base cannot translate — that IS its contract

    def test_drive_arc(self):
        api, calls = _rec_env()
        defaults.drive_arc(api, 0.8, -0.5)
        assert calls == [("arc", 0.8, -0.5)]

    def test_lift_and_waist(self):
        api, calls = _rec_env()
        defaults.set_lift_pose(api, {"lifter_pitch_1_joint": 0.1})
        defaults.turn_waist(api, 0.5)
        assert calls == [("lift", {"lifter_pitch_1_joint": 0.1}), ("waist", 0.5)]

    def test_home_and_joint(self):
        api, calls = _rec_env()
        defaults.home(api)
        defaults.move_joint(api, [0.0, 1.0])
        assert calls == [("home",), ("joint", [0.0, 1.0])]

    @pytest.mark.parametrize(
        ("fn", "arg", "expected_state"),
        [
            (defaults.activate_suction, None, True),
            (defaults.deactivate_suction, None, False),
            (defaults.close_gripper, None, True),
            (defaults.open_gripper, 80.0, False),
        ],
    )
    def test_end_effector(self, fn, arg, expected_state):
        api, calls = _rec_env()
        res = fn(api) if arg is None else fn(api, arg)
        assert res["ok"] is True
        assert calls == [("ee", expected_state)]


class _FakeMotionEnv:
    """Minimal env exposing just what move_direction needs."""

    z_min_safe = 20.0
    workspace_bounds = (-300.0, -300.0, 300.0, 300.0)

    def __init__(self):
        self._pose = SimpleNamespace(x=100.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0)
        self.moved_to = None

    def get_flange_pose(self):
        return self._pose

    def move_to_flange(self, pose):
        self.moved_to = pose
        self._pose = pose


@pytest.mark.parametrize("action", ["home", "goto_xyzr"])
def test_optional_motion_sample_reaches_api_in_tip_frame(action):
    env = _FakeMotionEnv()
    env.tool_offset_mm = 25
    sample = MotionSample(env._pose, goal_reached=True, dispatched=True)
    env.home = Mock(return_value=sample)
    env.move_to_flange = Mock(return_value=sample)
    api = BaseRobotApi(env)
    result = api.home() if action == "home" else defaults.goto_xyzr(api, 100, 0, 200, 0)
    assert result == {
        "ok": True,
        "goal_reached": True,
        "evidence": "measured",
        "dispatched": True,
        "actual_pose": {"x": 100, "y": pytest.approx(0), "z": 175, "rx": 180, "ry": 0, "rz": 0},
    }
    assert env.home.call_count + env.move_to_flange.call_count == 1


def test_legacy_motion_verbs_keep_their_returns():
    env = _FakeMotionEnv()
    env.home = Mock(return_value=None)
    api = BaseRobotApi(env)
    assert api.home() is None
    assert defaults.goto_xyzr(api, 100, 0, 200, 0) is None
    assert defaults.move_direction(api, "left", 20) == {
        "ok": True,
        "direction": "left",
        "distance_mm": 20,
        "pose": {"x": 100, "y": 20, "z": 200},
    }


def test_relative_motion_reports_measured_tip_separately_from_target():
    env = _FakeMotionEnv()
    env.get_flange_pose = Mock(wraps=env.get_flange_pose)
    sample = MotionSample(SimpleNamespace(x=100, y=13, z=202), goal_reached=False, dispatched=True)
    env.move_to_flange = Mock(return_value=sample)

    def convert(pose):
        return {"x": pose.x, "y": pose.y, "z": pose.z - 20}

    result = defaults.move_direction(SimpleNamespace(env=env), "left", 20, flange_to_tip=convert)
    assert result["pose"] == {"x": 100, "y": 20, "z": 180}
    assert result["actual_pose"] == {"x": 100, "y": 13, "z": 182}
    assert result["ok"] is False and result["goal_reached"] is False
    assert result["direction"] == "left" and result["distance_mm"] == 20
    env.get_flange_pose.assert_called_once_with()
    env.move_to_flange.assert_called_once()


@pytest.mark.parametrize("pose", [{"x": 1, "y": 2}, {"x": True, "y": 2, "z": 3}, {"x": 1, "y": 2, "z": np.nan}])
def test_invalid_post_motion_feedback_does_not_authorize_recovery(pose):
    api = BaseRobotApi(SimpleNamespace(move_to_flange=lambda target: MotionSample(pose, True, True)))
    result = defaults.goto_xyzr(api, 100, 0, 200, 0)
    assert result["dispatched"] is True and result["skip_recovery"] is True
    assert result["ok"] is False and result["goal_reached"] is None
    assert "actual_pose" not in result


@pytest.mark.parametrize("error", [RunCancelled, KeyboardInterrupt])
def test_motion_receipt_propagates_cancellation_and_interrupts(error):
    sample = MotionSample(_FakeMotionEnv()._pose, goal_reached=True, dispatched=True)
    with pytest.raises(error):
        defaults.motion_receipt(SimpleNamespace(flange_to_tip=Mock(side_effect=error)), sample)


class TestMoveDirection:
    """Direct move_direction checks the env envelope and does not look like a started move."""

    def test_left_moves_plus_y(self):
        env = _FakeMotionEnv()
        res = defaults.move_direction(SimpleNamespace(env=env), "left", 20)
        assert res["ok"] is True
        assert env.moved_to.y == 20.0  # left = +y
        assert env.moved_to.x == 100.0
        assert env.moved_to.z == 200.0

    def test_out_of_bounds_raises(self):
        from jiuwensymbiosis.errors import find_skip_recovery_exception

        with pytest.raises(ValueError, match="out of") as info:
            defaults.move_direction(SimpleNamespace(env=_FakeMotionEnv()), "right", 10_000)
        assert find_skip_recovery_exception(info.value) is info.value

    def test_unknown_direction_raises(self):
        with pytest.raises(ValueError, match="unknown direction"):
            defaults.move_direction(SimpleNamespace(env=_FakeMotionEnv()), "sideways", 10)

    @pytest.mark.parametrize("distance", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_distance_never_reaches_driver(self, distance):
        env = _FakeMotionEnv()
        env.workspace_bounds = None

        with pytest.raises(ValueError, match="finite and positive"):
            defaults.move_direction(SimpleNamespace(env=env), "up", distance)

        assert env.moved_to is None

    def test_non_finite_target_never_reaches_driver(self):
        env = _FakeMotionEnv()
        env.workspace_bounds = None
        env._pose.x = float("nan")

        with pytest.raises(ValueError, match="finite") as info:
            defaults.move_direction(SimpleNamespace(env=env), "up", 10)

        assert info.value.code == "pose_feedback_unavailable"
        assert env.moved_to is None

    def test_malformed_z_min_safe_is_refused_not_skipped(self):
        from jiuwensymbiosis.errors import PreDispatchRefusal, find_skip_recovery_exception

        env = _FakeMotionEnv()
        env.z_min_safe = "x"
        with pytest.raises(PreDispatchRefusal, match="z_min_safe") as info:
            defaults.move_direction(SimpleNamespace(env=env), "up", 10)
        assert find_skip_recovery_exception(info.value) is info.value
        assert env.moved_to is None

    def test_non_finite_z_min_safe_is_refused_not_skipped(self):
        from jiuwensymbiosis.errors import PreDispatchRefusal, find_skip_recovery_exception

        env = _FakeMotionEnv()
        env.z_min_safe = float("nan")
        with pytest.raises(PreDispatchRefusal, match="z_min_safe") as info:
            defaults.move_direction(SimpleNamespace(env=env), "up", 10)
        assert find_skip_recovery_exception(info.value) is info.value
        assert env.moved_to is None

    def test_malformed_workspace_bounds_is_refused_not_skipped(self):
        from jiuwensymbiosis.errors import PreDispatchRefusal, find_skip_recovery_exception

        env = _FakeMotionEnv()
        env.workspace_bounds = "wide"
        with pytest.raises(PreDispatchRefusal, match="workspace_bounds") as info:
            defaults.move_direction(SimpleNamespace(env=env), "up", 10)
        assert find_skip_recovery_exception(info.value) is info.value
        assert env.moved_to is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "params",
        [
            {"direction": "right", "distance_mm": 10_000},
            {"direction": "sideways", "distance_mm": 10},
            {"direction": "up", "distance_mm": 0},
            {"direction": "up", "distance_mm": float("nan")},
        ],
    )
    async def test_pre_motion_refusal_is_not_a_dispatched_move(self, params):
        from jiuwensymbiosis.api.actions import MOVE_DIRECTION, implements
        from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool

        class _Api:
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self, env):
                self.env = env

            @implements(MOVE_DIRECTION)
            def move_direction(self, direction: str, distance_mm: float):
                return defaults.move_direction(self, direction, distance_mm)

        env = _FakeMotionEnv()
        result = await RobotControlTool(_Api(env)).invoke({"action": "move_direction", "params": params})
        assert result.success is False
        assert result.data["error_code"] == "safety_rejected"
        assert result.data["dispatched"] is False
        assert result.data["skip_recovery"] is True
        assert env.moved_to is None

    @pytest.mark.parametrize("distance", ["abc", None])
    def test_non_numeric_distance_never_reaches_driver(self, distance):
        from jiuwensymbiosis.errors import PreDispatchRefusal, find_skip_recovery_exception

        env = _FakeMotionEnv()
        with pytest.raises(PreDispatchRefusal, match="finite and positive") as info:
            defaults.move_direction(SimpleNamespace(env=env), "up", distance)
        assert env.moved_to is None
        assert find_skip_recovery_exception(info.value) is info.value

    def test_non_string_direction_is_a_marked_refusal(self):
        from jiuwensymbiosis.errors import PreDispatchRefusal, find_skip_recovery_exception

        env = _FakeMotionEnv()
        with pytest.raises(PreDispatchRefusal, match="unknown direction") as info:
            defaults.move_direction(SimpleNamespace(env=env), 5, 10)
        assert env.moved_to is None
        assert find_skip_recovery_exception(info.value) is info.value
        assert info.value.skip_recovery is True

    def test_unread_pose_is_not_a_dispatched_move(self):
        from jiuwensymbiosis.errors import PreDispatchRefusal, find_skip_recovery_exception

        class _DeadEnv(_FakeMotionEnv):
            def get_flange_pose(self):
                raise RuntimeError("link down")

        env = _DeadEnv()
        with pytest.raises(PreDispatchRefusal, match="unreadable") as info:
            defaults.move_direction(SimpleNamespace(env=env), "up", 10)
        assert info.value.code == "pose_feedback_unavailable"
        assert env.moved_to is None
        assert find_skip_recovery_exception(info.value) is info.value
        assert info.value.skip_recovery is True

    @pytest.mark.asyncio
    async def test_unread_pose_through_robot_control_is_not_dispatched(self):
        from jiuwensymbiosis.api.actions import MOVE_DIRECTION, implements
        from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool

        class _DeadEnv(_FakeMotionEnv):
            def get_flange_pose(self):
                raise RuntimeError("link down")

        class _Api:
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self, env):
                self.env = env

            @implements(MOVE_DIRECTION)
            def move_direction(self, direction: str, distance_mm: float):
                return defaults.move_direction(self, direction, distance_mm)

        env = _DeadEnv()
        result = await RobotControlTool(_Api(env)).invoke(
            {"action": "move_direction", "params": {"direction": "up", "distance_mm": 10}}
        )
        assert result.success is False
        assert result.data["error_code"] == "pose_feedback_unavailable"
        assert result.data["dispatched"] is False
        assert result.data["skip_recovery"] is True
        assert env.moved_to is None


class TestPoseHelpers:
    @pytest.mark.parametrize(
        ("pose", "policy", "r", "expected_yaw"),
        [
            (SimpleNamespace(x=1, y=2, z=3, rz=40), "preserve", None, 40),
            ({"x": 1, "y": 2, "z": 3, "r": 25}, "preserve", None, 25),
            (SimpleNamespace(x=1, y=2, z=3, r=25), "preserve", 8, 8),
            ({"x": 1, "y": 2, "z": 3}, "top_down", None, 0),
            ({"x": 1, "y": 2, "z": 3}, "preserve", None, 0),
        ],
    )
    def test_goto_accepts_scara_and_xyz_feedback(self, pose, policy, r, expected_yaw):
        env = _FakeMotionEnv()
        env.get_flange_pose = Mock(return_value=pose)
        defaults.goto_xyzr(SimpleNamespace(env=env), 150, 0, 100, r=r, orientation_policy=policy)
        env.get_flange_pose.assert_called_once_with()
        assert (env.moved_to.rx, env.moved_to.ry, env.moved_to.rz) == (180, 0, expected_yaw)

    def test_pose_to_dict_emits_only_the_fields_the_pose_has(self):
        assert defaults.pose_to_dict(SimpleNamespace(x=1, y=2, z=3, r=4)) == {"x": 1.0, "y": 2.0, "z": 3.0, "r": 4.0}

    def test_goto_xyzr_keeps_the_current_yaw_when_r_is_omitted(self):
        env = _FakeMotionEnv()
        env._pose.rz = 42.0
        defaults.goto_xyzr(SimpleNamespace(env=env), 150.0, 0.0, 100.0)
        assert env.moved_to.rz == 42.0
        assert (env.moved_to.rx, env.moved_to.ry) == (180.0, 0.0)

    def test_preserve_keeps_the_live_tilt_so_the_move_is_a_pure_translation(self):
        env = _FakeMotionEnv()
        env._pose.rx, env._pose.ry, env._pose.rz = 90.0, 45.0, 42.0
        defaults.goto_xyzr(SimpleNamespace(env=env), 150.0, 0.0, 100.0, orientation_policy="preserve")
        assert (env.moved_to.rx, env.moved_to.ry) == (90.0, 45.0)

    def test_explicit_yaw_overrides_the_live_one_under_preserve(self):
        env = _FakeMotionEnv()
        env._pose.rx, env._pose.ry, env._pose.rz = 90.0, 45.0, 42.0
        defaults.goto_xyzr(SimpleNamespace(env=env), 150.0, 0.0, 100.0, 7.0, orientation_policy="preserve")
        assert (env.moved_to.rx, env.moved_to.ry, env.moved_to.rz) == (90.0, 45.0, 7.0)

    def test_a_policy_the_generic_form_cannot_honour_is_refused_not_ignored(self):
        from jiuwensymbiosis.errors import PreDispatchRefusal, find_skip_recovery_exception

        env = _FakeMotionEnv()
        with pytest.raises(PreDispatchRefusal, match="orientation_policy") as info:
            defaults.goto_xyzr(SimpleNamespace(env=env), 150.0, 0.0, 100.0, orientation_policy="grasp")
        assert env.moved_to is None
        assert find_skip_recovery_exception(info.value) is info.value
        assert info.value.skip_recovery is True
        assert info.value.code == "safety_rejected"

    def test_an_unreadable_pose_is_a_predispatch_refusal(self):
        from jiuwensymbiosis.errors import PreDispatchRefusal, find_skip_recovery_exception

        class _DeadEnv:
            moved_to = None

            def get_flange_pose(self):
                raise RuntimeError("link down")

            def move_to_flange(self, pose):
                self.moved_to = pose

        env = _DeadEnv()
        with pytest.raises(PreDispatchRefusal, match="unreadable") as info:
            defaults.goto_xyzr(SimpleNamespace(env=env), 150.0, 0.0, 100.0)
        assert info.value.code == "pose_feedback_unavailable"
        assert env.moved_to is None
        assert find_skip_recovery_exception(info.value) is info.value

    @pytest.mark.parametrize(
        ("pose", "yaw"),
        [
            (None, None),
            ({}, 15),
            ({"x": 1, "z": 3, "r": 25}, None),
            ({"x": 1, "y": 2, "z": float("nan")}, None),
            ({"x": 1, "y": 2, "z": 3, "rz": None}, None),
            ({"x": 1, "y": 2, "z": 3, "rz": float("inf")}, None),
            ({"x": 1, "y": 2, "z": 3, "r": True}, None),
            ({"x": 1, "y": 2, "z": 3, "r": np.bool_(True)}, None),
            ({"x": 1, "y": 2, "z": 3, "rx": 10, "rz": 0}, None),
            ({"x": 1, "y": 2, "z": 3, "rx": 10, "ry": 0}, None),
            ({"rz": 0, "rx": "bad"}, None),
        ],
    )
    def test_invalid_starting_orientation_prevents_dispatch(self, pose, yaw):
        from jiuwensymbiosis.errors import PreDispatchRefusal

        env = _FakeMotionEnv()
        env._pose = pose
        with pytest.raises(PreDispatchRefusal) as info:
            defaults.goto_xyzr(SimpleNamespace(env=env), 150, 0, 100, r=yaw, orientation_policy="preserve")
        assert info.value.code == "pose_feedback_unavailable"
        assert info.value.skip_recovery and info.value.pre_dispatch_only
        assert env.moved_to is None

    def test_goto_validates_explicit_target_before_reading_and_skips_unneeded_read(self):
        from jiuwensymbiosis.errors import PreDispatchRefusal

        env = _FakeMotionEnv()
        env.get_flange_pose = lambda: pytest.fail("unexpected pose read")
        api = SimpleNamespace(env=env)
        with pytest.raises(PreDispatchRefusal) as info:
            defaults.goto_xyzr(api, "bad", 0, 100)
        assert info.value.code == "safety_rejected" and env.moved_to is None
        defaults.goto_xyzr(api, 150, 0, 100, r=15)
        assert env.moved_to.rz == 15


class TestApprovedDirectionTarget:
    """The one-shot stash is a command slot, not a second pose sample."""

    def _target(self, z: float, direction: str = "down", distance_mm: float = 15.0):
        from types import SimpleNamespace

        tip = {"x": 0.0, "y": 0.0, "z": z}
        flange = SimpleNamespace(x=0.0, y=0.0, z=z, rx=180.0, ry=0.0, rz=0.0)
        return SimpleNamespace(direction=direction, distance_mm=distance_mm, flange=flange, tip=tip)

    def test_store_then_take_returns_the_target_once(self):
        api = SimpleNamespace()
        target = self._target(185.0)
        defaults.store_approved_direction_target(api, target)
        assert defaults.take_approved_direction_target(api, "down", 15) is target
        assert defaults.take_approved_direction_target(api, "down", 15) is None

    def test_take_on_an_empty_slot_is_none(self):
        assert defaults.take_approved_direction_target(SimpleNamespace(), "down", 15) is None
        assert defaults.take_approved_direction_target(None) is None

    def test_clear_drops_a_leftover_target(self):
        api = SimpleNamespace()
        defaults.store_approved_direction_target(api, self._target(185.0))
        defaults.clear_approved_direction_target(api)
        assert defaults.take_approved_direction_target(api) is None

    def test_mismatched_request_discards_the_slot(self):
        api = SimpleNamespace()
        defaults.store_approved_direction_target(api, self._target(185.0, direction="down", distance_mm=15.0))
        assert defaults.take_approved_direction_target(api, "up", 15) is None
        assert defaults.take_approved_direction_target(api, "down", 15) is None

    def test_resolved_target_wins_over_the_slot(self):
        env = _FakeMotionEnv()
        api = SimpleNamespace(env=env)
        defaults.store_approved_direction_target(api, self._target(185.0, direction="down", distance_mm=15.0))
        explicit = self._target(160.0, direction="down", distance_mm=40.0)
        result = defaults.move_direction(api, "down", 15, resolved_target=explicit)
        assert env.moved_to.z == 160.0
        assert result["pose"]["z"] == 160.0
        # The unused slot is left in place; a later matching take can still see it.
        leftover = defaults.take_approved_direction_target(api, "down", 15)
        assert leftover is not None
        assert leftover.tip["z"] == 185.0

    def test_direction_target_accepts_a_mapping_pose(self):
        env = _FakeMotionEnv()
        api = SimpleNamespace(env=env)
        resolved = defaults.direction_target(
            api,
            "down",
            15,
            pose={"x": 0.0, "y": 0.0, "z": 200.0, "rx": 180.0, "ry": 0.0, "rz": 0.0},
        )
        assert resolved.flange.z == 185.0
        assert resolved.tip["z"] == 185.0
