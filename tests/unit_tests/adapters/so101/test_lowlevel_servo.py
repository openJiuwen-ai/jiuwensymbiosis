# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""SO-101 streamed Cartesian servo limits, catch-up and error compensation."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from jiuwensymbiosis.adapters.so101.geometry import (
    So101Pose,
    matrix_m_to_pose_mm_deg,
    pose_mm_deg_to_matrix_m,
)
from jiuwensymbiosis.adapters.so101.lowlevel import (
    ARM_JOINT_ORDER,
)

from .lowlevel_helpers import (
    FakeFollower,
    FakeKinematics,
    ZeroSolutionKinematics,
    connected_driver,
    make_driver,
    make_driver_config,
)


class TestServoToPose:
    def test_servo_cartesian_search_preserves_fk_progress_for_coupled_joints(self, tmp_path):
        """Joint-wise clipping must not turn an upward Cartesian step downward."""

        class CoupledKinematics:
            def forward_kinematics(self, q):
                q = np.asarray(q, dtype=float)
                # The full IK solution for z=101 is (10, -8).  Clipping both
                # joints to +0.6/-0.6 would produce z=99.94 (down), whereas a
                # Cartesian fraction preserves the positive FK direction.
                z = 100.0 + 0.9 * q[0] + q[1]
                return pose_mm_deg_to_matrix_m(So101Pose(0.0, 0.0, z, 0.0, 0.0, 0.0))

            def inverse_kinematics(self, _current, desired, position_weight=1.0, orientation_weight=0.01):
                target_z = matrix_m_to_pose_mm_deg(np.asarray(desired, dtype=float)).z
                delta = target_z - 100.0
                return np.array([10.0 * delta, -8.0 * delta, 0.0, 0.0, 0.0])

        # Keep this target outside the terminal deadband: this test exercises
        # coupled-joint Cartesian progress, not endpoint hold behavior.
        driver, follower, _ = connected_driver(
            tmp_path,
            z_min_safe_mm=10.0,
            servo_max_joint_step_deg=1.0,
            servo_goal_tolerance_mm=0.5,
        )
        driver._kin = CoupledKinematics()
        driver.servo_to_pose(So101Pose(0.0, 0.0, 101.0, 0.0, 0.0, 0.0))

        sent = follower.sent_actions[-1]
        sent_q = np.array([sent[f"{name}.pos"] for name in ARM_JOINT_ORDER])
        sent_z = matrix_m_to_pose_mm_deg(driver._kin.forward_kinematics(sent_q)).z
        assert sent_q[0] > 0.0 and sent_q[1] < 0.0
        assert sent_z > 100.0

    def test_servo_to_pose_first_command_obeys_step_and_velocity_limits(self, tmp_path):
        driver, follower, sleep_log = connected_driver(tmp_path, z_min_safe_mm=10.0, servo_max_joint_step_deg=1.0)
        follower._arm = [0.0, 0.0, 5.0, 0.0, 0.0]
        sent_before = len(follower.sent_actions)

        driver.servo_to_pose(So101Pose(0.0, 0.0, 70.0, 0.0, 0.0, 0.0))

        sent = follower.sent_actions[sent_before:]
        assert len(sent) == 1
        # The test fixture's blocking Cartesian step is 1 mm, so the fast path
        # derives a 2 mm per-tick cap. The first send still uses the 0.02 s
        # minimum period, making the 60 mm/s Cartesian velocity cap the active
        # 1.2 mm limit. In FakeKinematics that is 0.12 deg, below both the
        # 30 deg/s joint velocity cap (0.6 deg/tick) and the configured
        # 1.0-degree joint per-call cap.
        # The Cartesian alpha search refines the largest safe candidate with a
        # finite number of IK solves; allow its sub-0.0001-degree quantization.
        assert sent[0]["elbow_flex.pos"] == pytest.approx(5.12, abs=1e-4)
        assert sleep_log == []

    def test_servo_to_pose_rejects_bad_ik_before_send(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, z_min_safe_mm=10.0, ik_position_tolerance_mm=0.1)

        driver._kin = ZeroSolutionKinematics("fake")
        sent_before = len(follower.sent_actions)
        with pytest.raises(ValueError, match="position residual"):
            driver.servo_to_pose(So101Pose(100.0, 200.0, 300.0, 0.0, 0.0, 0.0))
        assert len(follower.sent_actions) == sent_before

    def test_servo_to_pose_rejects_when_not_connected(self, tmp_path):
        cfg = make_driver_config(z_min_safe_mm=10.0)
        driver, _follower, _ = make_driver(cfg, tmp_path)
        with pytest.raises(RuntimeError, match="before connect"):
            driver.servo_to_pose(So101Pose(0.0, 0.0, 70.0, 0.0, 0.0, 0.0))

    def test_servo_to_pose_rejects_non_finite_target(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, z_min_safe_mm=10.0)
        sent_before = len(follower.sent_actions)
        with pytest.raises(ValueError, match="must be finite"):
            driver.servo_to_pose(So101Pose(float("nan"), 0.0, 70.0, 0.0, 0.0, 0.0))
        assert len(follower.sent_actions) == sent_before

    def test_servo_to_pose_rejects_target_below_z_floor(self, tmp_path):
        driver, follower, _ = connected_driver(
            tmp_path, z_min_safe_mm=50.0, workspace_bounds=(0.0, -300.0, 500.0, 300.0)
        )
        sent_before = len(follower.sent_actions)
        with pytest.raises(ValueError, match="below driver z_min_safe"):
            driver.servo_to_pose(So101Pose(10.0, 0.0, 10.0, 0.0, 0.0, 0.0))
        assert len(follower.sent_actions) == sent_before

    def test_servo_to_pose_rejects_target_outside_xy_bounds(self, tmp_path):
        driver, follower, _ = connected_driver(
            tmp_path, z_min_safe_mm=10.0, workspace_bounds=(0.0, -300.0, 500.0, 300.0)
        )
        sent_before = len(follower.sent_actions)
        # x=-50 is outside [0, 500]
        with pytest.raises(ValueError, match="out of workspace x"):
            driver.servo_to_pose(So101Pose(-50.0, 0.0, 70.0, 0.0, 0.0, 0.0))
        assert len(follower.sent_actions) == sent_before

    def test_servo_to_pose_rejects_orientation_residual(self, tmp_path):
        driver, follower, _ = connected_driver(
            tmp_path,
            z_min_safe_mm=-500.0,
            ik_position_tolerance_mm=10.0,
            ik_orientation_tolerance_deg=0.1,  # tight: any orientation drift rejects
        )

        class DriftKin(FakeKinematics):
            # Exact position but FK orientation differs from the requested one
            # (returns the requested joints, but forward_kinematics applies a
            # fixed rotation offset so the orientation residual is nonzero).
            def forward_kinematics(self, q):
                mat = super().forward_kinematics(q)
                # Inject a small rotation about z so orientation residual > 0.1 deg.
                theta = math.radians(1.0)
                rot = np.array(
                    [
                        [math.cos(theta), -math.sin(theta), 0, 0],
                        [math.sin(theta), math.cos(theta), 0, 0],
                        [0, 0, 1, 0],
                        [0, 0, 0, 1],
                    ]
                )
                return (rot @ np.asarray(mat)).tolist()

        driver._kin = DriftKin("fake", "gripper_frame_link", list(ARM_JOINT_ORDER))
        sent_before = len(follower.sent_actions)
        with pytest.raises(ValueError, match="orientation residual"):
            driver.servo_to_pose(So101Pose(10.0, 20.0, 70.0, 0.0, 0.0, 90.0))
        assert len(follower.sent_actions) == sent_before

    def test_servo_to_pose_enforces_min_send_period(self, tmp_path):
        now = 10.0

        def fake_monotonic() -> float:
            return now

        cfg = make_driver_config(z_min_safe_mm=10.0, servo_min_send_period_s=1.0)
        driver, follower, _ = make_driver(cfg, tmp_path, monotonic=fake_monotonic)
        driver.connect()
        follower._arm = [0.0, 0.0, 5.0, 0.0, 0.0]
        target = So101Pose(0.0, 0.0, 70.0, 0.0, 0.0, 0.0)
        assert driver.servo_to_pose(target) is True
        sent_after_first = len(follower.sent_actions)
        planned_q = driver._servo_planned_q.copy()
        planned_matrix = driver._servo_planned_matrix.copy()
        # Second call within the min send period must be skipped (no new action).
        assert driver.servo_to_pose(target) is False
        assert len(follower.sent_actions) == sent_after_first
        assert np.array_equal(driver._servo_planned_q, planned_q)
        assert np.array_equal(driver._servo_planned_matrix, planned_matrix)

        # Sub-microsecond floating error at a nominal one-second period must not
        # turn the next command into another false rate-gate skip.
        now += 1.0 - 0.5e-6
        assert driver.servo_to_pose(target) is True
        assert len(follower.sent_actions) == sent_after_first + 1

    def test_servo_holds_planned_endpoint_inside_position_deadband_when_orientation_is_best_effort(self, tmp_path):
        now = 10.0

        def fake_monotonic() -> float:
            return now

        cfg = make_driver_config(
            z_min_safe_mm=10.0,
            servo_goal_tolerance_mm=1.0,
            ik_orientation_tolerance_deg=None,
        )
        driver, follower, _ = make_driver(cfg, tmp_path, monotonic=fake_monotonic)
        driver.connect()
        # Planned/live FK is 0.5 mm from the requested Z but has a 90-degree
        # orientation residual. With a null orientation tolerance, SO-101 must
        # hold this endpoint instead of demanding another 0.001 mm improvement
        # or trying to solve an unattainable orientation-only step.
        planned_q = np.array([1.0, 2.0, 6.95, 0.0, 0.0])
        follower._arm = planned_q.tolist()
        driver._servo_planned_q = planned_q.copy()
        driver._servo_planned_matrix = driver._kin.forward_kinematics(planned_q)
        driver._servo_last_send_t = now - 0.021
        target = So101Pose(10.0, 20.0, 70.0, 0.0, 0.0, 90.0)
        sent_before = len(follower.sent_actions)

        assert driver.servo_to_pose(target) is True

        sent = follower.sent_actions[sent_before:]
        assert len(sent) == 1
        assert [sent[0][f"{name}.pos"] for name in ARM_JOINT_ORDER] == pytest.approx(planned_q)
        assert np.array_equal(driver._servo_planned_q, planned_q)

    def test_servo_endpoint_overcompensation_closes_live_steady_state_error(self, tmp_path):
        now = 10.0

        def fake_monotonic() -> float:
            return now

        cfg = make_driver_config(
            z_min_safe_mm=10.0,
            servo_goal_tolerance_mm=1.0,
            settle_overcompensate=True,
            settle_gain=0.5,
        )
        follower = FakeFollower(config=None)
        follower.steady_offset = [0.0, 0.0, -0.5, 0.0, 0.0]
        driver, _, _ = make_driver(cfg, tmp_path, follower, monotonic=fake_monotonic)
        driver.connect()
        planned_q = np.array([1.0, 2.0, 7.0, 0.0, 0.0])
        follower._arm = (planned_q + np.asarray(follower.steady_offset)).tolist()
        driver._servo_planned_q = planned_q.copy()
        driver._servo_planned_matrix = driver._kin.forward_kinematics(planned_q)
        driver._servo_last_send_t = now - 0.021
        target = So101Pose(10.0, 20.0, 70.0, 0.0, 0.0, 90.0)
        initial_error = float(np.max(np.abs(np.asarray(follower._arm) - planned_q)))

        for _ in range(6):
            assert driver.servo_to_pose(target) is True
            now += 0.021

        final_error = float(np.max(np.abs(np.asarray(follower._arm) - planned_q)))
        assert final_error < initial_error / 10.0
        assert follower.sent_actions[-1]["elbow_flex.pos"] > planned_q[2]
        # Compensation is execution-only: it must never become the next IK seed.
        assert np.array_equal(driver._servo_planned_q, planned_q)
        assert np.array_equal(driver._servo_planned_matrix, driver._kin.forward_kinematics(planned_q))

    def test_servo_endpoint_compensation_state_resets_when_target_leaves_deadband(self, tmp_path):
        now = 10.0

        def fake_monotonic() -> float:
            return now

        cfg = make_driver_config(
            z_min_safe_mm=10.0,
            servo_goal_tolerance_mm=1.0,
            servo_max_joint_step_deg=10.0,
            servo_max_joint_vel_dps=500.0,
        )
        driver, follower, _ = make_driver(cfg, tmp_path, monotonic=fake_monotonic)
        driver.connect()
        planned_q = np.array([1.0, 2.0, 7.0, 0.0, 0.0])
        follower._arm = planned_q.tolist()
        driver._servo_planned_q = planned_q.copy()
        driver._servo_planned_matrix = driver._kin.forward_kinematics(planned_q)
        driver._servo_last_send_t = now - 0.021

        assert driver.servo_to_pose(So101Pose(10.0, 20.0, 70.0, 0.0, 0.0, 0.0)) is True
        assert driver._servo_endpoint_state is not None

        now += 0.021
        assert driver.servo_to_pose(So101Pose(10.0, 20.0, 80.0, 0.0, 0.0, 0.0)) is True
        assert driver._servo_endpoint_state is None

    def test_servo_endpoint_overcompensation_falls_back_when_soft_limit_would_be_exceeded(self, tmp_path, caplog):
        now = 10.0

        def fake_monotonic() -> float:
            return now

        cfg = make_driver_config(
            z_min_safe_mm=-500.0,
            servo_goal_tolerance_mm=1.0,
            settle_overcompensate=True,
            settle_gain=0.5,
        )
        follower = FakeFollower(config=None)
        follower.track = False
        driver, _, _ = make_driver(cfg, tmp_path, follower, monotonic=fake_monotonic)
        driver.connect()
        planned_q = np.array([89.8, 0.0, 7.0, 0.0, 0.0])
        follower._arm = [89.0, 0.0, 7.0, 0.0, 0.0]
        driver._servo_planned_q = planned_q.copy()
        driver._servo_planned_matrix = driver._kin.forward_kinematics(planned_q)
        driver._servo_last_send_t = now - 0.021
        target = So101Pose(898.0, 0.0, 70.0, 0.0, 0.0, 0.0)
        caplog.set_level("WARNING", logger="jiuwensymbiosis.adapters.so101.lowlevel")

        assert driver.servo_to_pose(target) is True

        assert follower.sent_actions[-1]["shoulder_pan.pos"] == pytest.approx(planned_q[0])
        assert "over-command" in caplog.text
        assert "re-sending bare planned target" in caplog.text

    def test_servo_to_pose_enforces_max_joint_vel_dps(self, tmp_path):
        # With a tiny servo_max_joint_vel_dps and a large inter-send interval
        # (simulated by manually rewinding _servo_last_send_t far into the past),
        # the velocity cap rather than the per-call step cap binds.
        driver, follower, _ = connected_driver(
            tmp_path,
            z_min_safe_mm=10.0,
            servo_min_send_period_s=1e-6,
            servo_max_joint_step_deg=10.0,
            servo_max_joint_vel_dps=1.0,  # 1 deg/s
            servo_max_cartesian_step_mm=100.0,
        )
        follower._arm = [0.0, 0.0, 5.0, 0.0, 0.0]
        # Pretend the previous send was 0.5s ago → vel_cap = 1.0 * 0.5 = 0.5 deg,
        # tighter than servo_max_joint_step_deg=10, so q_cmd is clipped to 0.5 deg.
        driver._servo_last_send_t = time.monotonic() - 0.5
        sent_before = len(follower.sent_actions)
        driver.servo_to_pose(So101Pose(0.0, 0.0, 70.0, 0.0, 0.0, 0.0))
        sent = follower.sent_actions[sent_before:]
        assert len(sent) == 1
        # vel_cap (≈0.5 deg, not the 10 deg step cap) binds: elbow ≈ 5.5, well
        # below the 7.0 a step-cap-only path would allow. abs=0.01 covers the
        # few-µs IK/validate overhead in dt (do not tighten to an exact dt).
        assert sent[0]["elbow_flex.pos"] == pytest.approx(5.5, abs=0.01)
        assert sent[0]["elbow_flex.pos"] < 7.0

    def test_servo_pauses_plan_until_live_joints_catch_up(self, tmp_path, caplog):
        now = 10.0

        def fake_monotonic() -> float:
            return now

        cfg = make_driver_config(
            z_min_safe_mm=-100.0,
            servo_min_send_period_s=0.1,
            servo_max_joint_step_deg=10.0,
            servo_max_joint_vel_dps=500.0,
            servo_max_cartesian_step_mm=100.0,
            tracking_error_deg=0.1,
        )
        follower = FakeFollower(config=None)
        follower.track = False
        follower._arm = [0.0, 0.0, 5.0, 0.0, 0.0]
        driver, _, _ = make_driver(cfg, tmp_path, follower, monotonic=fake_monotonic)
        driver.connect()
        target = So101Pose(20.0, 0.0, 70.0, 0.0, 0.0, 0.0)

        assert driver.servo_to_pose(target) is True
        first_planned_q = driver._servo_planned_q.copy()
        first_planned_matrix = driver._servo_planned_matrix.copy()
        sent_after_first = len(follower.sent_actions)
        assert np.max(np.abs(first_planned_q - np.asarray(follower._arm))) > cfg.tracking_error_deg

        # The frozen encoders exceed the allowance. This tick must hold both
        # plans while dispatching a bounded catch-up command rather than
        # advancing Cartesian planning or waiting passively.
        now += 0.101
        caplog.set_level("WARNING", logger="jiuwensymbiosis.adapters.so101.lowlevel")
        assert driver.servo_to_pose(target) is True
        assert len(follower.sent_actions) == sent_after_first + 1
        assert np.array_equal(driver._servo_planned_q, first_planned_q)
        assert np.array_equal(driver._servo_planned_matrix, first_planned_matrix)
        assert "servo catch-up hold" in caplog.text

        # Once the physical arm reaches the held point, planning resumes from
        # that exact state rather than re-anchoring to a newer live seed.
        follower._arm = first_planned_q.tolist()
        now += 0.101
        assert driver.servo_to_pose(target) is True
        assert len(follower.sent_actions) == sent_after_first + 2
        assert not np.array_equal(driver._servo_planned_q, first_planned_q)

    def test_servo_catchup_overcompensation_reduces_static_joint_lag_without_advancing_plan(self, tmp_path):
        now = 10.0

        def fake_monotonic() -> float:
            return now

        cfg = make_driver_config(
            z_min_safe_mm=-100.0,
            servo_min_send_period_s=0.1,
            servo_max_joint_step_deg=10.0,
            servo_max_joint_vel_dps=500.0,
            tracking_error_deg=3.0,
            settle_overcompensate=True,
            settle_gain=0.5,
            settle_drift_abort_samples=0,
        )
        follower = FakeFollower(config=None)
        planned_q = np.array([0.0, 0.0, 5.0, 0.0, 0.0])
        follower.steady_offset = [0.0, 0.0, 3.02, 0.0, 0.0]
        follower._arm = (planned_q + np.asarray(follower.steady_offset)).tolist()
        driver, _, _ = make_driver(cfg, tmp_path, follower, monotonic=fake_monotonic)
        driver.connect()
        driver._servo_planned_q = planned_q.copy()
        driver._servo_planned_matrix = driver._kin.forward_kinematics(planned_q)
        driver._servo_last_send_t = now - 0.101
        planned_matrix = driver._servo_planned_matrix.copy()
        initial_error = float(np.max(np.abs(np.asarray(follower._arm) - planned_q)))

        assert driver.servo_to_pose(So101Pose(0.0, 0.0, 100.0, 0.0, 0.0, 0.0)) is True

        final_error = float(np.max(np.abs(np.asarray(follower._arm) - planned_q)))
        assert final_error < initial_error
        assert follower.sent_actions[-1]["elbow_flex.pos"] < planned_q[2]
        assert np.array_equal(driver._servo_planned_q, planned_q)
        assert np.array_equal(driver._servo_planned_matrix, planned_matrix)

    def test_servo_chains_planned_pose_and_previous_ik_seed_despite_encoder_lag(self, tmp_path):
        now = 10.0

        def fake_monotonic() -> float:
            return now

        class RecordingKinematics(FakeKinematics):
            def __init__(self):
                super().__init__("fake", "gripper_frame_link", list(ARM_JOINT_ORDER))
                self.seeds: list[np.ndarray] = []

            def inverse_kinematics(self, current, desired, position_weight=1.0, orientation_weight=0.01):
                self.seeds.append(np.asarray(current, dtype=float).copy())
                return super().inverse_kinematics(current, desired, position_weight, orientation_weight)

        cfg = make_driver_config(
            z_min_safe_mm=-100.0,
            servo_min_send_period_s=0.02,
            servo_max_joint_step_deg=10.0,
            servo_max_joint_vel_dps=500.0,
        )
        follower = FakeFollower(config=None)
        follower.track = False
        follower._arm = [0.0, 0.0, 5.0, 0.0, 0.0]
        driver, _, _ = make_driver(cfg, tmp_path, follower, monotonic=fake_monotonic)
        driver.connect()
        kin = RecordingKinematics()
        driver._kin = kin
        target = So101Pose(20.0, 0.0, 70.0, 0.0, 0.0, 0.0)

        driver.servo_to_pose(target)
        first_planned_q = driver._servo_planned_q.copy()
        first_planned_pose = matrix_m_to_pose_mm_deg(driver._servo_planned_matrix.copy())
        assert not np.allclose(first_planned_q, follower._arm)
        assert np.allclose(driver._servo_planned_matrix, kin.forward_kinematics(first_planned_q))

        # The real encoder remains at the original pose. The next call must
        # nevertheless continue from the previous command state.
        now += 0.021
        kin.seeds.clear()
        driver.servo_to_pose(target)
        second_planned_pose = matrix_m_to_pose_mm_deg(driver._servo_planned_matrix.copy())

        assert kin.seeds
        assert all(np.allclose(seed, first_planned_q) for seed in kin.seeds)
        assert second_planned_pose.x > first_planned_pose.x
        assert second_planned_pose.z > first_planned_pose.z
        assert follower._arm == [0.0, 0.0, 5.0, 0.0, 0.0]
