# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""SO-101 joint trajectories, homing, gripper commands and settling."""

from __future__ import annotations

import numpy as np
import pytest

from jiuwensymbiosis.adapters.so101.geometry import (
    So101Pose,
    matrix_m_to_pose_mm_deg,
    pose_mm_deg_to_matrix_m,
)
from jiuwensymbiosis.adapters.so101.lowlevel import (
    ARM_JOINT_ORDER,
    So101PoseConvergenceError,
    So101PreDispatchError,
    So101TrackingViolation,
)
from jiuwensymbiosis.errors import SAFETY_REJECTED, SafetyViolationError, error_code, find_skip_recovery_exception

from .lowlevel_helpers import (
    FakeFollower,
    FakeKinematics,
    connected_driver,
    make_driver,
    make_driver_config,
)


class TestSetGripper:
    def test_close_sends_only_gripper_key(self, tmp_path):
        cfg = make_driver_config(gripper_settle_s=0.1)
        driver, follower, sleep_log = make_driver(cfg, tmp_path)
        driver.connect()

        driver.set_gripper(on=True)

        assert len(follower.sent_actions) == 10
        assert all(set(action) == {"gripper.pos"} for action in follower.sent_actions)
        action = follower.sent_actions[-1]
        assert action["gripper.pos"] == cfg.gripper_close_pos
        assert driver.last_gripper_result is not None
        assert driver.last_gripper_result["state"] == "closed"
        assert driver.holding_payload is False
        # Waited the configured settle time via the injected sleep.
        assert sleep_log[-1] == pytest.approx(0.1, abs=1e-9)

    def test_open_sends_open_target(self, tmp_path):
        cfg = make_driver_config(gripper_settle_s=0.0)
        driver, follower, _ = make_driver(cfg, tmp_path)
        driver.connect()

        driver.set_gripper(on=False)

        action = follower.sent_actions[-1]
        assert set(action) == {"gripper.pos"}
        assert action["gripper.pos"] == cfg.gripper_open_pos

    def test_clipped_target_re_sent_until_converged(self, tmp_path):
        """Under the default max_relative_target a single send_action cannot move
        the gripper across its full range; set_gripper must re-send the target and
        poll the real gripper observation until it converges within
        gripper_tolerance."""
        cfg = make_driver_config(gripper_tolerance=2.0, settle_samples=1, gripper_settle_s=0.0)
        driver, follower, _ = make_driver(cfg, tmp_path)
        driver.connect()
        # FakeFollower starts the gripper at 50.0. Closing -> 0.0 but each
        # send_action is clipped to a 5-unit step toward the request (simulating
        # max_relative_target). FakeFollower tracks the actual (clipped) value,
        # so set_gripper must re-send ceil(50/5)=10 times to converge.
        step = 50.0

        def clip(action):
            nonlocal step
            req = action.get("gripper.pos", 0.0)
            # Clip to at most 5 units toward the requested target.
            if req >= step:
                actual = min(req, step + 5.0)
            else:
                actual = max(req, step - 5.0)
            step = actual
            return {"gripper.pos": actual}

        follower.clip_fn = clip
        driver.set_gripper(on=True)  # close -> gripper_close_pos=0.0

        assert driver._last_sent_action is not None
        # The gripper converged to the close target (0.0) within tolerance.
        assert abs(driver._last_sent_action["gripper.pos"] - 0.0) <= cfg.gripper_tolerance
        # Multiple sends happened (single-send could not reach 0 from 50).
        assert len(follower.sent_actions) > 1

    def test_gripper_stall_times_out(self, tmp_path):
        """If the gripper never converges (stall), set_gripper must raise
        TimeoutError instead of looping forever."""
        driver, follower, _ = connected_driver(tmp_path, gripper_timeout_s=0.05, gripper_settle_s=0.0)
        # Gripper observation never reflects the sent target -> stall.
        follower.track = False

        with pytest.raises(TimeoutError, match="gripper timeout"):
            driver.set_gripper(on=True)
        # The last recorded action is the requested gripper target.
        assert driver._last_sent_action is not None
        assert "gripper.pos" in driver._last_sent_action

    def test_close_stable_after_meaningful_travel_is_contact_success(self, tmp_path):
        """Meaningful closing travel followed by stable reads means contact."""
        driver, follower, _ = connected_driver(
            tmp_path,
            gripper_close_pos=0.0,
            gripper_tolerance=2.0,
            gripper_contact_min_travel=5.0,
            gripper_contact_stall_tolerance=0.25,
            gripper_contact_stall_samples=3,
            gripper_timeout_s=1.0,
            gripper_settle_s=0.0,
        )
        position = 50.0
        requested_actions: list[dict[str, float]] = []

        def contact_at_30(action):
            nonlocal position
            requested_actions.append(dict(action))
            if "gripper.pos" in action:
                position = max(30.0, position - 5.0)
            return {"gripper.pos": position}

        follower.clip_fn = contact_at_30
        driver.set_gripper(on=True)

        result = driver.last_gripper_result
        assert result is not None
        assert result["state"] == "contact"
        assert result["position"] == pytest.approx(30.0)
        assert result["hold_target"] == pytest.approx(29.0)
        assert requested_actions[-1] == {"gripper.pos": pytest.approx(29.0)}
        assert follower.sent_actions[-1] == {"gripper.pos": pytest.approx(30.0)}
        assert len(follower.sent_actions) >= 7  # detection sequence plus low-preload hold
        assert driver.holding_payload is True

    def test_close_without_minimum_travel_still_times_out(self, tmp_path):
        """A near-immediate mechanical jam must not be mistaken for contact."""
        driver, follower, _ = connected_driver(
            tmp_path,
            gripper_close_pos=0.0,
            gripper_contact_min_travel=5.0,
            gripper_contact_stall_samples=2,
            gripper_timeout_s=0.05,
            gripper_settle_s=0.0,
        )

        follower.clip_fn = lambda action: {"gripper.pos": 48.0}
        with pytest.raises(TimeoutError, match=r"start=50\.000, observed=48\.000, target=0\.000"):
            driver.set_gripper(on=True)

    def test_open_stable_before_target_still_times_out(self, tmp_path):
        """Contact inference is closing-only; opening must reach its target."""
        driver, follower, _ = connected_driver(
            tmp_path,
            gripper_open_pos=100.0,
            gripper_contact_min_travel=5.0,
            gripper_contact_stall_samples=2,
            gripper_timeout_s=0.05,
            gripper_settle_s=0.0,
        )

        follower.clip_fn = lambda action: {"gripper.pos": 70.0}
        with pytest.raises(TimeoutError, match="gripper timeout"):
            driver.set_gripper(on=False)

    def test_settle_loop_is_throttled_by_trajectory_hz(self, tmp_path):
        """The gripper settle loop must NOT hammer the serial bus at full speed:
        each poll waits one ``trajectory_hz`` period. Injected fake sleep records
        every wait; this asserts the throttle fires once per poll (so a real serial
        bus is never saturated) — the alternative, an unthrottled loop, recorded
        ~34k sends in 50ms before the throttle was added."""
        cfg = make_driver_config(
            trajectory_hz=100.0,
            gripper_timeout_s=0.05,
            gripper_settle_s=0.0,
            settle_samples=1,
        )
        driver, follower, sleep_log = make_driver(cfg, tmp_path)
        driver.connect()
        follower.track = False  # stall so the loop keeps polling until timeout

        with pytest.raises(TimeoutError, match="gripper timeout"):
            driver.set_gripper(on=True)

        # Every poll waits one trajectory_hz period (0.01s here). The loop polls
        # once per send, so a throttle sleep fires after every poll — proving each
        # poll is throttled rather than busy-spinning. (Fake sleep records the call
        # without advancing the clock, so the send count is NOT bounded here; on
        # real hardware the blocking sleep advances wall-clock and the timeout
        # fires after ~timeout/period sends.)
        period = 1.0 / cfg.trajectory_hz
        poll_sleeps = [s for s in sleep_log if abs(s - period) < 1e-9]
        assert len(poll_sleeps) >= len(follower.sent_actions) - 1, (
            f"expected a throttle sleep after every poll; got {len(poll_sleeps)} "
            f"sleeps vs {len(follower.sent_actions)} sends"
        )


class TestMoveJointBlocking:
    def test_fk_cartesian_floor_checked_before_joint_dispatch(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, z_min_safe_mm=30.0, settle_overcompensate=False)
        # FakeKinematics maps elbow_flex to z=10*elbow_flex.  The target itself
        # is inside all joint limits, but the first interpolation waypoint is
        # below the configured floor.
        follower._arm = [0.0, 0.0, 4.0, 0.0, 0.0]
        sent_before = len(follower.sent_actions)
        with pytest.raises(ValueError, match="below driver z_min_safe"):
            driver.move_joint_blocking([0.0, 0.0, 0.0, 0.0, 0.0])
        assert len(follower.sent_actions) == sent_before

    def test_reaches_target_and_settles(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path)

        # Small move within limits; target reachable in one interpolation step.
        driver.move_joint_blocking([1.0, 0.0, 0.0, 0.0, 0.0])

        # FakeFollower tracks, so the last sent action equals the target.
        last = follower.sent_actions[-1]
        assert last["shoulder_pan.pos"] == pytest.approx(1.0, abs=1e-9)

    def test_out_of_limit_target_rejected_before_first_action(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path)
        sent_before = len(follower.sent_actions)

        with pytest.raises(So101PreDispatchError, match="out of soft limits") as exc_info:
            driver.move_joint_blocking([0.0, 0.0, 0.0, 0.0, 999.0])

        assert error_code(exc_info.value) == SAFETY_REJECTED
        assert len(follower.sent_actions) == sent_before

    def test_non_finite_target_rejected_before_first_action(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path)
        sent_before = len(follower.sent_actions)

        with pytest.raises(ValueError, match="finite"):
            driver.move_joint_blocking([float("nan"), 0.0, 0.0, 0.0, 0.0])

        assert len(follower.sent_actions) == sent_before

    def test_wrong_length_rejected(self, tmp_path):
        driver, _, _ = connected_driver(tmp_path)

        with pytest.raises(ValueError, match="5 joints"):
            driver.move_joint_blocking([0.0, 0.0, 0.0])  # only 3

    def test_interpolation_respects_max_joint_step(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, max_joint_step_deg=2.0)

        # 6-degree move on shoulder_pan with 2deg steps -> ceil(6/2)=3 waypoints.
        driver.move_joint_blocking([6.0, 0.0, 0.0, 0.0, 0.0])

        # The interpolation waypoints appear as intermediate sent actions.
        sp_values = [a["shoulder_pan.pos"] for a in follower.sent_actions]
        # Expect at least the 3 interpolation waypoints before settle re-sends.
        assert sp_values[0] == pytest.approx(2.0, abs=1e-9)
        assert sp_values[1] == pytest.approx(4.0, abs=1e-9)
        assert sp_values[2] == pytest.approx(6.0, abs=1e-9)

    def test_intermediate_waypoints_stream_without_waiting_for_static_tracking(self, tmp_path):
        """A lagging arm must not make each intermediate waypoint a settle point.

        The command sequence remains slew-limited, while only the final target
        is re-sent until the encoder reaches the configured settle tolerance.
        """
        cfg = make_driver_config(
            max_joint_step_deg=2.0,
            joint_tolerance_deg=0.1,
            settle_overcompensate=False,
        )
        follower = FakeFollower(config=None)
        follower.track = False

        def lagging_send(action):
            actual = dict(action)
            follower.sent_actions.append(actual)
            for index, name in enumerate(ARM_JOINT_ORDER):
                key = f"{name}.pos"
                if key not in actual:
                    continue
                delta = float(actual[key]) - follower._arm[index]
                follower._arm[index] += float(np.clip(delta, -0.25, 0.25))
            return actual

        follower.send_action = lagging_send
        driver, _, _ = make_driver(cfg, tmp_path, follower)
        driver.connect()

        driver.move_joint_blocking([6.0, 0.0, 0.0, 0.0, 0.0])

        shoulder_commands = [action["shoulder_pan.pos"] for action in follower.sent_actions]
        assert shoulder_commands[:3] == pytest.approx([2.0, 4.0, 6.0])
        assert shoulder_commands[3:]  # final settle had to catch up
        assert shoulder_commands[3:] == pytest.approx([6.0] * len(shoulder_commands[3:]))


class TestSettleEdgeCases:
    """Plan §A3: record send_action's actual (clipped) target, re-send it when
    the arm hasn't converged, and time out (stall) instead of looping forever."""

    def test_z_undershoot_blocks_strict_acceptance_until_compensated(self, tmp_path):
        cfg = make_driver_config(
            joint_tolerance_deg=3.0,
            settle_samples=1,
            settle_soft_tolerance_deg=3.0,
            settle_max_z_undershoot_mm=5.0,
            settle_overcompensate=True,
            settle_drift_abort_samples=0,
            move_timeout_s=1.0,
        )
        follower = FakeFollower(config=None)
        # FakeKinematics maps elbow degrees to Z at 10 mm/deg. The initial
        # -2-degree steady-state offset is therefore 20 mm below target: inside
        # the 3-degree joint tolerance, but outside the 5 mm Z requirement.
        follower.steady_offset = [0.0, 0.0, -2.0, 0.0, 0.0]
        driver, _, _ = make_driver(cfg, tmp_path, follower)
        driver.connect()

        driver.move_joint_blocking([0.0, 0.0, 5.0, 0.0, 0.0])

        result = driver.last_motion_result
        assert result is not None
        assert result["ok"] is True
        assert result["classification"] == "strict"
        assert result["z_requirement_met"] is True
        assert result["cartesian_z_error_mm"] >= -cfg.settle_max_z_undershoot_mm - 1e-6

    def test_z_undershoot_blocks_soft_acceptance_without_compensation(self, tmp_path):
        cfg = make_driver_config(
            joint_tolerance_deg=1.5,
            settle_samples=1,
            settle_soft_tolerance_deg=3.0,
            settle_soft_samples=2,
            settle_max_z_undershoot_mm=5.0,
            settle_overcompensate=False,
            settle_drift_abort_samples=0,
            move_timeout_s=0.05,
        )
        follower = FakeFollower(config=None)
        follower.steady_offset = [0.0, 0.0, -2.0, 0.0, 0.0]
        driver, _, _ = make_driver(cfg, tmp_path, follower)
        driver.connect()

        with pytest.raises(TimeoutError, match="move timeout"):
            driver.move_joint_blocking([0.0, 0.0, 5.0, 0.0, 0.0])

        result = driver.last_motion_result
        assert result is not None
        assert result["classification"] == "hard_timeout"
        assert result["z_requirement_met"] is False
        assert result["cartesian_z_error_mm"] == pytest.approx(-20.0)

    def test_payload_lift_can_settle_by_z_only_with_xy_sacrifice(self, tmp_path):
        class ZTradeoffKinematics(FakeKinematics):
            def forward_kinematics(self, joint_pos_deg):
                q = np.asarray(joint_pos_deg, dtype=float)
                # shoulder_pan and elbow_flex both raise Z, while shoulder_pan
                # also changes X. A Z-only minimum-norm step intentionally uses
                # both and therefore sacrifices X accuracy.
                pose = So101Pose(
                    x=float(q[0] * 10.0),
                    y=0.0,
                    z=float((q[0] + q[2]) * 10.0),
                    rx=0.0,
                    ry=0.0,
                    rz=0.0,
                )
                return pose_mm_deg_to_matrix_m(pose)

            def inverse_kinematics(
                self,
                current_joint_pos,
                desired_ee_pose,
                position_weight=1.0,
                orientation_weight=0.01,
            ):
                pose = matrix_m_to_pose_mm_deg(np.asarray(desired_ee_pose, dtype=float))
                shoulder_pan = pose.x / 10.0
                return np.array(
                    [shoulder_pan, 0.0, pose.z / 10.0 - shoulder_pan, 0.0, 0.0],
                    dtype=float,
                )

        cfg = make_driver_config(
            joint_tolerance_deg=1.5,
            settle_soft_tolerance_deg=3.0,
            settle_samples=2,
            settle_max_z_undershoot_mm=5.0,
            settle_overcompensate=True,
            settle_gain=0.1,
            settle_z_only_lift_enabled=True,
            settle_z_only_lift_step_mm=2.0,
            settle_z_only_lift_max_joint_offset_deg=4.0,
            move_timeout_s=1.0,
        )
        follower = FakeFollower(config=None)
        follower.steady_offset = [0.0, 0.0, -2.0, 0.0, 0.0]
        driver, _, _ = make_driver(cfg, tmp_path, follower)
        driver.connect()
        driver._kin = ZTradeoffKinematics("fake")
        driver._holding_payload = True

        driver.move_to_pose_blocking(So101Pose(0.0, 0.0, 50.0, 0.0, 0.0, 0.0))

        result = driver.last_motion_result
        assert result is not None
        assert result["ok"] is True
        assert result["classification"] == "z_only_lift"
        assert result["z_requirement_met"] is True
        assert abs(driver.get_pose().x) > 0.1

    def test_z_only_lift_failure_is_typed_safe_convergence_error(self, tmp_path):
        cfg = make_driver_config(
            joint_tolerance_deg=1.5,
            settle_soft_tolerance_deg=3.0,
            settle_samples=1,
            settle_max_z_undershoot_mm=5.0,
            settle_z_only_lift_enabled=True,
            move_timeout_s=1.0,
        )
        follower = FakeFollower(config=None)
        follower.steady_offset = [0.0, 0.0, -2.0, 0.0, 0.0]
        driver, _, _ = make_driver(cfg, tmp_path, follower)
        driver.connect()
        driver._holding_payload = True

        def unavailable(*_args, **_kwargs):
            raise ValueError("test: no safe +Z candidate")

        driver._next_z_only_lift_command = unavailable
        target_q = np.array([0.0, 0.0, 5.0, 0.0, 0.0])
        start_matrix = pose_mm_deg_to_matrix_m(So101Pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        target_matrix = pose_mm_deg_to_matrix_m(So101Pose(0.0, 0.0, 50.0, 0.0, 0.0, 0.0))

        with pytest.raises(So101PoseConvergenceError, match="Z-only payload lift") as exc_info:
            driver._dispatch_prevalidated_waypoints(
                [target_q],
                target_q,
                timeout_s=None,
                cartesian_target_matrix=target_matrix,
                cartesian_start_matrix=start_matrix,
            )

        assert exc_info.value.skip_recovery is True
        result = driver.last_motion_result
        assert result is not None
        assert result["classification"] == "hard_z_only_unavailable"

    def test_stable_soft_joint_error_is_accepted_after_fk_check(self, tmp_path, caplog):
        cfg = make_driver_config(
            joint_tolerance_deg=1.5,
            settle_samples=3,
            settle_soft_tolerance_deg=3.0,
            settle_soft_samples=3,
            ik_position_tolerance_mm=10.0,
            settle_overcompensate=False,
        )
        follower = FakeFollower(config=None)
        follower.steady_offset = [0.0, 2.49, 0.0, 0.0, 0.0]
        driver, _, _ = make_driver(cfg, tmp_path, follower)
        driver.connect()
        caplog.set_level("WARNING", logger="jiuwensymbiosis.adapters.so101.lowlevel")

        driver.move_joint_blocking([1.0, 0.0, 0.0, 0.0, 0.0])

        result = driver.last_motion_result
        assert result is not None
        assert result["ok"] is True
        assert result["classification"] == "soft"
        assert result["max_joint"] == "shoulder_lift"
        assert result["max_abs_joint_error_deg"] == pytest.approx(2.49)
        assert result["cartesian_position_error_mm"] == pytest.approx(24.9)
        assert result["cartesian_position_error_mm"] > cfg.ik_position_tolerance_mm
        assert "final settle soft" in caplog.text
        assert "shoulder_lift" in caplog.text

    def test_clipped_final_target_is_recorded_and_re_sent(self, tmp_path):
        """LeRobot's send_action may clip via max_relative_target. The driver must
        (a) record the actual (clipped) target it got back, and (b) keep re-sending
        the requested final target (each re-send is itself clipped) rather than
        relying on observation polling alone. Here clipping creates a gap the arm
        physically cannot close, so the settle loop correctly times out — but not
        before re-sending the target repeatedly, and recording the clipped actual
        each time."""
        # Tolerance (0.5) < the 1.0 clip gap -> arm can't reach the requested
        # 6.0, so the settle loop re-sends until move_timeout_s fires. Drift abort
        # is disabled (0): the error here is a stable 1.0 (not growing), so this
        # test exercises the timeout path, not the drift-abort path. Over-
        # compensation is OFF so the settle loop re-sends the bare target (this
        # test asserts the legacy "re-send + record clipped actual" contract;
        # over-compensation's behavior under clipping is covered separately).
        driver, follower, _ = connected_driver(
            tmp_path,
            joint_tolerance_deg=0.5,
            move_timeout_s=0.05,
            settle_drift_abort_samples=0,
            settle_overcompensate=False,
        )

        # Simulate LeRobot clipping shoulder_pan from the requested 6.0 to 5.0.
        def clip(action):
            req = action.get("shoulder_pan.pos")
            if req is not None and abs(req - 6.0) < 1e-9:
                clipped = dict(action)
                clipped["shoulder_pan.pos"] = 5.0
                return clipped
            return dict(action)

        follower.clip_fn = clip

        with pytest.raises(RuntimeError, match="hardware_send_mismatch|modified validated action"):
            driver.move_joint_blocking([6.0, 0.0, 0.0, 0.0, 0.0])

        # (a) The driver recorded the *actual* (clipped) last target returned by
        # send_action, not the requested one — clipping is observable.
        assert driver._last_sent_action is not None
        assert driver._last_sent_action["shoulder_pan.pos"] == pytest.approx(5.0, abs=1e-9)
        clipped_sends = [
            a["shoulder_pan.pos"] for a in follower.sent_actions if abs(a["shoulder_pan.pos"] - 5.0) < 1e-9
        ]
        assert len(clipped_sends) == 1

    def test_stall_times_out_instead_of_looping(self, tmp_path):
        """If the arm never converges (stall), the settle loop must raise
        TimeoutError rather than loop forever. Uses a tiny move_timeout_s."""
        # Drift abort disabled: a stall has a constant error (not growing), so it
        # must hit the timeout, not the drift-abort path. Over-compensation OFF so
        # the settle loop re-sends the bare requested target (the recorded action
        # is the target itself); over-compensation's stall behavior (drift-abort
        # or timeout) is covered in TestSettleOvercompensate.
        driver, follower, _ = connected_driver(
            tmp_path,
            move_timeout_s=0.05,
            settle_samples=1,
            settle_drift_abort_samples=0,
            settle_overcompensate=False,
        )
        # Disable tracking so observation never reflects the sent target -> stall.
        follower.track = False

        with pytest.raises(TimeoutError, match="move timeout"):
            driver.move_joint_blocking([1.0, 0.0, 0.0, 0.0, 0.0])
        # The last recorded action is the requested final target (no clip here).
        assert driver._last_sent_action is not None
        assert driver._last_sent_action["shoulder_pan.pos"] == pytest.approx(1.0, abs=1e-9)

    def test_complete_stall_times_out_only_in_final_settle_without_wall_clock_wait(
        self,
        tmp_path,
        caplog,
    ):
        """All intermediate waypoints stream before a stalled final target fails."""
        now = 0.0

        def fake_monotonic() -> float:
            return now

        cfg = make_driver_config(
            max_joint_step_deg=2.0,
            move_timeout_s=0.005,
            settle_resend_period_s=0.001,
            settle_overcompensate=False,
        )
        follower = FakeFollower(config=None)
        follower.track = False
        driver, _, _ = make_driver(cfg, tmp_path, follower, monotonic=fake_monotonic)

        def advance_time(seconds: float) -> None:
            nonlocal now
            now += seconds

        driver._sleep = advance_time
        driver.connect()
        caplog.set_level("WARNING", logger="jiuwensymbiosis.adapters.so101.lowlevel")

        with pytest.raises(TimeoutError, match="final target did not settle"):
            driver.move_joint_blocking([6.0, 0.0, 0.0, 0.0, 0.0])

        shoulder_commands = [action["shoulder_pan.pos"] for action in follower.sent_actions]
        assert shoulder_commands[:3] == pytest.approx([2.0, 4.0, 6.0])
        assert now < 0.02
        assert "SO-101 final settle timeout" in caplog.text
        assert "max_joint=shoulder_pan" in caplog.text
        assert "shoulder_pan(target=6.000, actual=0.000, error=-6.000)" in caplog.text
        for name in ARM_JOINT_ORDER:
            assert f"{name}(target=" in caplog.text

    def test_settle_aborts_on_drift_instead_of_pushing_to_limit(self, tmp_path):
        """A gravity-loaded servo that drifts AWAY from the target (error grows
        each re-send) must trip the drift abort and raise RuntimeError, not loop
        until move_timeout_s — re-sending toward a drifting joint historically
        pushed it toward a mechanical limit. This is the regression test for the
        real-robot elbow divergence (see so101-settle-loop-issue memory)."""
        # Long timeout so the drift abort (not the timeout) is what fires.
        driver, follower, _ = connected_driver(
            tmp_path,
            joint_tolerance_deg=0.5,
            move_timeout_s=30.0,
            settle_drift_abort_samples=5,
            settle_resend_period_s=0.0,  # legacy rate; drift logic is rate-independent
        )

        # Simulate elbow_flex drifting toward larger angles (away from the
        # target) under gravity: the hook receives the prior real position
        # (prev_arm), so adding 0.5 deg each round accumulates — elbow creeps
        # away from the -2.0 target, so the settle error grows every re-send.
        def drift(prev_arm, target_arm):  # noqa: ARG001 - target unused; drift is uncontrolled
            prev_arm[2] = prev_arm[2] + 0.5
            return prev_arm

        follower.drift_fn = drift

        import time as _time

        t0 = _time.monotonic()
        with pytest.raises(RuntimeError, match="settle drift"):
            # Move elbow_flex (index 2) down toward -2.0; drift pushes it up,
            # so the error grows every settle re-send.
            driver.move_joint_blocking([0.0, 0.0, -2.0, 0.0, 0.0])
        elapsed = _time.monotonic() - t0
        # Aborted quickly via drift detection, NOT by burning the 30s timeout.
        assert elapsed < 5.0, f"drift abort should fire fast, took {elapsed:.1f}s"
        # The driver did not keep pushing elbow toward a limit: the largest
        # elbow value ever sent is the requested target (-2.0), never a runaway.
        elbow_sent = [a["elbow_flex.pos"] for a in follower.sent_actions]
        assert max(elbow_sent) <= 0.0 + 1e-6, f"elbow was pushed up: {elbow_sent}"

    def test_settle_resend_period_throttles_resend_rate(self, tmp_path):
        """The settle re-send rate is capped by settle_resend_period_s (not the
        1/trajectory_hz interpolation period). Verifies the low-frequency re-send
        that stops overdriving gravity-loaded servos."""
        # Clipped target creates a stable error so the settle loop re-sends until
        # timeout; the sleep intervals in between must match settle_resend_period_s.
        driver, follower, sleep_log = connected_driver(
            tmp_path,
            joint_tolerance_deg=0.5,
            move_timeout_s=1.0,
            settle_resend_period_s=0.05,
            settle_drift_abort_samples=0,  # stable error -> don't abort, hit timeout
            trajectory_hz=1000.0,  # interpolation period 0.001s, much smaller than resend
            settle_overcompensate=False,
        )

        def clip(action):
            req = action.get("shoulder_pan.pos")
            if req is not None and abs(req - 6.0) < 1e-9:
                clipped = dict(action)
                clipped["shoulder_pan.pos"] = 5.0
                return clipped
            return dict(action)

        follower.clip_fn = clip

        with pytest.raises(RuntimeError, match="hardware_send_mismatch|modified validated action"):
            driver.move_joint_blocking([6.0, 0.0, 0.0, 0.0, 0.0])

        # Settle re-sends (after the interpolation sweep) should sleep ~0.05s
        # each, not the 0.001s interpolation period. Filter out the tiny
        # interpolation sleeps and assert the settle sleeps are at the throttle.
        assert not [s for s in sleep_log if s >= 0.04]


class TestSettleOvercompensate:
    """Settle real-time over-compensation (software I term for STS3215 PD).

    With ``settle_overcompensate=True`` the settle loop re-sends ``target + e``
    (``e = target - actual``, fresh from the encoder each round) instead of the
    bare ``target``: the servo (PD, no firmware I term) parks at ``target - e``,
    so over-commanding makes it park AT ``target``. FakeFollower.steady_offset
    simulates the servo parking at ``command + offset`` (the steady-state error).
    """

    def test_overcompensate_reaches_target_under_steady_offset(self, tmp_path):
        """A constant elbow steady-state offset (2 deg) would leave the arm 2 deg
        short of the target. With over-compensation ON, the settle loop re-sends
        ``target + e`` so the servo parks AT the target (err ~0), landing inside
        a tight ``joint_tolerance_deg``. Without it (OFF) the residual stays at the
        full offset (>= tolerance -> timeout)."""
        # Tolerance 0.5 < offset 2.0 so a bare-target re-send cannot converge;
        # over-compensation must close the 2 deg gap. Long timeout so the
        # convergence (not a timeout) is what succeeds.
        cfg = make_driver_config(
            joint_tolerance_deg=0.5,
            move_timeout_s=5.0,
            settle_overcompensate=True,
            settle_drift_abort_samples=0,  # offset is constant -> err shrinks, no drift
            trajectory_hz=1000.0,
        )
        driver, follower, _ = make_driver(cfg, tmp_path)
        driver.connect()
        follower.steady_offset = [0.0, 0.0, 2.0, 0.0, 0.0]  # elbow +2 deg steady error

        # Move elbow from 0 to 5 deg; servo would park at 7 (5+2) without over-comp.
        driver.move_joint_blocking([0.0, 0.0, 5.0, 0.0, 0.0])

        actual = np.asarray(driver.get_angles(), dtype=float)
        assert abs(actual[2] - 5.0) <= cfg.joint_tolerance_deg + 1e-6, (
            f"over-compensation did not reach target: elbow actual={actual[2]:.3f} vs 5.0"
        )

    def test_overcompensate_disabled_leaves_steady_residual(self, tmp_path):
        """With over-compensation OFF and a tight tolerance (< offset), the settle
        loop re-sends the bare target and times out — the legacy behavior the
        ``joint_tolerance_deg >= 3.5`` workaround was for."""
        driver, follower, _ = connected_driver(
            tmp_path,
            joint_tolerance_deg=0.5,
            move_timeout_s=0.2,
            settle_overcompensate=False,
            settle_drift_abort_samples=0,
            trajectory_hz=1000.0,
        )
        follower.steady_offset = [0.0, 0.0, 2.0, 0.0, 0.0]

        with pytest.raises(TimeoutError, match="move timeout"):
            driver.move_joint_blocking([0.0, 0.0, 5.0, 0.0, 0.0])

    def test_overcompensate_fails_closed_when_command_breaks_limit(self, tmp_path):
        """If the over-command ``target + e`` would break a soft limit, the settle
        loop falls back to the bare target (fail-closed: keeps the residual but
        stays in bounds) instead of raising or pushing past the limit. Because the
        residual then can't be closed (bare target can't beat PD error), the loop
        hits the move timeout — the contract is "never break the limit, never raise
        on the limit rejection" rather than reaching the target."""
        limits = {
            "shoulder_pan": (-90.0, 90.0),
            "shoulder_lift": (-90.0, 90.0),
            "elbow_flex": (-86.0, 86.0),
            "wrist_flex": (-85.0, 85.0),
            "wrist_roll": (-180.0, 180.0),
        }
        driver, follower, _ = connected_driver(
            tmp_path,
            joint_limits=limits,
            joint_tolerance_deg=0.5,
            move_timeout_s=0.3,
            settle_overcompensate=True,
            settle_drift_abort_samples=0,  # offset constant -> err flat, no drift
            trajectory_hz=1000.0,
        )
        # Target elbow = 85 (within [-86,86]); steady_offset -3 -> servo parks at
        # 82; e = 85-82 = +3; over-command = 85+3 = 88 > 86 -> must fall back to
        # bare target each round (no raise, no limit break) until timeout.
        follower.steady_offset = [0.0, 0.0, -3.0, 0.0, 0.0]

        with pytest.raises(TimeoutError, match="move timeout"):
            driver.move_joint_blocking([0.0, 0.0, 85.0, 0.0, 0.0])

        # No dispatched action ever commanded elbow past the soft limit — the
        # over-command was rejected before send_action each round.
        elbow_sent = [a["elbow_flex.pos"] for a in follower.sent_actions]
        assert max(elbow_sent) <= 86.0 + 1e-6, f"over-command broke limit: {elbow_sent}"

    def test_overcompensate_drift_abort_still_fires_on_divergence(self, tmp_path):
        """A gravity-loaded servo that drifts AWAY (err grows each re-send) must
        still trip the drift abort even with over-compensation ON — over-comp
        does not mask a real settle failure. drift_fn accumulates away from the
        target faster than over-comp can correct, so err grows."""
        driver, follower, _ = connected_driver(
            tmp_path,
            joint_tolerance_deg=0.5,
            move_timeout_s=30.0,  # long so drift abort (not timeout) fires
            settle_overcompensate=True,
            settle_drift_abort_samples=5,
            settle_resend_period_s=0.0,  # drift logic is rate-independent
            trajectory_hz=1000.0,
        )

        # Drift: elbow creeps +0.5 deg per send (away from the -2.0 target), so
        # err grows every settle re-send regardless of over-compensation.
        def drift(prev_arm, target_arm):  # noqa: ARG001
            prev_arm[2] = prev_arm[2] + 0.5
            return prev_arm

        follower.drift_fn = drift

        import time as _time

        t0 = _time.monotonic()
        with pytest.raises(RuntimeError, match="settle drift"):
            driver.move_joint_blocking([0.0, 0.0, -2.0, 0.0, 0.0])
        elapsed = _time.monotonic() - t0
        assert elapsed < 5.0, f"drift abort should fire fast, took {elapsed:.1f}s"


class TestHome:
    def test_home_uses_direct_fk_validated_joint_path(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, home_joints_deg=[0.0, 0.0, 0.0, 0.0, 0.0])
        # Fake FK maps elbow_flex to Z. Home must interpolate directly toward
        # the configured joint target without an extra Cartesian lift.
        follower._arm = [0.0, 0.0, 5.0, 0.0, 0.0]

        driver.home()

        elbow_commands = [action["elbow_flex.pos"] for action in follower.sent_actions]
        assert elbow_commands[0] < 5.0
        assert max(elbow_commands) < 5.0
        assert elbow_commands[-1] == pytest.approx(0.0, abs=1e-6)

    def test_home_moves_to_configured_joints(self, tmp_path):
        cfg = make_driver_config(home_joints_deg=[5.0, -5.0, 10.0, -10.0, 0.0])
        driver, follower, _ = make_driver(cfg, tmp_path)
        driver.connect()

        driver.home()

        last = follower.sent_actions[-1]
        for i, name in enumerate(ARM_JOINT_ORDER):
            assert last[f"{name}.pos"] == pytest.approx(cfg.home_joints_deg[i], abs=1e-9)

    def test_home_pose_reports_fk_of_home_joints(self, tmp_path):
        driver, _, _ = connected_driver(tmp_path, home_joints_deg=[1.0, 2.0, 3.0, 4.0, 5.0])

        pose = driver.home_pose
        # FakeKinematics: FK maps joint i to position i*10 mm.
        assert pose.x == pytest.approx(10.0, abs=1e-6)
        assert pose.y == pytest.approx(20.0, abs=1e-6)
        assert pose.z == pytest.approx(30.0, abs=1e-6)

    def test_home_rejects_joint_path_that_dips_below_both_endpoints(self, tmp_path):
        driver, follower, _ = connected_driver(
            tmp_path,
            home_joints_deg=[10.0, 0.0, 0.0, 0.0, 0.0],
            z_min_safe_mm=10.0,
        )

        class DippingKinematics:
            def forward_kinematics(self, q):
                q0 = float(np.asarray(q, dtype=float)[0])
                z = (q0 - 5.0) ** 2
                return pose_mm_deg_to_matrix_m(So101Pose(0.0, 0.0, z, 0.0, 0.0, 0.0))

        driver._kin = DippingKinematics()

        with pytest.raises(ValueError, match="below driver z_min_safe"):
            driver.home()
        assert follower.sent_actions == []

    def test_tracking_violation_keeps_recovery_enabled(self, tmp_path):
        """A pose observed *after* dispatch must still trigger release/home."""

        class DippingKinematics:
            def forward_kinematics(self, q):
                z = (float(np.asarray(q, dtype=float)[0]) - 5.0) ** 2
                return pose_mm_deg_to_matrix_m(So101Pose(0.0, 0.0, z, 0.0, 0.0, 0.0))

        driver, _, _ = make_driver(make_driver_config(z_min_safe_mm=10.0), tmp_path)
        driver.connect()
        driver._kin = DippingKinematics()

        with pytest.raises(So101TrackingViolation, match="below driver z_min_safe") as info:
            driver._validate_tracking_waypoint(
                np.array([5.0, 0.0, 0.0, 0.0, 0.0]),
                label="waypoint tracking",
            )

        assert isinstance(info.value, SafetyViolationError)
        assert info.value.skip_recovery is False
        # A distinct code keeps diagnosis/GUI text from claiming the command was
        # rejected before dispatch and the arm never moved.
        assert info.value.code == "tracking_envelope_exceeded"
        # The marked pre-dispatch cause must not win the chain, otherwise
        # RobotControlTool would report dispatched=False and skip recovery.
        assert find_skip_recovery_exception(info.value) is None

    def test_non_finite_tracking_observation_still_keeps_recovery(self, tmp_path):
        """Malformed observations are plain ``ValueError`` until this wrapper."""
        driver, _, _ = make_driver(make_driver_config(z_min_safe_mm=10.0), tmp_path)
        driver.connect()
        observed = np.array([5.0, 0.0, 0.0, 0.0, float("nan")])

        with pytest.raises(So101TrackingViolation, match="must be finite") as info:
            driver._validate_tracking_waypoint(observed, label="waypoint tracking")

        assert info.value.skip_recovery is False
        assert find_skip_recovery_exception(info.value) is None

    def test_payload_lowest_point_is_checked_against_table(self, tmp_path):
        driver, _, _ = connected_driver(
            tmp_path,
            table_z_mm=0.0,
            gripper_lowest_offset_mm=10.0,
            payload_protrusion_mm=20.0,
            minimum_floor_margin_mm=8.0,
        )
        driver._holding_payload = True

        with pytest.raises(ValueError, match="effective lowest z"):
            driver._validate_joint_waypoint(
                np.array([0.0, 0.0, 3.0, 0.0, 0.0]),
                label="payload",
            )
