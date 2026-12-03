# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""SO-101 blocking Cartesian planning, safety and pose convergence."""

from __future__ import annotations

import numpy as np
import pytest

from jiuwensymbiosis.adapters.so101.geometry import (
    So101Pose,
    matrix_m_to_pose_mm_deg,
    position_error_mm,
)
from jiuwensymbiosis.adapters.so101.lowlevel import (
    ARM_JOINT_ORDER,
    So101PoseConvergenceError,
    So101PreDispatchError,
    So101TrackingViolation,
)
from jiuwensymbiosis.errors import SAFETY_REJECTED, error_code, find_skip_recovery_exception

from .lowlevel_helpers import (
    FakeKinematics,
    ZeroSolutionKinematics,
    connected_driver,
    make_driver,
    make_driver_config,
)


class TestCartesianReachability:
    def test_exact_position_with_excess_yaw_is_accepted_without_orientation_tolerance(self, tmp_path):
        driver, follower, _ = connected_driver(
            tmp_path, ik_position_tolerance_mm=0.001, ik_orientation_tolerance_deg=None, z_min_safe_mm=10.0
        )
        follower._arm = [1.0, 2.0, 10.0, 0.0, 0.0]
        driver.move_to_pose_blocking(So101Pose(10.0, 20.0, 300.0, 0, 0, 45.0))
        assert follower.sent_actions[-1]["elbow_flex.pos"] == pytest.approx(30.0)

    def test_orientation_tolerance_explicit_rejects_on_excess(self, tmp_path):
        driver, follower, _ = connected_driver(
            tmp_path, ik_position_tolerance_mm=0.001, ik_orientation_tolerance_deg=0.001, z_min_safe_mm=10.0
        )
        follower._arm = [1.0, 2.0, 10.0, 0.0, 0.0]
        sent_before = len(follower.sent_actions)

        # Force an orientation mismatch: target has nonzero Euler rz, but
        # FakeKinematics IK always zeroes rx/ry/rz, so FK residual = the full
        # target orientation magnitude, exceeding 0.001 deg at every waypoint.
        # The seed-chain planner rejects the first invalid waypoint before send.
        with pytest.raises(ValueError, match="orientation residual"):
            driver.move_to_pose_blocking(So101Pose(10.0, 20.0, 300.0, 0, 0, 45.0))
        assert len(follower.sent_actions) == sent_before

    def test_position_residual_rejected_when_over_tolerance(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, ik_position_tolerance_mm=0.0001, z_min_safe_mm=10.0)
        sent_before = len(follower.sent_actions)

        # Sabotage the fake IK so it returns a joint config that FK cannot match
        # the desired position. IK always returns zeros — FK of zeros = origin,
        # far from any non-origin desired. The first invalid seed-chain waypoint
        # is rejected before dispatch.
        follower._arm = [0.0, 0.0, 0.0, 0.0, 0.0]

        driver._kin = ZeroSolutionKinematics("fake")
        with pytest.raises(So101PreDispatchError, match="position residual") as exc_info:
            driver.move_to_pose_blocking(So101Pose(100.0, 200.0, 300.0, 0, 0, 0))
        assert exc_info.value.skip_recovery is True
        assert len(follower.sent_actions) == sent_before

    def test_position_residual_retries_position_only_from_same_seed(self, tmp_path, caplog):
        driver, follower, _ = connected_driver(
            tmp_path,
            ik_position_tolerance_mm=0.1,
            ik_orientation_weight=0.01,
            ik_orientation_tolerance_deg=None,
            z_min_safe_mm=-500.0,
        )
        follower._arm = [0.0, 0.0, 5.0, 0.0, 0.0]

        class OrientationBiasedKin(FakeKinematics):
            def __init__(self):
                super().__init__("fake", "gripper_frame_link", list(ARM_JOINT_ORDER))
                self.calls: list[tuple[np.ndarray, float]] = []

            def inverse_kinematics(self, current, desired, position_weight=1.0, orientation_weight=0.01):
                self.calls.append((np.asarray(current, dtype=float).copy(), float(orientation_weight)))
                if orientation_weight != 0.0:
                    return np.zeros(5)
                return super().inverse_kinematics(
                    current,
                    desired,
                    position_weight=position_weight,
                    orientation_weight=orientation_weight,
                )

        kin = OrientationBiasedKin()
        driver._kin = kin
        caplog.set_level("INFO", logger="jiuwensymbiosis.adapters.so101.lowlevel")

        driver.move_to_pose_blocking(So101Pose(10.0, 20.0, 70.0, 0.0, 0.0, 0.0))

        assert len(kin.calls) >= 2
        first_seed, first_weight = kin.calls[0]
        retry_seed, retry_weight = kin.calls[1]
        assert first_weight == pytest.approx(0.01)
        assert retry_weight == pytest.approx(0.0)
        assert np.array_equal(first_seed, retry_seed)
        assert "accepted position-only retry from the same seed" in caplog.text

    def test_explicit_orientation_tolerance_disables_position_only_retry(self, tmp_path):
        driver, follower, _ = connected_driver(
            tmp_path,
            ik_position_tolerance_mm=0.1,
            ik_orientation_weight=0.01,
            ik_orientation_tolerance_deg=180.0,
            z_min_safe_mm=-500.0,
        )
        follower._arm = [0.0, 0.0, 5.0, 0.0, 0.0]
        weights: list[float] = []

        class AlwaysBadWeightedKin(FakeKinematics):
            def inverse_kinematics(self, current, desired, position_weight=1.0, orientation_weight=0.01):
                weights.append(float(orientation_weight))
                return np.zeros(5)

        driver._kin = AlwaysBadWeightedKin("fake", "gripper_frame_link", list(ARM_JOINT_ORDER))

        with pytest.raises(So101PreDispatchError, match="position residual"):
            driver.move_to_pose_blocking(So101Pose(10.0, 20.0, 70.0, 0.0, 0.0, 0.0))

        assert weights == pytest.approx([0.01])


class TestCartesianSafetyChecks:
    """P1.3: the driver repeats Z-floor + XY-bound checks before dispatching,
    and pre-validates the whole interpolated path — not just the endpoint."""

    def test_target_below_z_floor_rejected_before_send(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, z_min_safe_mm=30.0)
        follower._arm = [0.0, 0.0, 2.0, 0.0, 0.0]  # start at 20 mm, below the floor
        sent_before = len(follower.sent_actions)

        with pytest.raises(So101PreDispatchError, match="below driver z_min_safe") as exc_info:
            driver.move_to_pose_blocking(So101Pose(0.0, 0.0, 25.0, 0, 0, 0))
        assert error_code(exc_info.value) == SAFETY_REJECTED
        assert len(follower.sent_actions) == sent_before

    def test_target_out_of_xy_bounds_rejected(self, tmp_path):
        driver, follower, _ = connected_driver(
            tmp_path, workspace_bounds=(0.0, -300.0, 500.0, 300.0), z_min_safe_mm=10.0
        )
        sent_before = len(follower.sent_actions)

        # x=600 > xmax=500.
        with pytest.raises(ValueError, match="out of workspace x"):
            driver.move_to_pose_blocking(So101Pose(600.0, 0.0, 50.0, 0, 0, 0))
        assert len(follower.sent_actions) == sent_before

    def test_ik_endpoint_below_z_floor_rejected(self, tmp_path):
        """Target is safe (z=26, above floor 25) and the IK residual is within
        tolerance (2 mm < 3 mm), but the IK solution's FK z (24 mm) is below the
        floor. This is the 5-DoF case the boundary check exists for: a target
        that is itself safe but whose reachable IK endpoint is not. The boundary
        check must fire before dispatch."""
        cfg = make_driver_config(z_min_safe_mm=25.0, ik_position_tolerance_mm=3.0)

        class _DriftKin(FakeKinematics):
            # IK solves to a config 2 mm below the commanded waypoint z (within
            # the 3 mm residual tolerance, but below the 25 mm floor for the
            # endpoint at z=26 -> FK z=24).
            def inverse_kinematics(self, current, desired, position_weight=1.0, orientation_weight=0.01):
                wp = matrix_m_to_pose_mm_deg(np.asarray(desired, dtype=float))
                return np.array([wp.x / 10.0, wp.y / 10.0, (wp.z - 2.0) / 10.0, 0.0, 0.0], dtype=float)

        driver, follower, _ = make_driver(cfg, tmp_path, follower=None)
        driver.connect()
        # Safe start (FK z = 5*10 = 50 mm). _DriftKin drifts 2 mm below each wp;
        # for the endpoint wp z=26 -> FK z=24 < 25.
        follower._arm = [0.0, 0.0, 5.0, 0.0, 0.0]
        driver._kin = _DriftKin("fake", "gripper_frame_link", list(ARM_JOINT_ORDER))
        sent_before = len(follower.sent_actions)

        with pytest.raises(ValueError, match="below driver z_min_safe"):
            driver.move_to_pose_blocking(So101Pose(0.0, 0.0, 26.0, 0, 0, 0))
        assert len(follower.sent_actions) == sent_before

    def test_target_above_z_ceiling_rejected_before_send(self, tmp_path):
        """Symmetric to the z-floor: a target above z_max_safe is rejected
        before any action is sent. Guards against too-high/awkward postures."""
        driver, follower, _ = connected_driver(tmp_path, z_min_safe_mm=-10.0, z_max_safe_mm=50.0)
        sent_before = len(follower.sent_actions)

        # Target z=60 > z_max_safe=50. Must reject before any action.
        with pytest.raises(ValueError, match="above driver z_max_safe"):
            driver.move_to_pose_blocking(So101Pose(0.0, 0.0, 60.0, 0, 0, 0))
        assert len(follower.sent_actions) == sent_before

    def test_z_ceiling_none_does_not_reject(self, tmp_path):
        """Default z_max_safe_mm=None means no upper check — a high target is
        not rejected. Preserves the legacy behaviour for configs that don't set
        the ceiling."""
        driver, follower, _ = connected_driver(tmp_path, z_min_safe_mm=-500.0)  # z_max_safe_mm left at None
        # Safe start well above the floor; FakeKinematics FK z = joint[2]*10.
        follower._arm = [0.0, 0.0, 30.0, 0.0, 0.0]
        sent_before = len(follower.sent_actions)

        driver.move_to_pose_blocking(So101Pose(0.0, 0.0, 300.0, 0, 0, 0))
        # No ceiling -> high target dispatched without rejection.
        assert len(follower.sent_actions) > sent_before

    def test_safe_target_dispatches_and_settles(self, tmp_path):
        """Sanity: a fully-safe target (z, xy within bounds) does dispatch."""
        driver, follower, _ = connected_driver(
            tmp_path, z_min_safe_mm=10.0, workspace_bounds=(0.0, -300.0, 500.0, 300.0)
        )
        # Safe start above the z-floor so the interpolated path stays in bounds
        # (FakeKinematics FK z = joint[2] * 10 mm). The new EE-interpolation
        # planner validates EVERY waypoint's FK z, not just the endpoint.
        follower._arm = [1.0, 2.0, 5.0, 0.0, 0.0]  # FK z = 50 mm, xy=(10,20)
        sent_before = len(follower.sent_actions)

        driver.move_to_pose_blocking(So101Pose(10.0, 20.0, 50.0, 0, 0, 0))
        # Dispatched at least one action.
        assert len(follower.sent_actions) > sent_before

    def test_cartesian_path_respects_interp_step(self, tmp_path):
        """Contract: the dispatched Cartesian path is a sequence of IK waypoints
        spaced by ``cartesian_interp_step_mm`` (EE translation), one IK per step
        seeded by the previous solution. FakeKinematics IK is exact, so adjacent
        joint deltas = total joint delta / steps and must stay small."""
        # Use a large interp step so the waypoint count is predictable and small.
        # 10 mm/step over a 200 mm move => ~20 waypoints.
        cfg = make_driver_config(z_min_safe_mm=10.0, max_joint_step_deg=2.0, cartesian_interp_step_mm=10.0)
        driver, follower, _ = make_driver(cfg, tmp_path)
        driver.connect()
        # Safe start above the z-floor (FakeKinematics FK z = joint[2] * 10 mm);
        # start at z=100 so the lerp to z=300 stays >= 10 mm throughout.
        follower._arm = [0.0, 0.0, 10.0, 0.0, 0.0]
        sent_before = len(follower.sent_actions)

        # FakeKinematics: FK(q) maps q_i -> position_i*10 mm; IK inverts exactly.
        # Target (0, 0, 300) -> IK joint 2 = 30. From start joint 2 = 10, the
        # joint delta is 20 deg spread over ~20 steps => ~1 deg/step < max_joint_step.
        driver.move_to_pose_blocking(So101Pose(0.0, 0.0, 300.0, 0, 0, 0))

        arm_actions = follower.sent_actions[sent_before:]
        joint_seq = [
            [a[f"{n}.pos"] for n in ARM_JOINT_ORDER]
            for a in arm_actions
            if all(f"{n}.pos" in a for n in ARM_JOINT_ORDER)
        ]
        assert len(joint_seq) >= 15, f"expected >= 15 IK waypoints for a 200mm move at 10mm/step, got {len(joint_seq)}"
        # Every adjacent dispatched joint delta must respect the joint-step cap.
        for prev, cur in zip(joint_seq, joint_seq[1:], strict=False):
            max_delta = max(abs(c - p) for p, c in zip(prev, cur, strict=False))
            assert max_delta <= cfg.max_joint_step_deg + 1e-6, (
                f"adjacent joint delta {max_delta} exceeds max_joint_step_deg {cfg.max_joint_step_deg}"
            )

    def test_cartesian_rejects_ik_outside_joint_limits(self, tmp_path):
        """If IK returns a joint config outside the soft limits, the planner must
        reject before any dispatch (no bisecting away from a limit-violating IK —
        the seed chain already gives the best seed, so a limit violation means the
        target genuinely requires an out-of-bounds joint)."""
        cfg = make_driver_config(z_min_safe_mm=10.0, max_joint_step_deg=2.0, cartesian_interp_step_mm=10.0)

        class _OverLimitKin(FakeKinematics):
            """IK that maps the target normally but pushes shoulder_pan past its
            soft limit (+-90 deg) by adding a 100 deg offset."""

            def inverse_kinematics(self, current, desired, position_weight=1.0, orientation_weight=0.01):
                target_pose = matrix_m_to_pose_mm_deg(np.asarray(desired, dtype=float))
                return np.array(
                    [target_pose.x / 10.0 + 100.0, target_pose.y / 10.0, target_pose.z / 10.0, 0.0, 0.0],
                    dtype=float,
                )

        driver, follower, _ = make_driver(cfg, tmp_path, follower=None)
        driver.connect()
        follower._arm = [0.0, 0.0, 5.0, 0.0, 0.0]  # safe start (FK z=50)
        driver._kin = _OverLimitKin("fake", "gripper_frame_link", list(ARM_JOINT_ORDER))
        sent_before = len(follower.sent_actions)

        # Every IK waypoint has shoulder_pan ~ 100 deg > +90 soft limit, so the
        # planner must reject on the first waypoint and dispatch nothing.
        with pytest.raises(ValueError, match="out of soft limits"):
            driver.move_to_pose_blocking(So101Pose(10.0, 20.0, 50.0, 0, 0, 0))
        assert len(follower.sent_actions) == sent_before


class TestPoseConvergence:
    """Joint-space convergence trim that compensates the STS3215 PD steady-state
    error (firmware I term is inert). FakeFollower.steady_offset simulates the
    servo parking at command+offset instead of command, leaving a Cartesian
    residual the convergence loop closes by over-commanding q_target + accum_e
    (re-solving NO IK).
    """

    def test_convergence_compensates_constant_offset(self, tmp_path):
        """A constant joint steady-state offset (elbow 2 deg -> 20 mm z residual
        under FakeKinematics FK=joint*10mm) must be compensated by the convergence
        loop: after the first planned move the arm is 20 mm short, the loop
        over-commands q_target - offset, the servo parks at q_target, and the
        residual drops to ~0 within the iteration budget. ``joint_tolerance_deg``
        is set above 2 deg so the single-move settle converges (no timeout)."""
        cfg = make_driver_config(
            joint_tolerance_deg=3.0,  # > 2.0 deg offset so settle converges
            z_min_safe_mm=10.0,
            pose_convergence_max_iters=3,
            pose_convergence_tolerance_mm=1.0,
            max_joint_step_deg=2.0,
            cartesian_interp_step_mm=10.0,
        )
        driver, follower, _ = make_driver(cfg, tmp_path)
        driver.connect()
        # Safe start above the z-floor (FakeKinematics FK z = joint[2] * 10 mm).
        follower._arm = [0.0, 0.0, 10.0, 0.0, 0.0]  # FK z = 100 mm
        # STS3215 PD steady-state error: servo parks 2 deg off the commanded elbow.
        follower.steady_offset = [0.0, 0.0, 2.0, 0.0, 0.0]

        target = So101Pose(0.0, 0.0, 300.0, 0, 0, 0)
        driver.move_to_pose_blocking(target)

        # After convergence the real pose (FK of encoder joints) is within tol of target.
        actual = driver.get_pose()
        assert position_error_mm(actual, target) <= cfg.pose_convergence_tolerance_mm + 1e-6, (
            f"convergence failed: residual {position_error_mm(actual, target):.3f} mm"
        )

    def test_convergence_disabled_when_max_iters_zero(self, tmp_path):
        """``pose_convergence_max_iters=0`` restores the legacy single-move
        behavior: no convergence trim, so a steady offset leaves the full residual."""
        driver, follower, _ = connected_driver(
            tmp_path,
            joint_tolerance_deg=3.0,
            z_min_safe_mm=10.0,
            pose_convergence_max_iters=0,
            pose_convergence_tolerance_mm=1.0,
            max_joint_step_deg=2.0,
            cartesian_interp_step_mm=10.0,
        )
        follower._arm = [0.0, 0.0, 10.0, 0.0, 0.0]
        follower.steady_offset = [0.0, 0.0, 2.0, 0.0, 0.0]  # 20 mm z residual

        target = So101Pose(0.0, 0.0, 300.0, 0, 0, 0)
        comp_calls = 0
        orig_move_joint = driver.move_joint_blocking

        def counting_move_joint(q, *a, **kw):
            nonlocal comp_calls
            comp_calls += 1
            return orig_move_joint(q, *a, **kw)

        driver.move_joint_blocking = counting_move_joint
        driver.move_to_pose_blocking(target)

        # No convergence compensation: residual stays at the full 20 mm.
        actual = driver.get_pose()
        assert position_error_mm(actual, target) > 10.0, "expected no compensation with max_iters=0"
        # The convergence loop never ran (max_iters=0), so no compensation move.
        assert comp_calls == 0, f"expected no compensation with max_iters=0, got {comp_calls}"

    def test_convergence_small_residual_one_shot(self, tmp_path):
        """A residual already within ``pose_convergence_tolerance_mm`` must stop on
        iteration 1 with NO compensation move (the over-command path is skipped).

        Detection: wrap ``move_joint_blocking`` to count compensation calls. The
        planned move uses ``_dispatch_prevalidated_waypoints`` directly (not
        ``move_joint_blocking``), so any call to ``move_joint_blocking`` during
        ``move_to_pose_blocking`` is a convergence compensation move."""
        driver, follower, _ = connected_driver(
            tmp_path,
            joint_tolerance_deg=3.0,
            z_min_safe_mm=10.0,
            pose_convergence_max_iters=3,
            pose_convergence_tolerance_mm=1.0,
            max_joint_step_deg=2.0,
            cartesian_interp_step_mm=10.0,
        )
        follower._arm = [0.0, 0.0, 10.0, 0.0, 0.0]
        # 0.05 deg offset -> 0.5 mm residual < tol 1.0 mm: already "close enough".
        follower.steady_offset = [0.0, 0.0, 0.05, 0.0, 0.0]

        comp_calls = 0
        orig_move_joint = driver.move_joint_blocking

        def counting_move_joint(q, *a, **kw):
            nonlocal comp_calls
            comp_calls += 1
            return orig_move_joint(q, *a, **kw)

        driver.move_joint_blocking = counting_move_joint

        target = So101Pose(0.0, 0.0, 300.0, 0, 0, 0)
        driver.move_to_pose_blocking(target)

        actual = driver.get_pose()
        assert position_error_mm(actual, target) <= 1.0
        # Residual already within tol on iteration 1 -> no compensation move fired.
        assert comp_calls == 0, f"expected no compensation for within-tol residual, got {comp_calls} comp moves"

    def test_convergence_fail_closed_when_over_command_breaks_joint_limit(self, tmp_path, caplog):
        """An over-command that would break a soft limit must stop fail-closed
        (no raise): the arm stays at its current safe real pose rather than
        breaking the limit or triggering RecoveryRail."""
        # Tight elbow limit [-86, 86]; target places q_target.elbow near 85, and
        # the 2 deg steady offset pushes the over-command to 87 > 86 -> rejected.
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
            joint_tolerance_deg=3.0,
            z_min_safe_mm=10.0,
            pose_convergence_max_iters=3,
            pose_convergence_tolerance_mm=1.0,
            max_joint_step_deg=2.0,
            cartesian_interp_step_mm=10.0,
            move_timeout_s=0.05,
        )
        follower._arm = [0.0, 0.0, 10.0, 0.0, 0.0]
        # q_target elbow = 84 (z=840). A -2.5 deg steady offset parks the servo at
        # 81.5 (err 2.5 < joint_tolerance 3 -> settles). The convergence loop then
        # computes accum_e = 84 - 81.5 = +2.5, cmd_q elbow = 86.5 > 86 -> the
        # over-command breaks the soft limit, so the loop stops fail-closed (no raise).
        follower.steady_offset = [0.0, 0.0, -2.5, 0.0, 0.0]

        target = So101Pose(0.0, 0.0, 840.0, 0, 0, 0)  # q_target elbow = 84
        # The global Z-settle requirement prevents the low endpoint from being
        # accepted before the outer convergence phase. Because the observed arm
        # remains inside the validated soft joint band, this is still the typed
        # safe-not-reached condition rather than a hardware timeout.
        caplog.set_level("ERROR", logger="jiuwensymbiosis.adapters.so101.lowlevel")
        with pytest.raises(So101PoseConvergenceError, match="not reached") as exc_info:
            driver.move_to_pose_blocking(target)
        assert exc_info.value.skip_recovery is True
        assert driver.last_motion_result is not None
        assert driver.last_motion_result["classification"] == "safe_convergence_timeout"

        actual = driver.get_pose()
        # The arm never broke the elbow soft limit (real elbow <= 86).
        assert actual is not None  # get_pose did not raise
        # The last commanded elbow value never exceeded the limit.
        elbow_sent = [a["elbow_flex.pos"] for a in follower.sent_actions]
        assert max(elbow_sent) <= 86.0 + 1e-6, f"elbow over-command broke limit: {elbow_sent}"

    def test_convergence_max_iters_exhausted_stops_safely(self, tmp_path):
        """Exhaustion with a residual above tolerance is an explicit failure."""
        driver, _, _ = connected_driver(
            tmp_path,
            joint_tolerance_deg=3.0,
            z_min_safe_mm=-10.0,
            pose_convergence_max_iters=1,  # only ONE compensation attempt allowed
            pose_convergence_tolerance_mm=1.0,
            max_joint_step_deg=2.0,
            cartesian_interp_step_mm=10.0,
        )
        target = So101Pose(0.0, 0.0, 300.0, 0, 0, 0)
        driver.get_pose = lambda: So101Pose(0.0, 0.0, 0.0, 0, 0, 0)
        driver.get_angles = lambda: [0.0] * 5
        driver.move_joint_blocking = lambda *args, **kwargs: None

        with pytest.raises(So101PoseConvergenceError, match="iterations exhausted") as exc_info:
            driver._converge_to_pose(target, np.zeros(5), timeout_s=None)
        assert exc_info.value.residual_mm == pytest.approx(300.0)

    def test_convergence_propagates_a_post_dispatch_tracking_violation(self, tmp_path):
        """Wrapping it would mark the failure as already-safe and skip recovery."""
        driver, _, _ = connected_driver(
            tmp_path,
            z_min_safe_mm=-10.0,
            pose_convergence_max_iters=2,
            pose_convergence_tolerance_mm=1.0,
        )
        target = So101Pose(0.0, 0.0, 300.0, 0, 0, 0)
        driver.get_pose = lambda: So101Pose(0.0, 0.0, 0.0, 0, 0, 0)
        driver.get_angles = lambda: [0.0] * 5

        def tracking_violation(*args, **kwargs):
            raise So101TrackingViolation("observed pose below driver z_min_safe")

        driver.move_joint_blocking = tracking_violation

        with pytest.raises(So101TrackingViolation, match="below driver z_min_safe") as exc_info:
            driver._converge_to_pose(target, np.zeros(5), timeout_s=None)
        assert not isinstance(exc_info.value, So101PoseConvergenceError)
        assert find_skip_recovery_exception(exc_info.value) is None


class TestZFloorEscapeHatch:
    """A pose already under ``z_min_safe`` must not trap the arm there.

    Gravity droop settles the real arm a few mm below where it was commanded, so
    the observed pose can end up under the floor. The floor stops the arm being
    driven *into* the table; a path that climbs out of a violating start stays
    legal, one that sinks further does not.

    ``FakeKinematics`` maps ``elbow_flex`` to z = 10 * elbow_flex.
    """

    def test_move_joint_climbs_out_of_a_below_floor_start(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, z_min_safe_mm=30.0)
        follower._arm = [0.0, 0.0, 2.0, 0.0, 0.0]  # z=20 mm, under the 30 mm floor

        driver.move_joint_blocking([0.0, 0.0, 5.0, 0.0, 0.0])

        assert follower._arm[2] == pytest.approx(5.0, abs=1e-6)

    def test_move_joint_still_refuses_to_sink_further(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, z_min_safe_mm=30.0)
        follower._arm = [0.0, 0.0, 2.0, 0.0, 0.0]
        sent_before = len(follower.sent_actions)

        with pytest.raises(So101PreDispatchError, match="escape floor"):
            driver.move_joint_blocking([0.0, 0.0, 1.0, 0.0, 0.0])

        assert len(follower.sent_actions) == sent_before

    def test_home_climbs_out_of_a_below_floor_start(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, z_min_safe_mm=30.0, home_joints_deg=[0.0, 0.0, 5.0, 0.0, 0.0])
        follower._arm = [0.0, 0.0, 2.0, 0.0, 0.0]

        driver.home()

        assert follower._arm[2] == pytest.approx(5.0, abs=1e-6)

    def test_goto_pose_climbs_out_of_a_below_floor_start(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, z_min_safe_mm=30.0)
        follower._arm = [0.0, 0.0, 2.0, 0.0, 0.0]

        driver.move_to_pose_blocking(So101Pose(0.0, 0.0, 50.0, 0.0, 0.0, 0.0))

        assert follower._arm[2] == pytest.approx(5.0, abs=1e-6)

    def test_a_legal_start_keeps_the_configured_floor(self, tmp_path):
        driver, follower, _ = connected_driver(tmp_path, z_min_safe_mm=30.0)
        follower._arm = [0.0, 0.0, 4.0, 0.0, 0.0]  # z=40 mm, above the floor
        sent_before = len(follower.sent_actions)

        with pytest.raises(So101PreDispatchError, match="below driver z_min_safe"):
            driver.move_joint_blocking([0.0, 0.0, 0.0, 0.0, 0.0])

        assert len(follower.sent_actions) == sent_before
