# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""SO-101 connection, calibration, torque ownership and teardown."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jiuwensymbiosis.adapters.so101.lowlevel import (
    ARM_JOINT_ORDER,
    So101Driver,
    _check_lerobot_version,
)
from jiuwensymbiosis.agent.lifecycle import HardwareCleanupError
from jiuwensymbiosis.env.protocol import HandGuidingDriver, HandGuidingRecoveryError

from .lowlevel_helpers import (
    FakeFollower,
    FakeKinematics,
    fake_lerobot_import,
    make_calib_file,
    make_driver,
    make_driver_config,
)


class _FakeTorqueBus:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def disable_torque(self, names=None) -> None:
        self.calls.append(("disable", tuple(names or ())))

    def enable_torque(self, names=None) -> None:
        self.calls.append(("enable", tuple(names or ())))


class TestCalibrationSupport:
    def test_public_torque_methods_keep_driver_in_control_of_private_bus(self, tmp_path):
        driver, follower, _ = make_driver(make_driver_config(), tmp_path)
        torque_bus = _FakeTorqueBus()
        follower.bus = torque_bus
        driver.connect()

        driver.disable_arm_torque()
        driver.enable_arm_torque()
        driver.restore_all_torque()

        assert torque_bus.calls == [
            ("disable", ARM_JOINT_ORDER),
            ("enable", ARM_JOINT_ORDER),
            ("enable", ()),
        ]

    def test_preset_current_joint_goal_writes_observed_arm_only(self, tmp_path):
        driver, follower, _ = make_driver(make_driver_config(), tmp_path)
        follower._arm = [10.0, 20.0, 30.0, 40.0, 50.0]
        driver.connect()

        driver.preset_current_joint_goal()

        assert follower.sent_actions == [
            {
                "shoulder_pan.pos": 10.0,
                "shoulder_lift.pos": 20.0,
                "elbow_flex.pos": 30.0,
                "wrist_flex.pos": 40.0,
                "wrist_roll.pos": 50.0,
            }
        ]

    def test_preset_current_joint_goal_rejects_invalid_observation_without_sending(self, tmp_path):
        driver, follower, _ = make_driver(make_driver_config(), tmp_path)
        driver.connect()
        follower._arm = [10.0, 20.0, math.nan, 40.0, 50.0]

        with pytest.raises(ValueError, match="must be finite"):
            driver.preset_current_joint_goal()

        assert follower.sent_actions == []

    def test_forward_kinematics_mm_owns_unit_conversion(self, tmp_path):
        driver, _, _ = make_driver(make_driver_config(), tmp_path)
        driver.connect()

        transform = driver.forward_kinematics_mm([1.0, 2.0, 3.0, 0.0, 0.0])

        np.testing.assert_allclose(transform[:3, 3], [10.0, 20.0, 30.0])


class TestHandGuiding:
    @staticmethod
    def _connected(tmp_path):
        driver, follower, _ = make_driver(make_driver_config(), tmp_path)
        bus = _FakeTorqueBus()
        follower.bus = bus
        follower._arm = [10.0, 20.0, 30.0, 40.0, 50.0]
        follower._gripper = 42.0
        driver.connect()
        return driver, follower, bus

    def test_driver_satisfies_the_hand_guiding_port(self, tmp_path):
        driver, _, _ = self._connected(tmp_path)

        assert isinstance(driver, HandGuidingDriver)

    def test_arm_only_release_leaves_the_gripper_powered_and_out_of_the_preset(self, tmp_path):
        driver, follower, bus = self._connected(tmp_path)

        with driver.hand_guiding():
            assert bus.calls == [("disable", ARM_JOINT_ORDER)]

        assert bus.calls == [("disable", ARM_JOINT_ORDER), ("enable", ())]
        assert "gripper.pos" not in follower.sent_actions[-1]

    def test_full_release_drops_every_motor_and_presets_the_gripper(self, tmp_path):
        driver, follower, bus = self._connected(tmp_path)

        with driver.hand_guiding(include_end_effector=True):
            assert bus.calls == [("disable", ())]

        assert bus.calls == [("disable", ()), ("enable", ())]
        # Without this the gripper would snap back to its pre-release goal.
        assert follower.sent_actions[-1]["gripper.pos"] == 42.0

    def test_preset_failure_keeps_torque_disabled(self, tmp_path):
        driver, follower, bus = self._connected(tmp_path)

        with pytest.raises(HandGuidingRecoveryError, match="preset_current_joint_goal"):
            with driver.hand_guiding():
                follower._arm = [10.0, 20.0, math.nan, 40.0, 50.0]

        assert bus.calls == [("disable", ARM_JOINT_ORDER)]

    def test_body_error_stays_the_root_cause_of_a_failed_restore(self, tmp_path):
        driver, follower, _ = self._connected(tmp_path)

        with pytest.raises(HandGuidingRecoveryError) as excinfo:
            with driver.hand_guiding():
                follower._arm = [10.0, 20.0, math.nan, 40.0, 50.0]
                raise KeyboardInterrupt("operator aborted")

        assert isinstance(excinfo.value.__cause__, KeyboardInterrupt)

    def test_hold_and_release_cycle_inside_the_context(self, tmp_path):
        driver, _, bus = self._connected(tmp_path)

        with driver.hand_guiding():
            driver.restore_torque_at_current_pose()
            driver.release_for_hand_guiding()

        assert bus.calls == [
            ("disable", ARM_JOINT_ORDER),
            ("enable", ()),
            ("disable", ARM_JOINT_ORDER),
            ("enable", ()),
        ]


def _driver_with_follower(cfg, follower, *, kinematics_factory=FakeKinematics):
    return So101Driver(
        cfg,
        so_follower_factory=lambda robot_cfg: follower,
        kinematics_factory=kinematics_factory,
        lerobot_import=fake_lerobot_import,
    )


class TestConnect:
    def test_unvalidated_config_refuses_before_import_or_serial_open(self):
        cfg = make_driver_config(safety_validated=False)
        driver = So101Driver(cfg)

        def unexpected_import():
            raise AssertionError("LeRobot import must not run before the safety gate")

        driver._import_lerobot = unexpected_import
        with pytest.raises(RuntimeError, match="not safety-validated"):
            driver.connect()
        assert driver._connected is False

    def test_missing_calibration_file_raises(self, tmp_path):
        cfg = make_driver_config()
        follower = FakeFollower(config=None)
        follower.calibration_fpath = "/nonexistent/does_not_exist.json"
        driver = _driver_with_follower(cfg, follower)
        with pytest.raises(RuntimeError, match="calibration file not found"):
            driver.connect()
        assert driver._connected is False

    def test_missing_action_feature_raises(self, tmp_path):
        cfg = make_driver_config()
        follower = FakeFollower(config=None)
        follower.calibration_fpath = make_calib_file(tmp_path)
        follower.action_features.pop("wrist_roll.pos")
        driver = _driver_with_follower(cfg, follower)
        with pytest.raises(RuntimeError, match="action_features missing"):
            driver.connect()
        assert driver._connected is False

    def test_configured_camera_start_failure_aborts_connection(self, tmp_path, monkeypatch):
        from jiuwensymbiosis.perception import camera as camera_module

        class FailedCamera:
            def __init__(self, **kwargs):
                pass

            def start(self):
                return False

            def stop(self):
                pass

        monkeypatch.setattr(camera_module, "RealSenseCamera", FailedCamera)
        cfg = make_driver_config(camera_serial="missing-camera")
        driver, follower, _ = make_driver(cfg, tmp_path)

        with pytest.raises(RuntimeError, match="configured camera.*failed to start"):
            driver.connect()
        assert driver._connected is False
        assert follower.connected is False

    def test_camera_start_rollback_failure_retains_camera_for_disconnect_retry(self, tmp_path, monkeypatch):
        from jiuwensymbiosis.perception import camera as camera_module

        class FailedRollbackCamera:
            def __init__(self, **kwargs):
                self.stop_calls = 0

            def start(self):
                return False

            def stop(self):
                self.stop_calls += 1
                if self.stop_calls == 1:
                    raise RuntimeError("camera stop failed")

        monkeypatch.setattr(camera_module, "RealSenseCamera", FailedRollbackCamera)
        driver, follower, _ = make_driver(make_driver_config(camera_serial="missing-camera"), tmp_path)

        with pytest.raises(HardwareCleanupError, match="So101Driver.connect") as failed:
            driver.connect()

        camera = driver._camera
        assert camera is not None
        assert "configured camera" in str(failed.value.original_error)
        assert any("camera stop failed" in str(error) for error in failed.value.cleanup_errors)
        assert driver._connected is False
        assert driver._robot is None
        assert follower.connected is False

        driver.disconnect()
        assert camera.stop_calls == 2
        assert driver._camera is None

    def test_connect_rollback_disconnect_failure_retains_robot_for_retry(self, tmp_path):
        cfg = make_driver_config()
        follower = FakeFollower(config=None)
        follower.calibration_fpath = make_calib_file(tmp_path)
        disconnect_calls = 0
        original_disconnect = follower.disconnect

        def disconnect_once_fails():
            nonlocal disconnect_calls
            disconnect_calls += 1
            if disconnect_calls == 1:
                raise RuntimeError("serial disconnect uncertain")
            original_disconnect()

        follower.disconnect = disconnect_once_fails

        class _BadKin:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("kinematics construction failed")

        driver = _driver_with_follower(cfg, follower, kinematics_factory=_BadKin)

        with pytest.raises(HardwareCleanupError, match="So101Driver.connect") as failed:
            driver.connect()

        assert "kinematics construction failed" in str(failed.value.original_error)
        assert any("serial disconnect uncertain" in str(error) for error in failed.value.cleanup_errors)
        assert driver._robot is follower
        assert driver._connected is False
        assert follower.connected is True

        driver.disconnect()
        assert disconnect_calls == 2
        assert driver._robot is None
        assert driver._connected is False
        assert follower.connected is False

    def test_disconnect_is_idempotent(self, tmp_path):
        cfg = make_driver_config()
        driver, _, _ = make_driver(cfg, tmp_path)
        driver.connect()
        driver.disconnect()
        # Calling again must not raise.
        driver.disconnect()
        driver.close()  # alias path also safe

    def test_kinematics_failure_closes_opened_bus(self, tmp_path):
        """P1.2: if a post-connect step (kinematics build) fails, the already-opened
        follower must be torn down — no serial/torque leak."""
        cfg = make_driver_config()
        follower = FakeFollower(config=None)
        follower.calibration_fpath = make_calib_file(tmp_path)
        disconnect_calls = []
        orig_disconnect = follower.disconnect

        def tracking_disconnect():
            disconnect_calls.append(True)
            return orig_disconnect()

        follower.disconnect = tracking_disconnect

        class _BadKin:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("kinematics build failed")

        driver = _driver_with_follower(cfg, follower, kinematics_factory=_BadKin)
        with pytest.raises(RuntimeError, match="kinematics build failed"):
            driver.connect()
        # The follower's bus was opened in step 4 and MUST be closed when the
        # step-7 kinematics build fails — otherwise the hardware leaks.
        assert disconnect_calls, "follower.disconnect() was never called after a post-connect failure"
        assert follower.connected is False
        assert driver._connected is False

    def test_kinematics_built_with_configured_frame(self, tmp_path):
        cfg = make_driver_config(ik_target_frame="gripper_frame_link")
        driver, _, _ = make_driver(cfg, tmp_path)
        driver.connect()
        assert driver._kin.target_frame_name == "gripper_frame_link"

    def test_home_use_init_pose_overrides_unvalidated_gate(self, tmp_path):
        """home_use_init_pose=True bypasses the safety_validated fail-closed
        gate (connecting is the only way to read current joints) and uses the
        startup joint pose as home_joints_deg at runtime."""
        kw = {"home_joints_deg": None, "safety_validated": False, "home_use_init_pose": True}
        cfg = make_driver_config(**kw)
        follower = FakeFollower(config=None)
        follower.calibration_fpath = make_calib_file(tmp_path)
        # Park the (fake) arm at a non-zero startup pose within soft limits.
        follower._arm = [5.0, -5.0, 10.0, -10.0, 0.0]
        driver = _driver_with_follower(cfg, follower)
        driver.connect()
        assert driver._connected is True
        # Runtime home was overwritten with the startup pose, not None.
        expected_home = [5.0, -5.0, 10.0, -10.0, 0.0]
        assert cfg.home_joints_deg == expected_home
        # And home() dispatches that overwritten pose.
        driver.home()
        last = follower.sent_actions[-1]
        for i, name in enumerate(ARM_JOINT_ORDER):
            assert last[f"{name}.pos"] == pytest.approx(expected_home[i], abs=1e-9)

    def test_home_use_init_pose_refuses_pose_outside_soft_limits(self, tmp_path):
        """Even with home_use_init_pose=True, a startup pose outside joint_limits
        is rejected at Step 8 (the soft-limit safety net), so an operator who
        parked the arm illegally is refused rather than trusting an illegal home."""
        kw = {"home_joints_deg": None, "safety_validated": False, "home_use_init_pose": True}
        cfg = make_driver_config(**kw)
        follower = FakeFollower(config=None)
        follower.calibration_fpath = make_calib_file(tmp_path)
        # shoulder_pan soft limit is (-90, 90); 120.0 is outside.
        follower._arm = [120.0, 0.0, 0.0, 0.0, 0.0]
        driver = _driver_with_follower(cfg, follower)
        with pytest.raises(ValueError, match="home_joints_deg.*out of soft limits"):
            driver.connect()
        assert driver._connected is False


class _FakeDeadZoneBus:
    """Records dead-zone register traffic; ``fail_write`` forces the error path."""

    def __init__(self, events: list, initial: int = 1, fail_write: bool = False) -> None:
        self.events = events
        self.values = {(reg, motor): initial for reg in ("CW_Dead_Zone", "CCW_Dead_Zone") for motor in ARM_JOINT_ORDER}
        self.fail_write = fail_write

    def read(self, register: str, motor: str, normalize: bool = True) -> int:
        return self.values[(register, motor)]

    def write(self, register: str, motor: str, value: int) -> None:
        if self.fail_write:
            raise RuntimeError("bus write failed")
        self.values[(register, motor)] = value
        self.events.append(("write", register, motor, value))


def _make_settle_driver(tmp_path, *, disable_torque: bool, fail_write: bool = False):
    events: list = []
    follower = FakeFollower(config=None)
    follower.bus = _FakeDeadZoneBus(events, fail_write=fail_write)
    orig_disconnect = follower.disconnect

    def recording_disconnect() -> None:
        events.append(("follower_disconnect",))
        orig_disconnect()

    follower.disconnect = recording_disconnect
    cfg = make_driver_config(disable_torque_on_disconnect=disable_torque)
    driver, _, sleep_log = make_driver(cfg, tmp_path, follower=follower)
    return driver, follower, events, sleep_log


class TestTeardownSettle:
    """Leaving the arm under torque must damp the servo limit cycle first."""

    def test_dead_zone_is_widened_then_restored_before_disconnect(self, tmp_path):
        driver, follower, events, sleep_log = _make_settle_driver(tmp_path, disable_torque=False)
        driver.connect()
        driver.disconnect()

        widened = [e for e in events if e[0] == "write" and e[3] != 1]
        assert {e[2] for e in widened} == set(ARM_JOINT_ORDER)
        assert {e[3] for e in widened} == {4}
        assert len(widened) == 2 * len(ARM_JOINT_ORDER), "both CW and CCW dead zones must be pulsed"

        # Every register must be back to its original value on the hardware.
        assert set(follower.bus.values.values()) == {1}

        disconnect_at = events.index(("follower_disconnect",))
        assert all(events.index(e) < disconnect_at for e in widened), "settle must finish before the port closes"
        assert 0.5 in sleep_log, "the servo needs dwell time to bleed off the oscillation"

    def test_no_settle_when_torque_is_released(self, tmp_path):
        driver, _, events, _ = _make_settle_driver(tmp_path, disable_torque=True)
        driver.connect()
        driver.disconnect()

        assert [e for e in events if e[0] == "write"] == []
        assert ("follower_disconnect",) in events

    def test_write_failure_still_disconnects(self, tmp_path):
        driver, follower, events, _ = _make_settle_driver(tmp_path, disable_torque=False, fail_write=True)
        driver.connect()
        # A settle/restore error is now visible to the session so resource
        # admission can fail closed. The independently successful port close
        # still runs and its handle is dropped.
        with pytest.raises(HardwareCleanupError, match="So101Driver.disconnect"):
            driver.disconnect()

        assert ("follower_disconnect",) in events
        assert driver._connected is False
        assert follower.connected is False

    def test_follower_without_bus_is_tolerated(self, tmp_path):
        cfg = make_driver_config(disable_torque_on_disconnect=False)
        driver, follower, _ = make_driver(cfg, tmp_path)
        assert not hasattr(follower, "bus")
        driver.connect()
        driver.disconnect()  # must not raise
        assert follower.connected is False

    def test_failed_register_restore_stays_blocked_after_port_close(self, tmp_path, monkeypatch):
        driver, follower, events, _ = _make_settle_driver(tmp_path, disable_torque=False)
        driver.connect()
        write = follower.bus.write

        def fail_restore(register, motor, value):
            if value == 1:
                raise RuntimeError("dead-zone restore failed")
            write(register, motor, value)

        monkeypatch.setattr(follower.bus, "write", fail_restore)
        for _ in range(2):
            with pytest.raises(HardwareCleanupError, match="dead-zone restore failed"):
                driver.disconnect()
        assert events.count(("follower_disconnect",)) == 1
        assert set(follower.bus.values.values()) == {4}
        with pytest.raises(HardwareCleanupError, match="dead-zone restore failed"):
            driver.connect()


class TestLeRobotVersionGuard:
    """The optional extra pins the LeRobot major/minor range; the driver must
    reject an installed release outside it before importing its private paths."""

    def test_accepts_supported_07_versions(self):
        for version in ("0.7.0", "0.7.1", "0.7.3"):
            _check_lerobot_version(version)

    def test_rejects_old_and_next_major_versions(self):
        for version in ("0.6.0", "0.6.1", "0.8.0", "1.0.0"):
            with pytest.raises(RuntimeError, match="requires LeRobot >=0.7.0,<0.8.0"):
                _check_lerobot_version(version)
