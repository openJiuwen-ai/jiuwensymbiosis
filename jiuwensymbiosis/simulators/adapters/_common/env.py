"""Shared simulation observations and environment capabilities."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

from jiuwensymbiosis.env.base import BaseRobotEnv, RobotObservation
from jiuwensymbiosis.perception.frame import CameraFrame

from .driver import SimulationDriver


class SimulationEnv(BaseRobotEnv):
    low_level: SimulationDriver
    name = "symbiosis_sim"
    capabilities = frozenset({"motion.base"})
    supports_lateral = True
    cameras = ("head_cam",)
    _base_step_limits = (1.0, 3.141592653589793)

    def __init__(self, driver: SimulationDriver, *, state: dict | None = None):
        self.driver = driver
        self.low_level = driver
        self._last_frame: CameraFrame | None = None
        self.on_rgbd_frame: Callable | None = None
        self.on_detection: Callable | None = None
        self.capabilities = type(self).capabilities if driver.actions_enabled else frozenset()
        if driver.observation_mode == "ground_truth":
            self.capabilities |= {"simulation.truth"}
            if driver.actions_enabled:
                self.capabilities |= {"motion.goal"}
                if state is None:
                    read_status = getattr(driver.preview, "status", None)
                    state = read_status() if read_status is not None else {}
                if state.get("scene", {}).get("arm_planning_ready"):
                    self.capabilities |= {"motion.joint", "motion.tool_pose"}
                    self.joint_units = "rad"
                    if state.get("scene", {}).get("effectors_ready"):
                        self.capabilities |= {"grasp.parallel"}

    def connect(self) -> None:
        self.driver.connect()

    def disconnect(self) -> None:
        self.driver.close()

    def navigate_relative(self, dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0) -> dict:
        from jiuwensymbiosis.simulators.common.base_motion import validate_move

        validate_move(dx_m, dy_m, dyaw_rad)
        if self.driver.observation_mode == "perception" and any((dx_m, dy_m, dyaw_rad)):
            from jiuwensymbiosis.motion.target_approach import TargetApproachTuning
            from jiuwensymbiosis.perception.frame import check_observed_corridor, check_observed_rotation

            # Also cover direct navigate_relative / rotate_base tool calls; a
            # caller must not bypass the approach action's observation guard.
            stopped = self.driver.navigate_relative(0.0, 0.0, 0.0)
            if not stopped.get("ok") or not stopped.get("settled") or stopped.get("stop_confirmation") != "measured":
                return {**stopped, "ok": False, "reason": "stop_unconfirmed"}
            frame = self.grab_calibrated_frame()
            tuning = TargetApproachTuning()
            refusal = check_observed_rotation(
                frame, dyaw_rad, frame.metadata.get("body_bounds_m"), tuning.min_clearance_m
            )
            if not refusal:
                translation_unsupported = dy_m != 0 or dx_m < 0
                combined = dx_m != 0 and dyaw_rad != 0
                if translation_unsupported or combined:
                    refusal = "translation_clearance_unobserved"
                else:
                    refusal = check_observed_corridor(frame, dx_m, tuning.body_radius_m, tuning.min_clearance_m)
            self.validate_frame(frame)
            if refusal:
                return {
                    "ok": False,
                    "goal_reached": False,
                    "reason": refusal,
                    "settled": True,
                    "stop_confirmation": "measured",
                    "motion_executed": False,
                    "frame_id": frame.frame_id,
                }
        return self.driver.navigate_relative(dx_m, dy_m, dyaw_rad)

    def move_tool_poses(self, group: str, poses: dict[str, list[float]], speed: float = 1.0) -> dict:
        return self.driver.move_arm(group=group, poses=poses, speed=speed)

    @property
    def effector_payloads(self) -> dict[str, bool | None] | None:
        state = self.driver.preview.status()
        if not state.get("scene", {}).get("arm_planning_ready"):
            return None
        fresh = state.get("state") == "ready" and time.monotonic() - state.get("measured_at", 0) <= 2
        return {n: e.get("holding_payload") if fresh else None for n, e in state.get("effectors", {}).items()}

    @property
    def holding_payload(self) -> bool | None:
        values = list((self.effector_payloads or {}).values())
        return True if True in values else False if values and all(v is False for v in values) else None

    def set_gripper(self, opened: bool, effector: str | None = None) -> dict:
        state = self.driver.preview.status()
        if state.get("state") != "ready" or time.monotonic() - state.get("measured_at", 0) > 2:
            raise RuntimeError("Effector state unavailable or stale")
        names = list(state.get("effectors", {}))
        if effector is None:
            if len(names) != 1:
                raise ValueError("Specify a configured effector; automatic selection requires exactly one")
            effector = names[0]
        if effector not in names:
            raise ValueError("Unknown effector")
        return self.driver.move_arm(effector=effector, opened=opened)

    def get_observation(self) -> RobotObservation:
        # Preserve freshness/ownership validation without exposing simulator truth
        # through shared planner, tracing or observation consumers.
        self.driver.observe()
        return RobotObservation()

    def grab_calibrated_frame(self, camera: str | None = None) -> CameraFrame:
        import numpy as np

        if self.driver.observation_mode != "perception" or camera not in {None, "head_cam"}:
            raise ValueError("Perception is restricted to the head RGB-D camera")
        capture = self.driver.preview.capture_image("head_cam", cancelled=self.driver.cancelled, include_depth=True)
        calibration = capture["camera"]
        frame = CameraFrame(
            rgb=capture["rgb"],
            depth_m=capture["depth_m"],
            intrinsics=np.asarray(calibration["K"]),
            tf_base_cam=np.asarray(calibration["T_base_camera_mm"]),
            frame_id=capture["id"],
            captured_monotonic_s=capture["captured_at"],
            metadata={
                "body_bounds_m": capture.get("body_bounds_m"),
                **{
                    key: capture[key]
                    for key in ("scene_instance_id", "config_revision", "step", "motion_id", "base_sample")
                },
            },
        )
        self.validate_frame(frame)
        self._last_frame = frame
        if self.on_rgbd_frame is not None:
            self.on_rgbd_frame(capture)
        return frame

    def validate_frame(self, frame: CameraFrame) -> None:
        if self.driver.cancelled.is_set():
            raise RuntimeError("Perception cancelled")
        status = self.driver.preview.status()
        identity = (
            status.get("scene", {}).get("instance_id"),
            status.get("config_revision"),
            (status.get("base_motion") or {}).get("id"),
        )
        expected = tuple(frame.metadata.get(key) for key in ("scene_instance_id", "config_revision", "motion_id"))
        fresh = frame.captured_monotonic_s is not None and 0 <= time.monotonic() - frame.captured_monotonic_s < 5.0
        ready = status.get("state") == "ready" and time.monotonic() - status.get("measured_at", 0) <= 2
        if not ready or not fresh or identity != expected:
            raise RuntimeError("RGB-D scene changed or state expired")
        observation = status.get("base_observation") or {}
        before = frame.metadata.get("base_sample", {})
        if len(observation.get("position_m", [])) != 3 or len(before.get("position_m", [])) != 3:
            raise RuntimeError("RGB-D base pose unavailable")
        if (
            math.dist(observation["position_m"], before["position_m"]) > 0.005
            or abs(math.remainder(observation["body_yaw_rad"] - before["body_yaw_rad"], 2 * math.pi)) > 0.01
        ):
            raise RuntimeError("RGB-D base pose changed during sensing")
        velocities = (observation.get("linear_velocity_m_s"), observation.get("angular_velocity_rad_s"))
        if any(
            v is None or math.sqrt(sum(x * x for x in v)) >= limit
            for v, limit in zip(velocities, (0.008, 0.02), strict=True)
        ):
            raise RuntimeError("RGB-D base moved during sensing")

    def check_target_step(self, forward_m: float, turn_rad: float, frame_id: str, tuning) -> str | None:
        from jiuwensymbiosis.perception.frame import check_observed_corridor, check_observed_rotation

        frame = self._last_frame
        if frame is None or frame.frame_id != frame_id:
            return "stale_target_frame"
        self.validate_frame(frame)
        refusal = check_observed_rotation(frame, turn_rad, frame.metadata.get("body_bounds_m"), tuning.min_clearance_m)
        if refusal:
            return refusal
        return check_observed_corridor(frame, forward_m, tuning.body_radius_m, tuning.min_clearance_m)

    @property
    def target_frame(self) -> CameraFrame | None:
        return self._last_frame

    def home(self) -> None:
        # Home is unavailable for configured arm planning until payload-aware recovery exists.
        if "motion.joint" in self.capabilities:
            raise RuntimeError("Automatic arm homing is not configured")
        result = self.navigate_relative(0.0)
        if not result["ok"]:
            raise RuntimeError("Cannot confirm stationary home posture")
