# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Known-map environment for a Nav2 mobile base."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any, Literal

import numpy as np

from jiuwensymbiosis._cancel_context import current_cancel_token
from jiuwensymbiosis.agent.lifecycle import HardwareCleanupError
from jiuwensymbiosis.contracts import NavigationResult
from jiuwensymbiosis.env.base import BaseRobotEnv, RobotObservation
from jiuwensymbiosis.motion.navigation.map_binding import LocalizationStatus, MapBinding
from jiuwensymbiosis.ros2.contracts import Nav2Endpoints
from jiuwensymbiosis.ros2.navigation.nav_transport import (
    REQUIRED_NAV_SOURCE,
    Ros2NavTransport,
    SubprocessRos2NavTransport,
)
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)


class Ros2NavigationEnv(BaseRobotEnv):
    """Capability-gated ROS 2 Nav2 environment with fail-closed ``MapBinding`` enforcement."""

    capabilities: frozenset[str] = frozenset(
        {
            "motion.goal",
            "motion.base",
            "vision.camera",
            "vision.depth",
        }
    )
    supports_lateral: bool | None = None

    def __init__(
        self,
        *,
        expected_map_binding: MapBinding,
        endpoints: Nav2Endpoints | None = None,
        transport: Ros2NavTransport | None = None,
        ros2_python: str = "/usr/bin/python3",
        map_reference_yaml: Path | None = None,
        use_sim_time: bool = True,
        spool_dir: Path | str | None = None,
        env_overrides: dict[str, str] | None = None,
        supports_lateral: bool | None = None,
        max_xy_std_m: float = 0.35,
        max_yaw_std_rad: float = 0.25,
        nav_timeout_s: float = 60.0,
        spin_timeout_s: float = 25.0,
    ) -> None:
        super().__init__()
        self.supports_lateral = supports_lateral
        self.expected_map_binding = expected_map_binding
        self.transport: Ros2NavTransport = (
            transport
            if transport is not None
            else SubprocessRos2NavTransport(
                expected_map_binding,
                ros2_python=ros2_python,
                endpoints=endpoints,
                map_reference_yaml=map_reference_yaml,
                use_sim_time=use_sim_time,
                spool_dir=spool_dir,
                env_overrides=env_overrides,
            )
        )
        self.max_xy_std_m = float(max_xy_std_m)
        self.max_yaw_std_rad = float(max_yaw_std_rad)
        self.nav_timeout_s = float(nav_timeout_s)
        self.spin_timeout_s = float(spin_timeout_s)
        self._connected = False
        self._connect_lock = threading.RLock()
        self._closed = False
        self._motion_lock = threading.Lock()
        self._stop_unconfirmed = False
        self._last_settled_stamp_ns: int = 0
        self._last_localization: LocalizationStatus | None = None
        self._last_camera_extrinsics: dict[str, float] | None = None
        self._stamped_plan_guard: tuple[MapBinding, int] | None = None
        self._awaiting_plan = False

    @property
    def is_connected(self) -> bool:
        """Read connection ownership without triggering the lazy worker startup."""
        with self._connect_lock:
            return self._connected and not self._closed

    @property
    def last_settled_stamp_ns(self) -> int:
        return self._last_settled_stamp_ns

    @property
    def last_camera_extrinsics(self) -> dict[str, float] | None:
        return dict(self._last_camera_extrinsics) if self._last_camera_extrinsics is not None else None

    def register_viewpoint_plan_guard(self, map_binding: MapBinding, localization_epoch: int) -> None:
        """Record the map binding and localization epoch used to plan the next goals."""
        self._stamped_plan_guard = (map_binding, int(localization_epoch))
        self._awaiting_plan = False

    def clear_viewpoint_plan_guard(self) -> None:
        self._stamped_plan_guard = None
        # Once explicit preparation starts, passive observations cannot
        # authorize a failed turn, even if localization subsequently recovers.
        self._awaiting_plan = True

    def connect(self) -> None:
        with self._connect_lock:
            if self._connected and self._closed:
                raise RuntimeError("Retry Nav2 cleanup before reconnecting")
            if not self._connected:
                self.transport.connect()
                self._connected = True
                self._closed = False

    def disconnect(self) -> None:
        with self._connect_lock:
            self._closed = True
            self._stamped_plan_guard = None
            self._awaiting_plan = False
            if not self._connected:
                return
            try:
                self.transport.disconnect()
            except HardwareCleanupError:
                raise
            except Exception as exc:
                raise HardwareCleanupError("Ros2NavigationEnv.disconnect", cleanup_errors=(exc,)) from exc
            self._connected = False
            self._last_settled_stamp_ns = 0
            self._last_localization = None

    def _request(self, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        with self._connect_lock:
            if self._closed:
                raise RuntimeError("Nav2 session is closed. Call connect() explicitly to reopen it.")
            self.connect()
        return self.transport.request(payload, timeout_s=timeout_s)

    def home(self) -> None:
        """Safe stop/cancel for mobile-base-only Nav2 env (no arm joints to home)."""
        if not self.cancel_navigation()["ok"]:
            raise RuntimeError("Nav2 stop unconfirmed")

    def get_localization_status(self) -> LocalizationStatus:
        """Query live localization status from the ROS 2 Nav2 worker."""
        reply = self._request({"cmd": "status"}, timeout_s=10.0)
        self._assert_ros2_source(reply)
        if reply.get("missing_streams"):
            logger.warning(
                "No samples on %s. Check ROS topics, frame IDs and publisher QoS.", reply.get("missing_streams")
            )
        raw_loc = reply.get("localization")
        if reply.get("ok") is not True or not isinstance(raw_loc, dict):
            raise RuntimeError(f"Missing localization payload from ROS 2 Nav2 worker: {reply}")
        status = LocalizationStatus.from_dict(raw_loc)
        self._last_localization = status
        cam_ext = reply.get("camera_extrinsics")
        if isinstance(cam_ext, dict):
            self._last_camera_extrinsics = {str(k): float(v) for k, v in cam_ext.items()}
        settled_ns = reply.get("settled_stamp_ns")
        if reply.get("settled") is True and type(settled_ns) is int and settled_ns > self._last_settled_stamp_ns:
            self._last_settled_stamp_ns = settled_ns
        return status

    def set_initial_pose(self, x: float, y: float, yaw: float, *, wait_s: float = 4.0) -> LocalizationStatus:
        """Publish ``/initialpose`` on known-map startup and return updated ``LocalizationStatus``."""
        reply = self._request(
            {"cmd": "set_initial_pose", "x": float(x), "y": float(y), "yaw": float(yaw), "wait_s": float(wait_s)},
            timeout_s=max(12.0, wait_s + 6.0),
        )
        self._assert_ros2_source(reply)
        status = LocalizationStatus.from_dict(reply["localization"])
        self._last_localization = status
        cam_ext = reply.get("camera_extrinsics")
        if isinstance(cam_ext, dict):
            self._last_camera_extrinsics = {str(k): float(v) for k, v in cam_ext.items()}
        settled_ns = reply.get("settled_stamp_ns")
        if reply.get("settled") is True and type(settled_ns) is int and settled_ns > self._last_settled_stamp_ns:
            self._last_settled_stamp_ns = settled_ns
        return status

    def reinitialize_global_localization(self, *, timeout_s: float = 5.0) -> tuple[bool, str, LocalizationStatus]:
        """Call ``/reinitialize_global_localization`` to scatter AMCL particles globally."""
        reply = self._request(
            {"cmd": "reinitialize_global_localization", "timeout_s": float(timeout_s)},
            timeout_s=max(10.0, timeout_s + 5.0),
        )
        self._assert_ros2_source(reply)
        status = LocalizationStatus.from_dict(reply["localization"])
        self._last_localization = status
        ok = bool(reply.get("ok", False))
        reason = str(reply.get("reason") or ("ok" if ok else "reinit_failed"))
        return ok, reason, status

    def capture_settled_rgbd_raw(
        self,
        min_settled_stamp_ns: int | None = None,
        *,
        observation_id: str | None = None,
        timeout_s: float = 8.0,
    ) -> dict[str, Any]:
        """Capture post-settle RGB-D and its synced transform.

        The worker derives the returned observation ID from the sensor pair. The optional
        request label is accepted for compatibility.
        """
        if self._stop_unconfirmed or self._last_settled_stamp_ns <= 0:
            raise RuntimeError("Post-settle RGB-D requires a measured stop")
        eff_min_ns = max(self._last_settled_stamp_ns, int(min_settled_stamp_ns or 0))
        req: dict[str, Any] = {
            "cmd": "capture_settled_rgbd",
            "min_settled_stamp_ns": eff_min_ns,
            "timeout_s": float(timeout_s),
        }
        if observation_id:
            req["observation_id"] = observation_id
        reply = self._request(req, timeout_s=timeout_s + 5.0)
        self._assert_ros2_source(reply)
        if not reply.get("ok"):
            raise RuntimeError(f"Post-settle RGB-D capture failed: {reply.get('reason', reply)}")
        npz_path = Path(str(reply["npz_path"]))
        if isinstance(self.transport, SubprocessRos2NavTransport):
            if npz_path.is_symlink() or npz_path.resolve().parent != self.transport.spool_dir:
                raise RuntimeError("Capture file outside the navigation spool")
            if not npz_path.match("arrival_rgbd_*.npz"):
                raise RuntimeError("Invalid capture filename")
        try:
            if int(reply["frame_stamp_ns"]) <= eff_min_ns:
                raise RuntimeError("RGB-D frame predates the measured stop")
            with np.load(npz_path) as data:
                rgb = np.array(data["rgb"], dtype=np.uint8, copy=True)
                depth_m = np.array(data["depth_m"], dtype=np.float32, copy=True)
                intrinsics_k = np.array(data["intrinsics_k"], dtype=np.float64, copy=True)
                t_map_camera = np.array(data["t_map_camera"], dtype=np.float64, copy=True)
        finally:
            npz_path.unlink(missing_ok=True)
        cam_ext = reply.get("camera_extrinsics")
        if isinstance(cam_ext, dict):
            self._last_camera_extrinsics = {str(k): float(v) for k, v in cam_ext.items()}
        return {
            "observation_id": str(reply["observation_id"]),
            "frame_stamp_ns": int(reply["frame_stamp_ns"]),
            "rgb": rgb,
            "depth_m": depth_m,
            "intrinsics_k": intrinsics_k,
            "t_map_camera": t_map_camera,
        }

    def get_observation(self) -> RobotObservation:
        loc = self.get_localization_status()
        # A passive refresh must not bless a plan invalidated by relocalization.
        if self._stamped_plan_guard is None and not self._awaiting_plan:
            ready, _ = loc.is_navigable(
                self.expected_map_binding, max_xy_std_m=self.max_xy_std_m, max_yaw_std_rad=self.max_yaw_std_rad
            )
            if ready:
                self.register_viewpoint_plan_guard(loc.map_binding, loc.localization_epoch)
        x, y, yaw = loc.pose_xy_yaw
        return RobotObservation(
            pose={"x": x, "y": y, "yaw_rad": yaw},
            extra={
                "source": REQUIRED_NAV_SOURCE,
                "localization": loc.to_dict(),
                "last_settled_stamp_ns": self._last_settled_stamp_ns,
            },
        )

    @staticmethod
    def _assert_ros2_source(reply: dict[str, Any]) -> None:
        source = str(reply.get("source") or "")
        if source != REQUIRED_NAV_SOURCE:
            raise RuntimeError(
                f"Invalid navigation backend source {source!r}; "
                f"ROS 2 navigation strictly requires {REQUIRED_NAV_SOURCE!r} (simulation_ground_truth is forbidden)"
            )

    def navigation_plan_drift(self) -> str | None:
        """Report a changed epoch without refreshing the guard on an unexecuted plan."""
        if self._stamped_plan_guard is None:
            return None
        _, epoch = self._stamped_plan_guard
        live = self.get_localization_status()
        if live.localization_epoch != epoch:
            return f"localization_epoch_changed: live={live.localization_epoch} != expected={epoch}"
        return None

    def _preflight_localization(
        self,
        *,
        expected_map_binding: MapBinding | None = None,
        expected_localization_epoch: int | None = None,
    ) -> tuple[bool, str, LocalizationStatus]:
        loc = self.get_localization_status()
        guard = self._stamped_plan_guard
        target_binding = (
            expected_map_binding
            if expected_map_binding is not None
            else (guard[0] if guard is not None else self.expected_map_binding)
        )
        if not target_binding.matches(self.expected_map_binding):
            return False, "map_binding_mismatch", loc
        target_epoch = (
            expected_localization_epoch
            if expected_localization_epoch is not None
            else (guard[1] if guard is not None else None)
        )
        ok, reason = loc.is_navigable(
            target_binding,
            expected_epoch=target_epoch,
            max_xy_std_m=self.max_xy_std_m,
            max_yaw_std_rad=self.max_yaw_std_rad,
        )
        return ok, reason, loc

    @staticmethod
    def _rejected_motion(
        reason: str,
        *,
        terminal: str = "REJECTED",
        loc: LocalizationStatus | None = None,
        with_goal_fields: bool = True,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": False,
            "settled": False,
            "stop_confirmation": "unknown",
            "reason": reason,
            "source": REQUIRED_NAV_SOURCE,
            "nav2_terminal_status": terminal,
            "settled_stamp_ns": 0,
        }
        if with_goal_fields:
            out["goal_reached"] = False
            out["nav2_goal_id"] = ""
        if loc is not None:
            out["map_binding"] = loc.map_binding.to_dict()
            out["localization_epoch"] = loc.localization_epoch
        return out

    @staticmethod
    def _has_pose(reply: dict[str, Any]) -> bool:
        pose = reply.get("pose_xy_yaw")
        return (
            isinstance(pose, (tuple, list))
            and len(pose) == 3
            and all(type(v) in (float, int) and math.isfinite(v) for v in pose)
        )

    def _stop_evidence(self, reply: dict[str, Any], previous: int, *, cancel: bool = False) -> dict[str, Any]:
        self._assert_ros2_source(reply)
        stamp = reply.get("settled_stamp_ns")
        measured = (
            reply.get("settled") is True
            and reply.get("stop_confirmation") == "measured"
            and type(stamp) is int
            and stamp > previous
            and (not cancel or reply.get("ok") is True)
        )
        self._stop_unconfirmed = not measured
        if measured and stamp is not None:
            self._last_settled_stamp_ns = max(stamp, self._last_settled_stamp_ns)
            return reply
        reason = reply.get("reason")
        return {
            **reply,
            "ok": False,
            "settled": False,
            "stop_confirmation": "unknown",
            "settled_stamp_ns": 0,
            "reason": reason if reason and reason != "ok" else "stop_unconfirmed",
        }

    def _motion_request(self, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        if not math.isfinite(payload["timeout_s"]) or payload["timeout_s"] <= 0:
            return self._rejected_motion("invalid_timeout")
        if not self._motion_lock.acquire(blocking=False):
            return self._rejected_motion("motion_in_progress")
        try:
            if self._stop_unconfirmed:
                return self._rejected_motion("stop_unconfirmed")
            token = current_cancel_token()
            if token is not None:
                token.raise_if_set()
            previous = self._last_settled_stamp_ns
            # A transport exception can occur after acceptance. Only a measured stop clears this latch.
            self._stop_unconfirmed = True
            reply = self._request(payload, timeout_s=timeout_s)
            return self._stop_evidence(reply, previous)
        finally:
            self._motion_lock.release()

    def navigate_to_pose(
        self,
        x_m: float,
        y_m: float,
        yaw_rad: float,
        *,
        expected_map_binding: MapBinding | None = None,
        expected_localization_epoch: int | None = None,
        timeout_s: float | None = None,
        require_plan: bool = False,
    ) -> NavigationResult:
        """Execute Nav2 ``NavigateToPose`` after fail-closed ``MapBinding`` + localization check."""
        if require_plan and self._awaiting_plan:
            return self._rejected_motion(  # type: ignore[return-value]
                "missing_navigation_plan", terminal="PREFLIGHT_REJECTED"
            )
        if not (math.isfinite(x_m) and math.isfinite(y_m) and math.isfinite(yaw_rad)):
            return self._rejected_motion("invalid_nonfinite_goal", with_goal_fields=True)  # type: ignore[return-value]

        ok_loc, loc_reason, loc = self._preflight_localization(
            expected_map_binding=expected_map_binding,
            expected_localization_epoch=expected_localization_epoch,
        )
        if not ok_loc:
            return self._rejected_motion(  # type: ignore[return-value]
                loc_reason, terminal="PREFLIGHT_REJECTED", loc=loc, with_goal_fields=True
            )

        if require_plan and self._stamped_plan_guard is None:
            return self._rejected_motion(  # type: ignore[return-value]
                "missing_navigation_plan", terminal="PREFLIGHT_REJECTED", loc=loc
            )

        eff_timeout = self.nav_timeout_s if timeout_s is None else float(timeout_s)
        reply = self._motion_request(
            {
                "cmd": "navigate_to_pose",
                "localization_epoch": loc.localization_epoch,
                "x_m": float(x_m),
                "y_m": float(y_m),
                "yaw_rad": float(yaw_rad),
                "timeout_s": eff_timeout,
            },
            timeout_s=eff_timeout + 10.0,
        )
        settled = reply["settled"]
        settled_ns = reply["settled_stamp_ns"]
        stop_conf: Literal["measured", "unknown"] = "measured" if settled else "unknown"
        terminal = str(reply.get("nav2_terminal_status") or "UNKNOWN")
        goal_reached = reply.get("goal_reached") is True and terminal == "SUCCEEDED" and self._has_pose(reply)
        if terminal == "SUCCEEDED" and not goal_reached and reply.get("reason") == "ok":
            reply = {**reply, "reason": "missing_goal_feedback"}
        ok = reply.get("ok") is True and goal_reached and settled and stop_conf == "measured"

        out: NavigationResult = {
            "ok": ok,
            "goal_reached": goal_reached,
            "settled": settled,
            "stop_confirmation": stop_conf,
            "reason": str(reply.get("reason") or ("ok" if ok else f"nav2_{terminal.lower()}")),
            "source": REQUIRED_NAV_SOURCE,
            "nav2_goal_id": str(reply.get("nav2_goal_id") or ""),
            "nav2_terminal_status": terminal,
            "settled_stamp_ns": settled_ns,
            "map_binding": loc.map_binding.to_dict(),
            "localization_epoch": loc.localization_epoch,
        }
        if "position_error_m" in reply:
            out["position_error_m"] = float(reply["position_error_m"])
        if "yaw_error_rad" in reply:
            out["yaw_error_rad"] = float(reply["yaw_error_rad"])
        if self._has_pose(reply):
            out["final_state"] = {"pose_xy_yaw": list(reply.get("pose_xy_yaw", ()))}
        return out

    def _dispatch_rotate_base(
        self,
        dyaw_rad: float,
        *,
        loc: LocalizationStatus,
        timeout_s: float | None = None,
        relocalizing: bool = False,
    ) -> dict[str, Any]:
        eff_timeout = self.spin_timeout_s if timeout_s is None else float(timeout_s)
        reply = self._motion_request(
            {
                "cmd": "rotate_base",
                "relocalizing": relocalizing,
                "dyaw_rad": float(dyaw_rad),
                "timeout_s": eff_timeout,
                "localization_epoch": loc.localization_epoch,
            },
            timeout_s=eff_timeout + 10.0,
        )
        settled = reply["settled"]
        settled_ns = reply["settled_stamp_ns"]
        stop_conf: Literal["measured", "unknown"] = "measured" if settled else "unknown"
        terminal = str(reply.get("nav2_terminal_status") or "UNKNOWN")
        ok = reply.get("ok") is True and terminal == "SUCCEEDED" and settled and stop_conf == "measured"
        return {
            "ok": ok,
            "settled": settled,
            "stop_confirmation": stop_conf,
            "reason": str(reply.get("reason") or ("ok" if ok else f"nav2_spin_{terminal.lower()}")),
            "source": REQUIRED_NAV_SOURCE,
            "nav2_goal_id": str(reply.get("nav2_goal_id") or ""),
            "nav2_terminal_status": terminal,
            "settled_stamp_ns": settled_ns,
            "map_binding": loc.map_binding.to_dict(),
            "localization_epoch": loc.localization_epoch,
        }

    def rotate_base(
        self,
        dyaw_rad: float,
        *,
        expected_map_binding: MapBinding | None = None,
        expected_localization_epoch: int | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Execute Nav2 ``Spin`` in-place rotation and wait for measured settled stop."""
        if self._awaiting_plan and expected_localization_epoch is None:
            return self._rejected_motion(
                "missing_navigation_plan", terminal="PREFLIGHT_REJECTED", with_goal_fields=False
            )
        if not math.isfinite(dyaw_rad):
            return self._rejected_motion("invalid_nonfinite_dyaw")
        ok_loc, loc_reason, loc = self._preflight_localization(
            expected_map_binding=expected_map_binding,
            expected_localization_epoch=expected_localization_epoch,
        )
        if not ok_loc:
            return self._rejected_motion(loc_reason, terminal="PREFLIGHT_REJECTED", loc=loc)
        return self._dispatch_rotate_base(dyaw_rad, loc=loc, timeout_s=timeout_s)

    def rotate_base_for_relocalization(
        self,
        dyaw_rad: float,
        *,
        expected_map_binding: MapBinding | None = None,
        max_step_rad: float = math.pi,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Restricted in-place spin for global relocalization (exempts only ``state == 'localized'``)."""
        if not (math.isfinite(dyaw_rad) and math.isfinite(max_step_rad) and max_step_rad > 0.0):
            return self._rejected_motion("invalid_nonfinite_dyaw")
        if abs(dyaw_rad) > max_step_rad:
            return self._rejected_motion(f"relocalization_spin_angle_exceeded:{abs(dyaw_rad):.3f}>{max_step_rad:.3f}")
        loc = self.get_localization_status()
        target_binding = expected_map_binding if expected_map_binding is not None else self.expected_map_binding
        if not target_binding.matches(self.expected_map_binding) or not loc.map_binding.matches(target_binding):
            reason = (
                f"map_binding_mismatch: live=({loc.map_binding.scene_id},"
                f"{loc.map_binding.source_run_id},{loc.map_binding.map_fingerprint}) "
                f"!= expected=({target_binding.scene_id},"
                f"{target_binding.source_run_id},{target_binding.map_fingerprint})"
            )
            return self._rejected_motion(reason, terminal="PREFLIGHT_REJECTED", loc=loc)
        return self._dispatch_rotate_base(dyaw_rad, loc=loc, timeout_s=timeout_s, relocalizing=True)

    def cancel_navigation(self) -> dict[str, Any]:
        """Actively cancel any in-flight Nav2 goal and wait for settled stop."""
        previous = self._last_settled_stamp_ns
        self._stop_unconfirmed = True
        reply = self._request({"cmd": "cancel"}, timeout_s=10.0)
        return self._stop_evidence(reply, previous, cancel=True)
