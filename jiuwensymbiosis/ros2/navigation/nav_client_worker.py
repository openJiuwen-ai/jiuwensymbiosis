# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""System-Python ROS 2 Jazzy resident worker for Nav2 NavigateToPose, Spin, AMCL, and settled RGB-D.

Runs under ``/usr/bin/python3`` and communicates with the Conda Agent process over
newline-delimited JSON on stdin/stdout (see ``jiuwensymbiosis/ros2/worker.py``).
Keep module top-level imports strictly stdlib + numpy only so this file can be executed
by path without the host package on the system interpreter’s search path.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import select
import sys
import tempfile
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

import numpy as np

_ROS2_DIR = Path(__file__).resolve().parents[1]
_standalone = sys.modules.get("jiuwen_ros2_standalone")
if _standalone is None:
    _s = importlib.util.spec_from_file_location("jiuwen_ros2_standalone", _ROS2_DIR / "_standalone.py")
    if _s is None or _s.loader is None:
        raise ImportError("Cannot load _standalone.py")
    _standalone = importlib.util.module_from_spec(_s)
    sys.modules["jiuwen_ros2_standalone"] = _standalone
    _s.loader.exec_module(_standalone)
_contracts = _standalone.load_module_by_path("jiuwen_ros2_contracts", _ROS2_DIR / "contracts.py")
_image_decode = _standalone.load_module_by_path("jiuwen_ros2_image_decode", _ROS2_DIR / "image_decode.py")

_map_identity = _standalone.load_module_by_path(
    "jiuwen_map_fingerprint", Path(__file__).resolve().parents[2] / "motion" / "navigation" / "map_fingerprint.py"
)


def published_grid_digest(msg: Any) -> str:
    info = msg.info
    p, q = info.origin.position, info.origin.orientation
    if any((p.z, q.x, q.y)) or not math.isclose(math.hypot(q.w, q.z), 1.0, abs_tol=1e-8):
        raise ValueError("invalid planar occupancy grid origin")
    cells = np.asarray(msg.data, dtype=np.int8).reshape(info.height, info.width)
    digest: str = _map_identity.grid_digest(cells, info.resolution, (p.x, p.y, 2 * math.atan2(q.z, q.w)))
    return digest


_uuid_hex = _contracts.uuid_hex
_stamp_to_ns = _contracts.stamp_to_ns
_quat_to_yaw = _contracts.quat_to_yaw
_quat_to_rot_matrix = _contracts.quat_to_rot_matrix
_tf_to_matrix = _contracts.tf_to_matrix
_angle_diff = _contracts.angle_diff


_actions = _standalone.load_module_by_path("jiuwen_nav2_actions", Path(__file__).with_name("nav2_actions.py"))
OdomSettleTracker = _actions.OdomSettleTracker


class Ros2NavClientWorker:
    """Resident ROS 2 Jazzy node wrapping Nav2 NavigateToPose, Spin, AMCL, and settled RGB-D."""

    def __init__(
        self,
        *,
        scene_id: str,
        source_run_id: str,
        map_fingerprint: str,
        spool_dir: Path,
        map_frame: str = "map",
        map_reference_yaml: Path | None = None,
        endpoints: Any = None,
        use_sim_time: bool = False,
        odom_timeout_s: float = 1.5,
        tf_timeout_s: float = 1.5,
        max_xy_std_m: float = 0.35,
        max_yaw_std_rad: float = 0.25,
    ) -> None:
        import rclpy
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav2_msgs.action import NavigateToPose, Spin
        from nav_msgs.msg import Odometry
        from nav_msgs.srv import GetMap
        from rcl_interfaces.srv import GetParameters
        from rclpy.action import ActionClient
        from rclpy.parameter import Parameter
        from sensor_msgs.msg import CameraInfo, Image
        from std_msgs.msg import Bool
        from tf2_ros import Buffer, TransformListener

        self.scene_id = scene_id
        self.source_run_id = source_run_id
        self.expected_map_fingerprint = map_fingerprint
        self.map_fingerprint = "unverified"
        self._live_map_frame = map_frame
        self._map_revision: tuple[str, str, int] | None = None
        self._map_reference: tuple[str, str] | None = None
        self.spool_dir = _contracts.private_spool(spool_dir)
        self.endpoints = endpoints or _contracts.Nav2Endpoints()
        self.map_frame = map_frame
        self.map_reference_yaml = map_reference_yaml
        self.base_frame = self.endpoints.base_frame
        self.camera_frame = self.endpoints.camera_frame
        self.odom_timeout_s = float(odom_timeout_s)
        self.tf_timeout_s = float(tf_timeout_s)
        self.max_xy_std_m = float(max_xy_std_m)
        self.max_yaw_std_rad = float(max_yaw_std_rad)

        self.node = rclpy.create_node(
            "jiuwen_nav_client_worker",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, bool(use_sim_time))],
        )
        self._get_map = self.node.create_client(GetMap, "/map_server/map")
        self._map_parameters = self.node.create_client(GetParameters, "/map_server/get_parameters")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.node)
        self.nav_cli = ActionClient(self.node, NavigateToPose, "navigate_to_pose")
        self.spin_cli = ActionClient(self.node, Spin, "spin")
        self.init_pose_pub = self.node.create_publisher(
            PoseWithCovarianceStamped, self.endpoints.initial_pose_topic, 10
        )
        from std_srvs.srv import Empty

        self.reinit_global_cli = self.node.create_client(Empty, "/reinitialize_global_localization")

        sensor_qos, reliable_qos, info_qos = self._subscription_qos()

        self._settle = OdomSettleTracker()
        self._last_odom_wall: float | None = None
        self._last_odom_stamp_ns: int = 0
        self._last_tf_ok_wall: float | None = None
        self._localization_epoch: int = 0
        self._amcl_pose: tuple[float, float, float] | None = None
        self._amcl_xy_std: float = 999.0
        self._amcl_yaw_std: float = 999.0
        self._amcl_stamp_ns: int = 0
        self._amcl_after_ns = 0
        self._active_goal_handle: Any = None
        self._pending_acceptance: Any = None
        self._latest_rgb_msg: Any = None
        self._latest_depth_msg: Any = None
        self._depth_ring: deque[tuple[int, Any]] = deque(maxlen=12)
        self._latest_cam_info: Any = None
        self._next_diagnostic = time.monotonic() + 5.0
        self._stdin_buf: bytearray = bytearray()
        self._stdin_eof: bool = False
        self._pending_lines: deque[str] = deque()
        self._stop_requested: bool = False
        self._e_stop_active: bool = False

        self.node.create_subscription(Odometry, self.endpoints.odom_topic, self._on_odom, sensor_qos)
        self.node.create_subscription(
            PoseWithCovarianceStamped, self.endpoints.amcl_topic, self._on_amcl_pose, sensor_qos
        )
        self.node.create_subscription(Image, self.endpoints.rgb_topic, self._on_rgb, sensor_qos)
        self.node.create_subscription(Image, self.endpoints.depth_topic, self._on_depth, sensor_qos)
        self.node.create_subscription(CameraInfo, self.endpoints.camera_info_topic, self._on_cam_info, info_qos)
        self.node.create_subscription(Bool, self.endpoints.e_stop_topic, self._on_e_stop, reliable_qos)

    def _subscription_qos(self) -> tuple[Any, Any, Any]:
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

        sensor_qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        reliable_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        info_qos = latched_qos if self.endpoints.camera_info_qos == "latched" else sensor_qos

        return sensor_qos, reliable_qos, info_qos

    def _diagnose_streams(self) -> list[str]:
        now = time.monotonic()
        if now < self._next_diagnostic:
            return []
        self._next_diagnostic = now + 30.0
        streams = (
            (self.endpoints.odom_topic, self._last_odom_wall),
            (self.endpoints.amcl_topic, self._amcl_pose),
            (self.endpoints.camera_info_topic, self._latest_cam_info),
        )
        return [topic for topic, sample in streams if sample is None]

    def _fresh_odom(self) -> bool:
        return self._last_odom_wall is not None and time.monotonic() - self._last_odom_wall <= self.odom_timeout_s

    def _on_odom(self, msg: Any) -> None:
        stamp_ns = _stamp_to_ns(msg.header.stamp)
        if stamp_ns <= self._last_odom_stamp_ns:
            return
        self._last_odom_wall = time.monotonic()
        self._last_odom_stamp_ns = stamp_ns
        tw = msg.twist.twist
        self._settle.update(stamp_ns, tw.linear.x, tw.linear.y, tw.angular.z)

    def _on_amcl_pose(self, msg: Any) -> None:
        stamp_ns = _stamp_to_ns(msg.header.stamp)
        if stamp_ns <= self._amcl_after_ns or stamp_ns < self._amcl_stamp_ns:
            return
        if msg.header.frame_id != self.map_frame:
            self._invalidate_amcl_pose()
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        cov = list(msg.pose.covariance)
        if len(cov) < 36:
            self._invalidate_amcl_pose()
            return
        try:
            px, py = float(p.x), float(p.y)
            qx, qy, qz, qw = float(q.x), float(q.y), float(q.z), float(q.w)
            vx, vy, vyaw = float(cov[0]), float(cov[7]), float(cov[35])
        except (TypeError, ValueError):
            self._invalidate_amcl_pose()
            return
        q_norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if (
            not all(math.isfinite(v) for v in (px, py, qx, qy, qz, qw, q_norm, vx, vy, vyaw))
            or q_norm < 1e-6
            or min(vx, vy, vyaw) < 0.0
        ):
            self._invalidate_amcl_pose()
            return
        self._amcl_pose = (px, py, _quat_to_yaw(qx, qy, qz, qw))
        self._amcl_xy_std = math.sqrt(max(vx, vy))
        self._amcl_yaw_std = math.sqrt(vyaw)
        self._amcl_stamp_ns = _stamp_to_ns(msg.header.stamp)

    def _invalidate_amcl_pose(self) -> None:
        """Fail-closed reset when an AMCL pose message contains non-finite or negative values."""
        self._amcl_pose = None
        self._amcl_xy_std = 999.0
        self._amcl_yaw_std = 999.0
        self._amcl_stamp_ns = 0

    def _on_rgb(self, msg: Any) -> None:
        self._latest_rgb_msg = msg

    def _on_depth(self, msg: Any) -> None:
        self._latest_depth_msg = msg
        self._depth_ring.append((_stamp_to_ns(msg.header.stamp), msg))

    def _on_cam_info(self, msg: Any) -> None:
        self._latest_cam_info = msg

    def _on_e_stop(self, msg: Any) -> None:
        if bool(getattr(msg, "data", False)):
            self._e_stop_active = True

    def _is_e_stop_active(self) -> bool:
        return getattr(self, "_e_stop_active", False) is True

    @staticmethod
    def _e_stop_rejected_reply(*, with_goal_fields: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": False,
            "settled": False,
            "stop_confirmation": "unknown",
            "reason": "e_stop_active",
            "source": "ros2_nav2",
            "nav2_goal_id": "",
            "nav2_terminal_status": "E_STOP",
            "settled_stamp_ns": 0,
        }
        if with_goal_fields:
            out["goal_reached"] = False
        return out

    @staticmethod
    def _stdin_fileno() -> int | None:
        try:
            return sys.stdin.fileno()
        except (AttributeError, OSError, ValueError):
            return None

    def _extract_buffered_lines(self) -> None:
        while True:
            nl = self._stdin_buf.find(b"\n")
            if nl < 0:
                return
            line = bytes(self._stdin_buf[:nl]).decode("utf-8", errors="replace").strip()
            del self._stdin_buf[: nl + 1]
            if line:
                self._pending_lines.append(line)

    def _pump_stdin(self, *, blocking: bool) -> None:
        """Read available raw stdin bytes into ``_pending_lines`` without TextIOWrapper buffering skew."""
        self._extract_buffered_lines()
        if self._stdin_eof or (blocking and self._pending_lines):
            return
        fd = self._stdin_fileno()
        if fd is None:
            if blocking:
                raw = sys.stdin.readline()
                if not raw:
                    self._stdin_eof = True
                elif raw.strip():
                    self._pending_lines.append(raw.strip())
            return
        while not self._stdin_eof and (not self._pending_lines if blocking else True):
            if not blocking and not select.select([fd], [], [], 0.0)[0]:
                break
            try:
                chunk = os.read(fd, 4096)
            except (BlockingIOError, InterruptedError):
                if not blocking:
                    break
                continue
            if not chunk:
                self._stdin_eof = True
                tail = bytes(self._stdin_buf).decode("utf-8", errors="replace").strip()
                self._stdin_buf.clear()
                if tail:
                    self._pending_lines.append(tail)
                break
            self._stdin_buf.extend(chunk)
            self._extract_buffered_lines()

    def _poll_inflight_cancel(self) -> bool:
        """Non-blocking check on ``sys.stdin`` for mid-flight cancel/stop during blocking actions."""
        self._pump_stdin(blocking=False)
        remaining: deque[str] = deque()
        canceled = False
        while self._pending_lines:
            line = self._pending_lines.popleft()
            if line == "stop":
                self._stop_requested = True
                canceled = True
            else:
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and msg.get("cmd") in {"cancel_inflight", "cancel"}:
                    canceled = True
                else:
                    remaining.append(line)
        self._pending_lines.extend(remaining)
        if self._stdin_eof:
            self._stop_requested = True
            return True
        return canceled

    def _lookup_base_pose(self) -> tuple[float, float, float] | None:
        import rclpy.time

        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, rclpy.time.Time())
        except Exception:  # noqa: BLE001
            return None
        stamp = _stamp_to_ns(tf.header.stamp)
        age_ns = self.node.get_clock().now().nanoseconds - stamp
        if stamp <= 0 or abs(age_ns) > self.tf_timeout_s * 1e9:
            return None
        tr = tf.transform.translation
        q = tf.transform.rotation
        tx, ty = float(tr.x), float(tr.y)
        qx, qy, qz, qw = float(q.x), float(q.y), float(q.z), float(q.w)
        q_norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if not all(math.isfinite(v) for v in (tx, ty, qx, qy, qz, qw, q_norm)) or q_norm < 1e-6:
            return None
        self._last_tf_ok_wall = time.monotonic()
        return (tx, ty, _quat_to_yaw(qx, qy, qz, qw))

    def _camera_extrinsics_dict(self) -> dict[str, float] | None:
        import rclpy.time

        try:
            tf_bc = self.tf_buffer.lookup_transform(self.base_frame, self.camera_frame, rclpy.time.Time())
        except Exception:  # noqa: BLE001
            return None
        t_bc = _tf_to_matrix(tf_bc)
        height_m = float(t_bc[2, 3])
        # Optical +Z axis expressed in base_footprint (+X forward, +Y left, +Z up)
        z_fwd = t_bc[:3, 2]
        horiz = math.hypot(float(z_fwd[0]), float(z_fwd[1]))
        pitch_rad = math.atan2(float(z_fwd[2]), max(1e-9, horiz))
        out: dict[str, float] = {
            "height_m": round(height_m, 5),
            "pitch_rad": round(pitch_rad, 5),
        }
        if self._latest_cam_info is not None:
            w = float(self._latest_cam_info.width)
            h = float(self._latest_cam_info.height)
            k = list(self._latest_cam_info.k)
            fx = float(k[0])
            fy = float(k[4])
            valid_intrinsics = fx > 1e-6 and fy > 1e-6
            if valid_intrinsics and w > 0 and h > 0:
                out["hfov_rad"] = round(2.0 * math.atan(0.5 * w / fx), 5)
                out["vfov_rad"] = round(2.0 * math.atan(0.5 * h / fy), 5)
        return out

    def _map_service_reply(self, client: Any, request: Any) -> Any:
        import rclpy

        if not client.wait_for_service(timeout_sec=1.0):
            raise RuntimeError("map service unavailable")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=1.0)
        if not future.done():
            future.cancel()
            raise RuntimeError("map service timed out")
        return future.result()

    def _read_map_reference(self) -> tuple[str, str]:
        from rcl_interfaces.srv import GetParameters

        path = self.map_reference_yaml
        if path is None:
            response = self._map_service_reply(self._map_parameters, GetParameters.Request(names=["yaml_filename"]))
            path = Path(response.values[0].string_value)
            if not path.is_absolute():
                raise ValueError("map server must advertise an absolute yaml_filename")
        read_reference: Callable[[Path], tuple[str, str]] = _map_identity.read_map_reference
        return read_reference(path)

    def _published_map(self) -> Any:
        from nav_msgs.srv import GetMap

        return self._map_service_reply(self._get_map, GetMap.Request()).map

    def _refresh_map_binding(self) -> None:
        # GetMap returns the *currently loaded* grid, including LoadMap service changes.
        # The launch YAML is a reference for the legacy file hash, never live evidence by itself.
        fingerprint, frame, revision = "unverified", self.map_frame, None
        try:
            grid = self._published_map()
            digest = published_grid_digest(grid)
            frame = grid.header.frame_id
            if not frame:
                raise ValueError("missing occupancy grid frame")
            revision = (frame, digest, _stamp_to_ns(grid.info.map_load_time))
            fingerprint = "grid:" + digest
            if self._map_reference is None or revision != self._map_revision:
                self._map_reference = self._read_map_reference()
            artifact_hash, reference_digest = self._map_reference
            if digest == reference_digest:
                fingerprint = artifact_hash
        except Exception as exc:  # ROS, filesystem and raster decoding all fail closed.
            self._map_reference = None
            self.node.get_logger().warning(f"Could not verify active navigation map: {exc}", throttle_duration_sec=5.0)
        if self._map_revision is not None and revision != self._map_revision:
            self._localization_epoch += 1
            self._invalidate_amcl_pose()
        self._map_revision = revision
        self.map_fingerprint = fingerprint
        self._live_map_frame = frame or self.map_frame

    def _motion_map_matches(self, req: dict[str, Any]) -> bool:
        self._refresh_map_binding()
        return (
            self._map_reference is not None
            and self.map_fingerprint == self._map_reference[0] == self.expected_map_fingerprint
            and self._live_map_frame == self.map_frame
            and req.get("localization_epoch") == self._localization_epoch
        )

    def _localization_ready(self) -> bool:
        return (
            self._amcl_pose is not None
            and self._amcl_stamp_ns > self._amcl_after_ns
            and 0 <= self._amcl_xy_std <= self.max_xy_std_m
            and 0 <= self._amcl_yaw_std <= self.max_yaw_std_rad
            and self._lookup_base_pose() is not None
        )

    def _localization_status_dict(self) -> dict[str, Any]:
        self._refresh_map_binding()
        live_pose = self._lookup_base_pose()
        pose = live_pose or self._amcl_pose or (0.0, 0.0, 0.0)
        xy_std = float(self._amcl_xy_std)
        yaw_std = float(self._amcl_yaw_std)
        cov_valid = math.isfinite(xy_std) and xy_std >= 0.0 and math.isfinite(yaw_std) and yaw_std >= 0.0
        if self._amcl_pose is None or self._map_reference is None or live_pose is None:
            state = "unlocalized"
            xy_std = 999.0 if not cov_valid else xy_std
            yaw_std = 999.0 if not cov_valid else yaw_std
        elif not cov_valid:
            state = "degraded"
            xy_std = 999.0
            yaw_std = 999.0
        elif xy_std > self.max_xy_std_m or yaw_std > self.max_yaw_std_rad:
            state = "degraded"
        else:
            state = "localized"
        return {
            "state": state,
            "map_binding": {
                "scene_id": self.scene_id,
                "source_run_id": self.source_run_id,
                "map_fingerprint": self.map_fingerprint,
                "map_frame": self._live_map_frame,
                "alignment_source": "same_run_map",
            },
            "localization_epoch": self._localization_epoch,
            "valid_stamp_ns": self._amcl_stamp_ns,
            "pose_xy_yaw": [round(pose[0], 4), round(pose[1], 4), round(pose[2], 4)],
            "xy_std_m": round(xy_std, 4),
            "yaw_std_rad": round(yaw_std, 4),
            "tf_publisher": "nav2_amcl",
        }

    def _wait_for_settle(self, timeout_s: float = 4.0) -> tuple[bool, int]:
        import rclpy

        self._settle.reset()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and rclpy.ok():
            _actions.tick(self.node)
            if self._settle.settled:
                return True, self._settle.settled_stamp_ns
        return False, self._last_odom_stamp_ns

    def handle_set_initial_pose(self, req: dict[str, Any]) -> dict[str, Any]:
        import rclpy
        from geometry_msgs.msg import PoseWithCovarianceStamped

        x = float(req["x"])
        y = float(req["y"])
        yaw = float(req["yaw"])
        wait_s = float(req.get("wait_s", 4.0))

        # Wait briefly until /clock & /amcl_pose publisher exist so /initialpose is never dropped on cold start.
        warm_end = time.monotonic() + min(3.0, wait_s)
        while time.monotonic() < warm_end and rclpy.ok():
            _actions.tick(self.node)
            if self.init_pose_pub.get_subscription_count() > 0 and self.node.get_clock().now().nanoseconds > 0:
                break

        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.orientation.z = math.sin(0.5 * yaw)
        msg.pose.pose.orientation.w = math.cos(0.5 * yaw)
        cov = [0.0] * 36
        cov[0] = float(req.get("var_x", 0.02))
        cov[7] = float(req.get("var_y", 0.02))
        cov[35] = float(req.get("var_yaw", 0.02))
        msg.pose.covariance = cov
        self._localization_epoch += 1
        self._amcl_after_ns = max(self._amcl_stamp_ns, _stamp_to_ns(msg.header.stamp))
        self._invalidate_amcl_pose()
        self.init_pose_pub.publish(msg)

        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline and rclpy.ok():
            _actions.tick(self.node)
            if self._localization_ready():
                break
        settled, settled_ns = self._wait_for_settle(timeout_s=1.5)
        return {
            "ok": True,
            "source": "ros2_nav2",
            "localization": self._localization_status_dict(),
            "camera_extrinsics": self._camera_extrinsics_dict(),
            "settled": settled,
            "settled_stamp_ns": settled_ns,
        }

    def handle_reinitialize_global_localization(self, req: dict[str, Any]) -> dict[str, Any]:
        import rclpy
        from std_srvs.srv import Empty

        timeout_s = float(req.get("timeout_s", 5.0))
        if not self.reinit_global_cli.wait_for_service(timeout_sec=timeout_s):
            return {
                "ok": False,
                "reason": "reinitialize_global_localization_unavailable",
                "source": "ros2_nav2",
                "localization": self._localization_status_dict(),
            }
        self._localization_epoch += 1
        self._amcl_after_ns = max(self._amcl_stamp_ns, self.node.get_clock().now().nanoseconds)
        self._invalidate_amcl_pose()
        fut = self.reinit_global_cli.call_async(Empty.Request())
        deadline = time.monotonic() + timeout_s
        while not fut.done() and time.monotonic() < deadline and rclpy.ok():
            _actions.tick(self.node)
        if not fut.done():
            return {
                "ok": False,
                "reason": "reinitialize_global_localization_timeout",
                "source": "ros2_nav2",
                "localization": self._localization_status_dict(),
            }
        if fut.result() is None:
            raise RuntimeError("AMCL reset returned no response")
        return {"ok": True, "source": "ros2_nav2", "localization": self._localization_status_dict()}

    def _await_acceptance(self, future: Any) -> dict[str, Any] | None:
        """Retain unknown goals for explicit cancellation, including a late acknowledgement."""
        import rclpy

        self._pending_acceptance = future
        deadline = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < deadline and rclpy.ok():
            _actions.tick(self.node)
            if self._is_e_stop_active() or self._poll_inflight_cancel():
                stopped = self.handle_cancel()
                if self._is_e_stop_active():
                    return {
                        **stopped,
                        "ok": False,
                        "goal_reached": False,
                        "reason": "e_stop_active",
                        "nav2_terminal_status": "E_STOP",
                    }
                return {**stopped, "ok": False, "goal_reached": False, "reason": "nav2_interrupted"}
        if not future.done() or future.result() is None:
            return self._unresolved_motion_reply()
        self._pending_acceptance = None
        if not future.result().accepted:
            return {
                "ok": False,
                "settled": False,
                "goal_reached": False,
                "stop_confirmation": "unknown",
                "reason": "nav2_goal_rejected",
                "source": "ros2_nav2",
                "nav2_goal_id": "",
                "nav2_terminal_status": "REJECTED",
                "settled_stamp_ns": 0,
            }
        return None

    def _unresolved_motion_reply(self) -> dict[str, Any]:
        awaiting_ack = self._pending_acceptance is not None
        return {
            "ok": False,
            "goal_reached": False,
            "settled": False,
            "stop_confirmation": "unknown",
            "reason": "nav2_acceptance_unknown" if awaiting_ack else "nav2_goal_still_active",
            "source": "ros2_nav2",
            "nav2_terminal_status": "ACCEPTANCE_UNKNOWN" if awaiting_ack else "UNKNOWN",
            "settled_stamp_ns": 0,
        }

    def handle_navigate_to_pose(self, req: dict[str, Any]) -> dict[str, Any]:
        result = self._navigate(req)
        return {
            "goal_reached": False,
            "settled": False,
            "stop_confirmation": "unknown",
            "settled_stamp_ns": 0,
            "nav2_goal_id": "",
            **result,
        }

    def _navigate(self, req: dict[str, Any]) -> dict[str, Any]:
        import rclpy

        if self._is_e_stop_active():
            if self._pending_acceptance is not None or self._active_goal_handle is not None:
                return {
                    **self.handle_cancel(),
                    "ok": False,
                    "goal_reached": False,
                    "reason": "e_stop_active",
                    "nav2_terminal_status": "E_STOP",
                }
            return self._e_stop_rejected_reply(with_goal_fields=True)
        if self._pending_acceptance is not None or self._active_goal_handle is not None:
            return self._unresolved_motion_reply()
        x_m = float(req["x_m"])
        y_m = float(req["y_m"])
        yaw_rad = float(req["yaw_rad"])
        timeout_s = float(req.get("timeout_s", 45.0))

        if not self.nav_cli.wait_for_server(timeout_sec=10.0):
            return {
                "ok": False,
                "goal_reached": False,
                "settled": False,
                "stop_confirmation": "unknown",
                "reason": "nav2_server_unavailable",
                "source": "ros2_nav2",
                "nav2_goal_id": "",
                "nav2_terminal_status": "SERVER_UNAVAILABLE",
                "settled_stamp_ns": 0,
            }

        if not self._motion_map_matches(req):
            return {
                "ok": False,
                "reason": "map_binding_or_epoch_changed",
                "source": "ros2_nav2",
                "nav2_terminal_status": "PREFLIGHT_REJECTED",
            }
        if self._is_e_stop_active():
            return self._e_stop_rejected_reply(with_goal_fields=True)
        if self._poll_inflight_cancel():
            return {**self.handle_cancel(), "ok": False, "goal_reached": False, "reason": "nav2_interrupted"}
        if not self._localization_ready():
            return {
                "ok": False,
                "source": "ros2_nav2",
                "reason": "localization_not_ready",
                "nav2_terminal_status": "PREFLIGHT_REJECTED",
            }
        if not self._fresh_odom():
            return {
                "ok": False,
                "source": "ros2_nav2",
                "reason": "missing_fresh_odometry",
                "nav2_terminal_status": "PREFLIGHT_REJECTED",
            }
        send_fut = _actions.send_pose(self.nav_cli, self.node, self.map_frame, x_m, y_m, yaw_rad)
        rejected = self._await_acceptance(send_fut)
        if rejected is not None:
            return rejected
        goal_handle = send_fut.result()
        self._active_goal_handle = goal_handle
        gid = _uuid_hex(goal_handle.goal_id)
        res_fut = goal_handle.get_result_async()
        deadline = time.monotonic() + timeout_s
        terminal_status = "UNKNOWN"
        fault_reason = ""

        started = time.monotonic()
        _actions.tick(self.node)
        self._lookup_base_pose()

        while not res_fut.done() and time.monotonic() < deadline and rclpy.ok():
            if self._is_e_stop_active():
                fault_reason = "e_stop_active"
                terminal_status = "E_STOP"
                c_fut = goal_handle.cancel_goal_async()
                c_end = time.monotonic() + 3.0
                while (not c_fut.done() or not res_fut.done()) and time.monotonic() < c_end:
                    _actions.tick(self.node)
                break
            _actions.tick(self.node)
            if self._is_e_stop_active():
                fault_reason = "e_stop_active"
                terminal_status = "E_STOP"
                c_fut = goal_handle.cancel_goal_async()
                c_end = time.monotonic() + 3.0
                while (not c_fut.done() or not res_fut.done()) and time.monotonic() < c_end:
                    _actions.tick(self.node)
                break
            if self._poll_inflight_cancel():
                fault_reason = "nav2_canceled"
                terminal_status = "CANCELED"
                c_fut = goal_handle.cancel_goal_async()
                c_end = time.monotonic() + 3.0
                while (not c_fut.done() or not res_fut.done()) and time.monotonic() < c_end:
                    _actions.tick(self.node)
                break
            now = time.monotonic()
            self._lookup_base_pose()
            if now - (self._last_odom_wall or started) > self.odom_timeout_s:
                fault_reason = "odom_stream_timeout"
                terminal_status = "FAULT_ODOM_DROPPED"
                goal_handle.cancel_goal_async()
                break
            if now - (self._last_tf_ok_wall or started) > self.tf_timeout_s:
                fault_reason = "localization_tf_lost"
                terminal_status = "FAULT_LOCALIZATION_LOST"
                goal_handle.cancel_goal_async()
                break

        if not res_fut.done() and not fault_reason:
            fault_reason = "nav2_timeout"
            terminal_status = "TIMEOUT"
            goal_handle.cancel_goal_async()
            c_end = time.monotonic() + 3.0
            while not res_fut.done() and time.monotonic() < c_end:
                _actions.tick(self.node)
        elif res_fut.done() and not fault_reason:
            wrapped = res_fut.result()
            code = int(wrapped.status) if wrapped is not None else 0
            terminal_status = _actions.GOAL_STATUS_NAMES.get(code, f"CODE_{code}")

        if res_fut.done() and getattr(res_fut.result(), "status", None) in _actions.TERMINAL_GOAL_STATUSES:
            self._active_goal_handle = None
        if self._active_goal_handle is not None or fault_reason == "odom_stream_timeout":
            settled, settled_ns = False, 0
        else:
            settled, settled_ns = self._wait_for_settle(timeout_s=4.0)
            if (
                not settled
                and self._last_odom_wall is not None
                and (time.monotonic() - self._last_odom_wall) > self.odom_timeout_s
            ):
                fault_reason = "odom_stream_timeout"
                if terminal_status in {"ABORTED", "UNKNOWN"}:
                    terminal_status = "FAULT_ODOM_DROPPED"
        pose = self._lookup_base_pose()
        localization = self._localization_status_dict()
        feedback = {}
        if pose is not None and all(math.isfinite(v) for v in pose):
            feedback = {
                "position_error_m": round(math.hypot(pose[0] - x_m, pose[1] - y_m), 4),
                "yaw_error_rad": round(abs(_angle_diff(pose[2], yaw_rad)), 4),
                "pose_xy_yaw": [round(v, 4) for v in pose],
            }
        if terminal_status == "SUCCEEDED":
            if self._is_e_stop_active():
                fault_reason = "e_stop_active"
            elif not feedback or localization.get("state") != "localized" or not self._motion_map_matches(req):
                fault_reason = "missing_goal_feedback"
            elif not settled:
                fault_reason = "stop_unconfirmed"
        goal_reached = terminal_status == "SUCCEEDED" and not fault_reason
        ok = goal_reached and settled
        reason = "ok" if ok else (fault_reason or f"nav2_{terminal_status.lower()}")
        return {
            "ok": ok,
            "goal_reached": goal_reached,
            "settled": settled,
            "stop_confirmation": "measured" if settled else "unknown",
            "reason": reason,
            "source": "ros2_nav2",
            "nav2_goal_id": gid,
            "nav2_terminal_status": terminal_status,
            "settled_stamp_ns": settled_ns,
            **feedback,
            "localization": localization,
        }

    def handle_rotate_base(self, req: dict[str, Any]) -> dict[str, Any]:
        result = self._rotate(req)
        return {"settled": False, "stop_confirmation": "unknown", "settled_stamp_ns": 0, **result}

    def _rotate(self, req: dict[str, Any]) -> dict[str, Any]:
        import rclpy

        if self._is_e_stop_active():
            if self._pending_acceptance is not None or self._active_goal_handle is not None:
                return {
                    **self.handle_cancel(),
                    "ok": False,
                    "reason": "e_stop_active",
                    "nav2_terminal_status": "E_STOP",
                }
            return self._e_stop_rejected_reply(with_goal_fields=False)
        if self._pending_acceptance is not None or self._active_goal_handle is not None:
            return self._unresolved_motion_reply()
        dyaw_rad = float(req["dyaw_rad"])
        timeout_s = float(req.get("timeout_s", 20.0))
        if not self.spin_cli.wait_for_server(timeout_sec=10.0):
            return {
                "ok": False,
                "settled": False,
                "stop_confirmation": "unknown",
                "reason": "nav2_spin_unavailable",
                "source": "ros2_nav2",
                "nav2_goal_id": "",
                "nav2_terminal_status": "SERVER_UNAVAILABLE",
                "settled_stamp_ns": 0,
            }
        if not self._motion_map_matches(req):
            return {
                "ok": False,
                "reason": "map_binding_or_epoch_changed",
                "source": "ros2_nav2",
                "nav2_terminal_status": "PREFLIGHT_REJECTED",
            }
        if self._is_e_stop_active():
            return self._e_stop_rejected_reply(with_goal_fields=False)
        if self._poll_inflight_cancel():
            return {**self.handle_cancel(), "ok": False, "goal_reached": False, "reason": "nav2_interrupted"}
        if req.get("relocalizing") is not True and not self._localization_ready():
            return {
                "ok": False,
                "source": "ros2_nav2",
                "reason": "localization_not_ready",
                "nav2_terminal_status": "PREFLIGHT_REJECTED",
            }
        if not self._fresh_odom():
            return {
                "ok": False,
                "source": "ros2_nav2",
                "reason": "missing_fresh_odometry",
                "nav2_terminal_status": "PREFLIGHT_REJECTED",
            }
        send_fut = _actions.send_spin(self.spin_cli, dyaw_rad, int(timeout_s))
        rejected = self._await_acceptance(send_fut)
        if rejected is not None:
            return rejected
        gh = send_fut.result()
        self._active_goal_handle = gh
        gid = _uuid_hex(gh.goal_id)
        res_fut = gh.get_result_async()
        deadline = time.monotonic() + timeout_s
        canceled = False
        e_stop_aborted = False
        while not res_fut.done() and time.monotonic() < deadline and rclpy.ok():
            if self._is_e_stop_active():
                e_stop_aborted = True
                c_fut = gh.cancel_goal_async()
                c_end = time.monotonic() + 3.0
                while (not c_fut.done() or not res_fut.done()) and time.monotonic() < c_end:
                    _actions.tick(self.node)
                break
            _actions.tick(self.node)
            if self._is_e_stop_active():
                e_stop_aborted = True
                c_fut = gh.cancel_goal_async()
                c_end = time.monotonic() + 3.0
                while (not c_fut.done() or not res_fut.done()) and time.monotonic() < c_end:
                    _actions.tick(self.node)
                break
            if self._poll_inflight_cancel():
                canceled = True
                c_fut = gh.cancel_goal_async()
                c_end = time.monotonic() + 3.0
                while (not c_fut.done() or not res_fut.done()) and time.monotonic() < c_end:
                    _actions.tick(self.node)
                break
        if res_fut.done() and getattr(res_fut.result(), "status", None) in _actions.TERMINAL_GOAL_STATUSES:
            self._active_goal_handle = None
        if e_stop_aborted:
            terminal = "E_STOP"
        elif canceled:
            terminal = "CANCELED" if res_fut.done() and getattr(res_fut.result(), "status", None) == 5 else "UNKNOWN"
        elif not res_fut.done():
            gh.cancel_goal_async()
            terminal = "TIMEOUT"
        else:
            wrapped = res_fut.result()
            terminal = (
                _actions.GOAL_STATUS_NAMES.get(int(wrapped.status), f"CODE_{wrapped.status}") if wrapped else "UNKNOWN"
            )
        settled, settled_ns = self._wait_for_settle(timeout_s=4.0) if self._active_goal_handle is None else (False, 0)
        for _ in range(5):
            _actions.tick(self.node)
        e_stop_aborted = e_stop_aborted or self._is_e_stop_active()
        ok = terminal == "SUCCEEDED" and settled and not e_stop_aborted
        reason = "e_stop_active" if e_stop_aborted else ("ok" if ok else f"nav2_spin_{terminal.lower()}")
        return {
            "ok": ok,
            "settled": settled,
            "stop_confirmation": "measured" if settled else "unknown",
            "reason": reason,
            "source": "ros2_nav2",
            "nav2_goal_id": gid,
            "nav2_terminal_status": terminal,
            "settled_stamp_ns": settled_ns,
            "localization": self._localization_status_dict(),
        }

    def handle_capture_settled_rgbd(self, req: dict[str, Any]) -> dict[str, Any]:
        """Wait for a fresh RGB+Depth pair with ``stamp_ns > min_settled_stamp_ns`` and synced TF."""
        import rclpy
        import rclpy.duration
        import rclpy.time

        min_settled_ns = int(req.get("min_settled_stamp_ns") or 0)
        if min_settled_ns <= 0 or self._active_goal_handle is not None or self._pending_acceptance is not None:
            return {"ok": False, "source": "ros2_nav2", "reason": "stop_unconfirmed"}
        timeout_s = float(req.get("timeout_s", 8.0))
        sync_tol_ns = int(float(req.get("sync_tolerance_s", 0.10)) * 1e9)

        deadline = time.monotonic() + timeout_s
        matched_rgb: Any = None
        matched_depth: Any = None
        matched_stamp_ns: int = 0
        matched_tf: np.ndarray | None = None

        while time.monotonic() < deadline and rclpy.ok():
            _actions.tick(self.node)
            if not self._fresh_odom() or not self._settle.settled:
                continue
            if self._latest_rgb_msg is None or self._latest_cam_info is None:
                continue
            rgb_ns = _stamp_to_ns(self._latest_rgb_msg.header.stamp)
            if rgb_ns <= min_settled_ns:
                continue
            best_depth: Any = None
            best_dt = sync_tol_ns + 1
            for d_ns, d_msg in self._depth_ring:
                if d_ns <= min_settled_ns:
                    continue
                dt = abs(d_ns - rgb_ns)
                if dt <= sync_tol_ns and dt < best_dt:
                    best_dt = dt
                    best_depth = d_msg
            if best_depth is None:
                continue
            # Only use a transform resolved at the frame time.
            query_time = rclpy.time.Time(nanoseconds=rgb_ns)
            tf_stamped = None
            try:
                tf_stamped = self.tf_buffer.lookup_transform(
                    self.map_frame,
                    self.camera_frame,
                    query_time,
                    timeout=rclpy.duration.Duration(seconds=0.15),
                )
            except Exception:  # No transform synchronized to this frame.
                continue
            if tf_stamped is None or not self._fresh_odom():
                continue
            if abs(_stamp_to_ns(tf_stamped.header.stamp) - rgb_ns) > sync_tol_ns:
                continue
            matched_rgb = self._latest_rgb_msg
            matched_depth = best_depth
            matched_stamp_ns = rgb_ns
            matched_tf = _tf_to_matrix(tf_stamped)
            break

        missing_pair = matched_rgb is None or matched_depth is None
        if missing_pair or matched_tf is None or self._latest_cam_info is None:
            return {
                "ok": False,
                "reason": "rgbd_capture_timeout",
                "source": "ros2_nav2",
                "min_settled_stamp_ns": min_settled_ns,
            }

        rgb_arr = _image_decode.decode_image_msg(matched_rgb)
        depth_arr = _image_decode.decode_image_msg(matched_depth, depth_scale=0.001, invalid_depth_as_nan=True)
        k_flat = [float(v) for v in self._latest_cam_info.k]
        k_mat = np.array(k_flat, dtype=np.float64).reshape(3, 3)

        # A capture request can select the same buffered pair, even under a different caller label.
        pair_key = (
            self.scene_id,
            self.source_run_id,
            matched_rgb.header.frame_id,
            matched_stamp_ns,
            matched_depth.header.frame_id,
            _stamp_to_ns(matched_depth.header.stamp),
        )
        pair_digest = hashlib.sha256(json.dumps(pair_key, separators=(",", ":")).encode()).hexdigest()
        obs_id = f"rgbd_{pair_digest}"
        # The reply publishes the path only after a complete, exclusive write.
        with tempfile.NamedTemporaryFile(
            dir=_contracts.private_spool(self.spool_dir), prefix="arrival_rgbd_", suffix=".npz", delete=False
        ) as stream:
            npz_path = Path(stream.name)
            try:
                np.savez(
                    stream,
                    rgb=np.ascontiguousarray(rgb_arr, dtype=np.uint8),
                    depth_m=np.ascontiguousarray(depth_arr, dtype=np.float32),
                    intrinsics_k=k_mat,
                    t_map_camera=matched_tf,
                )
            except BaseException:
                npz_path.unlink(missing_ok=True)
                raise

        return {
            "ok": True,
            "source": "ros2_nav2",
            "observation_id": obs_id,
            "frame_stamp_ns": matched_stamp_ns,
            "min_settled_stamp_ns": min_settled_ns,
            "npz_path": str(npz_path),
            "t_map_camera": matched_tf.tolist(),
            "camera_extrinsics": self._camera_extrinsics_dict(),
        }

    def handle_cancel(self) -> dict[str, Any]:
        import rclpy

        pending = self._pending_acceptance
        if pending is not None:
            end = time.monotonic() + 3.0
            while not pending.done() and time.monotonic() < end and rclpy.ok():
                _actions.tick(self.node)
            if not pending.done() or pending.result() is None:
                return self._unresolved_motion_reply()
            goal = pending.result()
            if goal.accepted:
                self._active_goal_handle = goal
            self._pending_acceptance = None
        terminal = True
        if self._active_goal_handle is not None:
            result = self._active_goal_handle.get_result_async()
            self._active_goal_handle.cancel_goal_async()
            end = time.monotonic() + 3.0
            while not result.done() and time.monotonic() < end and rclpy.ok():
                _actions.tick(self.node)
            terminal = result.done() and getattr(result.result(), "status", None) in (4, 5, 6)
            if terminal:
                self._active_goal_handle = None
        settled, settled_ns = self._wait_for_settle(timeout_s=4.0) if terminal else (False, 0)
        return {
            "ok": terminal and settled,
            "settled": settled,
            "stop_confirmation": "measured" if settled else "unknown",
            "nav2_terminal_status": "CANCELED" if terminal else "UNKNOWN",
            "settled_stamp_ns": settled_ns,
            "source": "ros2_nav2",
        }

    def _next_request_line(self) -> str | None:
        if self._stop_requested:
            return "stop"
        import rclpy

        while rclpy.ok():
            self._pump_stdin(blocking=False)
            if self._pending_lines:
                # Drain callbacks already queued before handling a command.
                for _ in range(16):
                    rclpy.spin_once(self.node, timeout_sec=0.0)
                return self._pending_lines.popleft()
            if self._stdin_eof or self._stdin_fileno() is None:
                return None
            _actions.tick(self.node)
        return None

    def serve(self, output: TextIO | None = None) -> None:
        import rclpy

        replies = sys.stdout if output is None else output

        def emit(payload: dict[str, Any]) -> None:
            replies.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
            replies.flush()

        while rclpy.ok():
            line = self._next_request_line()
            if line is None or line == "stop":
                break
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = str(req.get("cmd") or "")
                if cmd == "ping":
                    emit({"ok": True, "source": "ros2_nav2"})
                elif cmd == "status":
                    _actions.tick(self.node)
                    emit(
                        {
                            "ok": True,
                            "source": "ros2_nav2",
                            "localization": self._localization_status_dict(),
                            "camera_extrinsics": self._camera_extrinsics_dict(),
                            "settled": self._settle.settled and self._fresh_odom(),
                            "missing_streams": self._diagnose_streams(),
                            "settled_stamp_ns": self._settle.settled_stamp_ns,
                            "e_stop_active": self._is_e_stop_active(),
                        }
                    )
                elif cmd == "set_initial_pose":
                    emit(self.handle_set_initial_pose(req))
                elif cmd == "reinitialize_global_localization":
                    emit(self.handle_reinitialize_global_localization(req))
                elif cmd == "navigate_to_pose":
                    emit(self.handle_navigate_to_pose(req))
                    if self._stop_requested:
                        break
                elif cmd == "rotate_base":
                    emit(self.handle_rotate_base(req))
                    if self._stop_requested:
                        break
                elif cmd == "capture_settled_rgbd":
                    emit(self.handle_capture_settled_rgbd(req))
                elif cmd == "cancel":
                    emit(self.handle_cancel())
                elif cmd == "cancel_inflight":
                    # Already idle when received outside an active goal loop; no stdout reply expected.
                    continue
                else:
                    emit({"ok": False, "reason": f"unknown_cmd:{cmd}", "source": "ros2_nav2"})
            except Exception as exc:  # noqa: BLE001
                emit(
                    {
                        "ok": False,
                        "reason": f"worker_exception:{exc}",
                        "source": "ros2_nav2",
                        "goal_reached": False,
                        "settled": False,
                        "stop_confirmation": "unknown",
                    }
                )
        try:
            stop = self.handle_cancel()
            if not (stop["ok"] and stop["settled"] and stop["stop_confirmation"] == "measured"):
                raise RuntimeError("Nav2 worker shutdown: base stop unconfirmed")
        finally:
            self.node.destroy_node()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resident ROS 2 Nav2 client worker")
    parser.add_argument("--serve", action="store_true", required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--source-run-id", required=True)
    parser.add_argument("--map-fingerprint", required=True)
    parser.add_argument("--map-reference-yaml", type=Path, help="Local frozen map.yaml when the map server is remote")
    parser.add_argument("--map-frame", default="map")
    parser.add_argument(
        "--spool-dir",
        type=Path,
        required=True,
    )
    for name, default in asdict(_contracts.Nav2Endpoints()).items():
        parser.add_argument("--" + name.replace("_", "-"), default=default)
    parser.add_argument("--use-sim-time", action="store_true", default=False)
    return parser


def main(argv: list[str] | None = None) -> None:
    default_fastdds = _contracts.DEFAULT_FASTDDS_PROFILE
    if default_fastdds.is_file():
        os.environ.setdefault("FASTRTPS_DEFAULT_PROFILES_FILE", str(default_fastdds))
        os.environ.setdefault("FASTDDS_DEFAULT_PROFILES_FILE", str(default_fastdds))
        os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"

    args = build_arg_parser().parse_args(argv)

    # Native DDS code can write diagnostics to fd 1 even when Python logging uses stderr.
    # Keep the original pipe exclusively for newline-delimited JSON replies.
    sys.stdout.flush()
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as replies:
        os.dup2(2, 1)
        try:
            _serve_ros(args, replies)
        finally:
            sys.stdout.flush()
            os.dup2(replies.fileno(), 1)


def _serve_ros(args: argparse.Namespace, replies: TextIO) -> None:
    import rclpy

    rclpy.init()
    try:
        worker = Ros2NavClientWorker(
            scene_id=args.scene_id,
            source_run_id=args.source_run_id,
            map_fingerprint=args.map_fingerprint,
            spool_dir=args.spool_dir,
            endpoints=_contracts.Nav2Endpoints(
                **{key: getattr(args, key) for key in asdict(_contracts.Nav2Endpoints())}
            ),
            map_frame=args.map_frame,
            map_reference_yaml=args.map_reference_yaml,
            use_sim_time=args.use_sim_time,
        )
        worker.serve(replies)
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
