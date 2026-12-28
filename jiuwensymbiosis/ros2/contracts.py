# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Shared navigation geometry, feedback constants and measured-stop tracking.

Keep this module stdlib-only at import time so ROS 2 workers running under
``/usr/bin/python3`` can load it directly by file path without importing
``jiuwensymbiosis`` (which eagerly imports ``openjiuwen``).
"""

from __future__ import annotations

import math
import os
import stat
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

DEFAULT_FASTDDS_PROFILE = Path(__file__).resolve().parent / "data" / "fastdds_shm.xml"
E_STOP_TOPIC = "/e_stop"
SETTLED_LINEAR_SPEED_M_S = 0.008
SETTLED_ANGULAR_SPEED_RAD_S = 0.02
SETTLED_DURATION_S = 0.6
SETTLED_ODOM_MAX_GAP_S = 0.1


@dataclass(frozen=True)
class Nav2Endpoints:
    """ROS names shared between the host config, worker argv and subscriptions."""

    base_frame: str = "base_footprint"
    camera_frame: str = "camera_optical_frame"
    odom_topic: str = "/odom"
    amcl_topic: str = "/amcl_pose"
    rgb_topic: str = "/camera/color/image_raw"
    depth_topic: str = "/camera/depth/image_raw"
    camera_info_topic: str = "/camera/color/camera_info"
    e_stop_topic: str = E_STOP_TOPIC
    initial_pose_topic: str = "/initialpose"
    camera_info_qos: str = "sensor"

    def __post_init__(self) -> None:
        for field in fields(self):
            name = getattr(self, field.name)
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Invalid Nav2 endpoint {field.name}")
        if self.camera_info_qos not in ("sensor", "latched"):
            raise ValueError("camera_info_qos must be sensor or latched")


def private_spool(path: Path) -> Path:
    """Reject links, foreign owners and non-private worker directories."""
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Nav2 spool must be a private directory owned by this user")
    return path.resolve()


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def angle_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def stamp_to_ns(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def uuid_hex(uuid_msg: Any) -> str:
    return bytes(int(b) for b in uuid_msg.uuid).hex()


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> Any:
    import numpy as np

    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def tf_to_matrix(tf_stamped: Any) -> Any:
    import numpy as np

    tr, q = tf_stamped.transform.translation, tf_stamped.transform.rotation
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat_to_rot_matrix(float(q.x), float(q.y), float(q.z), float(q.w))
    mat[:3, 3] = [float(tr.x), float(tr.y), float(tr.z)]
    return mat


class SettledStopTracker:
    """Unified fresh-sample settled-stop verifier shared across ROS 2 workers and simulators."""

    def __init__(
        self,
        *,
        linear_thresh_m_s: float = SETTLED_LINEAR_SPEED_M_S,
        angular_thresh_rad_s: float = SETTLED_ANGULAR_SPEED_RAD_S,
        stable_window_s: float = SETTLED_DURATION_S,
        max_sample_gap_s: float = SETTLED_ODOM_MAX_GAP_S,
    ) -> None:
        self.linear_thresh_m_s = float(linear_thresh_m_s)
        self.angular_thresh_rad_s = float(angular_thresh_rad_s)
        self.stable_window_s = float(stable_window_s)
        self.max_sample_gap_s = float(max_sample_gap_s)
        self.reset()

    def reset(self) -> None:
        self._last_time_s: float | None = None
        self._last_stamp_ns: int | None = None
        self._last_seq: int | None = None
        self._window_start_s: float | None = None
        self.stable_duration_s = 0.0
        self.settled = False
        self.settled_stamp_ns = 0

    def _clear_window(self) -> None:
        self._window_start_s = None
        self.stable_duration_s = 0.0
        self.settled = False
        self.settled_stamp_ns = 0

    def is_fresh(self, now_s: float) -> bool:
        return self._last_time_s is not None and 0 <= (float(now_s) - self._last_time_s) <= self.max_sample_gap_s

    def update_speed(
        self,
        sample_time_s: float,
        linear_speed_m_s: float,
        angular_speed_rad_s: float,
        *,
        stamp_ns: int | None = None,
        sample_seq: int | None = None,
    ) -> bool:
        t, lin, ang = float(sample_time_s), abs(float(linear_speed_m_s)), abs(float(angular_speed_rad_s))
        if not (math.isfinite(t) and math.isfinite(lin) and math.isfinite(ang)):
            self.reset()
            return False
        if stamp_ns is not None and stamp_ns <= 0:
            self.reset()
            return False
        old_seq = sample_seq is not None and self._last_seq is not None and sample_seq <= self._last_seq
        old_stamp = stamp_ns is not None and self._last_stamp_ns is not None and stamp_ns <= self._last_stamp_ns
        if old_seq or old_stamp:
            if self._last_time_s is not None and (t - self._last_time_s) > self.max_sample_gap_s + 1e-9:
                self._clear_window()
            return self.settled
        if self._last_time_s is not None:
            dt = t - self._last_time_s
            if dt <= 1e-12:
                return self.settled
            if dt > self.max_sample_gap_s + 1e-9:
                self._clear_window()
        self._last_time_s = t
        if stamp_ns is not None:
            self._last_stamp_ns = int(stamp_ns)
        if sample_seq is not None:
            self._last_seq = int(sample_seq)
        if lin < self.linear_thresh_m_s and ang < self.angular_thresh_rad_s:
            self._window_start_s = t if self._window_start_s is None else self._window_start_s
            self.stable_duration_s = max(0.0, t - self._window_start_s)
            if self.stable_duration_s >= self.stable_window_s - 1e-9:
                self.settled = True
                if stamp_ns is not None:
                    self.settled_stamp_ns = int(stamp_ns)
        else:
            self._clear_window()
        return self.settled

    def update_twist(
        self,
        sample_time_s: float,
        vx: float,
        vy: float,
        wz: float,
        *,
        stamp_ns: int | None = None,
        sample_seq: int | None = None,
    ) -> bool:
        return self.update_speed(
            sample_time_s, math.hypot(float(vx), float(vy)), abs(float(wz)), stamp_ns=stamp_ns, sample_seq=sample_seq
        )
