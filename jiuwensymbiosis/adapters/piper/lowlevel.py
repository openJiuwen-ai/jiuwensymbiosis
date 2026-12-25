# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Low-level Piper driver — 6-DoF AgileX arm over CAN.
Prerequisites:
  - ``piper_sdk`` installed; the CAN interface (e.g. ``can_left``) up at 1 Mbps.
  - Arm powered and not in an error state.
"""

from __future__ import annotations

import logging
import math
import numbers
import os
import threading
import time
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Any, NamedTuple
from weakref import WeakSet

import numpy as np

from jiuwensymbiosis.adapters.piper._calibration import load_calibration
from jiuwensymbiosis.adapters.piper.config import HELD_MIN_WIDTH_MM
from jiuwensymbiosis.adapters.piper.geometry import (
    FlangePose,
    normalize_flange_pose,
    rpy_deg_to_rot,
    tip_offset_in_base,
)
from jiuwensymbiosis.agent.cancel import current_cancel_token
from jiuwensymbiosis.agent.lifecycle import HardwareCleanupError
from jiuwensymbiosis.env.protocol import MotionSample
from jiuwensymbiosis.errors import SafetyViolationError
from jiuwensymbiosis.perception.camera import RealSenseCamera

logger = logging.getLogger(__name__)

# SDK boundary scale: piper speaks 0.001 mm and 0.001 deg.
_FACTOR = 1000.0
# Numerical roundoff only, far below the SDK's 0.001 mm command resolution.
_GEOMETRY_EPS_MM = 1e-9

# MotionCtrl_2 move modes.
_MOVE_P = 0x00  # point-to-point (reach-friendly; used for transit / home)
_MOVE_J = 0x01  # joint
_CTRL_CAN = 0x01
_GRIPPER_ENABLE = 0x01
# Gripper feedback. Frames arrive at 30-90 Hz; they are told apart by their SDK time stamp but
# timed by when this host first read them (see ``PiperLowLevel._poll_gripper_frame``), so a clock
# offset between the CAN stamps and this host cannot freeze or age a frame. A frame received
# longer ago than _GRIPPER_FEEDBACK_MAX_AGE_S (s, by this host's clock) no longer says where the
# fingers are. The fingers stand "still" when the frames from one read at least
# _GRIPPER_STALL_WINDOW_S before the latest one up to it differ by less than _GRIPPER_STILL_MM.
_GRIPPER_POLL_S = 0.02
_GRIPPER_FEEDBACK_MAX_AGE_S = 0.5
_GRIPPER_STALL_WINDOW_S = 0.15
_GRIPPER_STILL_MM = 0.3
# A width command has settled once a fresh frame shows the fingers within this (mm) of its target.
_GRIPPER_AT_TARGET_MM = 1.0
# A close is judged on frames that show the fingers still over a stall window after its last
# command; the first of them takes up to a frame period and a poll to arrive. Shorter settle
# times (s) could never judge a close.
_GRIPPER_MIN_SETTLE_S = 2 * _GRIPPER_STALL_WINDOW_S
# A still reading at or above this share of the effort the fingers can show presses on something:
# closed to 0 on an object, the firmware presses with up to the effort limit, while fingers at
# rest on nothing press with next to none.
_GRIPPER_PRESS_SHARE = 0.5
# The most effort (0.001 N·m) the fingers show: the reading stops rising near 2.08 N·m whatever
# the limit (bench, 2026-11-21: 2058-2086 at limits 3000 and 5000). A higher gripper_effort holds
# no harder, so pressing is judged against this ceiling instead.
_GRIPPER_EFFORT_CEILING = 2000
# Accepted close ramp speeds (mm/s). At the slowest a full stroke takes under 10 s; at the fastest
# one poll's step is 2 mm.
_GRIPPER_MIN_CLOSE_SPEED_MM_S = 10.0
_GRIPPER_MAX_CLOSE_SPEED_MM_S = 100.0
# GripperCtrl's effort range (0.001 N·m): the SDK takes 0-5000.
_GRIPPER_MAX_EFFORT = 5000
# Steepest accepted tip_floor_plane (rise per mm along the table): 45 deg.
_MAX_FLOOR_SLOPE = 1.0

# SocketCAN link pre-check (see _require_can_interface).
_NET_SYSFS = "/sys/class/net"
_ARPHRD_CAN = "280"  # linux/if_arp.h ARPHRD_CAN, as reported by <link>/type


# =============================================================================
# Per-run command log. Persists every ``[Piper]`` motion line to
# ``<per-run dir>/commands.log`` — the run directory shared with grasp-debug
# (see jiuwensymbiosis.utils.logging.current_run_dir) — so a real-run failure
# leaves a motion trace on disk. Disable with ``JIUWEN_PIPER_CMD_LOG=0``.
# =============================================================================
_CMD_LOG_PATH: Path | None = None
_CMD_LOG_HANDLER: logging.Handler | None = None
_CMD_LOG_PREVIOUS_LEVEL: int | None = None
_CMD_LOG_OWNERS: WeakSet[PiperLowLevel] = WeakSet()


def _detach_cmd_log_handler() -> None:
    """Stop routing immediately; retain a failed close for a later retry."""
    global _CMD_LOG_PATH, _CMD_LOG_HANDLER, _CMD_LOG_PREVIOUS_LEVEL
    if _CMD_LOG_HANDLER is not None:
        logger.removeHandler(_CMD_LOG_HANDLER)
    _CMD_LOG_PATH = None
    if _CMD_LOG_PREVIOUS_LEVEL is not None:
        if logger.level == logging.DEBUG:
            logger.setLevel(_CMD_LOG_PREVIOUS_LEVEL)
        _CMD_LOG_PREVIOUS_LEVEL = None
    if _CMD_LOG_HANDLER is not None:
        _CMD_LOG_HANDLER.close()
        _CMD_LOG_HANDLER = None


def _release_cmd_log_handler(owner: PiperLowLevel) -> None:
    if owner not in _CMD_LOG_OWNERS:
        return
    if len(_CMD_LOG_OWNERS) == 1:
        _detach_cmd_log_handler()
    _CMD_LOG_OWNERS.remove(owner)


def _attach_cmd_log_handler(*, owner: PiperLowLevel | None = None) -> Path | None:
    """Point the Piper command log at the current per-run directory.

    Called from the driver ctor on each ``connect()``; re-targets the file
    handler when the run directory changed (the GUI reconnects per task) so every
    run's motion lines land in that run's ``commands.log``. Opening is best-effort;
    failures closing an existing file propagate so cleanup can be retried.
    """
    global _CMD_LOG_PATH, _CMD_LOG_HANDLER, _CMD_LOG_PREVIOUS_LEVEL
    if os.environ.get("JIUWEN_PIPER_CMD_LOG", "") == "0":
        _detach_cmd_log_handler()
        return None
    from jiuwensymbiosis.utils.logging import (
        _OWNED_TAG,
        DEFAULT_FMT,
        current_run_dir,
    )

    path = current_run_dir() / "commands.log"
    if _CMD_LOG_HANDLER is not None and _CMD_LOG_PATH == path:
        if owner is not None:
            _CMD_LOG_OWNERS.add(owner)
        return path
    # A failed new attachment must never keep writing to the previous run.
    _detach_cmd_log_handler()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # DEBUG belongs to this command file; never reconfigure the root logger.
        # Main console/file handlers enforce the user's own severity threshold.
        # Reconnecting without a new run directory must retain earlier commands.
        handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter(DEFAULT_FMT, datefmt="%H:%M:%S"))
        setattr(handler, _OWNED_TAG, True)
        logger.addHandler(handler)
        if logger.level == logging.NOTSET or logger.level > logging.DEBUG:
            _CMD_LOG_PREVIOUS_LEVEL = logger.level
            logger.setLevel(logging.DEBUG)
        _CMD_LOG_PATH = path
        _CMD_LOG_HANDLER = handler
        if owner is not None:
            _CMD_LOG_OWNERS.add(owner)
        logger.info("[Piper] cmd log started: pid=%d log=%s", os.getpid(), path)
        return path
    except Exception as exc:
        logger.warning("[Piper] cmd log setup failed: %s", exc)
        return None


def _ang_diff_deg(a: float, b: float) -> float:
    """Shortest signed angular difference a-b in degrees, wrapped to [-180,180]."""
    return (a - b + 180.0) % 360.0 - 180.0


def _wrap_angle(millideg: int) -> int:
    """An SDK angle (0.001 deg) wrapped into (-180, 180] deg.

    The firmware answers an EndPoseCtrl carrying -180.000 deg with TARGET_POS_EXCEEDS_LIMIT and
    does not move, although it is the same orientation as +180; angles past +-180, which a servo
    loop slewing across the seam produces, are wrapped the same way.
    """
    wrapped = (millideg + 180_000) % 360_000 - 180_000
    return 180_000 if wrapped == -180_000 else wrapped


def _out_of_bounds(value: float, lo: float | None, hi: float | None) -> bool:
    """Check one axis against the enabled sides of an EPS-tolerant [lo, hi] box."""
    if lo is not None and value < lo - _GEOMETRY_EPS_MM:
        return True
    return hi is not None and value > hi + _GEOMETRY_EPS_MM


def _floor_plane(plane: Any) -> tuple[float, float, float] | None:
    """``tip_floor_plane`` validated: three finite numbers [a, b, c] whose slope is at most _MAX_FLOOR_SLOPE."""
    if plane is None:
        return None
    values = list(plane) if isinstance(plane, (list, tuple)) else []
    if len(values) != 3 or not all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in values):
        raise ValueError(f"[Piper] tip_floor_plane must be three numbers [a, b, c], got {plane!r}")
    a, b, c = (float(v) for v in values)
    if not all(math.isfinite(v) for v in (a, b, c)) or math.hypot(a, b) > _MAX_FLOOR_SLOPE:
        raise ValueError(
            f"[Piper] tip_floor_plane must be finite (z = a*x + b*y + c) with a slope hypot(a, b) <= "
            f"{_MAX_FLOOR_SLOPE}, got {plane!r}"
        )
    return a, b, c


def _finite(value: Any, name: str) -> float:
    """``value`` as a float when it is a finite number; a bool, a string or None is a ValueError too."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"[Piper] {name} must be a finite number, got {value!r}")
    return float(value)


def _checked_effort(value: Any, name: str) -> int:
    """A ``GripperCtrl`` effort (0.001 N·m): a whole number in [1, _GRIPPER_MAX_EFFORT], not a bool."""
    effort = _finite(value, name)
    if effort != int(effort) or not 1 <= effort <= _GRIPPER_MAX_EFFORT:
        raise ValueError(
            f"[Piper] {name} must be a whole number in [1, {_GRIPPER_MAX_EFFORT}] (0.001 N·m), got {value!r}"
        )
    return int(effort)


def _gripper_settings(open_mm: Any, settle_s: Any, close_speed: Any) -> tuple[float, float, float]:
    """The gripper settings checked before CAN opens; ValueError names the first unusable one."""
    values = {"gripper_open_mm": open_mm, "gripper_settle_s": settle_s, "gripper_close_speed_mm_s": close_speed}
    open_mm, settle_s, close_speed = (_finite(v, k) for k, v in values.items())
    ranges = (
        ("gripper_open_mm", open_mm, "> 0", open_mm > 0.0),
        # Shorter could never judge a close: see _GRIPPER_MIN_SETTLE_S.
        ("gripper_settle_s", settle_s, f">= {_GRIPPER_MIN_SETTLE_S}", settle_s >= _GRIPPER_MIN_SETTLE_S),
        (
            "gripper_close_speed_mm_s",
            close_speed,
            f"in [{_GRIPPER_MIN_CLOSE_SPEED_MM_S}, {_GRIPPER_MAX_CLOSE_SPEED_MM_S}]",
            _GRIPPER_MIN_CLOSE_SPEED_MM_S <= close_speed <= _GRIPPER_MAX_CLOSE_SPEED_MM_S,
        ),
    )
    for name, value, wanted, ok in ranges:
        if not ok:
            raise ValueError(f"[Piper] {name} must be {wanted}, got {value!r}")
    return open_mm, settle_s, close_speed


class GripperClose(NamedTuple):
    """What a close measured on the first reading that showed the fingers still after its last command."""

    width_mm: float | None  # the opening on that reading; None when there was none
    # Whether that reading pressed with _GRIPPER_PRESS_SHARE of gripper_effort, or of
    # _GRIPPER_EFFORT_CEILING when that is lower; None without one, or when it carried no effort.
    pressing: bool | None

    @property
    def holds(self) -> bool | None:
        """Whether the fingers hold something by that reading; None when it does not tell.

        Fingers apart that press hold something; fingers closed that do not press hold nothing.
        Apart without pressing (stalled in mid-air, a lost command) or pressing while closed (on
        each other, or on something thinner than ``HELD_MIN_WIDTH_MM``) tells neither.
        """
        if self.width_mm is None or self.pressing is None:
            return None
        apart = self.width_mm > HELD_MIN_WIDTH_MM
        return apart if apart == self.pressing else None


_UNKNOWN_CLOSE = GripperClose(None, None)


class _GripperFrame(NamedTuple):
    """One gripper feedback frame: opening (mm), effort (0.001 N·m) or None, and when it arrived.

    ``seen`` is the host's monotonic time when the read that first returned the frame ended and
    ``after`` when the successful read before it began, so the frame arrived in (after, seen].
    """

    width_mm: float
    effort: float | None
    seen: float
    after: float


def _stood_still(frames: list[_GripperFrame]) -> bool:
    """Whether ``frames`` (at least one, in arrival order) show the fingers still over a whole stall window.

    The latest frame arrived after its ``after`` and an earlier one by its ``seen``; from the last
    one at least a stall window before the latest, the readings differ by less than _GRIPPER_STILL_MM.
    Reading the latest frame again changes nothing: the window ends at its ``after``, which a repeat keeps.
    """
    latest = frames[-1].after
    anchor = next(
        (i for i in range(len(frames) - 1, -1, -1) if latest - frames[i].seen >= _GRIPPER_STALL_WINDOW_S), None
    )
    if anchor is None:
        return False
    widths = [f.width_mm for f in frames[anchor:]]
    return max(widths) - min(widths) < _GRIPPER_STILL_MM


def _is_can_interface(name: str) -> bool | None:
    """Identify SocketCAN links; None means the link type could not be read."""
    try:
        return (Path(_NET_SYSFS) / name / "type").read_text().strip() == _ARPHRD_CAN
    except OSError:
        return None


def _require_can_interface(can_port: str) -> None:
    """Reject an unusable ``can_port`` before the vendor SDK touches the bus.

    A wrong interface name is a configuration error, not an uncertain hardware
    state. Failing here keeps it an ordinary exception, so the caller's rollback
    stays *confirmed* and the resource records are released. Letting the SDK
    constructor raise instead yields no CAN handle to close, which can only be
    reported as cleanup-unconfirmed and blocks the device records until an
    operator reconciles them.

    A condition this cannot observe is never reported as a failure: without a
    readable sysfs view the verdict is left to the SDK.
    """
    try:
        interfaces = sorted(os.listdir(_NET_SYSFS))
    except OSError:
        return
    if can_port not in interfaces:
        available = [name for name in interfaces if _is_can_interface(name)]
        if available:
            raise RuntimeError(
                f"[Piper] CAN interface {can_port!r} does not exist. Available CAN interfaces: "
                f"{', '.join(available)}. Set `can_port` in the runtime YAML to one of these."
            )
        raise RuntimeError(
            f"[Piper] CAN interface {can_port!r} does not exist and no CAN interface is present. "
            "Check that the USB-CAN adapter is connected, then bring it up: "
            "`sudo ip link set can0 up type can bitrate 1000000`."
        )
    is_can = _is_can_interface(can_port)
    if is_can is None:
        return
    if not is_can:
        raise RuntimeError(
            f"[Piper] Network interface {can_port!r} exists but is not a CAN interface. "
            "Check `can_port` in the runtime YAML."
        )
    try:
        operstate = (Path(_NET_SYSFS) / can_port / "operstate").read_text().strip()
    except OSError:
        return
    # Linux UNKNOWN also covers drivers that do not implement operstate;
    # only a known unusable state is grounds to reject before SDK validation.
    if operstate not in {"up", "unknown"}:
        raise RuntimeError(
            f"[Piper] CAN interface {can_port!r} is {operstate!r}, not up. Bring it up first: "
            f"`sudo ip link set {can_port} up type can bitrate 1000000`."
        )


# =============================================================================
# Pose / joints
# =============================================================================
@dataclass
class PiperPose:
    x: float = 0.0  # mm
    y: float = 0.0
    z: float = 0.0
    rx: float = 0.0  # deg
    ry: float = 0.0
    rz: float = 0.0

    def as_tuple(self):
        return astuple(self)


@dataclass
class PiperJointAngles:
    """The 6 joint angles in degrees."""

    j1: float = 0.0
    j2: float = 0.0
    j3: float = 0.0
    j4: float = 0.0
    j5: float = 0.0
    j6: float = 0.0

    def as_tuple(self):
        return astuple(self)


# =============================================================================
# Driver
# =============================================================================
class PiperLowLevel:
    """CAN wrapper around an AgileX Piper (6-DoF) + parallel gripper + RealSense.

    Frame conventions:
      - ``get_pose`` / ``home_pose`` / ``move_to_pose_blocking`` speak FLANGE frame.
      - An object anchor supplies legacy home coordinates and safety limits;
        its home Z is converted once with ``flange_z = home_z + tool_offset_mm``
        to preserve the configured physical target. Without an anchor, home
        configuration is already in FLANGE frame.
      - The API rotates the tool extension to report current/home TIP poses.
    """

    def __init__(
        self,
        *,
        can_port: str = "can_left",
        move_speed: int = 50,
        tool_offset_mm: float = 0.0,
        # Radius of the fingertip disc tested against the horizontal and optional sloped floors.
        tool_tip_radius_mm: float = 0.0,
        # Calibration (preferred): tf_flange_cam + intrinsics + object anchor.
        calib_path: str | None = None,
        home_lift_mm: float = 250.0,
        z_safe_margin_mm: float = -10.0,
        # Fallback when no calibration is provided.
        home_pose_xyzrxryrz_mm_deg: list[float] | None = None,
        calib_object_xyzrxryrz_mm_deg: list[float] | None = None,
        z_min_safe_mm: float | None = None,
        # Optional table plane [a, b, c]: z = a*x + b*y + c.
        tip_floor_plane: list[float] | None = None,
        home_use_init_pose: bool = False,
        # Cartesian workspace box (mm). None disables that bound.
        x_min_mm: float | None = None,
        x_max_mm: float | None = None,
        y_min_mm: float | None = None,
        y_max_mm: float | None = None,
        z_max_mm: float | None = None,
        # Camera (optional).
        camera_serial: str | None = None,
        camera_resolution: tuple[int, int] = (640, 480),
        camera_fps: int = 30,
        # Gripper.
        gripper_open_mm: float = 70.0,
        gripper_effort: int = 1000,
        gripper_settle_s: float = 0.8,
        gripper_close_speed_mm_s: float = 40.0,
        # Motion completion polling.
        reach_tol_mm: float = 3.0,
        reach_tol_deg: float = 2.0,
        move_timeout_s: float = 30.0,
        enable_timeout_s: float = 8.0,
        # Fast abort: if the arm hasn't started moving AND the controller flags
        # the target as unreachable (motion_status REACH_TARGET_POS_FAILED) for
        # this long, abort instead of polling until move_timeout_s.
        unreachable_grace_s: float = 2.0,
    ) -> None:
        """Connect to CAN, enable arm/gripper, load calibration or fallback, init camera."""
        self._lock = threading.RLock()
        self._move_speed = max(1, min(100, int(move_speed)))
        self._gripper_effort = _checked_effort(gripper_effort, "gripper_effort")
        self._gripper_open_mm, self._gripper_settle_s, self._gripper_close_speed = _gripper_settings(
            gripper_open_mm, gripper_settle_s, gripper_close_speed_mm_s
        )
        self._gripper_state: bool = False  # False=open, True=closed
        # The width the latest GripperCtrl sent the fingers to (mm), the command in force: they
        # stand there, or wider on what they hold. Connect's enable command sends 0.
        self._gripper_sent_mm = 0.0
        # Every gripper command takes the next generation (under ``_lock``); a running close or
        # settle loop stops sending once its generation is no longer the latest.
        self._gripper_generation = 0
        self._closing = False
        # Whether the fingers hold something (see gripper_holding); None until feedback establishes it.
        self._holding: bool | None = None
        # Gripper feedback bookkeeping (see _poll_gripper_frame): the latest SDK time stamp, the
        # frame read with it, and the monotonic time of the latest read.
        self._feedback_lock = threading.Lock()
        self._feedback_stamp: float | None = None
        self._feedback_frame: _GripperFrame | None = None
        self._feedback_read = -math.inf
        self._reach_tol_mm = float(reach_tol_mm)
        self._reach_tol_deg = float(reach_tol_deg)
        self._move_timeout_s = float(move_timeout_s)
        self._unreachable_grace_s = float(unreachable_grace_s)
        self._xy_box = (x_min_mm, x_max_mm, y_min_mm, y_max_mm, z_max_mm)
        self._tool_offset_mm = float(tool_offset_mm)
        if not math.isfinite(self._tool_offset_mm) or self._tool_offset_mm < 0:
            raise ValueError("[Piper] tool_offset_mm must be finite and non-negative")
        self._tool_tip_radius_mm = _finite(tool_tip_radius_mm, "tool_tip_radius_mm")
        if self._tool_tip_radius_mm < 0:
            raise ValueError("[Piper] tool_tip_radius_mm must be finite and non-negative")
        for bound in self._xy_box:
            if bound is not None and not math.isfinite(bound):
                raise ValueError("[Piper] workspace bounds must be finite or None")
        for axis, lo, hi in (("x", x_min_mm, x_max_mm), ("y", y_min_mm, y_max_mm)):
            if lo is not None and hi is not None and lo > hi:
                raise ValueError(f"[Piper] {axis}_min_mm must be <= {axis}_max_mm; got {lo} > {hi}")
        self._tip_floor_plane = _floor_plane(tip_floor_plane)

        # --- connect + enable
        try:
            from piper_sdk import C_PiperInterface_V2
        except ImportError as exc:
            raise RuntimeError(
                "[Piper] piper_sdk not installed. `pip install piper_sdk` "
                "(and bring the CAN interface up) to use the real arm."
            ) from exc

        self._camera: RealSenseCamera | None = None
        self._arm: Any | None = None
        self._can_may_be_open = False
        self._closed = False
        self._cmd_log_path: Path | None = None
        try:
            self._cmd_log_path = _attach_cmd_log_handler(owner=self)
            self._initialize_connected_driver(locals(), C_PiperInterface_V2)
        except BaseException as original:
            try:
                self.close()
            except BaseException as cleanup:
                cleanup_errors = cleanup.cleanup_errors if isinstance(cleanup, HardwareCleanupError) else (cleanup,)
                raise HardwareCleanupError("PiperLowLevel.__init__", original, cleanup_errors) from original
            raise

    def _initialize_connected_driver(self, params: dict[str, Any], arm_factory: Any) -> None:
        """Validate workspace configuration before opening CAN, then capture live state."""
        can_port = params["can_port"]
        tool_offset_mm = params["tool_offset_mm"]
        calib_path = params["calib_path"]
        home_lift_mm = params["home_lift_mm"]
        z_safe_margin_mm = params["z_safe_margin_mm"]
        home_pose_xyzrxryrz_mm_deg = params["home_pose_xyzrxryrz_mm_deg"]
        calib_object_xyzrxryrz_mm_deg = params["calib_object_xyzrxryrz_mm_deg"]
        z_min_safe_mm = params["z_min_safe_mm"]
        home_use_init_pose = params["home_use_init_pose"]
        camera_serial = params["camera_serial"]
        camera_resolution = params["camera_resolution"]
        camera_fps = params["camera_fps"]
        enable_timeout_s = params["enable_timeout_s"]
        # --- calibration / workspace anchor
        # A calibration JSON always carries the camera geometry; its base-frame
        # ``object`` anchor is optional (schema-2 publications omit it). Legacy
        # home settings and z_min_safe follow the ANCHOR, not the file: without
        # one they come from config, and the camera transform still loads.
        # Normalize home to FLANGE and validate every effective workspace value
        # before constructing the SDK or enabling hardware.
        self._calib: dict[str, Any] | None = None
        self._tf_flange_cam: np.ndarray | None = None
        calib_object_xyz: Any | None = None
        if calib_path is not None:
            self._calib = load_calibration(calib_path)
            self._tf_flange_cam = self._calib["T_flange_cam"]["matrix_4x4"]
            anchor = self._calib.get("object")
            calib_object_xyz = None if anchor is None else anchor["xyz_base_mm"]
            if calib_object_xyz is None:
                logger.warning(
                    "[Piper] calibration %s carries no object anchor: home and z_min_safe come from "
                    "config (home coordinates are FLANGE-frame). Check "
                    "home_pose_xyzrxryrz_mm_deg / z_min_safe_mm / tool_offset_mm.",
                    calib_path,
                )
        if calib_object_xyz is not None:
            if len(calib_object_xyz) != 3:
                raise ValueError("[Piper] calibration object.xyz_base_mm must contain 3 coordinates")
            self._calib_object_pose = PiperPose(
                x=float(calib_object_xyz[0]),
                y=float(calib_object_xyz[1]),
                z=float(calib_object_xyz[2]),
            )
            # Preserve the legacy physical FLANGE home target, including its
            # original vertical tool offset. Orientation comes from live state.
            self._home_pose = (
                PiperPose()
                if home_use_init_pose
                else PiperPose(
                    x=self._calib_object_pose.x,
                    y=self._calib_object_pose.y,
                    z=self._calib_object_pose.z + float(home_lift_mm) + self.tool_offset_mm,
                )
            )
            z_min_safe = float(calib_object_xyz[2]) + float(z_safe_margin_mm)
            logger.debug(
                "[Piper] loaded calibration from %s: object_tip=%s, home_lift=%smm, "
                "z_safe_margin=%smm, tool_offset=%smm",
                calib_path,
                np.asarray(calib_object_xyz).round(2).tolist(),
                home_lift_mm,
                z_safe_margin_mm,
                tool_offset_mm,
            )
        else:
            if home_use_init_pose:
                self._home_pose = PiperPose()  # replaced by the live snapshot after connect
            else:
                if home_pose_xyzrxryrz_mm_deg is None or len(home_pose_xyzrxryrz_mm_deg) != 6:
                    raise ValueError(
                        "[Piper] no calibration object anchor is available and home_use_init_pose=False: "
                        "set home_pose_xyzrxryrz_mm_deg (6-tuple), set home_use_init_pose=True to use "
                        "the connection-time flange pose, or point calib_path at a calibration JSON "
                        "carrying object.xyz_base_mm."
                    )
                self._home_pose = PiperPose(*[float(v) for v in home_pose_xyzrxryrz_mm_deg])
            if z_min_safe_mm is None:
                z_min_safe_mm = 50.0
            if calib_object_xyzrxryrz_mm_deg is not None:
                if len(calib_object_xyzrxryrz_mm_deg) != 6:
                    raise ValueError("[Piper] calib_object_xyzrxryrz_mm_deg must be 6-tuple if given")
                self._calib_object_pose = PiperPose(*[float(v) for v in calib_object_xyzrxryrz_mm_deg])
            else:
                self._calib_object_pose = PiperPose()
            z_min_safe = float(z_min_safe_mm)
        self._z_min_safe = z_min_safe
        if not math.isfinite(self._z_min_safe):
            raise ValueError("[Piper] z_min_safe must be finite")
        for name, pose in (("home", self._home_pose), ("calibration object", self._calib_object_pose)):
            if not all(math.isfinite(value) for value in pose.as_tuple()):
                raise ValueError(f"[Piper] {name} pose must contain finite coordinates and angles")

        if calib_object_xyz is not None and self._calib_object_pose.z < self.z_min_safe:
            raise ValueError(
                f"[Piper] calibration object z ({self._calib_object_pose.z:.2f}) is below "
                f"z_min_safe ({self.z_min_safe:.2f}); refusing to start."
            )

        home_needs_live_pose = calib_object_xyz is not None or home_use_init_pose
        if not home_needs_live_pose:
            self._warn_if_home_uncommandable("configured")

        # Pre-check first: a bad interface name must fail as a plain configuration
        # error, before the SDK can leave the bus in an unconfirmable state.
        _require_can_interface(can_port)
        logger.info("[Piper] Connecting CAN %s ...", can_port)
        try:
            self._arm = arm_factory(can_port)
        except BaseException as original:
            unknown = RuntimeError("Piper SDK construction failed before returning a CAN handle")
            raise HardwareCleanupError("PiperLowLevel.__init__", original, (unknown,)) from original
        self._can_may_be_open = True
        self._arm.ConnectPort()
        t0 = time.time()
        while not self._arm.EnablePiper():
            if time.time() - t0 > float(enable_timeout_s):
                raise RuntimeError(
                    f"[Piper] EnablePiper() did not succeed within {enable_timeout_s}s "
                    f"on {can_port} — check power, E-stop, and CAN bitrate."
                )
            time.sleep(0.01)
        time.sleep(0.5)
        # Establish CAN command control mode (MOVE P). The arm powers up / exits
        # teaching in STANDBY and otherwise IGNORES EndPoseCtrl/JointCtrl/
        # GripperCtrl. IMPORTANT: on this firmware MotionCtrl_2 ALONE does not
        # actually flip STANDBY→CAN_CTRL — the mode only changes when the FIRST
        # real control command (EndPoseCtrl/JointCtrl) is sent, so every move
        # re-asserts the mode right before its command (see move_to_pose_blocking).
        # The gripper therefore only responds once the arm has been moved at
        # least once. Mirrors rlinf PiperController._set_control_mode(1, 0).
        self._arm.MotionCtrl_2(_CTRL_CAN, _MOVE_P, self._move_speed, 0x00)
        time.sleep(0.1)
        # Enable the gripper driver. Its width, 0, is the command in force from here on.
        self._send_gripper(0.0, self._gripper_generation)
        logger.info("[Piper] CAN %s connected + arm/gripper enabled.", can_port)

        # --- snapshot starting pose
        init_pose = self._read_pose()
        if init_pose is None:
            raise RuntimeError("[Piper] GetArmEndPoseMsgs() failed during init.")
        self._init_pose = init_pose  # FLANGE frame
        if calib_object_xyz is not None:
            # Inherit live orientation into the anchor-derived home / object poses
            # (both were built from a translation-only anchor above).
            self._home_pose = PiperPose(
                self._home_pose.x,
                self._home_pose.y,
                self._home_pose.z,
                init_pose.rx,
                init_pose.ry,
                init_pose.rz,
            )
            self._calib_object_pose = PiperPose(
                self._calib_object_pose.x,
                self._calib_object_pose.y,
                self._calib_object_pose.z,
                init_pose.rx,
                init_pose.ry,
                init_pose.rz,
            )
        if home_use_init_pose:
            self._home_pose = PiperPose(*init_pose.as_tuple())
            logger.debug("[Piper] home_use_init_pose=True; home=%s", self._home_pose.as_tuple())
        if home_needs_live_pose:
            self._warn_if_home_uncommandable("startup" if home_use_init_pose else "anchor-derived")
        logger.debug(
            "[Piper] init=%s home=%s z_min_safe=%.2fmm",
            init_pose.as_tuple(),
            self._home_pose.as_tuple(),
            self.z_min_safe,
        )

        # --- camera (optional)
        self._camera_serial = camera_serial
        if camera_serial:
            self._camera = RealSenseCamera(
                serial=camera_serial,
                resolution=camera_resolution,
                fps=camera_fps,
                log_prefix="[Piper]",
            )
            self._camera.start()

    # ============================================================== special methods
    def __del__(self) -> None:
        """Ensure close() is called on garbage collection."""
        try:
            self.close()
        except Exception:  # noqa: BLE001 - __del__ cleanup must never raise
            pass

    # ============================================================== properties
    @property
    def home_pose(self) -> PiperPose:
        """Physical home target in FLANGE coordinates, independent of calibration."""
        return self._home_pose

    @property
    def calib_object_pose(self) -> PiperPose:
        """Calibration anchor object pose (TIP frame when calibrated)."""
        return self._calib_object_pose

    @property
    def init_pose(self) -> PiperPose:
        """Starting flange pose captured at init."""
        return self._init_pose

    @property
    def z_min_safe(self) -> float:
        """Lowest allowed target TIP Z in mm, not a whole-robot collision constraint."""
        return self._z_min_safe

    def tip_z_floor(self, x_mm: float, y_mm: float, rx_deg: float, ry_deg: float, rz_deg: float) -> float:
        """Lowest TIP Z (mm) a target at base-frame TIP (x, y) with this orientation may have.

        The fingertip is a disc perpendicular to the tool axis. For each floor, the
        clearance is its radius times the norm of the floor normal projected onto the disc.
        This checks the entire fingertip disc at the target orientation.
        """
        floor = self._z_min_safe
        radius = self._tool_tip_radius_mm
        disc_axes = None
        if radius:
            disc_axes = rpy_deg_to_rot(rx_deg, ry_deg, rz_deg)[:, :2]
            floor += radius * math.hypot(*disc_axes[2])
        if self._tip_floor_plane is not None:
            a, b, c = self._tip_floor_plane
            plane_z = a * float(x_mm) + b * float(y_mm) + c
            if disc_axes is not None:
                plane_z += radius * math.hypot(*(np.array([a, b, -1.0]) @ disc_axes))
            if not math.isfinite(plane_z):
                raise SafetyViolationError(f"[Piper] no TIP floor at ({x_mm}, {y_mm}): plane height {plane_z}")
            floor = max(floor, plane_z)
        return floor

    def workspace_refusal_any_yaw(
        self, x_mm: float, y_mm: float, z_mm: float, rx_deg: float, ry_deg: float
    ) -> str | None:
        """Why the workspace box refuses a TIP target at (x, y, z) with this tilt whatever its yaw, or None.

        The TIP's XY and the FLANGE's Z do not change with the yaw, so a configured side they lie
        beyond refuses every yaw (judged like a command, with the same tolerance). The FLANGE's XY
        circles the TIP's as the yaw turns, so it is left to the yaw a command actually carries.
        The TIP floor is not judged here. Commands nothing.
        """
        offset = tip_offset_in_base(rx_deg, ry_deg, 0.0, self.tool_offset_mm)
        x_min, x_max, y_min, y_max, z_max = self._xy_box
        for axis, value, lo, hi in (("x", x_mm, x_min, x_max), ("y", y_mm, y_min, y_max)):
            if _out_of_bounds(value, lo, hi):
                return f"TIP {axis}={value:.1f}mm out of bounds [{lo}, {hi}]"
        flange_z = z_mm - float(offset[2])
        if _out_of_bounds(flange_z, None, z_max):
            return f"FLANGE z={flange_z:.1f}mm above z_max={z_max}mm"
        return None

    def flange_target_refusal(self, pose: FlangePose) -> str | None:
        """Why this FLANGE target would be refused before dispatch (TIP floor, workspace box), or None.

        The same checks as a command, on its SDK-quantized form; commands nothing.
        """
        reason = None
        try:
            self._prepare_flange_command(pose)
        except SafetyViolationError as exc:
            reason = str(exc)
        return reason

    @property
    def flange_z_min_safe(self) -> float:
        """Full-length flange Z reference satisfying the constant TIP floor at any orientation.

        ``hypot(tool_offset_mm, tool_tip_radius_mm)`` is the farthest the rounded fingertip
        reaches below the flange at any tilt. Commands use the actual target orientation and
        the floor at the target (``tip_z_floor``): a tilted tool may command below this
        reference, and ``tip_floor_plane`` may raise the floor above it locally. It does not
        model flange/tool geometry or guarantee collision-free motion.
        """
        return self.z_min_safe + math.hypot(self.tool_offset_mm, self._tool_tip_radius_mm)

    @property
    def tool_offset_mm(self) -> float:
        """Tool-tip extension along flange-local +Z (mm)."""
        return self._tool_offset_mm

    @property
    def tool_tip_radius_mm(self) -> float:
        """How far the rounded fingertip reaches sideways from the tool axis (mm)."""
        return self._tool_tip_radius_mm

    @property
    def tf_flange_cam(self) -> np.ndarray | None:
        """4x4 calibration matrix: camera pose in flange frame, or None."""
        return self._tf_flange_cam

    @property
    def has_calibration(self) -> bool:
        """True if a calibration JSON was loaded."""
        return self._calib is not None

    @property
    def calibration(self) -> dict[str, Any] | None:
        """Raw calibration dict, or None."""
        return self._calib

    @property
    def intrinsics(self) -> np.ndarray | None:
        """Camera intrinsics matrix (3x3) from live camera or None."""
        return self._camera.intrinsics if self._camera is not None else None

    @property
    def camera_serial(self) -> str | None:
        """Configured camera serial number, or None."""
        return self._camera_serial

    @property
    def gripper_state(self) -> bool:
        """True=closed, False=open."""
        return self._gripper_state

    # ============================================================== arm pose
    def get_pose(self) -> PiperPose:
        """Read the current flange pose; raises on failure."""
        p = self._read_pose()
        if p is None:
            raise RuntimeError("[Piper] failed to read end pose")
        return p

    def get_angles(self) -> PiperJointAngles:
        """Read the current joint angles; raises on failure."""
        a = self._read_angles()
        if a is None:
            raise RuntimeError("[Piper] failed to read joint angles")
        return a

    def grab_frames(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Grab (rgb, depth_m) from the camera, or None if no camera."""
        return self._camera.grab_frames() if self._camera is not None else None

    # =================================================================== move
    def move_to_pose_blocking(
        self,
        pose: FlangePose,
        sync_timeout_s: float | None = None,
        joint: bool = False,
    ) -> MotionSample | None:
        """Move to absolute pose in mm/deg (FLANGE) via EndPoseCtrl.

        Always uses MOVE P (point-to-point); this does not promise a straight
        Cartesian path. ``joint`` is a deprecated compatibility parameter and
        does not select the motion mode.
        Blocks (polls GetArmEndPoseMsgs) until within tolerance or timeout.
        """
        del joint
        command = self._prepare_flange_command(pose)
        x, y, z, rx, ry, rz = (value / _FACTOR for value in command)
        target = (x, y, z, rx, ry, rz)
        with self._lock:
            logger.debug(
                "[Piper] EndPoseCtrl(MOVE_P, %.2f, %.2f, %.2f, %.2f, %.2f, %.2f) ...",
                *target,
            )
            self._arm.MotionCtrl_2(_CTRL_CAN, _MOVE_P, self._move_speed, 0x00)
            self._arm.EndPoseCtrl(*command)
        return self._wait_pose_reached(
            target,
            sync_timeout_s or self._move_timeout_s,
            label="EndPose",
        )

    def servo_to_pose(self, pose: Any) -> None:
        """NON-BLOCKING FLANGE-frame pose command for the real-time servo loop.

        Sends one ``EndPoseCtrl`` (MOVE_P) toward the target and returns
        immediately — no ``_wait_pose_reached`` poll. The control loop is
        responsible for slew-limiting and for re-issuing toward the latest
        target each tick. The driver rejects targets outside the TIP/FLANGE
        workspace or below the TIP Z floor before sending a command.

        ``pose`` is a native FlangePose, a mapping, or an attribute object.
        Mappings/attribute objects require x/y/z (mm); optional rx/ry/rz (deg,
        with r as a yaw alias) default to the live flange orientation. Missing
        position fields are rejected before readback or dispatch. An incomplete
        orientation requires a successful readback for the TIP safety check.
        """
        flange = normalize_flange_pose(pose, read_pose=self.get_pose)
        command = self._prepare_flange_command(flange)
        with self._lock:
            self._arm.MotionCtrl_2(_CTRL_CAN, _MOVE_P, self._move_speed, 0x00)
            self._arm.EndPoseCtrl(*command)
        # Intentionally NO wait: return immediately so the servo loop keeps its rate.

    def move_joint_blocking(
        self,
        q: list[float],
        sync_timeout_s: float | None = None,
    ) -> None:
        """Move to joint configuration ``q`` (6 angles in deg) via MOVE J + JointCtrl."""
        if len(q) != 6:
            raise ValueError(f"[Piper] expected 6 joint angles, got {len(q)}")
        for i, v in enumerate(q):
            if not math.isfinite(v):
                raise ValueError(f"[Piper] non-finite q[{i}]={v}")
        q_int = [round(float(v) * _FACTOR) for v in q]
        with self._lock:
            logger.debug("[Piper] JointCtrl(%s) ...", [round(v, 2) for v in q])
            self._arm.MotionCtrl_2(_CTRL_CAN, _MOVE_J, self._move_speed, 0x00)
            self._arm.JointCtrl(*q_int)
        self._wait_joints_reached(q, sync_timeout_s or self._move_timeout_s)

    def home(self) -> MotionSample | None:
        """Move to the stored FLANGE home target via MOVE P (point-to-point)."""
        p = self._home_pose
        return self.move_to_pose_blocking(FlangePose(*p.as_tuple()))

    def _warn_if_home_uncommandable(self, source: str) -> None:
        """Diagnose home limits without preventing observation or joint calibration."""
        try:
            self._prepare_flange_command(FlangePose(*self._home_pose.as_tuple()))
        except SafetyViolationError as exc:
            logger.warning(
                "[Piper] %s home target %s cannot be commanded: %s. "
                "Connection remains available; home() and automatic recovery homing will be rejected.",
                source,
                self._home_pose.as_tuple(),
                exc,
            )

    # ================================================================ gripper
    def set_gripper(self, closed: bool) -> None:
        """Two-state convenience: close with :meth:`close_gripper_guarded`, open to ``gripper_open_mm``."""
        if closed:
            self.close_gripper_guarded()
        else:
            self.set_gripper_width(self._gripper_open_mm)

    def set_gripper_width(self, width_mm: float, effort: int | None = None) -> bool | None:
        """Command a gripper width (mm) + force (0.001 N·m units) and wait until it settles.

        ``effort`` holds for this command only: a later close sends ``gripper_effort``. Like every
        gripper command it ends a close or settle another thread is running. True once the fingers
        settled at the width (:meth:`_settle_gripper`); None when they did not within
        ``gripper_settle_s`` (stopped short of it, or no feedback), so where they stand is unknown;
        False when another gripper command or a cancelled run took over first, so where the fingers
        went is not its doing.

        Once it settled the hand is empty (:attr:`gripper_holding`) if it was the full open, to
        ``gripper_open_mm`` itself (which lies within the stroke), or if the hand was known empty
        before it and it does not narrow the command in force. From held or unknown, any other
        width leaves the hand unknown. A held object stops the fingers where they stand, and a
        width within ``_GRIPPER_AT_TARGET_MM`` of that settles there with the object still clamped:
        a narrower width does, and so does an open raised above ``gripper_open_mm`` to fingers
        already standing wider (``PiperEnv`` never narrows them), which settles without moving them.

        Known gap: only a width wider than ``gripper_open_mm`` sent at this level (code mode, a
        script) gets the fingers wider than it. Closing from there can squeeze a soft object below
        ``gripper_open_mm``; the full open then targets ``gripper_open_mm`` itself, and if the object
        springs back less than ``_GRIPPER_AT_TARGET_MM`` past it, the open settles and makes the
        hand known empty while the fingers still press on the object.
        """
        target = max(0.0, _finite(width_mm, "gripper width"))
        eff = None if effort is None else _checked_effort(effort, "effort")
        generation = self._claim_gripper()
        if generation is None:
            return False
        sent = time.monotonic()
        with self._lock:  # any later command takes a later generation, which refuses this one
            # Read before _send_gripper makes the hand unknown.
            known_empty = self._holding is False
            empties = target == self._gripper_open_mm or (known_empty and target >= self._gripper_sent_mm)
        if not self._send_gripper(target, generation, eff):
            return False
        settled = self._settle_gripper(target, generation, since=sent)
        if settled and empties:
            self._establish_holding(generation, False)
        return settled

    def gripper_width_mm(self) -> float | None:
        """Measured finger opening (mm), or None while it is unknown (see :meth:`_gripper_frame`)."""
        frame = self._gripper_frame()
        return None if frame is None else frame.width_mm

    @property
    def gripper_command_mm(self) -> float:
        """The command in force (mm): the width the latest GripperCtrl sent; connect sends 0."""
        return self._gripper_sent_mm

    @property
    def gripper_holding(self) -> bool | None:
        """Whether the fingers hold something, as the last gripper command established; None when unknown.

        Every command this driver sends makes it unknown first, connect's enable included, so a new
        driver (a reconnect) starts unknown. A startup feedback check or a close's verdict
        (:attr:`GripperClose.holds`) can establish it. A settled width command leaves the hand empty
        if it opens to ``gripper_open_mm`` itself or does not narrow the command in force while the
        hand was known empty (:meth:`set_gripper_width`).
        """
        return self._holding

    def read_startup_holding_payload(self) -> bool | None:
        """Check stationary startup feedback without commanding the fingers.

        The enable command targets zero width. Only fresh width and effort evidence can
        prove the jaws are closed on nothing. A prior command's unknown result is left
        unknown and cannot be replaced with a startup reading.
        """
        generation = 0  # the enable command is the only one in generation zero
        began = time.monotonic()
        still = self._still_reading(began, began + self._gripper_settle_s, generation)
        if still is None or still.width_mm < 0.0:
            return None
        verdict = self._measured_close(still).holds
        if verdict is None or not self._establish_holding(generation, verdict):
            return None
        return verdict

    def _measured_close(self, frame: _GripperFrame) -> GripperClose:
        threshold = _GRIPPER_PRESS_SHARE * min(self._gripper_effort, _GRIPPER_EFFORT_CEILING)
        pressing = None if frame.effort is None else frame.effort >= threshold
        return GripperClose(frame.width_mm, pressing)

    def _claim_gripper(self) -> int | None:
        """Start a new gripper command unless its run was cancelled or teardown has begun."""
        with self._lock:
            if self._superseded(self._gripper_generation):
                return None
            self._gripper_generation += 1
            return self._gripper_generation

    def _superseded(self, generation: int) -> bool:
        """Whether another gripper command took over from ``generation``, or the run it serves was cancelled."""
        token = current_cancel_token()
        return self._closing or generation != self._gripper_generation or (token is not None and token.is_set())

    def _establish_holding(self, generation: int, holding: bool | None) -> bool:
        """Record the payload state if this command still owns the gripper."""
        with self._lock:
            if self._superseded(generation):
                return False
            self._holding = holding
            return True

    def _gripper_frame(self) -> _GripperFrame | None:
        """The latest gripper feedback frame, or None when there is no fresh one.

        None when the SDK offers no gripper feedback, has not received a frame yet (its zero-filled
        placeholder never changes, so it never proves fresh), or its latest frame may have arrived
        longer than ``_GRIPPER_FEEDBACK_MAX_AGE_S`` ago. Without a read that recent, a newly seen
        frame could have arrived any time since the last one, so the feedback is watched for that
        long for a frame that proves it fresh.
        """
        frame, idle = self._poll_gripper_frame()
        if idle:
            deadline = time.monotonic() + _GRIPPER_FEEDBACK_MAX_AGE_S
            while not self._closing and not self._fresh(frame) and time.monotonic() < deadline:
                time.sleep(_GRIPPER_POLL_S)
                frame, _ = self._poll_gripper_frame()
        return frame if self._fresh(frame) else None

    def _frame_since(self, since: float) -> _GripperFrame | None:
        """One read: the SDK's latest gripper frame if it is fresh and arrived after monotonic time ``since``."""
        frame, _ = self._poll_gripper_frame()
        if frame is None or frame.after < since or not self._fresh(frame):
            return None
        return frame

    @staticmethod
    def _fresh(frame: _GripperFrame | None) -> bool:
        return frame is not None and time.monotonic() - frame.after <= _GRIPPER_FEEDBACK_MAX_AGE_S

    def _poll_gripper_frame(self) -> tuple[_GripperFrame | None, bool]:
        """Read the SDK's latest gripper frame once: (the frame, whether the previous read is too old to bound it).

        A time stamp not seen before is a new frame, received after the previous successful read
        began and by the time this one ended; its own value, a CAN receive time on whatever clock
        the SDK's host keeps, only tells frames apart. A read that fails is no read: it bounds
        nothing. ``GetArmGripperMsgs`` hands out the SDK's shared message object, which its CAN
        thread updates in place, so the fields read here may mix two consecutive frames: at most
        one frame behind.
        """
        with self._feedback_lock:
            if self._closing:
                return None, False
            read = getattr(self._arm, "GetArmGripperMsgs", None)
            if not callable(read):
                return None, False
            started = time.monotonic()
            try:
                msg = read()
                stamp = float(msg.time_stamp)
                state = msg.gripper_state
                width = float(state.grippers_angle) / _FACTOR
                effort = getattr(state, "grippers_effort", None)
                # The SDK's effort is a signed int16: only its size says how hard the fingers press.
                effort = None if effort is None else abs(float(effort))
            except Exception as exc:
                logger.debug("[Piper] gripper feedback unreadable: %s", exc)
                return None, False
            if not all(math.isfinite(value) for value in (stamp, width, effort or 0.0)):
                return None, False
            seen = time.monotonic()
            previous, self._feedback_read = self._feedback_read, started
            if stamp != self._feedback_stamp:
                self._feedback_stamp = stamp
                self._feedback_frame = _GripperFrame(width, effort, seen, previous)
            return self._feedback_frame, seen - previous > _GRIPPER_FEEDBACK_MAX_AGE_S

    def close_gripper_guarded(self) -> GripperClose | None:
        """Close on a speed-limited ramp down to 0; the effort limit, ``gripper_effort``, bounds the hold.

        The firmware has no speed setting: ``GripperCtrl`` drives to the commanded width as fast
        as the effort limit allows (~590 mm/s at 1 N·m). So the command runs open-loop by the
        clock, from the command in force (the width last sent; connect sends 0) down to 0 at
        ``gripper_close_speed_mm_s``: ``max(0, start - speed * t)`` every poll, each at
        ``gripper_effort``, the last exactly 0. It never widens, so closing again on something
        held never loosens it, and it never waits for the fingers: feedback changes no command.
        A host stall makes one larger step, to where the clock has got. Once the command is 0 the
        close ends at the first fresh reading that shows the fingers still over a stall window
        (:func:`_stood_still`), or at the deadline fixed when it starts, ``start / speed +
        gripper_settle_s``, which nothing extends.

        The result describes that still reading (:class:`GripperClose`), all None when there was
        none by the deadline: no feedback, stale feedback, or fingers that did not stand still; its
        verdict is what the hand then holds (:attr:`gripper_holding`). It is None instead when another
        gripper command, :meth:`close` or a cancelled run ended the close.
        """
        generation = self._claim_gripper()
        if generation is None:
            return None
        start = self._gripper_sent_mm
        began = time.monotonic()
        deadline = began + start / self._gripper_close_speed + self._gripper_settle_s
        zero_at = self._ramp_to_zero(start, began, generation)
        still = None if zero_at is None else self._still_reading(zero_at, deadline, generation)
        if self._superseded(generation):
            return None
        if still is None:
            logger.warning(
                "[Piper] gripper closed from %.1f mm: no still reading in %.2f s, outcome unknown",
                start,
                deadline - began,
            )
            return _UNKNOWN_CLOSE
        logger.info(
            "[Piper] gripper closed from %.1f mm in %.2f s: %.1f mm, effort %s",
            start,
            time.monotonic() - began,
            still.width_mm,
            still.effort,
        )
        measured = self._measured_close(still)
        self._establish_holding(generation, measured.holds)
        return measured

    def _ramp_to_zero(self, start_mm: float, began: float, generation: int) -> float | None:
        """Send the clock ramp from ``start_mm`` at monotonic time ``began`` down to 0.

        It reaches 0 by ``start_mm / gripper_close_speed_mm_s`` (plus a poll, or a host stall),
        before the close's deadline. When the 0 went out; None when another gripper command took over.
        """
        while True:
            now = time.monotonic()
            command = max(0.0, start_mm - self._gripper_close_speed * (now - began))
            if not self._send_gripper(command, generation, log=command <= 0.0):
                return None
            if command <= 0.0:
                return now
            time.sleep(_GRIPPER_POLL_S)

    def _still_reading(self, since: float, deadline: float, generation: int) -> _GripperFrame | None:
        """The first fresh frame after ``since`` that shows the fingers still (:func:`_stood_still`).

        None when there is none by monotonic time ``deadline`` (one more poll may be read after
        it), or once another gripper command took over.
        """
        frames: list[_GripperFrame] = []
        while not self._superseded(generation):
            frame = self._frame_since(since)
            if frame is not None:
                frames.append(frame)
                if _stood_still(frames):
                    return frame
            if time.monotonic() >= deadline:
                return None
            time.sleep(_GRIPPER_POLL_S)
        return None

    def _send_gripper(self, width_mm: float, generation: int, effort: int | None = None, *, log: bool = True) -> bool:
        """Send one GripperCtrl unless a later gripper command superseded ``generation``; whether it was sent."""
        width_int = max(0, round(float(width_mm) * _FACTOR))
        eff = int(effort) if effort is not None else self._gripper_effort
        with self._lock:
            if self._superseded(generation):
                return False
            if log:
                logger.debug("[Piper] GripperCtrl(width=%.1fmm, effort=%d)", width_mm, eff)
            self._holding = None  # unknown until this command reports, also when it raises
            self._arm.GripperCtrl(width_int, eff, _GRIPPER_ENABLE, 0)
            self._gripper_sent_mm = width_int / _FACTOR
            self._gripper_state = width_mm <= 0.0
        return True

    def _settle_gripper(self, target_mm: float, generation: int, *, since: float) -> bool | None:
        """Wait, at most ``gripper_settle_s`` from monotonic time ``since``, for the fingers to stand at ``target_mm``.

        Settled is a fresh frame that arrived after ``since`` within ``_GRIPPER_AT_TARGET_MM`` of
        the target: fingers that stopped short of it (stuck, held back) have not settled. True once
        they have; None when they had not in time, or without feedback; False when another gripper
        command took over first.
        """
        deadline = since + self._gripper_settle_s
        while not self._superseded(generation):
            frame = self._frame_since(since)
            if self._superseded(generation):
                return False
            if frame is not None and abs(frame.width_mm - target_mm) <= _GRIPPER_AT_TARGET_MM:
                return True
            if time.monotonic() >= deadline:
                return None
            time.sleep(_GRIPPER_POLL_S)
        return False

    # ============================================================== teardown
    def close(self) -> None:
        """End a running gripper loop, stop camera and disconnect CAN, retaining failed resources for retry."""
        with self._lock:
            if self._closed:
                return
            self._closing = True
            self._holding = None
            errors: list[BaseException] = []
            if self._camera is not None:
                try:
                    self._camera.stop()
                except BaseException as exc:
                    errors.append(exc)
                else:
                    self._camera = None
            # Leave the arm ENERGIZED and holding its pose: do NOT DisableArm
            # (that makes it go limp and drop whatever it is holding) and do NOT
            # force standby. Just drop the CAN connection — the firmware keeps the
            # last enabled state, so the arm holds position until power-cycled or
            # explicitly disabled.
            with self._feedback_lock:
                if self._can_may_be_open and self._arm is not None:
                    try:
                        self._arm.DisconnectPort()
                    except BaseException as exc:
                        errors.append(exc)
                    else:
                        self._can_may_be_open = False

            hardware_closed = self._camera is None and not self._can_may_be_open
            if hardware_closed:
                self._arm = None
                logger.info("[Piper] Closed.")
                try:
                    _release_cmd_log_handler(self)
                except BaseException as exc:
                    errors.append(exc)
            self._closed = hardware_closed and self not in _CMD_LOG_OWNERS
            if errors:
                raise HardwareCleanupError("PiperLowLevel.close", cleanup_errors=errors) from errors[0]

    # ============================================================== private helpers
    def _read_pose(self) -> PiperPose | None:
        """Thread-safe read of the arm end-pose from CAN; returns None on failure."""
        return self._read_pose_frame()[0]

    @staticmethod
    def _pose_stamp(frame: Any) -> float | None:
        try:
            stamp = _finite(frame.time_stamp, "end-pose stamp")
        except (AttributeError, TypeError, ValueError, OverflowError, OSError, RuntimeError):
            # Optional metadata must not turn a readable legacy pose into a timeout.
            return None
        return stamp if stamp > 0 else None

    def _read_pose_frame(self) -> tuple[PiperPose | None, float | None]:
        """Copy one SDK reading. The stamp tracks CAN updates, not an atomic six-axis snapshot."""
        try:
            with self._lock:
                if self._arm is None:
                    return None, None
                frame = self._arm.GetArmEndPoseMsgs()
                stamp = self._pose_stamp(frame)
                msg = frame.end_pose
                axes = (msg.X_axis, msg.Y_axis, msg.Z_axis, msg.RX_axis, msg.RY_axis, msg.RZ_axis)
                # The CAN thread can update this shared SDK object during the copy.
                if stamp != self._pose_stamp(frame):
                    stamp = None
            # Scaling a boolean would turn invalid feedback into a valid-looking angle.
            if any(isinstance(value, (bool, np.bool_)) for value in axes):
                raise ValueError("boolean in end-pose feedback")
            return PiperPose(*(value / _FACTOR for value in axes)), stamp
        except Exception as exc:  # noqa: BLE001 - CAN read may fail; return None
            logger.warning("[Piper] GetArmEndPoseMsgs failed: %s", exc)
            return None, None

    def _read_angles(self) -> PiperJointAngles | None:
        """Thread-safe read of joint angles from CAN; returns None on failure."""
        try:
            with self._lock:
                js = self._arm.GetArmJointMsgs().joint_state
            return PiperJointAngles(
                j1=js.joint_1 / _FACTOR,
                j2=js.joint_2 / _FACTOR,
                j3=js.joint_3 / _FACTOR,
                j4=js.joint_4 / _FACTOR,
                j5=js.joint_5 / _FACTOR,
                j6=js.joint_6 / _FACTOR,
            )
        except Exception as exc:  # noqa: BLE001 - CAN read may fail; return None
            logger.warning("[Piper] GetArmJointMsgs failed: %s", exc)
            return None

    def _validate_flange_target(self, pose: FlangePose) -> None:
        """Check a complete target: TIP floor, both XY positions, FLANGE ceiling."""
        for name, value in zip(("x", "y", "z", "rx", "ry", "rz"), pose.as_tuple(), strict=True):
            if not math.isfinite(value):
                raise SafetyViolationError(f"[Piper] non-finite FLANGE {name}={value}")
        offset = tip_offset_in_base(pose.rx_deg, pose.ry_deg, pose.rz_deg, self.tool_offset_mm)
        tx, ty, tz = pose.x_mm + offset[0], pose.y_mm + offset[1], pose.z_mm + offset[2]
        floor = self.tip_z_floor(tx, ty, pose.rx_deg, pose.ry_deg, pose.rz_deg)
        if tz < floor - _GEOMETRY_EPS_MM:
            raise SafetyViolationError(
                f"[Piper] TIP z={tz:.6f}mm below TIP floor={floor:.6f}mm at ({tx:.1f}, {ty:.1f}) "
                f"(z_min_safe={self.z_min_safe:.6f}mm, FLANGE z={pose.z_mm:.6f}mm, "
                f"target RPY=({pose.rx_deg:.6f}, {pose.ry_deg:.6f}, {pose.rz_deg:.6f}))"
            )
        x_min, x_max, y_min, y_max, z_max = self._xy_box
        for frame, x, y in (("FLANGE", pose.x_mm, pose.y_mm), ("TIP", tx, ty)):
            for axis, value, lo, hi in (("x", x, x_min, x_max), ("y", y, y_min, y_max)):
                if _out_of_bounds(value, lo, hi):
                    raise SafetyViolationError(f"[Piper] {frame} {axis}={value:.6f}mm out of bounds [{lo}, {hi}]")
        if z_max is not None and pose.z_mm > z_max + _GEOMETRY_EPS_MM:
            raise SafetyViolationError(f"[Piper] FLANGE z={pose.z_mm:.6f}mm above z_max={z_max}mm")

    def _prepare_flange_command(self, pose: FlangePose) -> tuple[int, int, int, int, int, int]:
        """Reject unsafe requests and validate the actual SDK-quantized target.

        Angles are wrapped into the firmware's (-180, 180] (see ``_wrap_angle``). Z rounds
        upward when needed at the TIP floor, using the quantized RPY. This only compensates
        command resolution; an unsafe original request is rejected first, and any resulting
        workspace violation is rejected.
        """
        self._validate_flange_target(pose)
        x, y, z, rx, ry, rz = (round(value * _FACTOR) for value in pose.as_tuple())
        rx, ry, rz = _wrap_angle(rx), _wrap_angle(ry), _wrap_angle(rz)
        rx_deg, ry_deg, rz_deg = rx / _FACTOR, ry / _FACTOR, rz / _FACTOR
        offset = tip_offset_in_base(rx_deg, ry_deg, rz_deg, self.tool_offset_mm)
        tip_x, tip_y = x / _FACTOR + float(offset[0]), y / _FACTOR + float(offset[1])
        floor = self.tip_z_floor(tip_x, tip_y, rx_deg, ry_deg, rz_deg)
        z = max(z, math.ceil((floor - float(offset[2])) * _FACTOR))
        command = (x, y, z, rx, ry, rz)
        self._validate_flange_target(FlangePose(*(value / _FACTOR for value in command)))
        return command

    def _wait_pose_reached(
        self,
        target: tuple[float, float, float, float, float, float],
        timeout_s: float,
        *,
        label: str = "motion",
        poll_s: float = 0.05,
        settle_polls: int = 3,
    ) -> MotionSample | None:
        """Poll the end pose until within tolerance of ``target`` and settled.

        Fast-aborts an UNREACHABLE target: if the arm hasn't started moving and
        the controller reports motion_status=REACH_TARGET_POS_FAILED for longer
        than ``unreachable_grace_s``, raise immediately instead of polling for
        the full ``timeout_s`` (the firmware silently refuses out-of-envelope
        EndPose targets — the arm just doesn't move).
        """
        tx, ty, tz, trx, try_, trz = target
        start, latest_stamp = self._read_pose_frame()
        sx, sy, sz = (start.x, start.y, start.z) if start is not None else (None, None, None)
        # Is the target a non-trivial distance from where we start? If so, a
        # reachable command will visibly move the arm within a second or two;
        # if the arm never moves, the firmware silently refused it (unreachable
        # / out of envelope). motion_status is NOT a reliable signal here — the
        # controller often keeps the prior REACH_TARGET_POS_SUCCESSFULLY flag —
        # so we key the fast-abort on "the pose never changed".
        # sx/sy/sz come from one tuple; the `sx is not None` short-circuit
        # guards them, but mypy can't track same-source narrowing, so the
        # operator error below is suppressed.
        start_far = (
            sx is not None
            and math.sqrt(
                (tx - sx) ** 2 + (ty - sy) ** 2 + (tz - sz) ** 2  # type: ignore[operator]
            )
            > self._reach_tol_mm + 5.0
        )
        t0 = time.time()
        in_tol_count = 0
        fresh_count = 0
        moved = False
        while True:
            p, stamp = self._read_pose_frame()
            advanced = stamp is not None and latest_stamp is not None and stamp > latest_stamp
            if stamp is not None and (latest_stamp is None or stamp > latest_stamp):
                latest_stamp = stamp
            if p is None or not all(math.isfinite(value) for value in p.as_tuple()):
                in_tol_count = fresh_count = 0
            else:
                pos_err = math.sqrt((p.x - tx) ** 2 + (p.y - ty) ** 2 + (p.z - tz) ** 2)
                rot_err = max(
                    abs(_ang_diff_deg(p.rx, trx)),
                    abs(_ang_diff_deg(p.ry, try_)),
                    abs(_ang_diff_deg(p.rz, trz)),
                )
                if pos_err <= self._reach_tol_mm and rot_err <= self._reach_tol_deg:
                    in_tol_count += 1
                    fresh_count = fresh_count + 1 if advanced else 0
                    if in_tol_count >= settle_polls:
                        # Preserve legacy blocking completion without extra polls. Only a
                        # sequence advancing past the post-command baseline earns a receipt.
                        if fresh_count >= settle_polls:
                            return MotionSample(flange=p, goal_reached=True, dispatched=True)
                        return None
                else:
                    in_tol_count = fresh_count = 0
                if not moved and sx is not None:
                    # sx/sy/sz guarded by the `sx is not None` check above
                    # (same-source tuple); mypy can't track it — see line ~630.
                    if math.sqrt((p.x - sx) ** 2 + (p.y - sy) ** 2 + (p.z - sz) ** 2) > 3.0:  # type: ignore[operator]
                        moved = True
            elapsed = time.time() - t0
            # PRIMARY unreachable signal: the firmware sets Arm Status =
            # TARGET_POS_EXCEEDS_LIMIT when the commanded EndPose is out of the
            # reachable envelope. (motion_status is NOT reliable — it keeps the
            # prior REACH_TARGET_POS_SUCCESSFULLY flag.) Give the command ~0.5s
            # to register the new target before trusting the flag.
            if elapsed > 0.5 and self._target_exceeds_limit():
                last = p.as_tuple() if p is not None else None
                raise RuntimeError(
                    f"[Piper] {label} target OUT OF REACH — Arm Status="
                    f"TARGET_POS_EXCEEDS_LIMIT after {elapsed:.1f}s "
                    f"(target={tuple(round(v, 1) for v in target)}, last={last}). "
                    "Aborted; arm held in place."
                )
            # Backstop: a far target the arm never started executing.
            if start_far and (not moved) and elapsed > self._unreachable_grace_s:
                last = p.as_tuple() if p is not None else None
                raise RuntimeError(
                    f"[Piper] {label} not executing — arm did not move from start after "
                    f"{elapsed:.1f}s; target likely UNREACHABLE / out of envelope "
                    f"(target={tuple(round(v, 1) for v in target)}, last={last}). "
                    "Aborted; arm held in place."
                )
            if timeout_s and elapsed > timeout_s:
                last = p.as_tuple() if p is not None else None
                raise RuntimeError(
                    f"[Piper] {label} did not reach target within {timeout_s:.1f}s "
                    f"(target={tuple(round(v, 1) for v in target)}, last={last})"
                )
            time.sleep(poll_s)

    def _target_exceeds_limit(self) -> bool:
        """True when the firmware flags the commanded EndPose as out of reach.

        The reliable "unreachable" signal is ``Arm Status`` (arm_status field) ==
        ``TARGET_POS_EXCEEDS_LIMIT(0x4)`` — NOT ``motion_status`` (which keeps the
        prior REACH_TARGET_POS_SUCCESSFULLY flag and is misleading here).
        """
        try:
            return "EXCEEDS_LIMIT" in str(self._arm.GetArmStatus().arm_status.arm_status)
        except Exception:  # noqa: BLE001 - status read best-effort; assume not exceeded
            return False

    def _wait_joints_reached(
        self,
        target_q: list[float],
        timeout_s: float,
        *,
        poll_s: float = 0.05,
        settle_polls: int = 3,
        tol_deg: float = 1.0,
    ) -> None:
        t0 = time.time()
        in_tol_count = 0
        while True:
            a = self._read_angles()
            if a is not None:
                err = max(abs(_ang_diff_deg(c, t)) for c, t in zip(a.as_tuple(), target_q, strict=True))
                if err <= tol_deg:
                    in_tol_count += 1
                    if in_tol_count >= settle_polls:
                        return
                else:
                    in_tol_count = 0
            if timeout_s and (time.time() - t0) > timeout_s:
                raise RuntimeError(
                    f"[Piper] JointCtrl did not reach target within {timeout_s:.1f}s "
                    f"(target={[round(v, 1) for v in target_q]})"
                )
            time.sleep(poll_s)
