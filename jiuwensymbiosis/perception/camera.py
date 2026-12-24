# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Intel RealSense camera wrapper — robot-agnostic.

Encapsulates one ``pyrealsense2`` pipeline + color/depth stream alignment +
the 3x3 intrinsics matrix needed by ``utils.geometry``.

Lazy import of ``pyrealsense2`` — if the package isn't installed, ``start()``
logs a warning and returns False, and ``grab_frames()`` returns None.

Construction never raises. Ordinary start failures (missing package, device
not found, pipeline start error) yield ``grab_frames() -> None``. If the SDK
cannot confirm rollback, ``start()`` raises ``HardwareCleanupError`` and keeps
the pipeline handle so its owner can retry cleanup.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from jiuwensymbiosis.agent.lifecycle import HardwareCleanupError

logger = logging.getLogger(__name__)

# Maximum wait for one frame from the configured device.
FRAME_TIMEOUT_MS = 2000

# Start-up warm-up: at least this many frames (the historical fixed warm-up), then until the depth
# fill rate rises by no more than _SETTLE_EPS over _SETTLE_WINDOW_S, for at most _SETTLE_MAX_S.
_SETTLE_MIN_FRAMES = 10
_SETTLE_WINDOW_S = 0.5
_SETTLE_EPS = 0.01
_SETTLE_MAX_S = 5.0


def _depth_fill_rate(frames: Any) -> float | None:
    """Fraction of depth pixels with a measurement, or None when the frameset carries no depth."""
    if frames is None:
        return None
    try:
        depth = frames.get_depth_frame()
        data = np.asanyarray(depth.get_data()) if depth else None
    except Exception as exc:
        logger.debug("depth fill rate unreadable: %s", exc)
        return None
    return float((data > 0).mean()) if data is not None and data.size else None


def _depth_settled(fills: list[tuple[float, float]], now: float) -> bool:
    """Whether the best fill rate of the last window is no longer above the best before it.

    True for a stream that delivered no depth at all, which keeps the fixed warm-up.
    """
    if not fills:
        return True
    recent = [fill for t, fill in fills if t >= now - _SETTLE_WINDOW_S]
    earlier = [fill for t, fill in fills if t < now - _SETTLE_WINDOW_S]
    return bool(recent and earlier) and max(recent) - max(earlier) <= _SETTLE_EPS


class RealSenseCamera:
    """One RealSense device, configured for color + depth at a given resolution.

    Lifecycle:
      * ``__init__`` only stores config.
      * ``start()`` opens the pipeline. Idempotent.
      * ``stop()`` releases it. Idempotent.
      * ``grab_frames()`` returns ``None`` until ``start()`` succeeds, then
        ``(rgb_uint8, depth_m_float32)`` per call (or ``None`` on a transient
        frame-grab error).

    The ``log_prefix`` constructor arg controls the log-line tag so adapters
    can keep their historical user-visible prefix unchanged.
    """

    def __init__(
        self,
        serial: str,
        resolution: tuple[int, int] = (640, 480),
        fps: int = 30,
        *,
        log_prefix: str = "[RealSense]",
    ) -> None:
        self.serial = serial
        self.resolution = tuple(resolution)
        self.fps = int(fps)
        self._log_prefix = log_prefix

        self._pipeline = None  # pyrealsense2.pipeline once started
        self._align = None  # pyrealsense2.align(rs.stream.color)
        self._depth_scale: float = 1.0
        self._intrinsics: np.ndarray | None = None

    # ----------------------------------------------------------------- state
    @property
    def is_running(self) -> bool:
        """True once ``start()`` has opened the pipeline."""
        return self._pipeline is not None

    @property
    def depth_scale(self) -> float:
        """Meters per raw depth unit. Set after ``start()`` succeeds; 1.0 before."""
        return self._depth_scale

    @property
    def intrinsics(self) -> np.ndarray | None:
        """3x3 K matrix. None until ``start()`` succeeds."""
        return self._intrinsics

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> bool:
        """Open the camera pipeline.

        Idempotent. Returns True on success, False on ordinary startup failure
        (with a warning logged). Raises ``HardwareCleanupError`` only when an
        unsuccessful startup cannot be rolled back.
        """
        if self._pipeline is not None:
            return True
        try:
            import pyrealsense2 as rs
        except ImportError:
            logger.warning(
                "%s pyrealsense2 not installed — skipping camera.",
                self._log_prefix,
            )
            return False
        try:
            pipeline = rs.pipeline()
            # Keep the handle as soon as it exists. ``pipeline.start`` and the
            # metadata queries below can fail after the SDK has opened the
            # device, and the exception path must still be able to stop it.
            self._pipeline = pipeline
            config = rs.config()
            config.enable_device(self.serial)
            config.enable_stream(
                rs.stream.color,
                self.resolution[0],
                self.resolution[1],
                rs.format.bgr8,
                self.fps,
            )
            config.enable_stream(
                rs.stream.depth,
                self.resolution[0],
                self.resolution[1],
                rs.format.z16,
                self.fps,
            )
            profile = pipeline.start(config)
            self._align = rs.align(rs.stream.color)
            self._depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
            color_intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self._intrinsics = np.array(
                [
                    [color_intr.fx, 0.0, color_intr.ppx],
                    [0.0, color_intr.fy, color_intr.ppy],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            self._warm_up(pipeline)
            logger.info(
                "%s Camera SN=%s ready (%dx%d@%d). K=[fx=%.1f, fy=%.1f, ppx=%.1f, ppy=%.1f], depth_scale=%.5fm/unit.",
                self._log_prefix,
                self.serial,
                self.resolution[0],
                self.resolution[1],
                self.fps,
                color_intr.fx,
                color_intr.fy,
                color_intr.ppx,
                color_intr.ppy,
                self._depth_scale,
            )
            return True
        except BaseException as e:  # noqa: BLE001 - rollback even on interruption
            cleanup_errors = []
            if self._pipeline is not None:
                try:
                    self._pipeline.stop()
                except BaseException as cleanup_exc:  # noqa: BLE001 - retain an unclosed handle for retry
                    cleanup_errors.append(cleanup_exc)
                else:
                    self._pipeline = None
                    self._align = None
                    self._intrinsics = None
            if cleanup_errors:
                raise HardwareCleanupError("RealSenseCamera.start", e, cleanup_errors) from e
            if not isinstance(e, Exception):
                raise
            logger.warning(
                "%s Camera init failed (%s); continuing without camera.",
                self._log_prefix,
                e,
            )
            return False

    def _warm_up(self, pipeline: Any) -> None:
        """Read frames until the depth fill rate stops rising, at most ``_SETTLE_MAX_S``.

        Depth keeps filling in for a while after the stream starts, recessed and dark surfaces
        last: on the Piper wrist camera an open box's floor went from 26 % to 83 % valid over
        ~1.5 s, and a measurement inside that window read the box's walls instead of its floor.
        So warm-up ends on a measurement rather than after a fixed frame count.
        """
        t0 = time.monotonic()
        fills: list[tuple[float, float]] = []
        count = 0
        while True:
            count += 1
            try:
                frames = pipeline.wait_for_frames(timeout_ms=FRAME_TIMEOUT_MS)
            except Exception as exc:
                # Transient timeouts are expected while the sensor warms up.
                logger.debug("%s warm-up frame grab failed (ignored): %s", self._log_prefix, exc)
                frames = None
            now = time.monotonic()
            fill = _depth_fill_rate(frames)
            if fill is not None:
                fills.append((now, fill))
            if count >= _SETTLE_MIN_FRAMES and _depth_settled(fills, now):
                if fills:
                    valid = 100.0 * fills[-1][1]
                    logger.info("%s depth settled after %.2fs (%.0f%% valid)", self._log_prefix, now - t0, valid)
                return
            if now - t0 > _SETTLE_MAX_S:
                state = "still filling in" if fills else "not arrived yet"
                logger.warning("%s depth %s after %.1fs; continuing", self._log_prefix, state, _SETTLE_MAX_S)
                return

    def stop(self) -> None:
        """Stop the pipeline. Safe to call multiple times or when never started."""
        if self._pipeline is None:
            return
        # Do not drop the only SDK handle until stop confirms success. Callers
        # retain this camera object on error so a later disconnect can retry.
        self._pipeline.stop()
        self._pipeline = None
        self._align = None
        self._intrinsics = None
        self._depth_scale = 1.0

    # -------------------------------------------------------------- frame grab
    def grab_frames(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Grab one aligned (rgb, depth_m) pair. depth in meters as float32.

        Returns None if the camera isn't running or the read failed.
        """
        if self._pipeline is None:
            return None
        try:
            frames = self._pipeline.wait_for_frames(timeout_ms=FRAME_TIMEOUT_MS)
            if self._align is not None:
                frames = self._align.process(frames)
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            if not color or not depth:
                return None
            bgr = np.asanyarray(color.get_data())
            rgb = bgr[:, :, ::-1].copy()
            depth_raw = np.asanyarray(depth.get_data())
            depth_m = depth_raw.astype(np.float32) * float(self._depth_scale)
            return rgb, depth_m
        except Exception as e:  # noqa: BLE001
            logger.warning("%s grab_frames error: %s", self._log_prefix, e)
            return None
