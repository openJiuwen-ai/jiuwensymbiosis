# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""``PiperApi`` — 6-DoF AgileX Piper + parallel gripper + open-vocab vision.

Design notes:
  * Agent-facing tool surface keeps the 4-DoF view (``goto_xyzr(x, y, z, r)``)
    where ``r`` becomes ``rz`` and ``rx, ry`` default to "tool pointing down".
    top-down pick prompts reuse the existing tool shape verbatim.
  * ``goto_xyzr`` uses the calibrated tilt; this API does not implement ``goto_pose``.
  * Parallel gripper (``open_gripper`` / ``close_gripper``) drives the piper
    ``GripperCtrl``: opening honours ``width_mm`` only while the hand is known empty; closing
    is a speed-limited ramp down to 0 whose hold the configured effort limit bounds; its grasp
    evidence is the measured opening and effort.
  * Vision: open-vocabulary detection (GroundingDINO + SAM2) on the wrist
    RealSense + 6-DoF eye-in-hand reprojection
    ``tf_base_cam = tf_base_flange(GetArmEndPose) @ tf_flange_cam``.

``_TOOL_DOWN_RX/RY`` defines the calibrated downward tilt in Euler degrees.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

if TYPE_CHECKING:
    from jiuwensymbiosis.adapters.piper.arm_model import PiperArmModel
    from jiuwensymbiosis.env.protocol import PiperFullDriver

from jiuwensymbiosis.adapters.piper.config import HELD_MIN_WIDTH_MM
from jiuwensymbiosis.adapters.piper.env import PiperEnv
from jiuwensymbiosis.adapters.piper.geometry import (
    FlangePose,
    flange_pose_to_tip,
    pixel_and_depth_to_base_xyz,
    resolve_yaw,
    tip_offset_in_base,
)
from jiuwensymbiosis.agent.cancel import RunCancelled
from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.actions import (
    ANALYZE_SCENE,
    CLOSE_GRIPPER,
    GET_GRASP_INFO_SIMPLE,
    GET_HOME_POSE,
    GET_IMAGE,
    GET_POSE,
    GOTO_XYZR,
    MOVE_DIRECTION,
    MOVE_JOINT,
    OPEN_GRIPPER,
    PIXEL_TO_BASE_XYZ,
    implements,
)
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.contracts import GraspFailure, GraspResult, MotionResult, MoveDirectionResult
from jiuwensymbiosis.errors import InferenceServiceError
from jiuwensymbiosis.perception.config import DetectorConfig
from jiuwensymbiosis.perception.detector_client import (
    check_detection_completion,
    create_detector_client,
    init_detector,
    segment_image,
)
from jiuwensymbiosis.perception.inventory import (
    RegionHint,
    associate_regions,
    box_bounds,
    coarse_position,
    detector_caption,
)
from jiuwensymbiosis.perception.object_geometry import object_geometry_from_mask
from jiuwensymbiosis.perception.vision import (
    apply_xy_correction,
    detect_and_centroid,
    dump_grasp_debug,
    nearest_object_depth,
)

logger = logging.getLogger(__name__)

# piper 的"工具竖直朝下"(ry=0)在工作区高处不可达、且够不到桌面物体顶面；
# 真机标定(2026-06-08)：略倾 ry≈30 才能在抓取高度可达。tip↔flange 因此带水平分量。
_TOOL_DOWN_RX = 180.0
_TOOL_DOWN_RY = 30.0


class PiperApi(BaseRobotApi):
    """6-DoF AgileX Piper + parallel gripper + open-vocab wrist vision.

    Every action this body offers is declared below, so this file IS the capability
    list. The ones whose implementation is the generic Env delegation forward to
    ``api.defaults``; the rest are Piper geometry (tilted tool, tip↔flange offset)
    or Piper vision (wrist eye-in-hand calibration).
    """

    # Grasp evidence is measured: ``close_gripper`` reports ``contact`` from the opening and the
    # effort the SDK's gripper feedback gives once the close has settled, and leaves it out when
    # they do not tell, which fails closed (grasp-evidence section of the adapter reference).
    env: PiperEnv

    # Marker capabilities: real things this body can do that no ACTION advertises, so the
    # class attr is the only way to declare them (see BaseRobotApi.capabilities). Leaving one
    # out is not cosmetic — the agent gates on ``api.capabilities & env.capabilities``, so an
    # ability the hardware has and the api forgets to claim is silently switched off.
    #   motion.servo  — servo_to_tip streams non-blocking tip targets, which is what lets the
    #                   fast path FOLLOW a target that keeps moving instead of aiming once.
    #   vision.depth   — the wrist camera returns aligned depth.
    capability = {"motion.servo", "vision.depth"}

    def __init__(
        self,
        env: PiperEnv,
        *,
        detector_service_url: str | None = "http://127.0.0.1:8114",
        detector_client: Any = None,
        default_object_name: str = "object",
        z_correction_mm: float = 0.0,
        grasp_z_offset_mm: float = -25.0,
        place_z_offset_mm: float = 75.0,
    ) -> None:
        """Initialize PiperApi with env, detector service URL, and grasp geometry constants."""
        super().__init__(env)
        self._detector_service_url = detector_service_url
        self._seg_fn: Callable[..., list[dict[str, Any]]] | None = detector_client
        self._default_object = default_object_name
        # Constant base-frame Z correction added to detections (see PiperConfig).
        self._z_correction_mm = float(z_correction_mm)
        # Offset from the detected TOP to the deterministic grasp point (see PiperConfig).
        self._grasp_z_offset_mm = float(grasp_z_offset_mm)
        # Stack place offset above a target's top (see PiperConfig).
        self._place_z_offset_mm = float(place_z_offset_mm)
        # The reach judge's arm model, built on first use; the error when it could not be.
        self._arm_model: PiperArmModel | None = None
        self._arm_model_error: str | None = None

    # ============================================================  Motion
    # ``home`` comes from BaseRobotApi — every body owes a safe posture.

    @implements(MOVE_DIRECTION)
    def move_direction(self, direction: str, distance_mm: float) -> MoveDirectionResult:
        return defaults.move_direction(self, direction, distance_mm, flange_to_tip=self.flange_to_tip)

    @implements(GET_POSE)
    def get_pose(self) -> dict:
        """Read the TIP position using the live flange orientation (mm/deg)."""
        return self.flange_to_tip(self.env.get_flange_pose())

    def flange_to_tip(self, p: Any) -> dict[str, float]:
        """Convert a vendor flange pose to the public TIP pose (mm/deg)."""
        return flange_pose_to_tip(p, self.env.tool_offset_mm)

    @implements(GET_HOME_POSE)
    def get_home_pose(self) -> dict:
        """Return the TIP pose at the driver's configured physical home target."""
        home = self.env.home_pose
        if home is None:
            raise RuntimeError(
                "PiperApi.get_home_pose: env not connected. Call session.connect() / use `with session:`."
            )
        pose = self.flange_to_tip(home)
        pose["r"] = pose["rz"]
        return pose

    @implements(GOTO_XYZR)
    def goto_xyzr(
        self,
        x: float,
        y: float,
        z: float,
        r: float | None = None,
        orientation_policy: Literal["top_down"] = "top_down",
    ) -> MotionResult | None:
        """Move the TIP to ``(x, y, z[, r])`` mm/deg, base frame, tool pointing down.

        ``top_down`` is the only policy this body offers, and the ``Literal`` says so, so a
        planner reads the restriction off the tool schema instead of discovering it in motion.
        Note what "down" means HERE: ``_TOOL_DOWN_RY = 30``, because real-machine calibration
        found vertical unreachable at grasp height. The label is shared; the number is the
        body's.

        The tool extension is rotated by the commanded orientation, including yaw, before
        converting the TIP target to a flange target.
        """
        if orientation_policy != "top_down":
            raise ValueError(
                f"PiperApi.goto_xyzr: this body only offers orientation_policy='top_down', got {orientation_policy!r}."
            )
        r = self._command_yaw(r)
        flange = self._tip_to_flange(x, y, z, r)
        logger.info(
            "[PiperApi] goto_xyzr TIP=(%.2f, %.2f, %.2f, rz=%.2f) -> flange=(%.2f, %.2f, %.2f, ry=%.1f)",
            x,
            y,
            z,
            r,
            flange.x_mm,
            flange.y_mm,
            flange.z_mm,
            _TOOL_DOWN_RY,
        )
        return defaults.motion_receipt(self, self.env.move_to_flange(flange))

    def _command_yaw(self, r: float | None) -> float:
        if r is not None:
            return float(r)
        return defaults.pose_value(defaults.read_flange_pose(self.env), "rz")

    def _tip_to_flange(
        self, x: float, y: float, z: float, r: float, *, rx: float = _TOOL_DOWN_RX, ry: float = _TOOL_DOWN_RY
    ) -> FlangePose:
        offset = tip_offset_in_base(rx, ry, r, self.env.tool_offset_mm)
        return FlangePose(
            float(x - offset[0]),
            float(y - offset[1]),
            float(z - offset[2]),
            rx,
            ry,
            r,
        )

    def servo_to_tip(self, pose: Mapping[str, Any]) -> None:
        """NON-BLOCKING servo command toward a TIP-frame pose (real-time loop).

        Mirrors ``goto_xyzr``'s tip→flange conversion (tilted tool ``ry``, tool
        offset) but issues the command via the env's non-blocking
        ``servo_to_flange`` instead of the blocking ``move_to_flange``. The
        real-time ``ServoController`` calls this each tick; ``get_pose`` (also
        TIP frame) is its matching pose reader, so the loop stays frame-
        consistent. ``pose`` keys: ``x/y/z`` (mm) plus optional ``rx/ry`` and ``r``/``rz`` (deg).
        Omitted roll and pitch use the calibrated tool-down defaults.
        A non-None ``rz`` takes precedence over ``r``; when both are missing
        or None, preserve the live flange yaw. XYZ is required; missing or
        None coordinates are rejected before readback or dispatch.
        """
        flange = self._servo_flange_target(pose)
        self.env.servo_to_flange(
            {
                "x": flange.x_mm,
                "y": flange.y_mm,
                "z": flange.z_mm,
                "rx": flange.rx_deg,
                "ry": flange.ry_deg,
                "rz": flange.rz_deg,
            }
        )

    def _servo_flange_target(self, pose: Mapping[str, Any]) -> FlangePose:
        if not isinstance(pose, Mapping):
            raise TypeError("Piper TIP pose must be a mapping with x/y/z fields.")
        missing = [key for key in ("x", "y", "z") if pose.get(key) is None]
        if missing:
            raise TypeError(f"Piper TIP pose missing required fields: {', '.join(missing)}.")
        x = float(pose["x"])
        y = float(pose["y"])
        z = float(pose["z"])
        r = self._command_yaw(resolve_yaw(pose))
        rx, ry = pose.get("rx"), pose.get("ry")
        return self._tip_to_flange(
            x,
            y,
            z,
            r,
            rx=_TOOL_DOWN_RX if rx is None else float(rx),
            ry=_TOOL_DOWN_RY if ry is None else float(ry),
        )

    # No flange-frame read/write here. "Where the flange is" depends on how long this
    # robot's tool happens to be, so it was never an action — task code wants the TIP
    # (get_pose / goto_xyzr). Bring-up, calibration and tool changes, where
    # the flange IS the thing you mean, go through the Env verbs directly:
    # ``env.get_flange_pose()`` / ``env.move_to_flange(FlangePose(...))``. Those skip
    # SafetyRail; the driver checks the target TIP height and TIP/FLANGE workspace
    # using the full commanded orientation, including for calibration moves.

    # ============================================================  Joint
    @implements(MOVE_JOINT)
    def move_joint(self, targets: dict[str, float]) -> Any:
        return defaults.move_joint(self, targets)

    # ============================================================  Gripper
    # The width is honoured while the hand is known empty (fingers opened no wider than a grasp
    # needs keep off its neighbours); force_n is accepted for contract parity: the hold force is
    # bounded by the configured gripper_effort, and closing is a speed-limited ramp down to 0.
    @implements(OPEN_GRIPPER)
    def open_gripper(self, width_mm: float | None = None) -> dict:
        """Open fully, or to ``width_mm`` while the hand is known empty.

        Whether the hand holds something is the driver's (``PiperEnv.holding_payload``): it is known
        empty once a close found nothing or a full open to ``gripper_open_mm`` settled, a partial
        open that settles keeps it so, and any other gripper command makes it unknown. A width is
        honoured only while it is known empty and the measured opening is known, and only a finite
        width above ``HELD_MIN_WIDTH_MM``; the measured opening and the command in force are lower
        bounds, so the fingers never close. While something is held, or that is unknown,
        it opens fully: how wide the close pressed it in, and so how far it springs back, is not
        measured. ``settled`` says whether a fresh reading showed the fingers at the width; an open
        that did not settle (stopped short, or no feedback) leaves what is held unknown and says
        so with ``holding_payload`` None. A settled one says ``holding_payload`` False once the
        driver took the hand to be empty, and None when it could not: fingers already standing
        wider than ``gripper_open_mm`` are not narrowed, so a full open settles where they stood,
        on whatever they hold. An open another gripper command or a cancelled run takes over before
        it settles fails (``ok`` False, ``state`` unknown) and leaves what is held unknown.
        """
        width = _partial_opening(
            width_mm, self.env.holding_payload, self.env.gripper_width_mm(), self.env.gripper_command_mm()
        )
        if width is None:
            if width_mm is not None:
                logger.warning("[PiperApi] open_gripper(width_mm=%r): width not honoured, opening fully", width_mm)
            stood = self.env.open_gripper()
        else:
            stood = self.env.set_gripper_width(width)
        if stood is False:
            # Another gripper command (or a cancelled run) took over: the fingers went where that
            # one sent them, so whether anything is still held is unknown.
            return _superseded()
        return {
            "ok": True,
            "state": "open",
            "settled": bool(stood),
            "holding_payload": False if stood and self.env.holding_payload is False else None,
            "width_mm": self.env.gripper_width_mm(),
        }

    @implements(CLOSE_GRIPPER)
    def close_gripper(self, force_n: float | None = None) -> dict:
        """Close with the driver's speed-limited ramp to 0; ``contact`` when its still reading tells.

        The opening and the effort of the first reading that shows the fingers still after the
        close must agree: ``contact`` is True for fingers standing apart (wider than
        ``HELD_MIN_WIDTH_MM``; closed on nothing they stop at 0-0.9 mm) that press with at least
        half the effort they can show (``gripper_effort``, at most the reading's ceiling), and False
        for fingers closed below it that do not. Anything else (fingers stalled apart without
        pressing, pressing while closed, no effort reading, no still reading at all) is unknown:
        the command ran (``ok`` True), but ``contact`` is left out, ``width_mm`` and
        ``holding_payload`` are None and ``reason`` says so, so the grasp counts as unconfirmed. A
        close another gripper command or a cancelled run took over before it ended fails like such
        an open (``ok`` False, ``state`` unknown).
        """
        del force_n
        measured = self.env.close_gripper()
        if measured is None:
            return _superseded()
        width, holds = measured
        if holds is None:
            return {
                "ok": True,
                "state": "closed",
                "width_mm": None,
                "holding_payload": None,
                "reason": "unknown whether anything is held: no reading after the close tells",
            }
        return {"ok": True, "state": "closed", "width_mm": width, "contact": holds}

    # ============================================================  Vision
    @implements(PIXEL_TO_BASE_XYZ)
    def pixel_to_base_xyz(self, u: float, v: float, depth_m: float) -> dict:
        ll = self._ll()
        if ll.tf_flange_cam is None:
            raise RuntimeError("pixel_to_base_xyz needs a loaded calibration (set calib_path in YAML).")
        calib = ll.calibration
        intrinsics = calib.get("intrinsics") if calib is not None else None
        if intrinsics is None:
            intrinsics = ll.intrinsics
        if intrinsics is None:
            raise RuntimeError("camera intrinsics unavailable (no calibration, no live camera)")
        p = self.env.get_flange_pose()
        flange_pose = FlangePose(p.x, p.y, p.z, p.rx, p.ry, p.rz)
        xyz = pixel_and_depth_to_base_xyz((u, v), depth_m, flange_pose, ll.tf_flange_cam, intrinsics)
        if calib is not None:
            xyz, _desc = apply_xy_correction(
                np.asarray(xyz, dtype=np.float64),
                xy_transform=calib.get("xy_transform"),
                xy_correction_mm=calib.get("xy_correction_mm"),
            )
        return {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}

    @implements(GET_GRASP_INFO_SIMPLE)
    def get_grasp_info_simple(self, object_name: str) -> GraspResult | GraspFailure:
        """Return grasp and place coordinates for the yaw sampled during detection.

        Pass the returned ``tip_floor_yaw_deg`` as ``r`` in ``goto_xyzr`` when using these heights.
        """
        ll = self._ll()
        captured_monotonic_s = time.monotonic()
        frames = ll.grab_frames()
        if frames is None:
            return {"ok": False, "reason": "no_camera", "object": object_name}
        rgb, depth_img_m = frames

        tcp_at_grab = self.env.get_flange_pose()
        self._ensure_detector()
        det = detect_and_centroid(
            rgb=rgb,
            depth_img_m=depth_img_m,
            seg_fn=self._seg_fn,
            captured_monotonic_s=captured_monotonic_s,
            object_name=object_name,
            tcp_at_grab=_PoseShim(tcp_at_grab),
        )
        if not det.get("ok"):
            # detect_and_centroid returns plain dict; structurally a GraspFailure
            return det  # type: ignore[return-value]

        u, v, depth_m = det["u"], det["v"], det["depth_m"]
        best = det["best"]
        img_w, img_h = det["img_shape"]
        mask_h, mask_w = det["mask_shape"]

        if ll.tf_flange_cam is None:
            raise RuntimeError("get_grasp_info_simple needs a loaded calibration (set calib_path in YAML).")
        calib = ll.calibration
        intrinsics = calib.get("intrinsics") if calib is not None else None
        intrinsics_src = "calib"
        if intrinsics is None:
            intrinsics = ll.intrinsics
            intrinsics_src = "live"
        if intrinsics is None:
            raise RuntimeError("camera intrinsics unavailable (no calibration, no live camera)")

        tcp_at_proj = self.env.get_flange_pose()
        if tcp_at_proj.as_tuple() != tcp_at_grab.as_tuple():
            logger.warning(
                "[grasp-debug] flange pose moved between frame grab and projection! grab=%s proj=%s",
                tcp_at_grab.as_tuple(),
                tcp_at_proj.as_tuple(),
            )
        flange_pose = FlangePose(
            tcp_at_proj.x,
            tcp_at_proj.y,
            tcp_at_proj.z,
            tcp_at_proj.rx,
            tcp_at_proj.ry,
            tcp_at_proj.rz,
        )
        xy_transform = calib.get("xy_transform") if calib is not None else None
        xy_corr = calib.get("xy_correction_mm") if (calib is not None and xy_transform is None) else None
        xyz_raw, xyz_final, corr_desc = self._project_grasp_point(
            u,
            v,
            depth_m,
            flange_pose,
            ll.tf_flange_cam,
            intrinsics,
            xy_transform,
            xy_corr,
        )

        intrinsics_flat = np.asarray(intrinsics, dtype=float).reshape(-1)
        logger.debug(
            "[grasp-debug] K_src=%s flange_pose=(%.2f, %.2f, %.2f, %.2f, %.2f, %.2f) "
            "raw_xyz_mm=(%.2f, %.2f, %.2f) corr=%s final_xyz_mm=(%.2f, %.2f, %.2f)",
            intrinsics_src,
            *flange_pose.as_tuple(),
            float(xyz_raw[0]),
            float(xyz_raw[1]),
            float(xyz_raw[2]),
            corr_desc,
            float(xyz_final[0]),
            float(xyz_final[1]),
            float(xyz_final[2]),
        )

        try:
            dump_grasp_debug(
                rgb=rgb,
                object_name=object_name,
                best=best,
                u=u,
                v=v,
                depth_m=depth_m,
                tcp_grab=_PoseShim(tcp_at_grab),
                tcp_proj=_PoseShim(tcp_at_proj),
                xyz_raw=xyz_raw,
                xyz_final=xyz_final,
                xy_corr=xy_corr,
                xy_transform=xy_transform,
                intrinsics_src=intrinsics_src,
                intrinsics=intrinsics_flat.tolist(),
                img_shape=(img_w, img_h),
                mask_shape=(mask_w, mask_h),
                extra_info={
                    "flange_pose_6dof": list(flange_pose.as_tuple()),
                    "frame_model": "piper_eye_in_hand_tf_base_flange@tf_flange_cam",
                },
            )
        except Exception as exc:  # noqa: BLE001 - debug dump must never break a grasp
            logger.debug("[grasp-debug] dump failed: %s", exc)

        result = self._grasp_result(
            object_name,
            u,
            v,
            depth_m,
            float(best["score"]),
            xyz_final,
            orientation=(_TOOL_DOWN_RX, _TOOL_DOWN_RY, flange_pose.rz_deg),
        )
        check_detection_completion(self._seg_fn, captured_monotonic_s, invalidate=self.invalidate_sensing_cache)
        return result

    def _grasp_result(
        self,
        object_name: str,
        u: float,
        v: float,
        depth_m: float,
        score: float,
        xyz_final: np.ndarray,
        *,
        orientation: tuple[float, float, float],
    ) -> GraspResult:
        # Deterministic grasp + stack-place geometry, computed HERE (perception side)
        # so the agent never does z math:
        #   grasp_z = top + grasp_z_offset_mm  (descend HERE to grasp the body);
        #   place_z = top + place_z_offset_mm  (descend HERE to release a held object
        #             ON TOP of this object, so the held object's bottom rests on this top);
        #   both clamped to the TIP floor goto_xyzr's tool reaches at this XY. A raised place_z
        #   releases the held object higher than planned, so the result says from where.
        top_z = float(xyz_final[2])
        x_f, y_f = float(xyz_final[0]), float(xyz_final[1])
        roll_deg, pitch_deg, yaw_deg = orientation
        z_floor = self.env.tip_z_floor(x_f, y_f, roll_deg, pitch_deg, yaw_deg)
        grasp_z = top_z + self._grasp_z_offset_mm
        place_z = top_z + self._place_z_offset_mm
        place_z_below_floor = None
        if z_floor is not None:
            grasp_z = max(grasp_z, float(z_floor))
            if place_z < float(z_floor):
                place_z_below_floor, place_z = place_z, float(z_floor)
                logger.warning(
                    "[PiperApi] %s: place_z %.1f mm is below the TIP floor, raised to %.1f mm: "
                    "a held object is released %.1f mm higher than planned",
                    object_name,
                    place_z_below_floor,
                    place_z,
                    place_z - place_z_below_floor,
                )
        logger.info(
            "[PiperApi] %s: pos=(%.1f, %.1f, %.1f) grasp_z=%.1f place_z=%.1f score=%.2f",
            object_name,
            x_f,
            y_f,
            top_z,
            grasp_z,
            place_z,
            score,
        )
        result: GraspResult = {
            "ok": True,
            "object": object_name,
            "position": [x_f, y_f, top_z],
            "grasp_z": grasp_z,
            "grasp_position": [x_f, y_f, grasp_z],
            "place_z": place_z,
            "place_position": [x_f, y_f, place_z],
            "tip_floor_yaw_deg": yaw_deg,
            "score": score,
            "pixel_uv": [u, v],
            "depth_m": depth_m,
        }
        if place_z_below_floor is not None:
            result["place_z_clamped_from_mm"] = place_z_below_floor
        return result

    def read_startup_holding_payload(self) -> bool | None:
        """Read the startup payload state without moving the jaws."""
        read = getattr(self.env.low_level, "read_startup_holding_payload", None)
        return read() if callable(read) else None

    def locate_inventory(self, describe: Callable[[np.ndarray], Sequence[RegionHint]]) -> list[dict[str, Any]]:
        """Locate the describer's objects with segmentation and depth from one calibrated wrist frame."""
        ll = self._ll()
        self._ensure_detector()
        if self._seg_fn is None:
            raise InferenceServiceError("Detection is disabled; configure detector.mode", service="vision")
        captured = time.monotonic()
        frames = ll.grab_frames()
        if frames is None:
            raise InferenceServiceError("No wrist camera frame for inventory", service="vision")
        rgb, depth = frames
        flange = self.env.get_flange_pose()
        home = self.get_home_pose()
        hints = list(describe(rgb))
        if not hints:
            return []
        detections = segment_image(self._seg_fn, rgb, detector_caption(hints), captured_monotonic_s=captured)
        matched = associate_regions(hints, detections)
        height, width = rgb.shape[:2]
        records = []
        for hint in hints:
            box = hint["box"]
            record: dict[str, Any] = {
                "id": hint["id"],
                "name": hint["name"],
                "color": hint["color"],
                "image_position": hint["position"],
                "box": box,
                "source": "vlm_box",
                "ok": False,
                "reason": "no_detection",
            }
            match = matched.get(hint["id"])
            if match is not None:
                det = detections[match.detection_index]
                box = match.box
                record.update(
                    source="detector",
                    reason="no_valid_depth",
                    box=box,
                    image_position=coarse_position(box, width, height),
                )
                mask = np.asarray(det["mask"], dtype=bool)
                if mask.shape != depth.shape:
                    logger.warning("[PiperApi] inventory mask and depth have different frame dimensions")
                else:
                    ys, xs = mask.nonzero()
                    if xs.size:
                        u, v = float(np.median(xs)), float(np.median(ys))
                        depth_m = nearest_object_depth(mask, depth, u, v)
                        if depth_m is not None:
                            point, extent = self._inventory_geometry(ll, flange, mask, depth, (u, v, depth_m))
                            result = self._grasp_result(
                                hint["name"],
                                u,
                                v,
                                depth_m,
                                float(det["score"]),
                                point,
                                orientation=(home["rx"], home["ry"], home["rz"]),
                            )
                            record.pop("reason")
                            record.update(result)
                            if extent is not None:
                                record["extent_mm"] = extent
                box = box_bounds(box, det["box"])
            else:
                alternative = hint.get("alternate_box")
                if alternative is not None:
                    # The detector supplied no evidence for either coordinate convention.
                    record["box"] = None
                    if coarse_position(alternative, width, height) != record["image_position"]:
                        record["image_position"] = "unknown"
                    box = box_bounds(box, alternative)
            edge_distances = {
                "left": box[0],
                "top": box[1],
                "right": width - 1 - box[2],
                "bottom": height - 1 - box[3],
            }
            record["cut_edges"] = [edge for edge, distance in edge_distances.items() if distance <= 2]
            records.append(record)
        check_detection_completion(self._seg_fn, captured, invalidate=self.invalidate_sensing_cache)
        return records

    def _inventory_geometry(
        self, ll: PiperFullDriver, flange: Any, mask: np.ndarray, depth: np.ndarray, sample: tuple[float, float, float]
    ) -> tuple[np.ndarray, list[float] | None]:
        tf_flange_cam = ll.tf_flange_cam
        if tf_flange_cam is None:
            raise RuntimeError("locate_inventory needs a loaded calibration (set calib_path in YAML).")
        calib = ll.calibration or {}
        intrinsics = calib.get("intrinsics")
        if intrinsics is None:
            intrinsics = ll.intrinsics
        if intrinsics is None:
            raise RuntimeError("camera intrinsics unavailable (no calibration, no live camera)")
        xy_transform = calib.get("xy_transform")
        xy_corr = calib.get("xy_correction_mm") if xy_transform is None else None
        flange_pose = FlangePose(*flange.as_tuple())
        _, xyz, _ = self._project_grasp_point(
            *sample,
            flange_pose,
            tf_flange_cam,
            intrinsics,
            xy_transform,
            xy_corr,
        )
        tf_base_cam = flange_pose.to_tf_base_flange() @ tf_flange_cam
        geometry = object_geometry_from_mask(mask, depth, np.asarray(intrinsics), tf_base_cam)
        extent = [geometry.long_mm, geometry.short_mm, geometry.height_mm]
        if geometry.ok and min(extent[:2]) > 0 and all(math.isfinite(size) for size in extent):
            return xyz, extent
        return xyz, None

    def _project_grasp_point(
        self,
        u: float,
        v: float,
        depth_m: float,
        flange: FlangePose,
        tf_flange_cam: np.ndarray,
        intrinsics: np.ndarray,
        xy_transform: Any,
        xy_corr: Any,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        xyz_raw = pixel_and_depth_to_base_xyz((u, v), depth_m, flange, tf_flange_cam, intrinsics)
        xyz_final, desc = apply_xy_correction(xyz_raw, xy_transform=xy_transform, xy_correction_mm=xy_corr)
        if self._z_correction_mm:
            xyz_final = np.array(xyz_final, dtype=np.float64, copy=True)
            xyz_final[2] += self._z_correction_mm
            desc = f"{desc}+z{self._z_correction_mm:+.0f}"
        return xyz_raw, xyz_final, desc

    @implements(GET_IMAGE)
    def get_image(self):
        return defaults.get_image(self)

    @implements(ANALYZE_SCENE)
    def analyze_scene(self, object_name: str | None = None) -> dict:
        target = object_name or self._default_object
        captured_monotonic_s = time.monotonic()
        rgb = self.get_image()
        if rgb is None:
            return {"ok": False, "reason": "no_camera"}
        self._ensure_detector()
        if self._seg_fn is None:
            return {"ok": False, "reason": "detector_unavailable"}
        try:
            results = segment_image(
                self._seg_fn,
                rgb,
                target,
                captured_monotonic_s=captured_monotonic_s,
            )
        except RunCancelled:
            raise
        except InferenceServiceError as exc:
            self.invalidate_sensing_cache()
            return {"ok": False, "reason": "detector_unavailable", "error_code": exc.code}
        except Exception as exc:  # noqa: BLE001 - surface detector failure as ok=False
            return {"ok": False, "reason": str(exc)}
        scores = sorted((float(r.get("score", 0.0)) for r in results), reverse=True)
        # The shared action means "every instance", so list them. This body has no
        # per-instance depth, so an entry carries score + pixel only; a planner still
        # learns HOW MANY there are, which is what drives a multi-target loop.
        objects = [
            {"object": target, "score": float(r.get("score", 0.0)), "pixel_uv": r.get("center") or r.get("pixel_uv")}
            for r in results
        ]
        check_detection_completion(self._seg_fn, captured_monotonic_s, invalidate=self.invalidate_sensing_cache)
        return {
            "ok": True,
            "object": target,
            "count": len(objects),
            "objects": objects,
            "n_detections": len(results),
            "top_scores": scores[:5],
        }

    # ============================================================  Planning
    def check_reachable(self, target: Any) -> bool | None:
        """Whether ``goto_xyzr`` can put the TIP on ``target`` from here (not an action).

        The Api half of the derived ``planning.reachability`` (``api/reachability.py``); the
        planner reads it directly. ``target`` is a mapping with ``position`` or ``center_mm``, or
        an xyz sequence (mm). The tool points down at the calibrated tilt. A point below the TIP
        floor is judged at the floor, the height ``get_grasp_info_simple`` clamps ``grasp_z`` and
        ``place_z`` to; ``goto_xyzr`` itself refuses a target below it.

        ``False`` only when no yaw reaches it: the TIP's XY or the flange's Z outside the
        configured workspace box, or the flange beyond the arm's reach ball (any joint angles)
        whatever the yaw. ``True`` when, at the live yaw that ``goto_xyzr`` keeps when its yaw is
        omitted, the driver would send the target and IK on the URDF finds joints within the
        limits (:class:`PiperArmModel`). Anything else is ``None``, unknown and never false: IK
        that does not converge, a target the box refuses at the live yaw only, no URDF or
        pinocchio, not connected, or no pose or joint reading.
        """
        xyz = _target_xyz(target)
        model = None if xyz is None or self.env.low_level is None else self._reach_model()
        if xyz is None or model is None:
            return None
        x, y, z = xyz
        try:
            yaw = float(self.env.get_flange_pose().rz)
            floor = self.env.tip_z_floor(x, y, _TOOL_DOWN_RX, _TOOL_DOWN_RY, yaw)
            tip_z = z if floor is None else max(z, floor)
            if self._out_of_reach_any_yaw(model, x, y, tip_z):
                return False
            flange = self._tip_to_flange(x, y, tip_z, yaw)
            if self.env.flange_target_refusal(flange) is not None:
                return None
            seed = np.radians(np.asarray(self.env.get_angles().as_tuple(), dtype=np.float64))
            return model.reaches(flange.to_tf_base_flange(), seed)
        except Exception as exc:
            logger.debug("[PiperApi] reachability of %s unknown: %s", xyz, exc)
            return None

    def tip_reachable(self, poses: Sequence[Mapping[str, float]]) -> list[bool | None]:
        """Judge exact servo poses with the driver's envelope and PR3's optional URDF IK."""
        model = self._reach_model()
        seed = None
        if model is not None:
            try:
                seed = np.radians(np.asarray(self.env.get_angles().as_tuple(), dtype=np.float64))
            except Exception as exc:
                logger.debug("[PiperApi] live IK seed unavailable: %s", exc)
        yaw = self.env.get_flange_pose().rz if any(resolve_yaw(pose) is None for pose in poses) else None
        results: list[bool | None] = []
        for pose in poses:
            flange = self._servo_flange_target({**pose, "rz": yaw} if resolve_yaw(pose) is None else pose)
            if self.env.flange_target_refusal(flange) is not None:
                results.append(False)
                continue
            target = flange.to_tf_base_flange()
            if model is not None and model.reach_ball_mm is not None:
                centre, radius = model.reach_ball_mm
                if np.linalg.norm(target[:3, 3] - centre) > radius:
                    results.append(False)
                    continue
            try:
                results.append(model.reaches(target, seed) if model is not None and seed is not None else None)
            except Exception as exc:
                logger.debug("[PiperApi] live IK verdict unavailable: %s", exc)
                results.append(None)
        return results

    def describe_reach(self) -> dict | None:
        """No reach envelope: Piper's judge answers per target (:meth:`check_reachable`) only."""
        return None

    def _out_of_reach_any_yaw(self, model: PiperArmModel, x: float, y: float, tip_z: float) -> bool:
        """Whether no yaw puts the TIP at (x, y, tip_z) tool-down: the workspace box or the reach ball refuses all."""
        if self.env.workspace_refusal_any_yaw(x, y, tip_z, _TOOL_DOWN_RX, _TOOL_DOWN_RY) is not None:
            return True
        if model.reach_ball_mm is None:
            return False
        # As the yaw turns, the flange circles the TIP at the tool's horizontal reach, at one height.
        centre, radius = model.reach_ball_mm
        offset = tip_offset_in_base(_TOOL_DOWN_RX, _TOOL_DOWN_RY, 0.0, self.env.tool_offset_mm)
        across = math.hypot(x - centre[0], y - centre[1]) - math.hypot(offset[0], offset[1])
        return math.hypot(across, tip_z - offset[2] - centre[2]) > radius

    def _reach_model(self) -> PiperArmModel | None:
        """The arm model the reach judge reads, built once; None without one (a load failure warns once)."""
        urdf, chains = self.env.urdf_path, self.env.arm_chains
        if not urdf or not chains or self._arm_model_error is not None:
            return None
        if self._arm_model is None:
            from jiuwensymbiosis.adapters.piper.arm_model import PiperArmModel  # pinocchio only when judged

            base, flange = chains["arm"]
            try:
                self._arm_model = PiperArmModel(urdf, base, flange)
            except Exception as exc:
                self._arm_model_error = str(exc)
                logger.warning("[PiperApi] no reachability judge from %s: %s", urdf, exc)
        return self._arm_model

    # ---------------------------------------------------------------- helpers
    def _ll(self) -> PiperFullDriver:
        """The vendor driver, for vision/calibration reads only (motion/gripper go via ``self.env``).

        The returned object satisfies CartesianDriver + JointDriver + CameraDriver +
        GripperDriver + VisionDriver. Callers accessing vision-specific attributes
        (``tf_flange_cam``, ``calibration``, ``intrinsics``, ``grab_frames``)
        should be aware that these come from the composite driver protocol.
        """
        ll = self.env.low_level
        if ll is None:
            raise RuntimeError("PiperApi: env not connected. Call session.connect() / use `with session:`.")
        return cast("PiperFullDriver", ll)

    def _ensure_detector(self) -> None:
        """Bind the legacy URL only for directly constructed, unmanaged APIs."""
        if self._seg_fn is None:
            self._seg_fn = (
                create_detector_client(DetectorConfig())
                if self._detector_service_url is None
                else init_detector(self._detector_service_url, request_scoped=True)
            )


def _superseded() -> dict[str, Any]:
    """The result of a gripper command another gripper command or a cancelled run took over."""
    return {
        "ok": False,
        "state": "unknown",
        "holding_payload": None,
        "reason": "superseded by another gripper command or a cancelled run",
    }


def _partial_opening(
    width_mm: Any, holding: bool | None, measured_mm: float | None, command_mm: float | None
) -> float | None:
    """The width ``open_gripper`` opens to, or None to open fully (see ``PiperApi.open_gripper``)."""
    if holding is not False or measured_mm is None or isinstance(width_mm, bool):
        return None
    width = float(width_mm) if isinstance(width_mm, (int, float)) else math.nan
    if not math.isfinite(width) or width <= HELD_MIN_WIDTH_MM:
        return None
    return max(width, measured_mm, 0.0 if command_mm is None else command_mm)


def _target_xyz(target: Any) -> tuple[float, float, float] | None:
    """The base-frame point (mm) of a reachability target, or None when it carries none."""
    xyz = target
    if isinstance(target, Mapping):
        xyz = next((target[k] for k in ("position", "center_mm") if target.get(k) is not None), None)
    try:
        x, y, z = (float(c) for c in xyz)
    except (TypeError, ValueError) as exc:
        logger.debug("[PiperApi] no point in reachability target %r: %s", target, exc)
        return None
    return (x, y, z) if all(math.isfinite(c) for c in (x, y, z)) else None


class _PoseShim:
    """Exposes a piper pose with an ``r`` alias for debug helpers
    (``detect_and_centroid`` / ``dump_grasp_debug``) that log ``pose.x/y/z/r``.
    """

    __slots__ = ("x", "y", "z", "rx", "ry", "rz", "r")

    def __init__(self, pose) -> None:
        """Copy pose fields + alias rz as r, debug helpers."""
        self.x = pose.x
        self.y = pose.y
        self.z = pose.z
        self.rx = pose.rx
        self.ry = pose.ry
        self.rz = pose.rz
        self.r = pose.rz
