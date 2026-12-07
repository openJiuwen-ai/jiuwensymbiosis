# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""``PiperApi`` — 6-DoF AgileX Piper + parallel gripper + open-vocab vision.

Design notes:
  * Agent-facing tool surface keeps the 4-DoF view (``goto_xyzr(x, y, z, r)``)
    where ``r`` becomes ``rz`` and ``rx, ry`` default to "tool pointing down".
    top-down pick prompts reuse the existing tool shape verbatim.
  * ``goto_xyzr`` uses the calibrated tilt; this API does not implement ``goto_pose``.
  * Parallel gripper (``open_gripper`` / ``close_gripper``) drives the piper
    ``GripperCtrl``; v1 uses two-state open/close (width/force args accepted but
    the configured open-width is used — richer control lives in the lowlevel).
  * Vision: open-vocabulary detection (GroundingDINO + SAM2) on the wrist
    RealSense + 6-DoF eye-in-hand reprojection
    ``tf_base_cam = tf_base_flange(GetArmEndPose) @ tf_flange_cam``.

``_TOOL_DOWN_RX/RY`` defines the calibrated downward tilt in Euler degrees.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

if TYPE_CHECKING:
    from jiuwensymbiosis.env.protocol import PiperFullDriver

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
from jiuwensymbiosis.contracts import GraspFailure, GraspResult
from jiuwensymbiosis.errors import InferenceServiceError
from jiuwensymbiosis.perception.config import DetectorConfig
from jiuwensymbiosis.perception.detector_client import (
    check_detection_completion,
    create_detector_client,
    init_detector,
    segment_image,
)
from jiuwensymbiosis.perception.vision import (
    apply_xy_correction,
    detect_and_centroid,
    dump_grasp_debug,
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

    # The v1 gripper exposes no feedback channel, so there is nothing to measure a close
    # against: command success is the best available evidence, declared here instead of
    # failing closed. Remove this when the driver exposes jaw/contact feedback (see the
    # grasp-evidence section of docs/zh/reference/adapter-reference.md).
    trust_command_grasp = True

    # Marker capabilities: real things this body can do that no ACTION advertises, so the
    # class attr is the only way to declare them (see BaseRobotApi.capabilities). Leaving one
    # out is not cosmetic — the agent gates on ``api.capabilities & env.capabilities``, so an
    # ability the hardware has and the api forgets to claim is silently switched off.
    #   motion.servo        — servo_to_tip streams non-blocking tip targets, which is what lets
    #                         the fast path FOLLOW a target that keeps moving instead of aiming once.
    #   vision.depth        — the wrist camera returns aligned depth.
    #   vision.eye_in_hand  — the camera rides the wrist/flange. A detection is a base-frame
    #                         point. Tracking adds the target's displacement since entry onto
    #                         the entry pose. Not a desk-fixed camera (that marker is
    #                         vision.eye_to_hand).
    capability = {"motion.servo", "vision.depth", "vision.eye_in_hand"}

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

    # ============================================================  Motion
    # ``home`` comes from BaseRobotApi — every body owes a safe posture.

    @implements(MOVE_DIRECTION)
    def move_direction(self, direction: str, distance_mm: float) -> dict:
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
    ) -> None:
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
        if r is None:
            r = self.env.get_flange_pose().rz
        flange = self._tip_to_flange(x, y, z, float(r))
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
        self.env.move_to_flange(flange)

    def _tip_to_flange(self, x: float, y: float, z: float, r: float) -> FlangePose:
        offset = tip_offset_in_base(_TOOL_DOWN_RX, _TOOL_DOWN_RY, r, self.env.tool_offset_mm)
        return FlangePose(
            float(x - offset[0]),
            float(y - offset[1]),
            float(z - offset[2]),
            _TOOL_DOWN_RX,
            _TOOL_DOWN_RY,
            r,
        )

    def servo_to_tip(self, pose: Mapping[str, Any]) -> None:
        """NON-BLOCKING servo command toward a TIP-frame pose (real-time loop).

        Mirrors ``goto_xyzr``'s tip→flange conversion (tilted tool ``ry``, tool
        offset) but issues the command via the env's non-blocking
        ``servo_to_flange`` instead of the blocking ``move_to_flange``. The
        real-time ``ServoController`` calls this each tick; ``get_pose`` (also
        TIP frame) is its matching pose reader, so the loop stays frame-
        consistent. ``pose`` keys: ``x/y/z`` (mm) + optional ``r``/``rz`` (deg).
        A non-None ``rz`` takes precedence over ``r``; when both are missing
        or None, preserve the live flange yaw. XYZ is required; missing or
        None coordinates are rejected before readback or dispatch.
        """
        if not isinstance(pose, Mapping):
            raise TypeError("Piper TIP pose must be a mapping with x/y/z fields.")
        missing = [key for key in ("x", "y", "z") if pose.get(key) is None]
        if missing:
            raise TypeError(f"Piper TIP pose missing required fields: {', '.join(missing)}.")
        x = float(pose["x"])
        y = float(pose["y"])
        z = float(pose["z"])
        r = resolve_yaw(pose)
        if r is None:
            r = self.env.get_flange_pose().rz
        flange = self._tip_to_flange(x, y, z, float(r))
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
    # v1 is two-state: the configured width/effort is used and width_mm / force_n are
    # accepted for contract parity only.
    @implements(OPEN_GRIPPER)
    def open_gripper(self, width_mm: float = 80.0) -> dict:
        return defaults.open_gripper(self, width_mm)

    @implements(CLOSE_GRIPPER)
    def close_gripper(self, force_n: float | None = None) -> dict:
        return defaults.close_gripper(self, force_n)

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
        xyz_raw = pixel_and_depth_to_base_xyz(
            (u, v),
            depth_m,
            flange_pose,
            ll.tf_flange_cam,
            intrinsics,
        )

        xy_transform = calib.get("xy_transform") if calib is not None else None
        xy_corr = calib.get("xy_correction_mm") if (calib is not None and xy_transform is None) else None
        xyz_final, corr_desc = apply_xy_correction(
            xyz_raw,
            xy_transform=xy_transform,
            xy_correction_mm=xy_corr,
        )
        if self._z_correction_mm:
            xyz_final = np.asarray(xyz_final, dtype=np.float64).copy()
            xyz_final[2] += self._z_correction_mm
            corr_desc = f"{corr_desc}+z{self._z_correction_mm:+.0f}"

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

        # Deterministic grasp + stack-place geometry, computed HERE (perception side)
        # so the agent never does z math:
        #   grasp_z = top + grasp_z_offset_mm  (descend HERE to grasp the body),
        #             clamped to the safety floor;
        #   place_z = top + place_z_offset_mm  (descend HERE to release a held object
        #             ON TOP of this object, so the held object's bottom rests on this top).
        top_z = float(xyz_final[2])
        z_floor = self.env.z_min_safe
        grasp_z = top_z + self._grasp_z_offset_mm
        if z_floor is not None:
            grasp_z = max(grasp_z, float(z_floor))
        place_z = top_z + self._place_z_offset_mm
        x_f, y_f = float(xyz_final[0]), float(xyz_final[1])
        logger.info(
            "[PiperApi] %s: pos=(%.1f, %.1f, %.1f) grasp_z=%.1f place_z=%.1f score=%.2f",
            object_name,
            x_f,
            y_f,
            top_z,
            grasp_z,
            place_z,
            best["score"],
        )
        check_detection_completion(self._seg_fn, captured_monotonic_s, invalidate=self.invalidate_sensing_cache)
        return {
            "ok": True,
            "object": object_name,
            "position": [x_f, y_f, top_z],
            "grasp_z": grasp_z,
            "grasp_position": [x_f, y_f, grasp_z],
            "place_z": place_z,
            "place_position": [x_f, y_f, place_z],
            "score": float(best["score"]),
            "pixel_uv": [u, v],
            "depth_m": depth_m,
        }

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
