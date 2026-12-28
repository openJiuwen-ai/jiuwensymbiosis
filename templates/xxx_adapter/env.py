# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""XxxEnv — hardware abstraction wrapping XxxDriver.

Follow the *driver delegation* pattern:
  - env.connect()    → creates self.low_level = XxxDriver(...)
  - env.disconnect() → calls self.low_level.disconnect(); sets to None
  - env.get_observation() → reads from self.low_level

See docs/zh/how-to/port-hardware-adapter.md for details.
"""

from __future__ import annotations

# TODO: Replace with your actual driver
from jiuwensymbiosis.adapters.xxx.lowlevel import XxxDriver

from jiuwensymbiosis.env.base import BaseRobotEnv, RobotObservation
from jiuwensymbiosis.env.protocol import MotionSample


class XxxEnv(BaseRobotEnv):
    """Hardware environment for the Xxx robot.

    Capabilities — declare what this robot body actually supports.
    Must be a subset of ``KNOWN_CAPABILITIES`` (env/base.py:35).
    Add capabilities your hardware supports; remove those it doesn't.
    """

    capabilities = frozenset(
        {
            "motion.cartesian",  # Cartesian end-effector commands
            # "motion.joint",       # [选填] Joint-space commands
            # "motion.servo",       # [选填] Non-blocking streaming pose commands
            # "motion.base",        # [选填] Mobile-base relative motion
            # "motion.base_servo",  # [选填] Streaming base drive
            # "motion.lift",        # [选填] Vertical torso/lifter position
            # "motion.waist",       # [选填] Torso yaw rotation
            # "motion.goal",        # [选填] Autonomous drive to a goal (nav stack)
            # "motion.dual_arm",    # [选填] Two arms acting in coordination
            # "grasp.suction",      # [选填] Suction cup
            # "grasp.parallel",     # [选填] Parallel gripper
            # "grasp.paddle",       # [选填] Two flat plates clamping a face each side
            # "manipulation.access",  # [选填] Real door/drawer/lid mechanism; generic default fails closed
            # "vision.camera",      # [选填] RGB image stream
            # "vision.depth",       # [选填] Depth stream
            # "vision.detection",   # [选填] Object detection (needs detector service)
            # "vision.eye_to_hand", # [选填] Camera fixed in base/world frame
            # "vision.search",      # [选填] Body can look around for a target
        }
    )
    name: str = "xxx"
    # For planning.reachability, expose urdf_path and arm_chains and implement Api.check_reachable.

    # Optional FinalStateProvider (env/final_state.py). Only advertise tokens that
    # read_final_state can measure strictly after sampled_after and by deadline.
    # final_state_tokens = frozenset({"payload.held"})
    # final_state_effectors = frozenset({"hand"})
    # Declare final_state_effectors only for a complete roster. Use properties for
    # configurable declarations that depend on self._cfg.
    # See docs/en/reference/adapter-reference.md.

    def __init__(self, cfg) -> None:
        """Store config reference; do NOT connect yet (deferred to connect())."""
        self._cfg = cfg
        if "motion.joint" in self.capabilities:
            self.joint_names = list(cfg.joint_names)
        self.low_level: XxxDriver | None = None  # ← driver delegate

    # ---------------------------------------------------------------- lifecycle

    def connect(self) -> None:
        """Open hardware connection. Must be idempotent."""
        if self.low_level is not None:
            return  # already connected
        # TODO: Pass real connection parameters from cfg
        self.low_level = XxxDriver()
        self.low_level.connect()

    def disconnect(self) -> None:
        """Release hardware. Must be idempotent and safe at any state."""
        if self.low_level is None:
            return  # already disconnected
        try:
            self.low_level.disconnect()
        finally:
            self.low_level = None

    # --------------------------------------------------------------- observation

    def get_observation(self) -> RobotObservation:
        """Best-effort snapshot. Should NOT raise on transient sensor gaps."""
        ll = self.low_level
        if ll is None:
            return RobotObservation()  # connected → return empty

        # Pose
        try:
            p = ll.get_pose()
            pose = {
                "x": p.x,
                "y": p.y,
                "z": p.z,
                "rx": getattr(p, "rx", 0.0),
                "ry": getattr(p, "ry", 0.0),
                "rz": getattr(p, "rz", 0.0),
            }
        except Exception:
            pose = None

        # Camera frames (only if vision.camera capability declared)
        rgb = None
        depth = None
        if "vision.camera" in self.capabilities:
            try:
                frames = ll.grab_frames()
                if frames is not None:
                    rgb, depth = frames
            except Exception:
                pass

        return RobotObservation(pose=pose, rgb=rgb, depth=depth)

    # ------------------------------------------------------------- safe posture

    def home(self) -> MotionSample | None:
        """Return the body to its safe home posture (blocking) — REQUIRED.

        ``home`` is the one unconditional action (``capability=None`` in the vocabulary),
        so every Env must say how THIS body gets back to a known-safe pose. A Cartesian
        arm delegates to the driver, as below; a body whose safe posture is composite
        (straighten a torso, square a waist, then fold the arms) writes that sequence here.
        """
        return self._require_cartesian().home()

    # ----------------------------------------------------------- optional overrides

    def reset(self) -> None:
        """Bring robot back to safe pose. Default: no-op. Override as needed."""
        pass

    def emergency_stop(self) -> None:
        """Software-level halt. Default: no-op. Hardware E-stop must be physical."""
        pass

    # ---------------------------------------------------------- safety boundaries

    @property
    def z_min_safe(self) -> float:
        """Z floor (mm) — SafetyRail reads this automatically.
        Expose from config so users can adjust via YAML.
        """
        return float(self._cfg.z_min_safe_mm)

    @property
    def workspace_bounds(self) -> tuple | None:
        """XY workspace bounds or None. SafetyRail reads this automatically."""
        cfg = self._cfg
        if cfg.x_min_mm is not None:
            return (cfg.x_min_mm, cfg.y_min_mm, cfg.x_max_mm, cfg.y_max_mm)
        return None

    @property
    def joint_limits(self) -> dict[str, tuple[float, float]] | None:
        """Joint soft limits from config, or None when unconfigured."""
        return getattr(self._cfg, "joint_limits", None)

    @joint_limits.setter
    def joint_limits(self, _: dict[str, tuple[float, float]] | None) -> None:
        raise AttributeError("XxxEnv.joint_limits is read-only (read from config)")

    # ---------------------------------------------------- robot body constants

    @property
    def home_pose(self):
        """Home pose (vendor Pose object) from the driver, or None before connect."""
        if self.low_level is not None:
            return self.low_level.home_pose
        return None

    @property
    def tool_offset_mm(self) -> float:
        """Flange-to-tip offset (mm) from the driver, or 0 before connect."""
        if self.low_level is not None:
            return float(self.low_level.tool_offset_mm)
        return 0.0
