# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Mock env for tests / dryrun. No hardware needed."""

from __future__ import annotations

import math
from time import monotonic, sleep
from types import SimpleNamespace
from typing import Any

import numpy as np

from jiuwensymbiosis._cancel_context import current_cancel_token
from jiuwensymbiosis.env.base import BaseRobotEnv, RobotObservation
from jiuwensymbiosis.env.final_state import FinalState, StateSample
from jiuwensymbiosis.env.mock_truth import MockSceneTruth


class MockArmEnv(BaseRobotEnv):
    """A stand-in 4-DOF arm. Tracks pose in memory; renders a dummy 2D scene.

    When a ``scene`` is provided (any object with ``render_rgb()`` and
    ``render_depth_m()`` methods, e.g. ``tests.mocks.mock_scene.MockScene``),
    ``get_observation`` renders RGB + depth from the scene instead of the
    default gray frame + center marker. This enables scene-aware mock apis
    to run the real perception pipeline against synthetic ground truth.

    ``simulation.truth`` is separate from rendering. It is declared only when
    the scene exposes ``objects``. A render-only scene still draws frames and
    does not advertise ground truth.
    """

    capabilities = frozenset(
        {
            "motion.cartesian",
            "motion.servo",
            "grasp.parallel",
            "vision.camera",
            "vision.detection",
            "manipulation.access",
        }
    )
    name = "mock_arm"
    final_state_tokens = frozenset({"body.home"})

    def __init__(
        self,
        home_pose: dict | None = None,
        z_min_safe: float = 0.0,
        image_hw: tuple[int, int] = (480, 640),
        workspace_bounds: tuple[float, float, float, float] | None = None,
        scene: Any = None,
    ) -> None:
        """Initialize mock arm with given home pose and safety limits.

        Args:
            scene: Optional scene object with ``render_rgb() -> np.ndarray`` and
                ``render_depth_m() -> np.ndarray`` methods. When set,
                ``get_observation`` renders from the scene. Ground truth is
                added only when the scene also exposes ``objects``.
        """
        self._home = home_pose or {"x": 200.0, "y": 0.0, "z": 250.0, "r": 0.0}
        self._pose = dict(self._home)
        self.z_min_safe = z_min_safe
        self.workspace_bounds = workspace_bounds
        self._suction = False
        self._connected = False
        self._image_hw = image_hw
        self._move_log: list[dict] = []
        self._scene = scene
        # Truth follows a provider that exposes objects, not a render scene.
        # The class-level set never includes simulation.truth; truth is
        # instance-only when the scene has objects.
        self._truth: MockSceneTruth | None = None
        if scene is not None and getattr(scene, "objects", None) is not None:
            self._truth = MockSceneTruth(scene)
            self.capabilities = frozenset(type(self).capabilities | {"simulation.truth"})
        # Test latch only. Empty until open_access; home and reset clear it.
        self._access_open: dict[str, bool] = {}

    # ------------------------------------------------ formal hardware contract
    # z_min_safe / workspace_bounds are plain instance attributes set in
    # __init__ (BaseRobotEnv declares them as writeable attributes).

    # -------------------------------------------------------------- lifecycle
    def connect(self) -> None:
        """Set connected flag."""
        self._connected = True

    def disconnect(self) -> None:
        """Clear connected flag."""
        self._connected = False

    def reset(self) -> None:
        """Reset pose back to home, release suction, clear the access latch and move log.

        An attached scene drops its truth snapshots immediately. A later
        query with an old ``snapshot_id`` fails instead of mixing generations.
        """
        self._pose = dict(self._home)
        self._suction = False
        self._access_open.clear()
        self._move_log.clear()
        if self._truth is not None:
            self._truth.invalidate()

    @property
    def truth_authorized(self) -> bool:
        return self._truth is not None

    def read_final_state(
        self,
        tokens: frozenset[str],
        *,
        effector: str | None = None,
        deadline: float,
        sampled_after: float | None = None,
    ) -> FinalState:
        """The simulated 4-DOF arm has exact pose readback. Suction commands do not prove contact."""
        if "body.home" not in tokens:
            return FinalState()
        token = current_cancel_token()
        for attempt in range(2):
            if token is not None:
                token.raise_if_set()
            if not self._connected or monotonic() >= deadline:
                return FinalState()
            current = self.get_flange_pose()
            at = monotonic()
            if token is not None:
                token.raise_if_set()
            if at >= deadline:
                return FinalState()
            if sampled_after is None or at > sampled_after:
                break
            # A synchronous mock can finish and sample in the same clock tick.
            # Remeasure once, never restamp an old pose or wait on a future timestamp.
            if attempt or at != sampled_after:
                return FinalState()
            sleep(min(0.001, deadline - at))
        pose = (current.x, current.y, current.z, current.r)
        home = self.home_pose
        target = (home["x"], home["y"], home["z"], home.get("r", home.get("rz", 0.0)))
        if not all(math.isfinite(v) for v in (*pose, *target)):
            return FinalState()
        sample = StateSample("body.home", None, pose == target, "mock_pose", at, min(deadline, at + 2.0))
        return FinalState((sample,))

    def query_truth(self, operation: str, params: dict | None = None) -> dict:
        """Read simulator ground truth. Requires a scene that exposes ``objects``."""
        if self._truth is None:
            raise RuntimeError(f"{self.name}: simulation.truth requires an attached MockScene with objects")
        return self._truth.query(operation, params)

    # ----------------------------------------------------------------- query
    def get_observation(self) -> RobotObservation:
        """Return a simulated observation with an RGB frame and current pose.

        When a ``scene`` is attached, renders RGB + depth from the scene
        (ground-truth consistent). Otherwise renders a gray frame with a
        center marker (legacy dryrun behavior).
        """
        if self._scene is not None:
            return RobotObservation(
                pose=dict(self._pose),
                rgb=self._scene.render_rgb(),
                depth=self._scene.render_depth_m(),
                extra={"suction": self._suction, "z_min_safe": self.z_min_safe},
            )
        h, w = self._image_hw
        rgb = np.full((h, w, 3), 96, dtype=np.uint8)
        # Draw a marker at center to simulate a detection target.
        cy, cx = h // 2, w // 2
        rgb[cy - 8: cy + 8, cx - 8: cx + 8] = (255, 255, 255)  # fmt: skip
        return RobotObservation(
            pose=dict(self._pose),
            rgb=rgb,
            extra={"suction": self._suction, "z_min_safe": self.z_min_safe},
        )

    # ------------------------------------------------------------------ ops
    def move(self, x: float, y: float, z: float, r: float | None = None) -> None:
        """Move to an absolute Cartesian pose. Raises if z below safe floor."""
        z_min = self.z_min_safe
        if z_min is not None and z < z_min:
            raise RuntimeError(f"z={z} below z_min_safe={z_min}")
        self._pose["x"] = float(x)
        self._pose["y"] = float(y)
        self._pose["z"] = float(z)
        if r is not None:
            self._pose["r"] = float(r)
        self._move_log.append(dict(self._pose))
        if self._truth is not None:
            self._truth.advance()

    def servo_to_flange(self, pose: Any) -> None:
        """Non-blocking pose command for the real-time servo loop.

        On the mock arm tip == flange and motion is instantaneous, so this just
        sets the pose (no settle wait). Accepts a mapping or attr-object with
        ``x/y/z`` and optional ``r``. The Z floor is still enforced.
        """

        def _get(key: str, default: float) -> float:
            v = pose.get(key) if isinstance(pose, dict) else getattr(pose, key, None)
            return float(v) if v is not None else float(default)

        x = _get("x", self._pose["x"])
        y = _get("y", self._pose["y"])
        z = _get("z", self._pose["z"])
        r = _get("r", _get("rz", self._pose.get("r", 0.0)))
        self.move(x, y, z, r)

    def home(self) -> None:
        """Return to the home pose and clear the test access latch."""
        self._pose = dict(self._home)
        self._move_log.append(dict(self._pose))
        self._access_open.clear()
        if self._truth is not None:
            self._truth.advance()

    def get_flange_pose(self) -> Any:
        """Return the current pose as a flange-frame attr object (tip == flange)."""
        pose = self._pose
        r = float(pose.get("r", pose.get("rz", 0.0)))
        return SimpleNamespace(
            x=float(pose["x"]),
            y=float(pose["y"]),
            z=float(pose["z"]),
            rx=float(pose.get("rx", 180.0)),
            ry=float(pose.get("ry", 0.0)),
            rz=float(pose.get("rz", r)),
            r=r,
        )

    @property
    def home_pose(self) -> dict[str, float]:
        """Return a copy of the home pose."""
        return dict(self._home)

    @home_pose.setter
    def home_pose(self, _: Any) -> None:
        raise AttributeError("MockArmEnv.home_pose is read-only (returns a copy of self._home)")

    def grab_rgb(self):
        """Override: return the observation RGB directly (avoids full snapshot)."""
        return self.get_observation().rgb

    def set_suction(self, on: bool) -> None:
        """Set the simulated suction state."""
        self._suction = bool(on)

    @property
    def access_open(self) -> dict[str, bool]:
        """Barrier latch for tests. Empty on construction; cleared by ``home`` and ``reset``."""
        return self._access_open
