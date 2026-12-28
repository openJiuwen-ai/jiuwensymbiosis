# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Shared motion actions for the known-map Nav2 adapter."""

from __future__ import annotations

from typing import Any

from jiuwensymbiosis.adapters.nav2.env import Ros2NavigationEnv
from jiuwensymbiosis.api.actions import NAVIGATE_TO_POSE, ROTATE_BASE, implements
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.api.world_state import WorldState
from jiuwensymbiosis.contracts import MeasuredBaseMotionResult, NavigationResult
from jiuwensymbiosis.motion.navigation.map_binding import LocalizationStatus, MapBinding


class Ros2NavigationApi(BaseRobotApi):
    """Shared-vocabulary Robot API backed exclusively by ROS 2 Nav2 (no simulation truth)."""

    env: Ros2NavigationEnv

    def __init__(self, env: Ros2NavigationEnv) -> None:
        super().__init__(env)

    def prepare_navigation(
        self, *, snapshot: WorldState | None = None, connected_only: bool = False
    ) -> LocalizationStatus:
        """Bind the plan to its observation, never to a newer epoch seen after planning."""
        if snapshot is None:
            self.env.clear_viewpoint_plan_guard()
            if connected_only and not self.env.is_connected:
                raise RuntimeError("Navigation session is not connected")
            status = self.env.get_localization_status()
        else:
            localization = snapshot.extra.get("localization")
            if not isinstance(localization, dict):
                raise RuntimeError("missing_planning_localization")
            status = LocalizationStatus.from_dict(localization)
        ok, reason = status.is_navigable(
            self.env.expected_map_binding, max_xy_std_m=self.env.max_xy_std_m, max_yaw_std_rad=self.env.max_yaw_std_rad
        )
        if not ok:
            raise RuntimeError(reason)
        self.env.register_viewpoint_plan_guard(status.map_binding, status.localization_epoch)
        return status

    @implements(NAVIGATE_TO_POSE)
    def navigate_to_pose(self, x_m: float, y_m: float, yaw_rad: float) -> NavigationResult:
        """Navigate to an exact map-frame pose via real ROS 2 Nav2 (enforces stamped plan guard if active)."""
        return self.env.navigate_to_pose(x_m=float(x_m), y_m=float(y_m), yaw_rad=float(yaw_rad), require_plan=True)

    @implements(ROTATE_BASE)
    def rotate_base(self, dyaw_rad: float) -> MeasuredBaseMotionResult:
        """Rotate in place by ``dyaw_rad`` (+ = left) via ROS 2 Nav2 Spin."""
        res = self.env.rotate_base(dyaw_rad=float(dyaw_rad))
        return res  # type: ignore[return-value]

    def navigate_with_plan_guard(
        self,
        x_m: float,
        y_m: float,
        yaw_rad: float,
        *,
        expected_map_binding: MapBinding,
        expected_localization_epoch: int,
    ) -> NavigationResult:
        """Dispatch a goal only if its original map and localization epoch still match."""
        return self.env.navigate_to_pose(
            x_m=float(x_m),
            y_m=float(y_m),
            yaw_rad=float(yaw_rad),
            expected_map_binding=expected_map_binding,
            expected_localization_epoch=expected_localization_epoch,
        )

    def get_localization_status(self) -> LocalizationStatus:
        return self.env.get_localization_status()

    @property
    def camera_extrinsics(self) -> dict[str, float] | None:
        return self.env.last_camera_extrinsics

    @property
    def last_settled_stamp_ns(self) -> int:
        return self.env.last_settled_stamp_ns

    def register_viewpoint_plan_guard(self, map_binding: MapBinding, localization_epoch: int) -> None:
        self.env.register_viewpoint_plan_guard(map_binding, localization_epoch)

    def cancel_navigation(self) -> dict[str, Any]:
        return self.env.cancel_navigation()
