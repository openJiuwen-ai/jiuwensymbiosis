"""Planned arm and effector actions for scenes advertising the corresponding capabilities."""

from __future__ import annotations

from typing import cast

from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.actions import (
    CLOSE_GRIPPER,
    MOVE_JOINT,
    MOVE_TOOL_POSES,
    OPEN_GRIPPER,
    implements,
)
from jiuwensymbiosis.contracts import (
    CloseEffectorResult,
    PlannedMotionResult,
)

from .api import SimulationTruthMotionApi


class SimulationArmMotionApi(SimulationTruthMotionApi):
    @implements(MOVE_JOINT)
    def move_joint(self, targets: dict[str, float]) -> PlannedMotionResult:
        return cast(PlannedMotionResult, defaults.move_joint(self, targets))

    @implements(MOVE_TOOL_POSES)
    def move_tool_poses(self, group: str, poses: dict[str, list[float]], speed: float = 1.0) -> PlannedMotionResult:
        return cast(PlannedMotionResult, self.env.move_tool_poses(group, poses, speed))


class SimulationManipulationApi(SimulationArmMotionApi):
    @implements(OPEN_GRIPPER)
    def open_gripper(self, width_mm: float = 80.0, *, effector: str | None = None) -> CloseEffectorResult:
        return cast(CloseEffectorResult, self.env.set_gripper(True, effector))

    @implements(CLOSE_GRIPPER)
    def close_gripper(self, force_n: float | None = None, *, effector: str | None = None) -> CloseEffectorResult:
        return cast(CloseEffectorResult, self.env.set_gripper(False, effector))
