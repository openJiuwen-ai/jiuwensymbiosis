"""Shared action bindings for visual, depth and truth observations."""

from __future__ import annotations

from typing import cast

from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.actions import (
    APPROACH_TARGET,
    LOCATE_TARGET,
    NAVIGATE_RELATIVE,
    NAVIGATE_TO_ENTITY,
    NAVIGATE_TO_POSE,
    ROTATE_BASE,
    SEARCH_TARGET,
    SIM_GET_ENTITY_STATE,
    SIM_GET_ROBOT_STATE,
    SIM_LIST_ENTITIES,
    implements,
)
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.contracts import (
    NavigationResult,
    SimulationSnapshotResult,
)

from .env import SimulationEnv


class SimulationApi(BaseRobotApi):
    env: SimulationEnv

    @implements(NAVIGATE_RELATIVE)
    def navigate_relative(self, dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0) -> dict:
        return defaults.navigate_relative(self, dx_m, dy_m, dyaw_rad)

    @implements(ROTATE_BASE)
    def rotate_base(self, dyaw_rad: float) -> dict:
        return defaults.rotate_base(self, dyaw_rad)


class SimulationPerceptionApi(BaseRobotApi):
    env: SimulationEnv
    scene_camera = "head_cam"
    capability = frozenset({"vision.camera", "vision.depth"})

    def __init__(self, env: SimulationEnv, detector_client):
        super().__init__(env)
        self._seg_fn = detector_client

    def viz_update(self, camera: str, prompt: str, rgb, detection: dict | None) -> None:
        callback = getattr(self.env, "on_detection", None)
        if callback is not None:
            frame = self.env.target_frame
            if frame is not None:
                callback(frame.frame_id, prompt, rgb, detection)

    @implements(LOCATE_TARGET)
    def locate_target(self, object_name: str, reference: str | None = None, relation: str = "on") -> dict:
        from jiuwensymbiosis.perception.scene3d import locate_target

        return cast(dict, locate_target(self, object_name, reference, relation))

    @implements(SEARCH_TARGET)
    def search_target(self, object_name: str = "box", reference: str | None = None, relation: str = "on") -> dict:
        return defaults.search_target(self, object_name, reference, relation)


class SimulationPerceptionMotionApi(SimulationPerceptionApi):
    @implements(NAVIGATE_RELATIVE)
    def navigate_relative(self, dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0) -> dict:
        return defaults.navigate_relative(self, dx_m, dy_m, dyaw_rad)

    @implements(ROTATE_BASE)
    def rotate_base(self, dyaw_rad: float) -> dict:
        return defaults.rotate_base(self, dyaw_rad)

    @implements(APPROACH_TARGET)
    def approach_target(
        self, object_name: str, target_distance_m: float = 1.2, reference: str | None = None, relation: str = "on"
    ) -> dict:
        from jiuwensymbiosis.motion.target_approach import approach_target

        return approach_target(self, object_name, target_distance_m, reference, relation)


class SimulationTruthApi(BaseRobotApi):
    env: SimulationEnv

    @implements(SIM_LIST_ENTITIES)
    def sim_list_entities(
        self, query: str = "", kind: str = "", limit: int = 20, offset: int = 0, snapshot_id: str = ""
    ) -> SimulationSnapshotResult:
        return cast(
            SimulationSnapshotResult,
            self.env.low_level.query_truth(
                "list_entities",
                {"query": query, "kind": kind, "limit": limit, "offset": offset, "snapshot_id": snapshot_id},
            ),
        )

    @implements(SIM_GET_ROBOT_STATE)
    def sim_get_robot_state(self, snapshot_id: str = "") -> SimulationSnapshotResult:
        return cast(
            SimulationSnapshotResult, self.env.low_level.query_truth("robot_state", {"snapshot_id": snapshot_id})
        )

    @implements(SIM_GET_ENTITY_STATE)
    def sim_get_entity_state(
        self, entity_id: str, frame: str = "world", snapshot_id: str = ""
    ) -> SimulationSnapshotResult:
        return cast(
            SimulationSnapshotResult,
            self.env.low_level.query_truth(
                "entity_state", {"entity_id": entity_id, "frame": frame, "snapshot_id": snapshot_id}
            ),
        )


class SimulationTruthMotionApi(SimulationTruthApi):
    @implements(NAVIGATE_RELATIVE)
    def navigate_relative(self, dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0) -> dict:
        return defaults.navigate_relative(self, dx_m, dy_m, dyaw_rad)

    @implements(ROTATE_BASE)
    def rotate_base(self, dyaw_rad: float) -> dict:
        return defaults.rotate_base(self, dyaw_rad)

    @implements(NAVIGATE_TO_POSE)
    def navigate_to_pose(self, x_m: float, y_m: float, yaw_rad: float) -> NavigationResult:
        from jiuwensymbiosis.simulators.adapters._common.navigation_execution import navigate

        return navigate(self.env.low_level, {"x_m": x_m, "y_m": y_m, "yaw_rad": yaw_rad})

    @implements(NAVIGATE_TO_ENTITY)
    def navigate_to_entity(self, entity_id: str, stand_off_m: float = 0.4) -> NavigationResult:
        from jiuwensymbiosis.simulators.adapters._common.navigation_execution import navigate

        return navigate(self.env.low_level, {"entity_id": entity_id, "stand_off_m": stand_off_m})
