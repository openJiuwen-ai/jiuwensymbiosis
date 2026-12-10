# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""In-memory arm session for the outcome CLI and the mock eval suite.

This module ships with the package. It does not import ``tests``. The action
set matches the gripper, motion, and access methods on the test double, so an
installed ``jiuwensymbiosis-outcome --mock`` / ``jiuwensymbiosis-eval`` can
build a session when the tests tree is absent.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from jiuwensymbiosis.api.actions import (
    ANALYZE_SCENE,
    CLOSE_ACCESS,
    CLOSE_GRIPPER,
    GET_GRASP_INFO_SIMPLE,
    GET_HOME_POSE,
    GET_IMAGE,
    GET_POSE,
    GOTO_XYZR,
    HOME,
    OPEN_ACCESS,
    OPEN_GRIPPER,
    PIXEL_TO_BASE_XYZ,
    SIM_GET_ENTITY_STATE,
    SIM_GET_ROBOT_STATE,
    SIM_LIST_ENTITIES,
    implements,
)
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.env.mock import MockArmEnv

_LIST_FIELDS = ("entity_id", "name", "kind", "category", "dynamic", "collision")


def _access_name(object_name: Any) -> str | dict[str, Any]:
    """A barrier name, or a failure result. Non-strings are not coerced."""
    if not isinstance(object_name, str):
        return {"ok": False, "object_name": "", "state": "closed", "reason": "bad object_name"}
    name = object_name.strip()
    if not name:
        return {"ok": False, "object_name": "", "state": "closed", "reason": "missing object_name"}
    return name


class _BlockScene:
    """One cube on the table, for ``MockArmEnv.get_observation``.

    The footprint is the cube's size around the image center, shifted by its
    base XY. ``objects`` exposes this cube so ``MockArmEnv`` can attach
    ``MockSceneTruth`` and advertise ``simulation.truth`` at the instance.
    The outcome api still serves the fixed entity table used by checkers.
    """

    def __init__(
        self,
        *,
        name: str,
        base_xy_mm: tuple[float, float],
        size_mm: tuple[float, float, float],
        color: tuple[int, int, int],
        image_hw: tuple[int, int] = (480, 640),
        camera_height_mm: float = 500.0,
    ) -> None:
        self.name = name
        self.base_xy_mm = base_xy_mm
        self.size_mm = size_mm
        self.color = color
        self.image_hw = image_hw
        self.camera_height_mm = camera_height_mm
        # MockSceneTruth reads name/base_xy_mm/size_mm off each entry.
        self.objects = [self]

    def _rect(self) -> tuple[int, int, int, int]:
        height, width = self.image_hw
        cx = width // 2 + int(self.base_xy_mm[0])
        cy = height // 2 - int(self.base_xy_mm[1])
        half_w = max(int(self.size_mm[0] / 2), 1)
        half_h = max(int(self.size_mm[1] / 2), 1)
        u1 = max(0, cx - half_w)
        v1 = max(0, cy - half_h)
        u2 = min(width, cx + half_w)
        v2 = min(height, cy + half_h)
        return u1, v1, u2, v2

    def render_rgb(self) -> np.ndarray:
        """HxWx3 uint8 frame with the cube painted on a gray table."""
        height, width = self.image_hw
        rgb = np.full((height, width, 3), 96, dtype=np.uint8)
        u1, v1, u2, v2 = self._rect()
        if u2 > u1 and v2 > v1:
            rgb[v1:v2, u1:u2] = self.color
        return rgb

    def render_depth_m(self) -> np.ndarray:
        """HxW float32 depth in metres. The table is the background; the cube top is closer."""
        height, width = self.image_hw
        background = self.camera_height_mm / 1000.0
        depth = np.full((height, width), background, dtype=np.float32)
        u1, v1, u2, v2 = self._rect()
        if u2 > u1 and v2 > v1:
            depth[v1:v2, u1:u2] = (self.camera_height_mm - self.size_mm[2]) / 1000.0
        return depth


class _OutcomeMockApi(BaseRobotApi):
    """In-memory Piper-like api used by the outcome commands.

    ``trust_command_grasp`` is set because the mock has no measured grasp
    channel: a successful close is what establishes ``payload.held``.
    """

    env: MockArmEnv
    trust_command_grasp = True

    def __init__(
        self,
        env: MockArmEnv,
        *,
        detection_result: dict[str, Any] | None = None,
        pixel_result: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(env)
        self._call_log: list[str] = []
        self._detection_result = detection_result or {
            "ok": True,
            "position": [230.0, 0.0, 50.0],
            "score": 0.9,
            "pixel_uv": [320, 240],
            "depth_m": 0.20,
        }
        self._pixel_result = pixel_result or {"x": 230.0, "y": 0.0, "z": 50.0}

    @implements(HOME)
    def home(self) -> None:
        self._call_log.append("home")
        self.env.home()

    @implements(GET_POSE)
    def get_pose(self) -> dict[str, Any]:
        self._call_log.append("get_pose")
        return self.env.get_observation().pose or {}

    @implements(GET_HOME_POSE)
    def get_home_pose(self) -> dict[str, Any]:
        home = self.env.home_pose
        if isinstance(home, dict):
            return home
        return {
            "x": home.x,
            "y": home.y,
            "z": home.z,
            "rx": getattr(home, "rx", 0),
            "ry": getattr(home, "ry", 0),
            "rz": getattr(home, "rz", 0),
        }

    @implements(GOTO_XYZR)
    def goto_xyzr(
        self,
        x: float,
        y: float,
        z: float,
        r: float | None = None,
        orientation_policy: str = "top_down",
    ) -> None:
        self._call_log.append(f"goto_xyzr({x},{y},{z},{r},{orientation_policy})")
        self.env.move(x, y, z, r)

    def activate_suction(self) -> dict[str, Any]:
        self._call_log.append("activate_suction")
        self.env.set_suction(True)
        return {"ok": True, "state": "on"}

    def deactivate_suction(self) -> dict[str, Any]:
        self._call_log.append("deactivate_suction")
        self.env.set_suction(False)
        return {"ok": True, "state": "off"}

    @implements(CLOSE_GRIPPER)
    def close_gripper(self, force_n: float | None = None) -> dict[str, Any]:
        self._call_log.append(f"close_gripper({force_n})")
        self.env.set_suction(True)
        return {"ok": True, "state": "closed"}

    @implements(OPEN_GRIPPER)
    def open_gripper(self, width_mm: float = 70.0) -> dict[str, Any]:
        self._call_log.append(f"open_gripper({width_mm})")
        self.env.set_suction(False)
        return {"ok": True, "state": "open"}

    @property
    def access_open(self) -> dict[str, bool]:
        """The env's test latch. Cleared when the env homes or resets."""
        return self.env.access_open

    @implements(OPEN_ACCESS)
    def open_access(self, object_name: str) -> dict[str, Any]:
        self._call_log.append(f"open_access({object_name!r})")
        named = _access_name(object_name)
        if isinstance(named, dict):
            return named
        self.env.access_open[named] = True
        return {"ok": True, "object_name": named, "state": "open"}

    @implements(CLOSE_ACCESS)
    def close_access(self, object_name: str) -> dict[str, Any]:
        self._call_log.append(f"close_access({object_name!r})")
        named = _access_name(object_name)
        if isinstance(named, dict):
            return named
        if self.env.access_open.get(named) is not True:
            return {"ok": False, "object_name": named, "state": "closed", "reason": "not open"}
        self.env.access_open[named] = False
        return {"ok": True, "object_name": named, "state": "closed"}

    @implements(GET_GRASP_INFO_SIMPLE)
    def get_grasp_info_simple(self, object_name: str) -> dict[str, Any]:
        self._call_log.append(f"get_grasp_info_simple({object_name!r})")
        return dict(self._detection_result)

    @implements(PIXEL_TO_BASE_XYZ)
    def pixel_to_base_xyz(self, u: float, v: float, depth_m: float) -> dict[str, Any]:
        self._call_log.append(f"pixel_to_base_xyz({u},{v},{depth_m})")
        return dict(self._pixel_result)

    @implements(GET_IMAGE)
    def get_image(self) -> Any:
        return self.env.get_observation().rgb

    @implements(ANALYZE_SCENE)
    def analyze_scene(self, object_name: str | None = None) -> dict[str, Any]:
        self._call_log.append(f"analyze_scene({object_name!r})")
        return {"ok": True, "objects": []}


class _OutcomeTruthApi(_OutcomeMockApi):
    """Mock api plus ``simulation.truth`` reads over a fixed entity table."""

    def __init__(self, env: MockArmEnv, entities: list[dict[str, Any]]) -> None:
        super().__init__(env)
        self._truth_entities = entities

    @implements(SIM_LIST_ENTITIES)
    def sim_list_entities(
        self,
        query: str = "",
        kind: str = "",
        limit: int = 20,
        offset: int = 0,
        snapshot_id: str = "",
    ) -> dict[str, Any]:
        return _list_truth(
            self._truth_entities,
            query=query,
            kind=kind,
            limit=limit,
            offset=offset,
            snapshot_id=snapshot_id,
        )

    @implements(SIM_GET_ROBOT_STATE)
    def sim_get_robot_state(self, snapshot_id: str = "") -> dict[str, Any]:
        # Same fixed envelope as list/entity. Do not call env.query_truth:
        # that mints a new snapshot_id and would not line up with this table.
        return {**_truth_envelope(snapshot_id), "robot": _fixed_robot_state()}

    @implements(SIM_GET_ENTITY_STATE)
    def sim_get_entity_state(self, entity_id: str, frame: str = "world", snapshot_id: str = "") -> dict[str, Any]:
        return _get_truth(self._truth_entities, entity_id, frame=frame, snapshot_id=snapshot_id)


def build_outcome_mock_session(
    *,
    with_truth: bool = False,
    block_name: str = "block",
    center_mm: tuple[float, float, float] = (0.0, 0.0, 20.0),
    size_mm: tuple[float, float, float] = (40.0, 40.0, 40.0),
) -> Any:
    """``MockArmEnv`` + api session. With truth, one block is listed and rendered."""
    from jiuwensymbiosis.agent.session import RobotSession

    if not with_truth:
        env = MockArmEnv()
        env.connect()
        return RobotSession(env=env, api=_OutcomeMockApi(env), name="outcome-mock")

    scene = _BlockScene(
        name=block_name,
        base_xy_mm=(center_mm[0], center_mm[1]),
        size_mm=size_mm,
        color=(200, 80, 40),
    )
    # objects on the scene lets MockArmEnv attach MockSceneTruth and set
    # instance-level simulation.truth; no class-level capability override.
    env = MockArmEnv(scene=scene)
    env.connect()
    api = _OutcomeTruthApi(env, [_block_entity(block_name, center_mm, size_mm)])
    return RobotSession(env=env, api=api, name="outcome-mock")


def _block_entity(
    name: str,
    center_mm: tuple[float, float, float],
    size_mm: tuple[float, float, float],
) -> dict[str, Any]:
    cx = center_mm[0] / 1000.0
    cy = center_mm[1] / 1000.0
    cz = center_mm[2] / 1000.0
    sx = size_mm[0] / 1000.0
    sy = size_mm[1] / 1000.0
    sz = size_mm[2] / 1000.0
    return {
        "entity_id": name,
        "name": name,
        "kind": "object",
        "category": None,
        "dynamic": False,
        "collision": False,
        "position_m": [cx, cy, 0.0],
        "center_m": [cx, cy, cz],
        "bounds_m": [[cx - sx / 2, cy - sy / 2, 0.0], [cx + sx / 2, cy + sy / 2, sz]],
        "frame": "world",
    }


def _fixed_robot_state() -> dict[str, Any]:
    """Fixed-arm authored root, matching MockSceneTruth._robot."""
    return {
        "position_m": [0.0, 0.0, 0.0],
        "body_yaw_rad": 0.0,
        "linear_velocity_m_s": [0.0, 0.0, 0.0],
        "angular_velocity_rad_s": [0.0, 0.0, 0.0],
        "position_reference": "authored_root",
    }


def _truth_envelope(snapshot_id: str, frame: str = "world") -> dict[str, Any]:
    return {
        "source": "simulation_ground_truth",
        "scene_instance_id": "outcome-mock",
        "reset_generation": 0,
        "snapshot_id": snapshot_id or "outcome-mock",
        "step": 0,
        "sim_time": 0.0,
        "captured_at": 0.0,
        "frame": frame,
        "units": {"length": "m", "angle": "rad", "time": "s"},
    }


def _list_truth(
    entities: Sequence[Mapping[str, Any]],
    *,
    query: str,
    kind: str,
    limit: int,
    offset: int,
    snapshot_id: str,
) -> dict[str, Any]:
    folded = str(query or "").casefold()
    rows: list[dict[str, Any]] = []
    for entity in entities:
        name = str(entity.get("name") or "")
        if folded and folded not in name.casefold():
            continue
        if kind and kind != entity.get("kind"):
            continue
        row: dict[str, Any] = {}
        for key in _LIST_FIELDS:
            row[key] = entity.get(key)
        rows.append(row)
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("invalid_pagination")
    if type(offset) is not int or offset < 0:
        raise ValueError("invalid_pagination")
    end = offset + limit
    page = rows[offset:end]
    next_offset = end if end < len(rows) else None
    return {
        **_truth_envelope(snapshot_id),
        "entities": page,
        "total": len(rows),
        "next_offset": next_offset,
    }


def _get_truth(
    entities: Sequence[Mapping[str, Any]],
    entity_id: str,
    *,
    frame: str,
    snapshot_id: str,
) -> dict[str, Any]:
    if frame not in {"world", "base"}:
        raise ValueError("frame_must_be_world_or_base")
    for entity in entities:
        if entity.get("entity_id") == entity_id:
            # The inline scene has no mobile base, so the base frame equals world.
            return {**_truth_envelope(snapshot_id, frame), "entity": dict(entity)}
    raise ValueError("unknown_entity_id")


__all__ = ["build_outcome_mock_session"]
