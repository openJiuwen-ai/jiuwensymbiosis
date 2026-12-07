# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Ground-truth queries for a Mock arm that has a MockScene attached.

Snapshots follow the simulation guide: at most 16 retained, each valid for
60 seconds, and every snapshot dies on reset. Coordinates are metres and
radians. This does not talk to Genesis or MuJoCo.
"""

from __future__ import annotations

import hashlib
import math
import time
import uuid
from collections import OrderedDict
from typing import Any


_MAX_SNAPSHOTS = 16
_TTL_S = 60.0
_CONTRACT_KEYS = (
    "source",
    "scene_instance_id",
    "reset_generation",
    "snapshot_id",
    "step",
    "sim_time",
    "captured_at",
    "frame",
    "units",
)


class MockSceneTruth:
    """Paged, snapshot-scoped truth for objects sitting on a ``MockScene``."""

    def __init__(self, env: Any, scene: Any) -> None:
        self._env = env
        self._scene = scene
        self.scene_instance_id = uuid.uuid4().hex
        self.reset_generation = 0
        self._step = 0
        self._snapshots: OrderedDict[str, dict] = OrderedDict()

    def invalidate(self) -> None:
        """Drop every snapshot. Called from ``MockArmEnv.reset``."""
        self.reset_generation += 1
        self.scene_instance_id = uuid.uuid4().hex
        self._step = 0
        self._snapshots.clear()

    def query(self, operation: str, params: dict | None = None) -> dict:
        params = params or {}
        snapshot_id = params.get("snapshot_id") or None
        snapshot = self._snapshot(snapshot_id)
        meta = {key: snapshot[key] for key in _CONTRACT_KEYS}
        if operation == "list_entities":
            return {**meta, **self._list_entities(snapshot, params)}
        if operation == "robot_state":
            return {**meta, "robot": dict(snapshot["robot"])}
        if operation == "entity_state":
            return {**meta, **self._entity_state(snapshot, params)}
        raise ValueError("unknown_scene_query")

    def _entity_id(self, index: int, name: str) -> str:
        # Index keeps two objects that share a name from collapsing to one id.
        raw = f"{index}\0{name}".encode()
        return hashlib.sha256(raw).hexdigest()[:20]

    def _robot(self) -> dict:
        pose = self._env.get_observation().pose or {}
        yaw_deg = float(pose.get("r", pose.get("rz", 0.0)) or 0.0)
        return {
            "position_m": [
                float(pose.get("x", 0.0)) / 1000.0,
                float(pose.get("y", 0.0)) / 1000.0,
                float(pose.get("z", 0.0)) / 1000.0,
            ],
            "body_yaw_rad": math.radians(yaw_deg),
            "linear_velocity_m_s": [0.0, 0.0, 0.0],
            "angular_velocity_rad_s": [0.0, 0.0, 0.0],
            "position_reference": "mock_arm_tip",
        }

    def _entities(self) -> dict[str, dict]:
        found: dict[str, dict] = {}
        for index, obj in enumerate(self._scene.objects):
            entity_id = self._entity_id(index, obj.name)
            sx, sy, sz = (float(v) for v in obj.size_mm)
            x_mm, y_mm = obj.base_xy_mm
            found[entity_id] = {
                "entity_id": entity_id,
                "name": obj.name,
                "kind": str(getattr(obj, "kind", None) or "object"),
                "position_m": [x_mm / 1000.0, y_mm / 1000.0, (sz / 2.0) / 1000.0],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "size_m": [sx / 1000.0, sy / 1000.0, sz / 1000.0],
                "frame": "world",
            }
        return found

    def _snapshot(self, snapshot_id: str | None) -> dict:
        now = time.monotonic()
        for key, value in list(self._snapshots.items()):
            expired = now - value["captured_at"] > _TTL_S
            reset = value["reset_generation"] != self.reset_generation
            if expired or reset:
                del self._snapshots[key]
        if snapshot_id:
            cached = self._snapshots.get(snapshot_id)
            if cached is None:
                raise ValueError("snapshot_expired_or_scene_reset")
            return cached
        self._step += 1
        robot = self._robot()
        result = {
            "source": "simulation_ground_truth",
            "scene_instance_id": self.scene_instance_id,
            "reset_generation": self.reset_generation,
            "snapshot_id": uuid.uuid4().hex,
            "step": self._step,
            "sim_time": float(self._step),
            "captured_at": now,
            "frame": "world",
            "units": {"length": "m", "angle": "rad", "time": "s"},
            "robot": robot,
            "entities": self._entities(),
        }
        self._snapshots[result["snapshot_id"]] = result
        while len(self._snapshots) > _MAX_SNAPSHOTS:
            self._snapshots.popitem(last=False)
        return result

    def _list_entities(self, snapshot: dict, params: dict) -> dict:
        limit = params.get("limit", 20)
        offset = params.get("offset", 0)
        if type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("invalid_pagination")
        if type(offset) is not int or offset < 0:
            raise ValueError("invalid_pagination")
        query = str(params.get("query") or "").casefold()
        kind = str(params.get("kind") or "")
        matched = [
            entity
            for entity in snapshot["entities"].values()
            if query in entity["name"].casefold() and (not kind or kind == entity["kind"])
        ]
        page = matched[offset : offset + limit]
        listed = [
            {
                "entity_id": entity["entity_id"],
                "name": entity["name"],
                "kind": entity["kind"],
                "position_m": list(entity["position_m"]),
                "size_m": list(entity["size_m"]),
            }
            for entity in page
        ]
        next_offset = offset + limit if offset + limit < len(matched) else None
        return {"entities": listed, "total": len(matched), "next_offset": next_offset}

    def _entity_state(self, snapshot: dict, params: dict) -> dict:
        entity_id = params.get("entity_id")
        entity = snapshot["entities"].get(entity_id)
        if entity is None:
            raise ValueError("unknown_entity_id")
        frame = params.get("frame") or "world"
        if frame not in {"world", "base"}:
            raise ValueError("frame_must_be_world_or_base")
        if frame == "base":
            entity = _in_base(entity, snapshot["robot"])
        else:
            entity = dict(entity)
        return {"frame": frame, "entity": entity}


def _in_base(entity: dict, robot: dict) -> dict:
    """Express an entity pose in the arm tip frame. +X forward, +Y left, +Z up."""
    yaw = float(robot["body_yaw_rad"])
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    anchor = robot["position_m"]
    dx = entity["position_m"][0] - anchor[0]
    dy = entity["position_m"][1] - anchor[1]
    dz = entity["position_m"][2] - anchor[2]
    out = dict(entity)
    out["position_m"] = [cos_y * dx + sin_y * dy, -sin_y * dx + cos_y * dy, dz]
    out["frame"] = "base"
    return out
