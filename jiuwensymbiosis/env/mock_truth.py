# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Ground-truth queries for a Mock arm whose scene exposes objects.

Snapshots follow the simulation guide: at most 16 retained, each valid for
60 seconds, and every snapshot dies on reset. Coordinates are metres and
radians. A fixed arm's base is the authored root at the origin with yaw 0.
``frame="base"`` still rotates orientation and recomputes bounds by that yaw.
This does not talk to Genesis or MuJoCo.
"""

from __future__ import annotations

import hashlib
import math
import time
import uuid
from collections import OrderedDict
from typing import Any

from jiuwensymbiosis.simulators.truth_protocol import (
    TRUTH_EXPIRED_SNAPSHOT,
    TRUTH_LENGTH_UNIT,
    TRUTH_SOURCE,
    TRUTH_UNKNOWN_ENTITY,
    TRUTH_WORLD_FRAME,
)

_MAX_SNAPSHOTS = 16
_TTL_S = 60.0
# One mock command (move/home/servo_to_flange) is one step. No integrator; dt is 1 s.
_MOCK_DT_S = 1.0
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
# Genesis list_entities row (simulators/genesis/truth.py). Six keys only.
_LIST_ENTITY_KEYS = ("entity_id", "name", "kind", "category", "dynamic", "collision")


class MockSceneTruth:
    """Paged, snapshot-scoped truth for objects sitting on a scene with ``objects``."""

    def __init__(self, scene: Any) -> None:
        self._scene = scene
        self.scene_instance_id = uuid.uuid4().hex
        self.reset_generation = 0
        self._step = 0
        self._sim_time = 0.0
        self._snapshots: OrderedDict[str, dict] = OrderedDict()

    def invalidate(self) -> None:
        """Drop every snapshot. Called from ``MockArmEnv.reset``."""
        self.reset_generation += 1
        self.scene_instance_id = uuid.uuid4().hex
        self._step = 0
        self._sim_time = 0.0
        self._snapshots.clear()

    def advance(self, dt: float = _MOCK_DT_S) -> None:
        """Count one command. ``sim_time`` accumulates this ``dt``.

        The default is 1 second per step. Queries do not advance. Each
        ``move``, ``home``, and ``servo_to_flange`` call is one command.
        """
        if isinstance(dt, bool):
            raise ValueError("dt_must_be_positive_finite")
        if not isinstance(dt, (int, float)):
            raise ValueError("dt_must_be_positive_finite")
        if not math.isfinite(dt):
            raise ValueError("dt_must_be_positive_finite")
        if dt <= 0:
            raise ValueError("dt_must_be_positive_finite")
        self._step += 1
        self._sim_time += dt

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

    @staticmethod
    def _entity_id(index: int, name: str) -> str:
        # Index keeps two objects that share a name from collapsing to one id.
        raw = f"{index}\0{name}".encode()
        return hashlib.sha256(raw).hexdigest()[:20]

    @staticmethod
    def _robot() -> dict:
        """Fixed-arm authored root. The tool tip is not this frame."""
        return {
            "position_m": [0.0, 0.0, 0.0],
            "body_yaw_rad": 0.0,
            "linear_velocity_m_s": [0.0, 0.0, 0.0],
            "angular_velocity_rad_s": [0.0, 0.0, 0.0],
            "position_reference": "authored_root",
        }

    def _entities(self) -> dict[str, dict]:
        found: dict[str, dict] = {}
        for index, obj in enumerate(self._scene.objects):
            entity_id = self._entity_id(index, obj.name)
            sx, sy, sz = (float(v) / 1000.0 for v in obj.size_mm)
            # Footprint on the table plane (z=0) is the authored origin.
            # Geometric center sits at half height, matching Genesis wording.
            base_x = float(obj.base_xy_mm[0]) / 1000.0
            base_y = float(obj.base_xy_mm[1]) / 1000.0
            position = [base_x, base_y, 0.0]
            low = [base_x - sx / 2.0, base_y - sy / 2.0, 0.0]
            high = [base_x + sx / 2.0, base_y + sy / 2.0, sz]
            center = [(low[axis] + high[axis]) / 2.0 for axis in range(3)]
            found[entity_id] = {
                "entity_id": entity_id,
                "name": obj.name,
                "kind": str(getattr(obj, "kind", None) or "object"),
                "category": getattr(obj, "category", None),
                "semantic_source": "authored_name",
                "dynamic": False,
                "articulated": False,
                "collision": False,
                "position_m": position,
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "position_reference": "authored_origin",
                "bounds_m": [low, high],
                "center_m": center,
                "size_m": [sx, sy, sz],
                "frame": TRUTH_WORLD_FRAME,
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
                raise ValueError(TRUTH_EXPIRED_SNAPSHOT)
            return cached
        result = {
            "source": TRUTH_SOURCE,
            "scene_instance_id": self.scene_instance_id,
            "reset_generation": self.reset_generation,
            "snapshot_id": uuid.uuid4().hex,
            "step": self._step,
            "sim_time": float(self._sim_time),
            "captured_at": now,
            "frame": TRUTH_WORLD_FRAME,
            "units": {"length": TRUTH_LENGTH_UNIT, "angle": "rad", "time": "s"},
            "robot": self._robot(),
            "entities": self._entities(),
        }
        self._snapshots[result["snapshot_id"]] = result
        while len(self._snapshots) > _MAX_SNAPSHOTS:
            self._snapshots.popitem(last=False)
        return result

    @staticmethod
    def _list_entities(snapshot: dict, params: dict) -> dict:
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
        end = offset + limit
        page = matched[offset:end]
        listed = [{key: entity[key] for key in _LIST_ENTITY_KEYS} for entity in page]
        next_offset = end if end < len(matched) else None
        return {"entities": listed, "total": len(matched), "next_offset": next_offset}

    @staticmethod
    def _entity_state(snapshot: dict, params: dict) -> dict:
        entity_id = params.get("entity_id")
        entity = snapshot["entities"].get(entity_id)
        if entity is None:
            raise ValueError(TRUTH_UNKNOWN_ENTITY)
        frame = params.get("frame") or "world"
        if frame not in {"world", "base"}:
            raise ValueError("frame_must_be_world_or_base")
        if frame == "base":
            entity = _in_base(entity, snapshot["robot"])
        else:
            entity = dict(entity)
        return {"frame": frame, "entity": entity}


def _quat_multiply(left: list[float], right: list[float]) -> list[float]:
    w, x, y, z = left
    v, i, j, k = right
    return [
        w * v - x * i - y * j - z * k,
        w * i + x * v + y * k - z * j,
        w * j - x * k + y * v + z * i,
        w * k + x * j - y * i + z * v,
    ]


def _rotate_xy(x: float, y: float, z: float, cos_y: float, sin_y: float) -> list[float]:
    """Yaw rotation into the base frame. +X forward, +Y left, +Z up."""
    return [cos_y * x + sin_y * y, -sin_y * x + cos_y * y, z]


def _in_base(entity: dict, robot: dict) -> dict:
    """Express origin, orientation and bounds in the arm base frame.

    Quaternion uses the same left-multiply as Genesis ``in_base`` (yaw about +Z
    by ``-body_yaw_rad``). Bounds corners move with that rotation, then
    ``center_m`` and ``size_m`` are recomputed from the new box.
    """
    yaw = float(robot["body_yaw_rad"])
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    anchor = robot["position_m"]
    dx = entity["position_m"][0] - anchor[0]
    dy = entity["position_m"][1] - anchor[1]
    dz = entity["position_m"][2] - anchor[2]
    out = dict(entity)
    out["position_m"] = _rotate_xy(dx, dy, dz, cos_y, sin_y)
    out["quaternion_wxyz"] = _quat_multiply(
        [math.cos(yaw / 2.0), 0.0, 0.0, -math.sin(yaw / 2.0)],
        [float(v) for v in entity["quaternion_wxyz"]],
    )
    bounds = entity.get("bounds_m")
    if bounds is not None:
        low, high = bounds
        rotated: list[list[float]] = []
        for x in (low[0], high[0]):
            for y in (low[1], high[1]):
                for z in (low[2], high[2]):
                    rotated.append(_rotate_xy(x - anchor[0], y - anchor[1], z - anchor[2], cos_y, sin_y))
        new_low = [min(point[axis] for point in rotated) for axis in range(3)]
        new_high = [max(point[axis] for point in rotated) for axis in range(3)]
        out["bounds_m"] = [new_low, new_high]
        out["center_m"] = [(new_low[axis] + new_high[axis]) / 2.0 for axis in range(3)]
        out["size_m"] = [new_high[axis] - new_low[axis] for axis in range(3)]
    out["frame"] = "base"
    return out
