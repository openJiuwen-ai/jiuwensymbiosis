# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Bind one simulation scene and pin all final entity facts to one verified snapshot."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, TypeGuard

from jiuwensymbiosis.api.outcome_result import finite_number, nonempty_text
from jiuwensymbiosis.api.outcome_spec import EntitySpec
from jiuwensymbiosis.contracts import (
    TRUTH_LENGTH_UNIT,
    TRUTH_SOURCE,
    TRUTH_UNKNOWN_ENTITY,
    TRUTH_WORLD_FRAME,
    SimulationSnapshotResult,
)

TruthQuery = Callable[[str, dict[str, Any]], SimulationSnapshotResult]


class EvidenceUnavailable(Exception):
    """A stable reason for missing evidence, independent of driver error text."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, slots=True)
class SceneBinding:
    scene_instance_id: str
    reset_generation: int
    snapshot_id: str
    step: int
    captured_at: float


@dataclass(frozen=True, slots=True)
class EntityFact:
    index: int
    entity_id: str | None
    exists: bool | None
    center_mm: tuple[float, float, float] | None
    snapshot_id: str | None
    step: int | None
    captured_at: float | None
    code: str | None = None


def _counter(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _binding(data: SimulationSnapshotResult) -> SceneBinding:
    """A third-party truth reader must still satisfy the snapshot contract at runtime."""
    if data.get("source") != TRUTH_SOURCE or data.get("frame") != TRUTH_WORLD_FRAME:
        raise EvidenceUnavailable("invalid_snapshot")
    units = data.get("units")
    if not isinstance(units, dict) or units.get("length") != TRUTH_LENGTH_UNIT:
        raise EvidenceUnavailable("invalid_snapshot")
    if not nonempty_text(data.get("scene_instance_id")) or not nonempty_text(data.get("snapshot_id")):
        raise EvidenceUnavailable("invalid_snapshot")
    if not _counter(data.get("reset_generation")) or not _counter(data.get("step")):
        raise EvidenceUnavailable("invalid_snapshot")
    if not finite_number(data.get("captured_at")) or data["captured_at"] < 0:
        raise EvidenceUnavailable("invalid_snapshot")
    return SceneBinding(
        data["scene_instance_id"], data["reset_generation"], data["snapshot_id"], data["step"], data["captured_at"]
    )


def _center(entity: dict[str, Any]) -> tuple[float, float, float] | None:
    coords = entity.get("center_m")
    if isinstance(coords, (list, tuple)) and len(coords) == 3 and all(map(finite_number, coords)):
        x, y, z = (v * 1000.0 for v in coords)
        if all(map(math.isfinite, (x, y, z))):
            return x, y, z
    return None


class _Snapshot:
    """Pin the first successful final query. Never restart pagination on another frame."""

    def __init__(self, query: TruthQuery, scene: SceneBinding) -> None:
        self._query = query
        self.scene = scene
        self.frame: SceneBinding | None = None
        self.names: dict[str, str] | None = None
        self.details: dict[str, dict[str, Any] | None] = {}

    def query(self, operation: str, **params: Any) -> SimulationSnapshotResult:
        if self.frame is not None:
            params["snapshot_id"] = self.frame.snapshot_id
        data = self._query(operation, params)
        frame = _binding(data)
        if (
            frame.scene_instance_id != self.scene.scene_instance_id
            or frame.reset_generation != self.scene.reset_generation
        ):
            raise EvidenceUnavailable("scene_changed")
        if self.frame is None:
            # Same provider clock. A stationary scene may produce a new snapshot at the same step.
            if (
                frame.snapshot_id == self.scene.snapshot_id
                or frame.step < self.scene.step
                or frame.captured_at < self.scene.captured_at
            ):
                raise EvidenceUnavailable("stale_snapshot")
        elif frame != self.frame:
            raise EvidenceUnavailable("snapshot_mismatch")
        self.frame = frame
        return data

    def inventory(self) -> dict[str, str]:
        if self.names is not None:
            return self.names
        names: dict[str, str] = {}
        total = None
        while True:
            page = self.query("list_entities", offset=len(names), limit=50)
            rows, count = page.get("entities"), page.get("total")
            if not _counter(count) or not isinstance(rows, list):
                raise EvidenceUnavailable("incomplete_pagination")
            if total is not None and total != count:
                raise EvidenceUnavailable("incomplete_pagination")
            total = count
            for row in rows:
                if (
                    not isinstance(row, dict)
                    or not nonempty_text(row.get("entity_id"))
                    or not isinstance(row.get("name"), str)
                ):
                    raise EvidenceUnavailable("incomplete_pagination")
                if row["entity_id"] in names:
                    raise EvidenceUnavailable("incomplete_pagination")
                names[row["entity_id"]] = row["name"]
            offset = page.get("next_offset")
            if offset is None and len(names) == total:
                self.names = names
                return names
            if not rows or not _counter(offset):
                raise EvidenceUnavailable("incomplete_pagination")
            if offset != len(names) or offset >= total:
                raise EvidenceUnavailable("incomplete_pagination")

    def detail(self, key: str) -> dict[str, Any] | None:
        if key not in self.details:
            try:
                entity = self.query("entity_state", entity_id=key, frame=TRUTH_WORLD_FRAME).get("entity")
            except EvidenceUnavailable as exc:
                if exc.code != TRUTH_UNKNOWN_ENTITY:
                    raise
                entity = None
            else:
                if (
                    not isinstance(entity, dict)
                    or entity.get("entity_id") != key
                    or entity.get("frame", TRUTH_WORLD_FRAME) != TRUTH_WORLD_FRAME
                ):
                    raise EvidenceUnavailable("invalid_entity")
            self.details[key] = entity
        return self.details[key]

    def fact(self, index: int, item: EntitySpec, *, summary_only: bool = False) -> EntityFact:
        key = item.entity_id
        geometry = item.min_height_mm is not None or item.center_mm is not None
        code = None
        exists: bool | None = None
        center = None
        if key is None:
            matches = [k for k, name in self.inventory().items() if name == item.name]
            if len(matches) > 1:
                code = "ambiguous_entity"
            elif not matches:
                exists = False
            else:
                key = matches[0]
        if key is not None:
            if self.names is None and self.detail(key) is None:
                self.inventory()  # An unbound unknown_entity_id is never proof of absence.
            exists = self.names is None or key in self.names
            if exists and geometry and not summary_only:
                center = _center(self.detail(key) or {})
                if center is None:
                    code = "missing_center"
        if self.frame is None:
            raise EvidenceUnavailable("invalid_snapshot")
        return EntityFact(
            index, key, exists, center, self.frame.snapshot_id, self.frame.step, self.frame.captured_at, code
        )


def capture_scene(query: TruthQuery) -> SceneBinding:
    """Record the scene identity before planning, without reusing this snapshot at task end."""
    return _binding(query("list_entities", {"limit": 1}))


def read_entities(query: TruthQuery, scene: SceneBinding, items: tuple[EntitySpec, ...]) -> list[EntityFact]:
    snapshot = _Snapshot(query, scene)
    if any(item.name is not None for item in items):
        snapshot.inventory()
    facts: list[EntityFact] = []
    failure = None
    for index, item in enumerate(items):
        if failure is None:
            try:
                facts.append(snapshot.fact(index, item))
                continue
            except EvidenceUnavailable as exc:
                failure = exc.code
        # A broken detail stops all new queries. A complete, verified inventory
        # still establishes existence independently of the missing geometry.
        if snapshot.names is not None:
            summary = snapshot.fact(index, item, summary_only=True)
            facts.append(replace(summary, code=summary.code or failure))
        else:
            facts.append(EntityFact(index, item.entity_id, None, None, None, None, None, failure))
    return facts
