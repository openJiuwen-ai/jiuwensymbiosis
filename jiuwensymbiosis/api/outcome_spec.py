# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Immutable task evidence requirements and static truth admission."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, fields
from typing import Any, Literal

from jiuwensymbiosis.api.state import EXCLUDES, PAYLOAD_TOKENS, validate_tokens
from jiuwensymbiosis.env.base import env_capabilities
from jiuwensymbiosis.env.final_state import Environment


@dataclass(frozen=True, slots=True)
class EntitySpec:
    entity_id: str | None = None
    name: str | None = None
    exists: bool = True
    min_height_mm: float | None = None
    center_mm: tuple[float, float, float] | None = None
    tolerance_mm: float | None = None
    evidence: Literal["simulation.truth"] = "simulation.truth"


@dataclass(frozen=True, slots=True)
class OutcomeSpec:
    sequence_ok: bool = False
    requires: tuple[str, ...] = ()
    forbids: tuple[str, ...] = ()
    effector: str | None = None
    entities: tuple[EntitySpec, ...] = ()


def preflight_error(
    spec: OutcomeSpec, *, environment: Environment, capabilities: AbstractSet[str], authorized: bool, has_reader: bool
) -> str | None:
    """Judge only declared capabilities and policy, without connecting to the device."""
    if spec.entities and not (
        environment in ("simulation", "mock")
        and "simulation.truth" in capabilities
        and authorized is True
        and has_reader
    ):
        return "simulation_truth_unavailable"
    return None


def declared_effectors(spec: OutcomeSpec, env: Any) -> frozenset[str] | None:
    """Freeze the complete roster only for checks that depend on payload scope."""
    if PAYLOAD_TOKENS.isdisjoint((*spec.requires, *spec.forbids)):
        return None
    names = getattr(env, "final_state_effectors", None)
    return frozenset(names) if isinstance(names, AbstractSet) else None


def env_preflight_error(spec: OutcomeSpec, *, environment: Environment, env: Any) -> str | None:
    """Reject impossible checks before connecting or planning, without sampling the device."""
    if spec.entities:
        if environment not in ("simulation", "mock"):
            return "simulation_truth_unavailable"
        error = preflight_error(
            spec,
            environment=environment,
            capabilities=env_capabilities(env),
            authorized=getattr(env, "truth_authorized", False),
            has_reader=callable(getattr(env, "query_truth", None)),
        )
        if error:
            return error
    if spec.requires or spec.forbids:
        available = getattr(env, "final_state_tokens", None)
        reader = getattr(env, "read_final_state", None)
        if not isinstance(available, AbstractSet) or not callable(reader):
            return "final_state_unavailable"
        requested = {*spec.requires, *spec.forbids}
        if not requested <= available:
            return "final_state_unavailable"
        if spec.effector is not None:
            effectors = declared_effectors(spec, env)
            if effectors is not None and spec.effector not in effectors:
                return "final_state_unavailable"
    return None


def _object(pairs: Iterable[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"outcome: duplicate key {key!r}")
        result[key] = value
    return result


def _yaml(text: str) -> object:
    import yaml

    class Loader(yaml.SafeLoader):
        def construct_mapping(self, node: Any, deep: bool = False) -> dict[str, object]:
            # Inspect keys before SafeLoader flattens a merge or builds a dict.
            for key, _ in node.value:
                if key.tag == "tag:yaml.org,2002:merge":
                    raise ValueError("outcome: YAML merge keys are not allowed")
                if key.tag != "tag:yaml.org,2002:str":
                    raise ValueError("outcome: mapping keys must be strings")
            return _object(self.construct_pairs(node, deep=deep))

    try:
        loader = Loader(text)
        try:
            return loader.get_single_data()
        finally:
            loader.dispose()
    except yaml.YAMLError as exc:
        raise ValueError(f"outcome: invalid YAML: {exc}") from exc


def load_outcome(text: str, *, file_format: Literal["json", "yaml"]) -> OutcomeSpec:
    """Load a single wrapped declaration without silently overwriting duplicate keys."""
    if not isinstance(text, str):
        raise ValueError("outcome: expected text")
    try:
        if file_format == "json":
            data = json.loads(text, object_pairs_hook=_object)
        elif file_format == "yaml":
            data = _yaml(text)
        else:
            raise ValueError("outcome: expected json or yaml")
    except RecursionError as exc:
        raise ValueError("outcome: declaration nested too deeply") from exc
    if not isinstance(data, Mapping) or set(data) != {"outcome"}:
        raise ValueError("outcome: expected only the root key 'outcome'")
    return parse_outcome(data["outcome"])


def _mapping(data: object, path: str, cls: type[OutcomeSpec] | type[EntitySpec]) -> Mapping[str, object]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: expected an object")
    allowed = {field.name for field in fields(cls)}
    for key in data:
        if not isinstance(key, str) or key not in allowed:
            raise ValueError(f"{path}.{key}: unknown field")
    return data


def _name(data: Mapping[str, object], field: str, path: str) -> str | None:
    if field not in data:
        return None
    value = data[field]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}.{field}: expected a nonempty string")
    return value


def _number(value: object, path: str) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{path}: expected a finite number")


def _entity(data: object, index: int) -> EntitySpec:
    path = f"outcome.entities[{index}]"
    item = _mapping(data, path, EntitySpec)
    key, name = _name(item, "entity_id", path), _name(item, "name", path)
    if (key is None) == (name is None):
        raise ValueError(f"{path}: specify exactly one of entity_id or name")
    if item.get("evidence") != "simulation.truth":
        raise ValueError(f"{path}.evidence: expected simulation.truth")
    exists = item.get("exists", True)
    if not isinstance(exists, bool):
        raise ValueError(f"{path}.exists: expected a boolean")
    if not exists and item.keys() & {"min_height_mm", "center_mm", "tolerance_mm"}:
        raise ValueError(f"{path}.exists: absence cannot be combined with geometry")
    height = _number(item["min_height_mm"], f"{path}.min_height_mm") if "min_height_mm" in item else None
    if ("center_mm" in item) != ("tolerance_mm" in item):
        raise ValueError(f"{path}: center_mm and tolerance_mm must be supplied together")
    center = None
    tolerance = None
    if "center_mm" in item:
        coords = item["center_mm"]
        if not isinstance(coords, list) or len(coords) != 3:
            raise ValueError(f"{path}.center_mm: expected three coordinates")
        x, y, z = (_number(v, f"{path}.center_mm[{i}]") for i, v in enumerate(coords))
        center = (x, y, z)
        tolerance = _number(item["tolerance_mm"], f"{path}.tolerance_mm")
        if tolerance < 0:
            raise ValueError(f"{path}.tolerance_mm: expected a nonnegative number")
    return EntitySpec(key, name, exists, height, center, tolerance)


def _items(data: Mapping[str, object], field: str) -> list[object]:
    values = data.get(field, [])
    if not isinstance(values, list):
        raise ValueError(f"outcome.{field}: expected a list")
    return values


def _tokens(data: Mapping[str, object], field: str) -> tuple[str, ...]:
    tokens: list[str] = []
    for i, value in enumerate(_items(data, field)):
        if not isinstance(value, str) or value in tokens:
            raise ValueError(f"outcome.{field}[{i}]: expected a unique string")
        tokens.append(value)
    return validate_tokens(tokens, field=field, owner="outcome")


def parse_outcome(data: Mapping[str, object]) -> OutcomeSpec:
    """Validate the unwrapped Python argument and retain no caller-owned containers."""
    data = _mapping(data, "outcome", OutcomeSpec)
    if "sequence_ok" in data and data["sequence_ok"] is not True:
        raise ValueError("outcome.sequence_ok: only true is allowed")
    effector = _name(data, "effector", "outcome")
    requires, forbids = _tokens(data, "requires"), _tokens(data, "forbids")
    for token in requires:
        if token in forbids:
            raise ValueError(f"outcome.forbids: {token} is also required")
        if set(requires).intersection(EXCLUDES.get(token, ())):
            raise ValueError(f"outcome.requires: mutually exclusive states including {token}")
    entities = tuple(_entity(item, i) for i, item in enumerate(_items(data, "entities")))
    if len(set(entities)) != len(entities):
        raise ValueError("outcome.entities: duplicate condition")
    if not (requires or forbids or entities):
        raise ValueError("outcome: requires, forbids or entities must include a final condition")
    return OutcomeSpec("sequence_ok" in data, requires, forbids, effector, entities)


def outcome_data(spec: OutcomeSpec) -> dict[str, object]:
    """Return a detached canonical JSON declaration suitable for request identity."""
    data: dict[str, object] = {}
    if spec.sequence_ok:
        data["sequence_ok"] = True
    if spec.effector is not None:
        data["effector"] = spec.effector
    if spec.requires:
        data["requires"] = list(spec.requires)
    if spec.forbids:
        data["forbids"] = list(spec.forbids)
    if spec.entities:
        entities = []
        for item in spec.entities:
            row = {f.name: getattr(item, f.name) for f in fields(item) if getattr(item, f.name) is not None}
            if item.center_mm is not None:
                row["center_mm"] = list(item.center_mm)
            entities.append(row)
        data["entities"] = entities
    return data
