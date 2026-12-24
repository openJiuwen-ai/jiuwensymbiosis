# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Immutable task evidence requirements and static truth admission."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Literal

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
