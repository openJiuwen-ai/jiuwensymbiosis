# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Joint command validation shared by the motion rail, environments and drivers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real

from jiuwensymbiosis.errors import SAFETY_REJECTED, PreDispatchRefusal


def joint_position(label: str, raw: object, *, code: str = SAFETY_REJECTED) -> float:
    """Validate a finite position, letting the caller distinguish feedback from commands."""
    if isinstance(raw, bool) or not isinstance(raw, Real):
        raise PreDispatchRefusal(f"{label} is not a number: {raw!r}", code=code)
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PreDispatchRefusal(f"{label} cannot be represented as a finite position", code=code) from exc
    if not math.isfinite(value):
        raise PreDispatchRefusal(f"{label} is non-finite: {value!r}", code=code)
    return value


def normalize_joint_targets(targets: object) -> dict[str, float]:
    """Validate the complete command before any read-modify-write or dispatch."""
    if targets is None:
        raise PreDispatchRefusal("missing required joint targets")
    if not isinstance(targets, Mapping):
        raise PreDispatchRefusal(f"targets must be a mapping of joint name to position, got {type(targets).__name__}")
    if not targets:
        raise PreDispatchRefusal("targets is empty — name at least one joint to move")
    positions = {}
    for name, raw in targets.items():
        if not isinstance(name, str) or not name:
            raise PreDispatchRefusal(f"joint name must be a non-empty string, got {name!r}")
        positions[name] = joint_position(name, raw)
    return positions
