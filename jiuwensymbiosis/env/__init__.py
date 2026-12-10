# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Hardware contract and the in-memory bodies.

The offline dual-arm names are loaded on first access. That module imports the
action vocabulary, and the vocabulary's decorator module imports ``env.base``
while it is still initializing. Importing the dual-arm body from this file at
import time would cycle. The type-checking import below is not executed at runtime.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from jiuwensymbiosis.env.base import BaseRobotEnv, RobotObservation
from jiuwensymbiosis.env.mock import MockArmEnv

if TYPE_CHECKING:
    # ``X as X`` re-exports the name. Without it, ``__getattr__ -> Any`` types the import as Any.
    from jiuwensymbiosis.env.mock_dual_arm import MockDualArmApi as MockDualArmApi
    from jiuwensymbiosis.env.mock_dual_arm import MockDualArmEnv as MockDualArmEnv
    from jiuwensymbiosis.env.mock_dual_arm import MockDualArmSession as MockDualArmSession
    from jiuwensymbiosis.env.mock_dual_arm import WorldBox as WorldBox
    from jiuwensymbiosis.env.mock_dual_arm import build_mock_dual_arm_session as build_mock_dual_arm_session

__all__ = [
    "BaseRobotEnv",
    "MockArmEnv",
    "MockDualArmApi",
    "MockDualArmEnv",
    "MockDualArmSession",
    "RobotObservation",
    "WorldBox",
    "build_mock_dual_arm_session",
]

_DUAL_ARM_EXPORTS = frozenset(
    {
        "MockDualArmApi",
        "MockDualArmEnv",
        "MockDualArmSession",
        "WorldBox",
        "build_mock_dual_arm_session",
    }
)


def __getattr__(name: str) -> Any:
    """Import one offline dual-arm name the first time it is used."""
    if name not in _DUAL_ARM_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from jiuwensymbiosis.env.mock_dual_arm import (
        MockDualArmApi,
        MockDualArmEnv,
        MockDualArmSession,
        WorldBox,
        build_mock_dual_arm_session,
    )

    exports = {
        "MockDualArmApi": MockDualArmApi,
        "MockDualArmEnv": MockDualArmEnv,
        "MockDualArmSession": MockDualArmSession,
        "WorldBox": WorldBox,
        "build_mock_dual_arm_session": build_mock_dual_arm_session,
    }
    globals().update(exports)
    # ``name`` was checked against ``_DUAL_ARM_EXPORTS`` before the import.
    # A missing key is not a valid export, so surface the same AttributeError.
    value = exports.get(name)
    if value is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return value


def __dir__() -> list[str]:
    """Include the lazy dual-arm names before they have been imported."""
    return sorted(set(globals()) | _DUAL_ARM_EXPORTS)
