# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Read-only evidence supplied by an environment, independent of action APIs."""

from dataclasses import dataclass
from typing import Any, Literal, Protocol

Environment = Literal["hardware", "simulation", "mock", "unknown"]


@dataclass(frozen=True, slots=True)
class StateSample:
    """One measured token. Both times use the host's monotonic clock."""

    token: str
    effector: str | None
    value: bool | None
    basis: str
    sampled_at: float
    valid_until: float
    sequence: int | None = None
    source: Literal["device_observation", "action_feedback"] = "device_observation"


@dataclass(frozen=True, slots=True)
class FinalState:
    """An unknown or incomplete effector inventory is represented by None."""

    samples: tuple[StateSample, ...] = ()
    effectors: tuple[str, ...] | None = None


class TruthReader(Protocol):
    def query_truth(self, operation: str, params: dict[str, Any]) -> dict[str, Any]: ...
