# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Read-only evidence supplied by an environment, independent of action APIs."""

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from jiuwensymbiosis.contracts import SimulationSnapshotResult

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


@runtime_checkable
class FinalStateProvider(Protocol):
    """Optional Env capability. Declare final_state_effectors only for a known complete roster."""

    @property
    def final_state_tokens(self) -> frozenset[str]:
        """Measurements available to task acceptance, declared before connecting."""
        ...

    def read_final_state(
        self, tokens: frozenset[str], *, effector: str | None, deadline: float, sampled_after: float
    ) -> FinalState:
        """Measure strictly after sampled_after and return by deadline, both host monotonic times."""
        ...


class TruthReader(Protocol):
    """Read explicit simulation.truth snapshots, separate from body sensor observations."""

    @property
    def truth_authorized(self) -> bool:
        """Whether the current observation policy explicitly permits simulation truth."""
        ...

    def query_truth(self, operation: str, params: dict[str, Any]) -> SimulationSnapshotResult:
        """Use list_entities and entity_state on one scene and snapshot per read phase."""
        ...
