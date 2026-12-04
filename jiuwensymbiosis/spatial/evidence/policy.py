"""Persisted survey schema, association version and thresholds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MemoryPolicy:
    voxel_m: float = 0.03
    surface_distance_m: float = 0.09
    min_points: int = 12
    max_points: int = 4096
    min_overlap: float = 0.30
    min_score: float = 0.40
    ambiguity_margin: float = 0.12
    confirmation_translation_m: float = 0.05
    confirmation_rotation_rad: float = 0.15
    appearance_weight: float = 0.15

    def __post_init__(self) -> None:
        for name in ("voxel_m", "surface_distance_m", "confirmation_translation_m", "confirmation_rotation_rad"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"Invalid policy {name}")
        for name in ("min_overlap", "min_score", "ambiguity_margin"):
            if not np.isfinite(getattr(self, name)) or not 0 < getattr(self, name) < 1:
                raise ValueError(f"Invalid policy {name}")
        if not 3 <= self.min_points <= self.max_points or self.max_points > 100_000:
            raise ValueError("Invalid point budget")
        if not np.isfinite(self.appearance_weight) or not 0 <= self.appearance_weight <= 1:
            raise ValueError("Invalid appearance weight")


SCHEMA_VERSION = 2
SUPPORTED_READONLY_SCHEMAS = {"1", "2"}
ASSOCIATION_VERSION = "depth-supported-overlap-v9"

READONLY_ASSOCIATION_VERSIONS = frozenset(
    {
        "symmetric-surface-rgb-histogram-v2",
        "frustum-symmetric-surface-rgb-histogram-v3",
        "frustum-symmetric-surface-optional-appearance-v4",
        "frustum-symmetric-surface-optional-appearance-v5",
        "depth-visible-redundant-mask-symmetric-surface-v7",
        "depth-visible-redundant-mask-symmetric-surface-v8",
    }
)
