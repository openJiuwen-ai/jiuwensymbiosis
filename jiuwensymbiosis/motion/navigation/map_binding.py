# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Canonical map-fingerprint binding for spatial memory and localization gating.

Pure Subsystem-A contract with zero external ``jiuwen_memory`` or ROS 2 dependencies.
Prevents cross-scene mismatch when distinct environments share the same ``map`` frame name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jiuwensymbiosis.motion.navigation.map_fingerprint import compute_map_fingerprint as compute_map_fingerprint


@dataclass(frozen=True)
class MapBinding:
    """Immutable binding between a spatial-memory snapshot and a concrete occupancy map."""

    scene_id: str
    source_run_id: str
    map_fingerprint: str
    map_frame: str = "map"
    alignment_source: str = "same_run_map"

    def __post_init__(self) -> None:
        for name in ("scene_id", "source_run_id", "map_fingerprint", "map_frame", "alignment_source"):
            val = getattr(self, name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"MapBinding.{name} must be a nonempty string")
        if self.alignment_source != "same_run_map" and not self.alignment_source.startswith("frame_alignment:"):
            raise ValueError(
                f"Invalid alignment_source: {self.alignment_source!r}; "
                "expected 'same_run_map' or 'frame_alignment:<id>'"
            )

    def matches(self, other: MapBinding) -> bool:
        """Return True iff both bindings refer to the exact same scene, run, map fingerprint, and frame."""
        return (
            self.scene_id == other.scene_id
            and self.source_run_id == other.source_run_id
            and self.map_fingerprint == other.map_fingerprint
            and self.map_frame == other.map_frame
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "scene_id": self.scene_id,
            "source_run_id": self.source_run_id,
            "map_fingerprint": self.map_fingerprint,
            "map_frame": self.map_frame,
            "alignment_source": self.alignment_source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MapBinding:
        return cls(
            scene_id=str(data["scene_id"]),
            source_run_id=str(data["source_run_id"]),
            map_fingerprint=str(data["map_fingerprint"]),
            map_frame=str(data.get("map_frame", "map")),
            alignment_source=str(data.get("alignment_source", "same_run_map")),
        )

    @classmethod
    def from_run_dir(
        cls,
        run_dir: Path | str,
        *,
        scene_id: str,
        source_run_id: str | None = None,
        map_frame: str = "map",
        alignment_source: str = "same_run_map",
    ) -> MapBinding:
        root = Path(run_dir).resolve()
        map_dir = root / "map"
        fp = compute_map_fingerprint(map_dir / "map.yaml", map_dir / "map.pgm")
        return cls(
            scene_id=scene_id,
            source_run_id=source_run_id or root.name,
            map_fingerprint=fp,
            map_frame=map_frame,
            alignment_source=alignment_source,
        )


VALID_LOCALIZATION_STATES = frozenset({"localized", "unlocalized", "degraded", "lost"})


@dataclass(frozen=True)
class LocalizationStatus:
    """Live robot localization state bound to a concrete ``MapBinding`` and epoch."""

    state: str
    map_binding: MapBinding
    localization_epoch: int
    valid_stamp_ns: int
    pose_xy_yaw: tuple[float, float, float]
    xy_std_m: float
    yaw_std_rad: float
    tf_publisher: str = "nav2_amcl"

    def __post_init__(self) -> None:
        if self.state not in VALID_LOCALIZATION_STATES:
            raise ValueError(
                f"Invalid LocalizationStatus.state: {self.state!r}; expected one of {sorted(VALID_LOCALIZATION_STATES)}"
            )
        if self.localization_epoch < 0:
            raise ValueError("localization_epoch must be non-negative")
        if self.valid_stamp_ns < 0:
            raise ValueError("valid_stamp_ns must be non-negative")
        if len(self.pose_xy_yaw) != 3:
            raise ValueError("pose_xy_yaw must have 3 elements (x, y, yaw_rad)")
        if not all(math.isfinite(float(v)) for v in self.pose_xy_yaw):
            raise ValueError("pose_xy_yaw values must be finite")
        if not math.isfinite(float(self.xy_std_m)) or self.xy_std_m < 0.0:
            raise ValueError("xy_std_m must be finite and non-negative")
        if not math.isfinite(float(self.yaw_std_rad)) or self.yaw_std_rad < 0.0:
            raise ValueError("yaw_std_rad must be finite and non-negative")
        if not self.tf_publisher.strip():
            raise ValueError("tf_publisher must be a nonempty string")

    def is_navigable(
        self,
        expected_binding: MapBinding,
        *,
        expected_epoch: int | None = None,
        max_xy_std_m: float = 0.35,
        max_yaw_std_rad: float = 0.25,
    ) -> tuple[bool, str]:
        """Fail-closed check used at both viewpoint planning and Nav2 dispatch."""
        if not self.map_binding.matches(expected_binding):
            return (
                False,
                (
                    f"map_binding_mismatch: live=({self.map_binding.scene_id},"
                    f"{self.map_binding.source_run_id},{self.map_binding.map_fingerprint}) "
                    f"!= expected=({expected_binding.scene_id},"
                    f"{expected_binding.source_run_id},{expected_binding.map_fingerprint})"
                ),
            )
        if expected_epoch is not None and self.localization_epoch != expected_epoch:
            return (
                False,
                f"localization_epoch_changed: live={self.localization_epoch} != expected={expected_epoch}",
            )
        if self.valid_stamp_ns <= 0:
            return False, "localization_missing_timestamp"
        if self.state != "localized":
            return False, f"localization_not_ready:{self.state}"
        if not all(math.isfinite(float(v)) for v in self.pose_xy_yaw):
            return False, "localization_nonfinite_pose"
        if not (math.isfinite(float(self.xy_std_m)) and self.xy_std_m >= 0.0 and math.isfinite(float(max_xy_std_m))):
            return False, f"localization_covariance_nonfinite:xy_std_m={self.xy_std_m}"
        if not (
            math.isfinite(float(self.yaw_std_rad)) and self.yaw_std_rad >= 0.0 and math.isfinite(float(max_yaw_std_rad))
        ):
            return False, f"localization_covariance_nonfinite:yaw_std_rad={self.yaw_std_rad}"
        if not (self.xy_std_m <= max_xy_std_m):
            return False, f"localization_covariance_degraded:xy_std_m={self.xy_std_m:.3f}>{max_xy_std_m:.3f}"
        if not (self.yaw_std_rad <= max_yaw_std_rad):
            return False, f"localization_covariance_degraded:yaw_std_rad={self.yaw_std_rad:.3f}>{max_yaw_std_rad:.3f}"
        return True, "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "map_binding": self.map_binding.to_dict(),
            "localization_epoch": self.localization_epoch,
            "valid_stamp_ns": self.valid_stamp_ns,
            "pose_xy_yaw": [round(float(v), 4) for v in self.pose_xy_yaw],
            "xy_std_m": round(float(self.xy_std_m), 4),
            "yaw_std_rad": round(float(self.yaw_std_rad), 4),
            "tf_publisher": self.tf_publisher,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LocalizationStatus:
        pose = data["pose_xy_yaw"]
        return cls(
            state=str(data["state"]),
            map_binding=MapBinding.from_dict(data["map_binding"]),
            localization_epoch=int(data["localization_epoch"]),
            valid_stamp_ns=int(data["valid_stamp_ns"]),
            pose_xy_yaw=(float(pose[0]), float(pose[1]), float(pose[2])),
            xy_std_m=float(data["xy_std_m"]),
            yaw_std_rad=float(data["yaw_std_rad"]),
            tf_publisher=str(data.get("tf_publisher", "nav2_amcl")),
        )
