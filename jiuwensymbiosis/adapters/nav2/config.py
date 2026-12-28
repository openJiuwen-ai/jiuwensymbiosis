# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Source-relative configuration for a known-map Nav2 session."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from jiuwensymbiosis.adapters._common.config import load_yaml_config
from jiuwensymbiosis.motion.navigation.map_binding import MapBinding, compute_map_fingerprint
from jiuwensymbiosis.ros2.contracts import Nav2Endpoints


@dataclass(frozen=True)
class Nav2Config:
    path_fields: ClassVar = ("map_reference_yaml",)
    name: str
    binding: MapBinding
    map_reference_yaml: Path
    ros_domain_id: int
    endpoints: Nav2Endpoints
    use_sim_time: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> Nav2Config:
        return load_yaml_config(cls, path)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Nav2Config:
        if data.get("adapter", "nav2") != "nav2":
            raise ValueError("Expected adapter nav2")
        for key in ("map_reference_yaml", "scene_id", "source_run_id"):
            if not isinstance(data.get(key), str) or not data[key].strip():
                raise ValueError(f"Missing Nav2 configuration value: {key}")
        path = Path(data["map_reference_yaml"]).resolve()
        clock = data.get("use_sim_time", True)
        domain = data["ros_domain_id"] if "ros_domain_id" in data else int(os.environ.get("ROS_DOMAIN_ID", "0"))
        valid_domain = isinstance(domain, int) and not isinstance(domain, bool) and domain >= 0
        if not isinstance(clock, bool) or not valid_domain:
            raise ValueError("Invalid Nav2 clock or ROS domain")
        binding = MapBinding(
            data["scene_id"],
            data["source_run_id"],
            compute_map_fingerprint(path),
            map_frame=data.get("map_frame", "map"),
        )
        endpoints = Nav2Endpoints(**data.get("endpoints", {}))
        return cls(data.get("name", "nav2"), binding, path, domain, endpoints, clock)
