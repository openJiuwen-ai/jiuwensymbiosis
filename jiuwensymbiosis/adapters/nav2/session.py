# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Build a disconnected Nav2 session from a validated map snapshot."""

from jiuwensymbiosis.adapters._common.builder import make_builder
from jiuwensymbiosis.adapters.nav2.api import Ros2NavigationApi
from jiuwensymbiosis.adapters.nav2.config import Nav2Config
from jiuwensymbiosis.adapters.nav2.env import Ros2NavigationEnv


class _ConfiguredEnv(Ros2NavigationEnv):
    def __init__(self, cfg: Nav2Config) -> None:
        super().__init__(
            expected_map_binding=cfg.binding,
            map_reference_yaml=cfg.map_reference_yaml,
            endpoints=cfg.endpoints,
            use_sim_time=cfg.use_sim_time,
            env_overrides={"ROS_DOMAIN_ID": str(cfg.ros_domain_id)},
        )


def _resource_keys(cfg: Nav2Config) -> tuple[str, ...]:
    return (f"ros:{cfg.ros_domain_id}:/navigate_to_pose", f"ros:{cfg.ros_domain_id}:/spin")


build_nav2_session = make_builder(Nav2Config, _ConfiguredEnv, Ros2NavigationApi, resource_keys=_resource_keys)
