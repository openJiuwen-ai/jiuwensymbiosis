"""ROS localization adapter."""

from __future__ import annotations

from typing import Any

from jiuwensymbiosis.motion.navigation.map_binding import LocalizationStatus
from jiuwensymbiosis.ros2.navigation.nav_adapter import Ros2NavigationEnv


class Ros2AmclLocalizationProvider:
    """Body-independent AMCL localization provider backed by ``Ros2NavigationEnv``."""

    def __init__(self, env: Ros2NavigationEnv) -> None:
        self.env = env

    def get_status(self) -> LocalizationStatus:
        return self.env.get_localization_status()

    def reinitialize_global(self) -> tuple[bool, str, LocalizationStatus]:
        return self.env.reinitialize_global_localization()

    def spin_in_place(self, dyaw_rad: float) -> dict[str, Any]:
        return self.env.rotate_base_for_relocalization(dyaw_rad)
