"""Validated exploration controls shared by the workbench and standalone ROS processes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

RATES = {"1x": 1.0, "2x": 2.0, "4x": 4.0, "max": None}
# "max" runs the simulator unthrottled; bound its real-time factor conservatively for wall-clock protection.
MAX_RATE_SCALE_BOUND = 8.0
NAV2_COSTMAP_UPDATE_TIMEOUT_WALL_S = 0.30


def rate_scale(rate: str) -> float:
    """Upper bound of the sim/wall real-time factor implied by a requested rate."""
    value = RATES.get(rate)
    return MAX_RATE_SCALE_BOUND if value is None and rate in RATES else float(value or 1.0)


def costmap_update_timeout_sim_s(rate: str) -> float:
    """Nav2 ``costmap_update_timeout`` (sim seconds) keeping >= 0.30 wall seconds at ``rate``."""
    return round(NAV2_COSTMAP_UPDATE_TIMEOUT_WALL_S * max(1.0, rate_scale(rate)), 3)


@dataclass(frozen=True)
class Speed:
    forward: float
    lateral: float
    angular: float
    accel: float
    angular_accel: float
    capture_factor: float

    def navigation(self, *, rate: str = "1x", include_costmap_timeout: bool = True) -> dict[str, dict[str, Any]]:
        x, y, w = self.forward, self.lateral, self.angular
        a, z = self.accel, self.angular_accel
        # Keep Nav2 costmap update timeout >= 0.30 wall seconds at high sim rates (dual-clock protection).
        costmap_timeout_sim_s = costmap_update_timeout_sim_s(rate)
        controller_params: dict[str, Any] = {
            "FollowPath.vx_max": x,
            "FollowPath.vx_min": -min(x, 0.2),
            "FollowPath.vy_max": y,
            "FollowPath.wz_max": w,
            "FollowPath.ax_max": a,
            "FollowPath.ax_min": -a,
            "FollowPath.ay_max": a,
            "FollowPath.az_max": z,
        }
        if include_costmap_timeout:
            controller_params["costmap_update_timeout"] = costmap_timeout_sim_s
        return {
            "controller_server": controller_params,
            "velocity_smoother": {
                "max_velocity": [x, y, w],
                "min_velocity": [-min(x, 0.25), -y, -w],
                "max_accel": [0.8 * a, 0.8 * a, z / 1.2],
                "max_decel": [-a, -a, -z],
            },
        }


SPEEDS = {
    "fine": Speed(0.15, 0.12, 0.30, 0.6, 1.2, 1.0),
    "standard": Speed(0.30, 0.25, 0.60, 1.0, 1.8, 1.0),
    "fast": Speed(0.45, 0.35, 0.85, 1.2, 2.0, 1.5),
    "high": Speed(0.60, 0.45, 1.00, 1.4, 2.2, 2.0),
}
