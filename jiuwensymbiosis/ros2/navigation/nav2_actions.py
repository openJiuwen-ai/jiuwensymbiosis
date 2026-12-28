"""In-process Nav2 action primitives for mapping and localization workers."""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

_ROS2_DIR = Path(__file__).resolve().parents[1]
_standalone = sys.modules.get("jiuwen_ros2_standalone")
if _standalone is None:
    _s = importlib.util.spec_from_file_location("jiuwen_ros2_standalone", _ROS2_DIR / "_standalone.py")
    if _s is None or _s.loader is None:
        raise ImportError("Cannot load _standalone.py")
    _standalone = importlib.util.module_from_spec(_s)
    sys.modules["jiuwen_ros2_standalone"] = _standalone
    _s.loader.exec_module(_standalone)
_contracts = _standalone.load_module_by_path("jiuwen_ros2_contracts", _ROS2_DIR / "contracts.py")

_SettledBase: type[Any] = _contracts.SettledStopTracker

# action_msgs/msg/GoalStatus enum constants shared by Nav2 action callers.
GOAL_STATUS_NAMES: dict[int, str] = {
    0: "UNKNOWN",
    1: "ACCEPTED",
    2: "EXECUTING",
    3: "CANCELING",
    4: "SUCCEEDED",
    5: "CANCELED",
    6: "ABORTED",
}
TERMINAL_GOAL_STATUSES = frozenset({4, 5, 6})


class OdomSettleTracker(_SettledBase):
    """Continuous settled-stop verifier over fresh ``/odom`` samples."""

    def __init__(
        self,
        *,
        linear_thresh_mps: float = _contracts.SETTLED_LINEAR_SPEED_M_S,
        angular_thresh_radps: float = _contracts.SETTLED_ANGULAR_SPEED_RAD_S,
        stable_window_s: float = _contracts.SETTLED_DURATION_S,
        max_sample_gap_s: float = _contracts.SETTLED_ODOM_MAX_GAP_S,
    ) -> None:
        super().__init__(
            linear_thresh_m_s=linear_thresh_mps,
            angular_thresh_rad_s=angular_thresh_radps,
            stable_window_s=stable_window_s,
            max_sample_gap_s=max_sample_gap_s,
        )

    def update(self, stamp_ns: int, vx: float, vy: float, wz: float) -> bool:
        return bool(self.update_twist(float(stamp_ns) * 1e-9, vx, vy, wz, stamp_ns=int(stamp_ns)))


def send_pose(
    client: Any,
    node: Any,
    frame: str,
    x: float,
    y: float,
    yaw: float,
    *,
    feedback_callback: Callable[[Any], None] | None = None,
) -> Any:
    from nav2_msgs.action import NavigateToPose

    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = frame
    goal.pose.header.stamp = node.get_clock().now().to_msg()
    goal.pose.pose.position.x = float(x)
    goal.pose.pose.position.y = float(y)
    goal.pose.pose.orientation.z = math.sin(0.5 * yaw)
    goal.pose.pose.orientation.w = math.cos(0.5 * yaw)
    if feedback_callback is not None:
        return client.send_goal_async(goal, feedback_callback=feedback_callback)
    return client.send_goal_async(goal)


def send_spin(client: Any, angle: float, allowance_s: int) -> Any:
    from builtin_interfaces.msg import Duration
    from nav2_msgs.action import Spin

    goal = Spin.Goal()
    goal.target_yaw = float(angle)
    goal.time_allowance = Duration(sec=allowance_s, nanosec=0)
    return client.send_goal_async(goal)


def tick(node: Any, tick_callback: Callable[[], None] | None = None) -> None:
    import rclpy

    rclpy.spin_once(node, timeout_sec=0.05)
    if tick_callback is not None:
        tick_callback()
