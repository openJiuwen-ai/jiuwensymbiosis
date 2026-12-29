"""Motion lease, measured feedback and cancellation for a running simulator."""

from __future__ import annotations

import threading
import time
from typing import cast

from jiuwensymbiosis.simulators.common.chat import state_snapshot
from jiuwensymbiosis.simulators.common.diagnostics import report_failure
from jiuwensymbiosis.simulators.common.observation_policy import policy_id
from jiuwensymbiosis.simulators.common.preview import SimulationPreview
from jiuwensymbiosis.simulators.common.visual_policy import motion_abort_message, motion_feedback, policy_feedback


class SimulationDriver:
    def __init__(
        self,
        preview: SimulationPreview,
        cancelled: threading.Event | None = None,
        *,
        actions_enabled: bool = True,
        observation_mode: str = "visual",
    ):
        policy_id(observation_mode)
        self.observation_mode = observation_mode
        self.preview = preview
        self.cancelled = cancelled or threading.Event()
        self.owner: str | None = None
        self.results: list[dict] = []
        self.policy_actions: tuple[str, ...] = ()
        self.relative_navigation = True
        self.supports_lateral = True
        self.actions_enabled = actions_enabled
        self._recovery_observation_after: float | None = None
        self._truth_binding: tuple[str, int] | None = None
        self._stop_unconfirmed = False
        self.motion_abort: str | None = None

    def connect(self) -> None:
        if self.cancelled.is_set():
            raise RuntimeError("任务已取消。")
        if self.actions_enabled and self.owner is None:
            self.owner = self.preview.acquire_motion()

    def close(self) -> None:
        if self.owner is not None:
            if self._stop_unconfirmed and self.preview.status()["state"] not in {"stopped", "failed"}:
                raise RuntimeError("底盘最新测量未能确认停车；保留控制权，请停止后台。")
            self.preview.release_motion(self.owner)
            self.owner = None

    def require_motion(self) -> None:
        if not self.actions_enabled:
            raise RuntimeError("Agent 仿真控制已关闭。")
        if self.cancelled.is_set():
            raise RuntimeError("任务已取消。")
        if self.owner is None:
            raise RuntimeError("Simulation session is not connected")
        if self._recovery_observation_after is not None:
            if self.observation_mode == "ground_truth":
                raise RuntimeError("上次移动超时且已停稳；请先调用 sim_get_robot_state，再重新规划。")
            raise RuntimeError("上次动作未完成，机器人已停稳；请先调用 capture_camera(head_cam)，看图后重新规划。")

    def _abort_motion(self, message: str) -> None:
        if not self.cancelled.is_set():
            self.motion_abort = message
        self.cancelled.set()

    def fail_stop_confirmation(self) -> None:
        """Revoke movement and retain ownership after contradictory physical readback."""
        self._stop_unconfirmed = True
        self._abort_motion("无法从最新仿真测量确认机器人停稳，本轮已中止。")

    def query_truth(self, operation: str, params: dict) -> dict:
        if self.observation_mode != "ground_truth":
            raise RuntimeError("Simulation truth is disabled in visual mode")
        if self.cancelled.is_set():
            raise RuntimeError("任务已取消。")
        result = self.preview.query_scene(operation, params, cancelled=self.cancelled)
        binding = (result["scene_instance_id"], result["reset_generation"])
        if self._truth_binding is not None and binding != self._truth_binding:
            self._abort_motion("仿真场景已切换或重置，本轮已中止。")
            raise RuntimeError("Scene reset or changed during the Agent turn")
        self._truth_binding = binding
        if (
            operation == "robot_state"
            and self._recovery_observation_after is not None
            and result["captured_at"] >= self._recovery_observation_after
        ):
            self._recovery_observation_after = None
        return result

    def navigate_relative(self, dx_m: float, dy_m: float = 0.0, dyaw_rad: float = 0.0) -> dict:
        self.require_motion()
        if not self.relative_navigation:
            raise ValueError("Relative navigation is unavailable for this session")
        if dy_m and not self.supports_lateral:
            raise ValueError("Lateral navigation is unavailable for this session")
        owner = self.owner
        if owner is None:
            raise RuntimeError("Simulation session is not connected")
        action = "转身" if dx_m == dy_m == 0 and dyaw_rad else "移动"
        try:
            result = self.preview.navigate_relative(owner, dx_m, dy_m, dyaw_rad, cancelled=self.cancelled)
        except Exception as exc:
            # Transport/ownership errors do not certify that the robot stopped.
            cause = "等待动作结果超时" if isinstance(exc, TimeoutError) else "仿真动作执行异常"
            self._abort_motion(f"{action}时{cause}，本轮已中止。尚未确认机器人停稳。")
            report_failure("genesis.motion.failed", exc)
            error = TimeoutError if isinstance(exc, TimeoutError) else RuntimeError
            raise error("动作执行异常，无法确认停车，本轮已停止。") from None
        if not result.get("ok"):
            recoverable = (
                result.get("reason") == "motion_timeout"
                and result.get("settled") is True
                and not self.cancelled.is_set()
            )
            result = {**result, "recoverable": recoverable}
            if recoverable:
                self._recovery_observation_after = time.monotonic()
                result["next_observation"] = (
                    "sim_get_robot_state" if self.observation_mode == "ground_truth" else "capture_camera(head_cam)"
                )
            else:
                self._abort_motion(motion_abort_message(action, result))
        self.results.append(result)
        return (
            {**result, "source": "simulation_ground_truth"}
            if self.observation_mode == "ground_truth"
            else {**motion_feedback(result), "stop_confirmation": result.get("stop_confirmation", "unknown")}
            if self.observation_mode == "perception"
            else motion_feedback(result)
        )

    def move_joints_blocking(self, targets: dict[str, float]) -> dict:
        return self.move_arm(targets=targets)

    def move_arm(self, **goal) -> dict:
        self.require_motion()
        owner = self.owner
        if owner is None:
            raise RuntimeError("Genesis session is not connected")
        try:
            result = self.preview.move_arm(owner, cancelled=self.cancelled, **goal)
        except Exception:
            self.fail_stop_confirmation()
            raise
        if result.get("stop_confirmation") != "measured" or not result.get("settled"):
            self.fail_stop_confirmation()
        self.results.append(result)
        keys = (
            "ok plan_success goal_reached settled stop_confirmation "
            "reason holding_payload grasp_confirmed contact_confirmed placement_confirmed"
        ).split()
        return {key: result[key] for key in keys if key in result}

    def accept_camera_observation(self, camera_name: str, captured_at: float) -> None:
        """Unlock movement only after a post-stop head image reaches model context."""
        if (
            camera_name == "head_cam"
            and self._recovery_observation_after is not None
            and captured_at >= self._recovery_observation_after
        ):
            self._recovery_observation_after = None

    def policy_action(self, kind: str, **values) -> dict:
        self.require_motion()
        if kind not in self.policy_actions:
            raise ValueError("Unsupported simulation policy action for this session")
        try:
            result = self.preview.policy_action(cast(str, self.owner), kind, cancelled=self.cancelled, **values)
        except Exception as exc:
            self._abort_motion("仿真策略动作执行异常，本轮已中止。尚未确认机器人停稳。")
            report_failure("simulation.policy_action.failed", exc)
            raise RuntimeError("策略动作异常，停止结果尚未确认。") from None
        if (
            (kind, result.get("reason"))
            in {("kick_left", "kick_unconfirmed"), ("kick_right", "kick_unconfirmed"), ("sprint_2m", "sprint_short")}
            and result.get("settled") is True
            and not self.cancelled.is_set()
        ):
            self._recovery_observation_after = time.monotonic()
            result = {**result, "recoverable": True}
        elif not result.get("ok"):
            self._abort_motion(motion_abort_message("执行策略动作", result))
        self.results.append(result)
        return policy_feedback(result)

    def observe(self) -> dict:
        """Private physical readback for host validation/evidence, never model context."""
        if not self.actions_enabled:
            return state_snapshot(self.preview.status())
        if self.owner is None:
            raise RuntimeError("Simulation session is not connected")
        state = self.preview.motion_state(self.owner)
        if state["state"] != "ready" or time.monotonic() - state.get("measured_at", 0) > 2:
            raise RuntimeError("Simulation physical observation is unavailable or stale")
        observation = state.get("base_observation")
        if observation is None:
            raise RuntimeError("The current scene has no mobile base")
        return {
            **observation,
            "step": state["steps"],
            "sim_time": state["sim_time"],
            "scene_instance_id": state["scene"]["instance_id"],
            "scene_id": state["scene"].get("id"),
            "robot_id": state["scene"].get("robot_id"),
            "scene_contacts": state.get("scene_contacts"),
            "measured_at": state["measured_at"],
        }
