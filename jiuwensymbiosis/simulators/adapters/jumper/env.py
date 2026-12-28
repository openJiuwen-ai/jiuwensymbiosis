"""Jumper gripper feedback and payload-aware recovery."""

from __future__ import annotations

import time
from typing import Literal

from .._common.env import SimulationEnv


class JumperEnv(SimulationEnv):
    capabilities = frozenset({"motion.base", "grasp.parallel"})

    @property
    def holding_payload(self) -> bool | None:
        # Closed fingers are not grasp evidence. Unknown cannot authorize home;
        # the simulation host disables automatic recovery and faults revoke control.
        state = self.driver.preview.status()
        gripper = (state.get("robot") or {}).get("gripper") or {}
        measured = state.get("measured_at")
        if state.get("state") != "ready" or "closed_command" not in gripper:
            return None
        if not isinstance(measured, (int, float)) or isinstance(measured, bool):
            return None
        if not 0 <= time.monotonic() - measured <= 2:
            return None
        return False if gripper["closed_command"] is False else None

    def home(self) -> None:
        if self.holding_payload is not False:
            raise RuntimeError("Jumper 夹爪闭合或状态未知，禁止自动回位；请显式操作夹爪。")
        super().home()

    def jump(self) -> dict:
        return self.driver.policy_action("jump")

    def set_policy_gripper(self, closed: bool, side: Literal["left", "right"] = "left") -> dict:
        if side not in {"left", "right"}:
            raise ValueError("Jumper gripper requires left/right side")
        return self.driver.policy_action("set_gripper", side=side, closed=closed)

    def set_end_effector(self, engaged: bool) -> None:
        raise RuntimeError("Jumper 夹爪须通过 open_gripper/close_gripper 显式控制。")
