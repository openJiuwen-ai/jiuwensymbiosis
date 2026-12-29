"""Jumper shared actions and simulator-only jump."""

from __future__ import annotations

from typing import Literal

from jiuwensymbiosis.api.actions import (
    CLOSE_GRIPPER,
    OPEN_GRIPPER,
    implements,
)
from jiuwensymbiosis.api.state import apply_effects

from .._common.api import SimulationApi
from .env import JumperEnv


class JumperApi(SimulationApi):
    """Use make_session to bind the worker's advertised policy actions before use."""

    def __init__(self, env: JumperEnv):
        super().__init__(env)
        self.jumper_env = env

    def jump(self) -> dict:
        """Simulation-only extension; never registered as a shared robot action."""
        self.jumper_env.driver.require_motion()
        if self.jumper_env.holding_payload is not False:
            raise RuntimeError("Jumper 夹爪闭合或状态未知，跳跃前请先显式张开当前夹爪。")
        self.memory.invalidate_locations("simulation jump may move the body")
        self.memory.self_state = apply_effects(self.memory.self_state, invalidates=("body.home",))
        self.invalidate_sensing_cache()
        return self.jumper_env.jump()

    @implements(OPEN_GRIPPER)
    def open_gripper(
        self,
        width_mm: float = 80.0,
        *,
        effector: Literal["left", "right"] | None = None,
        side: Literal["left", "right"] = "left",
    ) -> dict:
        del width_mm  # The shared action requests the fully open stop; travel is calibrated in radians.
        result = self.jumper_env.set_policy_gripper(False, effector if effector is not None else side)
        return {**result, "state": "open" if result.get("ok") else "unconfirmed"}

    @implements(CLOSE_GRIPPER)
    def close_gripper(
        self,
        force_n: float | None = None,
        *,
        effector: Literal["left", "right"] | None = None,
        side: Literal["left", "right"] = "left",
    ) -> dict:
        del force_n  # The native trigger controls finger travel.
        result = self.jumper_env.set_policy_gripper(True, effector if effector is not None else side)
        return {**result, "state": "closed" if result.get("ok") else "unconfirmed"}
