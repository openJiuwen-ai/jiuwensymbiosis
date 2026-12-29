"""Bind only the jumper actions advertised by this worker."""

from collections.abc import Sequence

from ...common.policy_actions import JUMPER_ACTIONS
from .._common.driver import SimulationDriver
from .env import JumperEnv


def bind_jumper(driver: SimulationDriver, reported: Sequence[str]) -> JumperEnv:
    if not {"jump", "set_gripper"} <= set(reported):
        raise ValueError("Jumper 后台未报告完整策略动作，无法建立控制会话。")
    driver.policy_actions = tuple(dict.fromkeys(name for name in reported if name in JUMPER_ACTIONS))
    return JumperEnv(driver)
