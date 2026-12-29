"""Bind only the microduck actions advertised by this worker."""

from collections.abc import Sequence

from ...common.policy_actions import DUCK_ACTIONS
from .._common.driver import SimulationDriver
from .._common.env import SimulationEnv


def bind_microduck(driver: SimulationDriver, reported: Sequence[str]) -> SimulationEnv:
    driver.policy_actions = tuple(dict.fromkeys(name for name in reported if name in DUCK_ACTIONS))
    return SimulationEnv(driver)
