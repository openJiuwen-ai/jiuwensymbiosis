# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Suction test double: an in-memory cup, its API, and a paired session.

``MockSuctionEnv`` is not part of the installed package. Suction tools appear
only when this env is paired with ``MockSuctionApi``. ``make_mock_session``
selects that API when the env is a ``MockSuctionEnv``.
"""

from __future__ import annotations

from typing import Any

from jiuwensymbiosis.agent.session import RobotSession
from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.actions import ACTIVATE_SUCTION, DEACTIVATE_SUCTION, implements
from jiuwensymbiosis.env.mock import MockArmEnv
from tests.mocks.mock_api import _MockArmApi


class MockSuctionEnv(MockArmEnv):
    """In-memory 4-DoF arm whose end effector is a suction cup.

    ``BaseRobotEnv.set_end_effector`` dispatches ``grasp.parallel`` and
    ``grasp.suction`` with if/elif, so one body cannot advertise both.
    This subclass keeps the parent's capabilities except ``grasp.parallel``,
    and adds ``grasp.suction``. Pair it with ``MockSuctionApi``; the env
    alone does not expose suction tools. Gripper verbs are not implemented.
    """

    capabilities = (MockArmEnv.capabilities - {"grasp.parallel"}) | {"grasp.suction"}
    name = "mock_suction"

    def set_end_effector(self, engaged: bool) -> None:
        """Turn the suction cup on (True) or off (False).

        ``MockArmEnv`` has no ``low_level`` driver, so
        ``BaseRobotEnv.set_end_effector`` raises in ``_require_driver`` before
        it can dispatch ``grasp.suction``. This override records the cup
        through ``set_suction``.
        """
        self.set_suction(engaged)


class MockSuctionApi(_MockArmApi):
    """API paired with ``MockSuctionEnv``.

    Suction actions are real vocabulary entries (``@implements``), so the
    planner can see and call them. Parallel-gripper actions are absent.
    """

    env: MockSuctionEnv

    def __init__(
        self,
        env: MockSuctionEnv,
        *,
        detection_result: dict | None = None,
        pixel_result: dict | None = None,
    ) -> None:
        super().__init__(env, detection_result=detection_result, pixel_result=pixel_result)

    @implements(ACTIVATE_SUCTION)
    def activate_suction(self) -> dict:
        self._call_log.append("activate_suction")
        return defaults.activate_suction(self)

    @implements(DEACTIVATE_SUCTION)
    def deactivate_suction(self) -> dict:
        self._call_log.append("deactivate_suction")
        return defaults.deactivate_suction(self)


def make_suction_session(*, name: str = "mock_suction", **env_kwargs: Any) -> RobotSession:
    """Pair ``MockSuctionEnv`` with ``MockSuctionApi``."""
    env = MockSuctionEnv(**env_kwargs)
    return RobotSession(env=env, api=MockSuctionApi(env), name=name)
