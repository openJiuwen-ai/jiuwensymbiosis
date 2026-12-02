# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Base robot API capabilities and reachability discovery."""

from __future__ import annotations

from types import SimpleNamespace

from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.actions import GET_IMAGE, GET_POSE, GOTO_XYZR, ActionSpec, implements
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.api.reachability import Reachability
from jiuwensymbiosis.env.mock import MockArmEnv


class SimpleApi(BaseRobotApi):
    @implements(ActionSpec(name="my_tool", description="a body's own one-off action"))
    def my_tool(self) -> dict:
        return {"ok": True}


class MotionVisionApi(BaseRobotApi):
    capability = {"planning.reachability"}  # a marker capability: no action of its own

    @implements(GET_POSE)
    def get_pose(self) -> dict:
        return defaults.get_pose(self)

    @implements(GOTO_XYZR)
    def goto_xyzr(
        self, x: float, y: float, z: float, r: float | None = None, orientation_policy: str = "top_down"
    ) -> None:
        self.env.move(x, y, z, r)

    @implements(GET_IMAGE)
    def get_image(self):
        return None


class TestBaseRobotApiCapabilities:
    def test_simple_api_capabilities(self):
        env = MockArmEnv()
        api = SimpleApi(env)
        assert api.capabilities == frozenset()

    def test_capabilities_come_from_the_actions_implemented(self):
        env = MockArmEnv()
        api = MotionVisionApi(env)
        caps = api.capabilities
        assert "motion.cartesian" in caps
        assert "vision.camera" in caps

    def test_a_marker_capability_still_counts(self):
        # planning.reachability has no action to be inferred from, so the class attr
        # is the only way to advertise it.
        assert "planning.reachability" in MotionVisionApi(MockArmEnv()).capabilities

    def test_describe(self):
        env = MockArmEnv()
        api = SimpleApi(env)
        desc = api.describe()
        assert "name" in desc
        assert "env_capabilities" in desc
        assert "api_capabilities" in desc


def _Api(env):
    """A body holds the judge; the component reads the env through it."""
    return Reachability(SimpleNamespace(env=env))


def test_degrades_to_none_without_urdf():
    api = _Api(SimpleNamespace(urdf_path=None, arm_chains=None))
    assert api.check_reachable({"center_mm": [500, 0, 600]}) is None
    assert api.describe_reach() is None


def test_degrades_when_arm_chains_missing():
    api = _Api(SimpleNamespace(urdf_path="/some.urdf", arm_chains=None))
    assert api.check_reachable({"center_mm": [500, 0, 600]}) is None
    assert api.describe_reach() is None


def test_bad_target_returns_none():
    api = _Api(SimpleNamespace(urdf_path="/some.urdf", arm_chains={"l": ("base_link", "leaf")}))
    assert api.check_reachable({"center_mm": None}) is None
    assert api.check_reachable({}) is None


def test_the_component_declares_no_capability_of_its_own():
    """Holding a judge is not the same as having a URDF prior: the body declares
    planning.reachability itself, so the claim tracks the hardware, not the class list."""
    assert not hasattr(Reachability, "capability")
