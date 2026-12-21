# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for jiuwensymbiosis.tools.builder."""

from __future__ import annotations

import importlib

import pytest

from jiuwensymbiosis.agent.abstractions import LocalFunction
from jiuwensymbiosis.api.actions import HOME, implements
from jiuwensymbiosis.api.decorators import implemented_actions
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.tools.builder import build_robot_tools, list_tool_meta
from tests.mocks.mock_api import MockApi


class TestListToolMeta:
    def test_returns_all_tools(self, mock_api):
        metas = list_tool_meta(mock_api)
        assert len(metas) > 0
        for m in metas:
            assert "name" in m
            assert "description" in m

    def test_has_expected_tools(self, mock_api):
        metas = list_tool_meta(mock_api)
        names = {m["name"] for m in metas}
        assert "home" in names
        assert "goto_xyzr" in names
        assert "close_gripper" in names
        assert "get_grasp_info_simple" in names

    def test_capability_gating(self):
        env = MockArmEnv()
        api = MockApi(env)
        metas = list_tool_meta(api)
        for m in metas:
            if m.get("capability"):
                assert m["capability"] in api.capabilities


class TestBuildRobotTools:
    def test_returns_local_function_instances(self, mock_api):
        tools = build_robot_tools(mock_api)
        assert len(tools) > 0
        for t in tools:
            assert isinstance(t, LocalFunction)

    def test_count_matches_list_tool_meta(self, mock_api):
        tools = build_robot_tools(mock_api)
        metas = list_tool_meta(mock_api)
        assert len(tools) == len(metas)

    def test_capability_filtering(self):
        env = MockArmEnv()
        api = MockApi(env)
        metas = list_tool_meta(api)
        names = {m["name"] for m in metas}
        tools = build_robot_tools(api)
        tool_names = {t.card.name for t in tools}
        assert tool_names == names


class TestEnvIntersectionGating:
    """env∩api gating: tools whose capability the hardware lacks are dropped."""

    def _motion_only_env(self):
        from jiuwensymbiosis.env.base import BaseRobotEnv, RobotObservation

        class MotionOnlyEnv(BaseRobotEnv):
            capabilities = frozenset({"motion.cartesian"})
            name = "motion_only"

            def connect(self):
                pass

            def disconnect(self):
                pass

            def home(self):
                pass

            def get_observation(self):
                return RobotObservation()

        return MotionOnlyEnv()

    def test_env_lacking_cap_drops_tools(self):
        env = self._motion_only_env()
        # MockApi declares motion.cartesian + grasp.parallel + vision.detection.
        api = MockApi(env)
        names = {t.card.name for t in build_robot_tools(api, env=env)}
        assert "home" in names and "goto_xyzr" in names  # motion kept
        assert "close_gripper" not in names  # grasp.parallel gated out
        assert "open_gripper" not in names
        assert "get_grasp_info_simple" not in names  # vision.detection gated out

    def test_without_env_keeps_all_api_tools(self):
        env = self._motion_only_env()
        api = MockApi(env)
        names = {t.card.name for t in build_robot_tools(api)}  # no env → api caps only
        assert "close_gripper" in names
        assert "get_grasp_info_simple" in names

    def test_list_tool_meta_honors_env(self):
        env = self._motion_only_env()
        api = MockApi(env)
        names = {m["name"] for m in list_tool_meta(api, env=env)}
        assert "close_gripper" not in names
        assert "home" in names


class _Base:
    @implements(HOME)
    def home(self):
        return "base"


class _DecoratedOverride(_Base):
    @implements(HOME)
    def home(self, settle_s: float = 0.0):
        return "decorated override"


class _UndecoratedOverride(_Base):
    def home(self):
        return "undecorated override"


# The api classes the package ships (adapters and simulators), as "module:class".
_BUNDLED_APIS = (
    "jiuwensymbiosis.api.base:BaseRobotApi",
    "jiuwensymbiosis.adapters.piper.api:PiperApi",
    "jiuwensymbiosis.adapters.so101.api:So101Api",
    "jiuwensymbiosis.adapters.cruzr.api:CruzrApi",
    "jiuwensymbiosis.simulators.common.agent:SimulationApi",
    "jiuwensymbiosis.simulators.common.agent:SimulationPerceptionApi",
    "jiuwensymbiosis.simulators.common.agent:SimulationPerceptionMotionApi",
    "jiuwensymbiosis.simulators.common.agent:SimulationTruthApi",
    "jiuwensymbiosis.simulators.common.agent:SimulationTruthMotionApi",
    "jiuwensymbiosis.simulators.common.agent:JumperApi",
    "jiuwensymbiosis.simulators.common.agent:SimulationArmMotionApi",
    "jiuwensymbiosis.simulators.common.agent:SimulationManipulationApi",
)


def _bundled(path: str):
    module, name = path.split(":")
    cls = getattr(importlib.import_module(module), name)
    return cls.__new__(cls)  # the scan and the tool builder read the class, not the instance's state


class TestImplementedActions:
    """``api.decorators.implemented_actions``: the one scan that decides which tools a body offers, what
    ``robot_control`` dispatches and how the rails judge a call. Per attribute name once, the definition nearest
    the api's own class first. Metas compare by identity: two ``ToolMeta`` of one spec can be equal."""

    def test_a_decorated_override_is_offered_once_under_its_own_meta(self):
        [(name, meta)] = implemented_actions(_DecoratedOverride())
        assert name == "home" and meta is _DecoratedOverride.__dict__["home"].__tool_meta__

    def test_an_undecorated_override_is_offered_once_under_its_base_s_meta_and_reached(self):
        api = _UndecoratedOverride()
        [(name, meta)] = implemented_actions(api)
        assert name == "home" and meta is _Base.__dict__["home"].__tool_meta__
        assert api.home() == "undecorated override"

    @pytest.mark.parametrize("path", _BUNDLED_APIS)
    def test_no_bundled_body_offers_a_tool_twice(self, path):
        names = [tool.card.name for tool in build_robot_tools(_bundled(path))]
        assert names and len(names) == len(set(names)), sorted({name for name in names if names.count(name) > 1})

    def test_cruzr_s_own_home_wins_over_the_base_one(self):
        """``CruzrApi`` implements ``home`` again over ``BaseRobotApi.home``: one ``home``, Cruzr's."""
        from jiuwensymbiosis.adapters.cruzr.api import CruzrApi

        found = implemented_actions(_bundled("jiuwensymbiosis.adapters.cruzr.api:CruzrApi"))
        [home] = [meta for _name, meta in found if meta.name == "home"]
        assert home is CruzrApi.__dict__["home"].__tool_meta__
