# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""simulation.truth on a Mock arm that carries a MockScene."""

from __future__ import annotations

import pytest

from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.tools.builder import build_robot_tools
from jiuwensymbiosis.tools.robot_control_tool import _build_action_index
from tests.mocks.mock_api import MockSceneTruthApi
from tests.mocks.mock_scene import MockObject, MockScene

_CONTRACT = (
    "source",
    "scene_instance_id",
    "reset_generation",
    "snapshot_id",
    "step",
    "sim_time",
    "captured_at",
    "frame",
    "units",
)


def _object(name: str, x: float, kind: str = "object") -> MockObject:
    obj = MockObject(name=name, base_xy_mm=(x, 0.0), size_mm=(20.0, 10.0, 30.0), color=(200, 10, 10))
    obj.kind = kind  # type: ignore[attr-defined]
    return obj


def _scene() -> MockScene:
    return MockScene(
        objects=[
            _object("red cup", 0.0),
            _object("blue cup", 40.0),
            _object("red cup", 80.0),
        ]
    )


def _armed():
    env = MockArmEnv(scene=_scene())
    return env, MockSceneTruthApi(env)


def _assert_contract(result: dict) -> None:
    for key in _CONTRACT:
        assert key in result
    assert result["source"] == "simulation_ground_truth"
    assert result["units"] == {"length": "m", "angle": "rad", "time": "s"}
    assert result["frame"] == "world"
    assert isinstance(result["reset_generation"], int)
    assert isinstance(result["snapshot_id"], str) and result["snapshot_id"]


class TestThreeQueries:
    def test_paging_and_shared_snapshot(self):
        env, api = _armed()
        env.move(100.0, 0.0, 250.0, 0.0)
        first = api.sim_list_entities(limit=1)
        _assert_contract(first)
        assert first["total"] == 3
        assert first["next_offset"] == 1
        assert len(first["entities"]) == 1
        snap = first["snapshot_id"]

        # Move after the snapshot. Reusing the id must not pick up the new pose.
        env.move(400.0, 50.0, 300.0, 90.0)
        second = api.sim_list_entities(limit=1, offset=1, snapshot_id=snap)
        third = api.sim_get_robot_state(snapshot_id=snap)
        _assert_contract(second)
        _assert_contract(third)
        assert second["snapshot_id"] == third["snapshot_id"] == snap
        assert second["scene_instance_id"] == first["scene_instance_id"]
        assert second["reset_generation"] == first["reset_generation"]
        assert second["next_offset"] == 2
        assert len(second["entities"]) == 1

        entity = api.sim_get_entity_state(first["entities"][0]["entity_id"], snapshot_id=snap)
        _assert_contract(entity)
        assert entity["snapshot_id"] == snap
        assert entity["entity"]["entity_id"] == first["entities"][0]["entity_id"]
        assert entity["entity"]["name"]
        assert len(entity["entity"]["position_m"]) == 3
        assert entity["entity"]["size_m"] == pytest.approx([0.02, 0.01, 0.03])

        # Frozen robot pose is the pre-move tip, in metres.
        assert third["robot"]["position_m"] == pytest.approx([0.1, 0.0, 0.25])
        fresh = api.sim_get_robot_state()
        assert fresh["snapshot_id"] != snap
        assert fresh["robot"]["position_m"] == pytest.approx([0.4, 0.05, 0.3])

    def test_duplicate_names_and_unknown_kind(self):
        _env, api = _armed()
        page = api.sim_list_entities(query="red cup", limit=10)
        ids = [item["entity_id"] for item in page["entities"]]
        assert page["total"] == 2
        assert len(set(ids)) == 2
        assert api.sim_list_entities(kind="no-such-kind")["entities"] == []
        assert api.sim_list_entities(kind="no-such-kind")["total"] == 0
        assert api.sim_list_entities(kind="object")["total"] == 3

    def test_reset_expires_the_old_snapshot(self):
        env, api = _armed()
        first = api.sim_get_robot_state()
        generation = first["reset_generation"]
        instance = first["scene_instance_id"]
        env.reset()
        with pytest.raises(ValueError, match="snapshot_expired_or_scene_reset"):
            api.sim_get_robot_state(snapshot_id=first["snapshot_id"])
        fresh = api.sim_list_entities(limit=1)
        assert fresh["reset_generation"] == generation + 1
        assert fresh["scene_instance_id"] != instance
        assert fresh["total"] == 3

    def test_ttl_and_sixteen_snapshot_cap(self, monkeypatch):
        env, api = _armed()
        ids = [api.sim_get_robot_state()["snapshot_id"] for _ in range(17)]
        with pytest.raises(ValueError, match="snapshot_expired_or_scene_reset"):
            api.sim_get_entity_state("missing", snapshot_id=ids[0])
        # The newest one is still live; an unknown id is a different error.
        assert api.sim_get_robot_state(snapshot_id=ids[-1])["snapshot_id"] == ids[-1]
        held = ids[-1]
        captured = api.sim_get_robot_state(snapshot_id=held)["captured_at"]
        import jiuwensymbiosis.env.mock_truth as truth_mod

        monkeypatch.setattr(truth_mod.time, "monotonic", lambda: captured + 61)
        with pytest.raises(ValueError, match="snapshot_expired_or_scene_reset"):
            api.sim_get_robot_state(snapshot_id=held)
        assert env.has("simulation.truth")


class TestCapabilityGate:
    def test_planner_sees_truth_only_with_a_scene(self):
        env, api = _armed()
        index = _build_action_index(api, env=env, planner_only=True)
        assert {"sim_list_entities", "sim_get_robot_state", "sim_get_entity_state"} <= set(index)
        listed = index["sim_list_entities"](limit=2)
        assert listed["source"] == "simulation_ground_truth"
        assert len(listed["entities"]) == 2

        bare = MockArmEnv()
        bare_api = MockSceneTruthApi(bare)
        assert "simulation.truth" not in bare.capabilities
        assert "simulation.truth" not in MockArmEnv.capabilities
        bare_index = _build_action_index(bare_api, env=bare, planner_only=True)
        assert "sim_list_entities" not in bare_index
        names = {tool.card.name for tool in build_robot_tools(bare_api, env=bare, planner_only=True)}
        assert "sim_list_entities" not in names
        with pytest.raises(RuntimeError, match="MockScene"):
            bare.query_truth("list_entities", {})

    def test_base_frame_is_relative_to_the_captured_tip(self):
        env, api = _armed()
        env.move(0.0, 0.0, 0.0, 0.0)
        listed = api.sim_list_entities(limit=1)
        state = api.sim_get_entity_state(
            listed["entities"][0]["entity_id"],
            frame="base",
            snapshot_id=listed["snapshot_id"],
        )
        assert state["frame"] == "base"
        assert state["entity"]["frame"] == "base"
        # Tip is at the origin and yaw is 0, so base position matches world.
        assert state["entity"]["position_m"] == pytest.approx(listed["entities"][0]["position_m"])
