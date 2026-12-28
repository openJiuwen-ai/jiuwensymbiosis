# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""simulation.truth on a Mock arm that carries a MockScene."""

from __future__ import annotations

import math

import numpy as np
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
# Genesis entity after snapshot fill-in, and the list_entities row.
# simulators/backends/genesis/truth.py
_GENESIS_ENTITY_KEYS = {
    "entity_id",
    "name",
    "kind",
    "category",
    "semantic_source",
    "dynamic",
    "articulated",
    "collision",
    "position_m",
    "quaternion_wxyz",
    "position_reference",
    "bounds_m",
    "center_m",
    "size_m",
    "frame",
}
_GENESIS_LIST_KEYS = {"entity_id", "name", "kind", "category", "dynamic", "collision"}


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

        # Fixed-arm base is the authored root. The tip move above (including
        # yaw 90) must not leak into this snapshot or the next measurement.
        assert third["step"] == first["step"]
        assert third["sim_time"] == pytest.approx(first["sim_time"])
        assert third["robot"]["position_m"] == pytest.approx([0.0, 0.0, 0.0])
        assert third["robot"]["body_yaw_rad"] == pytest.approx(0.0)
        assert third["robot"]["position_reference"] == "authored_root"
        fresh = api.sim_get_robot_state()
        assert fresh["snapshot_id"] != snap
        # The intervening move, not the query, may advance the physics counter.
        assert fresh["step"] == first["step"] + 1
        assert fresh["sim_time"] == pytest.approx(float(fresh["step"]))
        assert fresh["robot"]["position_m"] == pytest.approx([0.0, 0.0, 0.0])
        assert fresh["robot"]["body_yaw_rad"] == pytest.approx(0.0)

    def test_query_does_not_advance_physics_step(self):
        env, api = _armed()
        first = api.sim_get_robot_state()
        second = api.sim_list_entities(limit=1)
        assert first["step"] == 0
        assert first["sim_time"] == pytest.approx(0.0)
        assert second["snapshot_id"] != first["snapshot_id"]
        assert second["step"] == first["step"]
        assert second["sim_time"] == pytest.approx(first["sim_time"])

        env.move(100.0, 0.0, 250.0, 0.0)
        after_move = api.sim_get_robot_state()
        assert after_move["step"] == first["step"] + 1
        assert after_move["sim_time"] == pytest.approx(float(after_move["step"]))

        env.servo_to_flange({"x": 120.0, "y": 0.0, "z": 250.0, "r": 0.0})
        after_servo = api.sim_get_robot_state()
        assert after_servo["step"] == after_move["step"] + 1
        assert after_servo["sim_time"] == pytest.approx(float(after_servo["step"]))
        again = api.sim_list_entities(limit=1)
        assert again["snapshot_id"] != after_servo["snapshot_id"]
        assert again["step"] == after_servo["step"]
        assert again["sim_time"] == pytest.approx(after_servo["sim_time"])

    def test_advance_accumulates_dt_and_rejects_bad_dt(self):
        env, api = _armed()
        env._truth.advance()
        env._truth.advance(0.5)
        state = api.sim_get_robot_state()
        assert state["step"] == 2
        assert state["sim_time"] == pytest.approx(1.5)
        with pytest.raises(ValueError):
            env._truth.advance(0)
        with pytest.raises(ValueError):
            env._truth.advance(-1)
        with pytest.raises(ValueError):
            env._truth.advance(float("nan"))
        held = api.sim_get_robot_state()
        assert held["step"] == 2
        assert held["sim_time"] == pytest.approx(1.5)

    def test_home_counts_one_command(self):
        env, api = _armed()
        before = api.sim_get_robot_state()
        env.home()
        after = api.sim_get_robot_state()
        assert after["step"] == before["step"] + 1
        assert after["sim_time"] == pytest.approx(before["sim_time"] + 1.0)

    def test_reset_zeroes_step_and_sim_time(self):
        env, api = _armed()
        env.move(100.0, 0.0, 250.0, 0.0)
        env.reset()
        fresh = api.sim_get_robot_state()
        assert fresh["step"] == 0
        assert fresh["sim_time"] == pytest.approx(0.0)

    def test_each_servo_command_counts_one(self):
        # Counts env.servo_to_flange commands, not every ServoController tick.
        env, api = _armed()
        before = api.sim_get_robot_state()
        env.servo_to_flange({"x": 110.0, "y": 0.0, "z": 250.0, "r": 0.0})
        mid = api.sim_get_robot_state()
        assert mid["step"] == before["step"] + 1
        assert mid["sim_time"] == pytest.approx(before["sim_time"] + 1.0)
        env.servo_to_flange({"x": 120.0, "y": 0.0, "z": 250.0, "r": 0.0})
        after = api.sim_get_robot_state()
        assert after["step"] == mid["step"] + 1
        assert after["sim_time"] == pytest.approx(mid["sim_time"] + 1.0)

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

    def test_render_only_scene_does_not_declare_truth(self):
        class _RenderOnly:
            def render_rgb(self):
                return np.zeros((4, 4, 3), dtype=np.uint8)

            def render_depth_m(self):
                return np.zeros((4, 4), dtype=np.float64)

        env = MockArmEnv(scene=_RenderOnly())
        assert env.has("simulation.truth") is False
        assert "simulation.truth" not in env.capabilities
        assert "simulation.truth" not in MockArmEnv.capabilities
        api = MockSceneTruthApi(env)
        index = _build_action_index(api, env=env, planner_only=True)
        assert "sim_list_entities" not in index
        assert "sim_get_robot_state" not in index
        assert "sim_get_entity_state" not in index
        with pytest.raises(RuntimeError, match="MockScene"):
            env.query_truth("list_entities", {})
        obs = env.get_observation()
        assert obs.rgb.shape == (4, 4, 3)
        assert int(obs.rgb[0, 0, 0]) == 0

    def test_base_frame_ignores_a_moved_tip(self):
        env, api = _armed()
        # tip ≠ 0 and yaw ≠ 0. A tip-anchored frame would shift the box by the
        # arm and rotate its quaternion by -90°.
        env.move(180.0, -40.0, 220.0, 90.0)
        listed = api.sim_list_entities(limit=1)
        snap = listed["snapshot_id"]
        entity_id = listed["entities"][0]["entity_id"]
        world = api.sim_get_entity_state(entity_id, frame="world", snapshot_id=snap)
        base = api.sim_get_entity_state(entity_id, frame="base", snapshot_id=snap)
        robot = api.sim_get_robot_state(snapshot_id=snap)

        assert robot["robot"]["position_m"] == pytest.approx([0.0, 0.0, 0.0])
        assert robot["robot"]["body_yaw_rad"] == pytest.approx(0.0)
        assert robot["robot"]["position_reference"] == "authored_root"
        assert base["frame"] == "base"
        assert base["entity"]["frame"] == "base"
        assert world["entity"]["position_m"] == pytest.approx([0.0, 0.0, 0.0])
        assert world["entity"]["center_m"] == pytest.approx([0.0, 0.0, 0.015])
        assert base["entity"]["position_m"] == pytest.approx(world["entity"]["position_m"])
        assert base["entity"]["quaternion_wxyz"] == pytest.approx([1.0, 0.0, 0.0, 0.0])
        assert base["entity"]["size_m"] == pytest.approx([0.02, 0.01, 0.03])
        assert base["entity"]["center_m"] == pytest.approx(world["entity"]["center_m"])
        assert base["entity"]["bounds_m"][0] == pytest.approx(world["entity"]["bounds_m"][0])
        assert base["entity"]["bounds_m"][1] == pytest.approx(world["entity"]["bounds_m"][1])

    def test_base_transform_rotates_quaternion_and_recomputes_size(self):
        import jiuwensymbiosis.env.mock_truth as truth_mod

        entity = {
            "position_m": [2.0, 3.0, 0.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "bounds_m": [[1.5, 2.0, 0.0], [2.5, 4.0, 1.0]],
            "center_m": [2.0, 3.0, 0.5],
            "size_m": [1.0, 2.0, 1.0],
            "frame": "world",
        }
        robot = {"position_m": [1.0, 1.0, 0.0], "body_yaw_rad": math.pi / 2}
        result = truth_mod._in_base(entity, robot)
        half = math.sqrt(0.5)
        assert result["position_m"] == pytest.approx([2.0, -1.0, 0.0])
        assert result["quaternion_wxyz"] == pytest.approx([half, 0.0, 0.0, -half])
        assert result["bounds_m"][0] == pytest.approx([1.0, -1.5, 0.0])
        assert result["bounds_m"][1] == pytest.approx([3.0, -0.5, 1.0])
        assert result["size_m"] == pytest.approx([2.0, 1.0, 1.0])
        assert result["center_m"] == pytest.approx([2.0, -1.0, 0.5])
        assert result["frame"] == "base"
        assert entity["frame"] == "world"
        assert entity["quaternion_wxyz"] == [1.0, 0.0, 0.0, 0.0]
        assert entity["size_m"] == [1.0, 2.0, 1.0]


class TestEntityShape:
    def test_keys_match_genesis_truth(self):
        _env, api = _armed()
        listed = api.sim_list_entities(limit=1)
        row = listed["entities"][0]
        assert set(row) == _GENESIS_LIST_KEYS
        assert row["category"] is None
        state = api.sim_get_entity_state(row["entity_id"], snapshot_id=listed["snapshot_id"])
        entity = state["entity"]
        assert set(entity) == _GENESIS_ENTITY_KEYS
        assert entity["position_reference"] == "authored_origin"
        assert entity["position_m"] == pytest.approx([0.0, 0.0, 0.0])
        assert entity["center_m"] == pytest.approx([0.0, 0.0, 0.015])
        assert entity["bounds_m"][0] == pytest.approx([-0.01, -0.005, 0.0])
        assert entity["bounds_m"][1] == pytest.approx([0.01, 0.005, 0.03])
        assert entity["size_m"] == pytest.approx([0.02, 0.01, 0.03])
        base = api.sim_get_entity_state(row["entity_id"], frame="base", snapshot_id=listed["snapshot_id"])
        assert set(base["entity"]) == _GENESIS_ENTITY_KEYS
        assert base["entity"]["category"] is None
