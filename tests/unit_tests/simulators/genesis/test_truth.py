"""Ground-truth queries through the scene registry and the Agent."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from jiuwensymbiosis.simulators.common import base_motion
from jiuwensymbiosis.simulators.common.agent import SimulationDriver, make_session
from jiuwensymbiosis.simulators.common.observation_policy import allowed_tools, history_for, policy_id
from jiuwensymbiosis.simulators.genesis import truth
from jiuwensymbiosis.simulators.genesis.truth import EntityRegistry
from jiuwensymbiosis.tools.builder import list_tool_meta


@pytest.fixture
def registry():
    runtime = SimpleNamespace(
        source=None,
        robot=None,
        motion=None,
        bodies=[],
        cycle=0,
        steps=12,
        settings=SimpleNamespace(scene_id="demo", dt=0.01),
        info={"instance_id": "scene-1"},
    )
    return truth.EntityRegistry(runtime)


def test_reused_snapshot_keeps_original_step_and_explicit_truth_source(registry):
    first = registry.query("list_entities", {})
    registry.runtime.steps += 10
    entity = registry.query(
        "entity_state", {"entity_id": first["entities"][0]["entity_id"], "snapshot_id": first["snapshot_id"]}
    )
    assert entity["snapshot_id"] == first["snapshot_id"]
    assert entity["step"] == 12 and entity["sim_time"] == pytest.approx(0.12)
    assert entity["source"] == "simulation_ground_truth"
    assert entity["entity"]["frame"] == "world"
    assert registry.query("list_entities", {})["step"] == 22


@pytest.mark.parametrize("params", [{"limit": True}, {"limit": 0}, {"limit": 51}, {"offset": True}, {"offset": -1}])
def test_invalid_pagination_is_rejected(registry, params):
    with pytest.raises(ValueError, match="invalid_pagination"):
        registry.query("list_entities", params)


def test_empty_search_and_missing_robot_do_not_invent_state(registry):
    result = registry.query("list_entities", {"query": "no such object", "limit": 1})
    assert result["entities"] == [] and result["total"] == 0 and result["next_offset"] is None
    with pytest.raises(ValueError, match="mobile_robot_state_unavailable"):
        registry.query("robot_state", {})
    with pytest.raises(ValueError, match="unknown_entity_id"):
        registry.query("entity_state", {"entity_id": "missing"})


def test_base_coordinates_transform_origin_and_bounds_without_changing_world_entity():
    entity = {
        "position_m": [2.0, 3.0, 0.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "bounds_m": [[1.5, 2.0, 0.0], [2.5, 4.0, 1.0]],
        "frame": "world",
    }
    robot = {"position_m": [1.0, 1.0, 0.0], "body_yaw_rad": math.pi / 2}
    result = truth.in_base(entity, robot)
    np.testing.assert_allclose(result["position_m"], [2, -1, 0], atol=1e-12)
    np.testing.assert_allclose(result["bounds_m"], [[1, -1.5, 0], [3, -0.5, 1]], atol=1e-12)
    np.testing.assert_allclose(result["quaternion_wxyz"], [math.sqrt(0.5), 0, 0, -math.sqrt(0.5)], atol=1e-12)
    assert result["frame"] == "base" and entity["frame"] == "world"
    assert entity["position_m"] == [2.0, 3.0, 0.0]


class Reading:
    def __init__(self, value):
        self.value = value

    def __getitem__(self, _):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return np.asarray(self.value).tolist()


class Body:
    def __init__(self, position):
        self.position = np.asarray(position, dtype=float)

    def get_pos(self):
        return Reading(self.position)

    def get_quat(self):
        return Reading([1, 0, 0, 0])

    def get_AABB(self):
        return Reading([self.position - 0.1, self.position + 0.1])


@pytest.fixture
def body_registry(monkeypatch):
    robot = Body([1, 2, 0.1])
    runtime = SimpleNamespace(
        source=None,
        robot=SimpleNamespace(name="robot", entity=robot),
        bodies=[Body([2, 3, 0.2]), Body([4, 5, 0.5]), Body([6, 7, 0.7])],
        settings=SimpleNamespace(scene_id="demo", dt=0.01),
        motion=True,
        cycle=0,
        steps=10,
        info={"instance_id": "instance-a"},
    )
    monkeypatch.setattr(
        base_motion, "measure", lambda _: {"position_m": robot.position.tolist(), "body_yaw_rad": math.pi / 2}
    )
    return EntityRegistry(runtime)


def test_pagination_and_base_frame_share_one_snapshot(body_registry):
    first = body_registry.query("list_entities", {"limit": 2})
    items = first["entities"]
    offset = first["next_offset"]
    while offset is not None:
        page = body_registry.query("list_entities", {"limit": 2, "offset": offset, "snapshot_id": first["snapshot_id"]})
        items += page["entities"]
        offset = page["next_offset"]
    assert len(items) == first["total"] == 6
    assert len({item["entity_id"] for item in items}) == 6
    target = next(e for e in items if e["name"] == "金色球")
    body_registry.runtime.bodies[0].position += 10
    result = body_registry.query(
        "entity_state", {"entity_id": target["entity_id"], "frame": "base", "snapshot_id": first["snapshot_id"]}
    )
    assert result["entity"]["position_m"] == pytest.approx([1, -1, 0.1])
    assert result["source"] == "simulation_ground_truth" and result["step"] == 10
    fresh = body_registry.query("entity_state", {"entity_id": target["entity_id"]})
    assert fresh["entity"]["position_m"] == [12, 13, 10.2]


def test_reset_expiry_and_registry_rebuild(body_registry, monkeypatch):
    snapshot = body_registry.query("list_entities", {})
    ids = list(body_registry.entities)
    assert list(EntityRegistry(body_registry.runtime).entities) == ids
    body_registry.runtime.cycle += 1
    with pytest.raises(ValueError, match="^snapshot_expired_or_scene_reset$"):
        body_registry.query("list_entities", {"snapshot_id": snapshot["snapshot_id"]})
    snapshot = body_registry.query("robot_state", {})
    monkeypatch.setattr(truth.time, "monotonic", lambda: snapshot["captured_at"] + 61)
    with pytest.raises(ValueError, match="^snapshot_expired_or_scene_reset$"):
        body_registry.query("robot_state", {"snapshot_id": snapshot["snapshot_id"]})


def test_readonly_truth_never_acquires_motion_and_visual_cannot_query():
    preview = SimpleNamespace(
        status=lambda: {"state": "ready"},
        acquire_motion=Mock(),
        query_scene=Mock(
            return_value={"source": "simulation_ground_truth", "scene_instance_id": "a", "reset_generation": 0}
        ),
    )
    session = make_session(preview, actions_enabled=False, observation_mode="ground_truth")
    session.strict_capabilities = True
    with session:
        assert session.api.sim_list_entities()["source"] == "simulation_ground_truth"
    preview.acquire_motion.assert_not_called()
    names = {m["name"] for m in list_tool_meta(session.api, env=session.env)}
    assert {"sim_list_entities", "sim_get_robot_state", "sim_get_entity_state"} <= names
    assert "navigate_to_entity" not in names
    with pytest.raises(RuntimeError, match="disabled"):
        SimulationDriver(preview).query_truth("list_entities", {})
    assert "sim_list_entities" not in allowed_tools("visual", True)
    assert not history_for(
        "visual", [{"role": "assistant", "content": "secret position", "observation_policy": policy_id("ground_truth")}]
    )


def test_truth_timeout_requires_fresh_measurement(body_registry):
    preview = SimpleNamespace(
        acquire_motion=Mock(return_value="owner"),
        query_scene=lambda op, params, **kw: body_registry.query(op, params),
        navigate_relative=Mock(return_value={"ok": False, "settled": True, "reason": "motion_timeout"}),
    )
    driver = SimulationDriver(preview, observation_mode="ground_truth")
    driver.connect()
    old = driver.query_truth("robot_state", {})
    driver.navigate_relative(0.1)
    driver.query_truth("robot_state", {"snapshot_id": old["snapshot_id"]})
    with pytest.raises(RuntimeError, match="sim_get_robot_state"):
        driver.require_motion()
    driver.query_truth("robot_state", {})
    driver.require_motion()
    assert not driver.cancelled.is_set()


def test_scene_change_during_agent_turn_is_terminal(body_registry):
    driver = SimulationDriver(
        SimpleNamespace(query_scene=lambda op, params, **kw: body_registry.query(op, params)),
        actions_enabled=False,
        observation_mode="ground_truth",
    )
    driver.query_truth("robot_state", {})
    body_registry.runtime.cycle += 1
    with pytest.raises(RuntimeError, match="Scene reset"):
        driver.query_truth("robot_state", {})
    assert driver.cancelled.is_set()


def test_authored_units_axis_duplicate_names_and_stable_ids(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom

    source = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageUpAxis(stage, "Y")
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    for path, x in (("/World/one/chair", 100), ("/World/two/chair", 300)):
        model = UsdGeom.Xform.Define(stage, path)
        model.GetPrim().SetMetadata("kind", "component")
        model.AddTranslateOp().Set(Gf.Vec3d(x, 200, 300))
        triangle = UsdGeom.Mesh.Define(stage, path + "/mesh")
        triangle.CreatePointsAttr([(0, 0, 0), (100, 0, 0), (0, 100, 0)])
        triangle.CreateFaceVertexCountsAttr([3])
        triangle.CreateFaceVertexIndicesAttr([0, 1, 2])
        triangle.CreateExtentAttr([(0, 0, 0), (100, 100, 0)])
    stage.GetRootLayer().Save()
    runtime = SimpleNamespace(
        source=source,
        robot=None,
        bodies=[],
        indoor=None,
        motion=None,
        cycle=0,
        steps=1,
        settings=SimpleNamespace(scene_id="chairs", dt=0.01),
        info={"instance_id": "a"},
    )
    body_registry = EntityRegistry(runtime)
    items = list(body_registry.entities.values())
    assert len(items) == 2 and items[0]["name"] == items[1]["name"] == "chair"
    assert items[0]["entity_id"] != items[1]["entity_id"]
    assert items[0]["position_m"] == [1, -3, 2]
    assert items[0]["bounds_m"] == [[1, -3, 2], [2, -3, 3]]
    assert list(EntityRegistry(runtime).entities) == list(body_registry.entities)


async def test_chat_switch_resets_history_without_changing_physics(monkeypatch):
    from jiuwensymbiosis.agent.config import ModelSpec
    from jiuwensymbiosis.simulators.common.chat import ChatError, SimulationChat
    from tests.helpers import genesis_ready_state

    preview = Mock()
    runner = Mock(return_value={"reply": "truth", "actions": []})
    monkeypatch.setattr("jiuwensymbiosis.simulators.common.agent.run_agent_query", runner)
    chat = SimulationChat(
        lambda: {**genesis_ready_state(), "base_observation": {"position_m": [0, 0, 0]}}, preview=preview
    )
    chat.observation_mode = "ground_truth"
    await chat.send("查询", ModelSpec())
    assert runner.call_args.kwargs["observation_mode"] == "ground_truth"
    assert not runner.call_args.kwargs["actions_enabled"]
    assert chat._history
    chat.observation_mode = "visual"
    assert not chat._history and chat.last_execution is None
    preview.configure.assert_not_called()
    chat._pending = object()
    with pytest.raises(ChatError, match="等待"):
        chat.observation_mode = "ground_truth"
