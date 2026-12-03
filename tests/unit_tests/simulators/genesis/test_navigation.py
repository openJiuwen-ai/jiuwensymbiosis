"""Indoor spawn, navigation and occupancy rasterization on synthetic geometry."""

import math
import time
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from jiuwensymbiosis.simulators.common.agent import make_session
from jiuwensymbiosis.simulators.common.camera import PreviewSettings
from jiuwensymbiosis.simulators.genesis.indoor import RoomMesh, read_room_meshes, supported_spawn
from jiuwensymbiosis.simulators.genesis.navigation import NavigationMap, _paint, _paint_obstacles
from jiuwensymbiosis.simulators.genesis.occupancy import build_occupancy


def mesh(triangles):
    triangles = np.asarray(triangles, dtype=float)
    return SimpleNamespace(
        mesh=SimpleNamespace(
            triangles=triangles, bounds=np.array([triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))])
        )
    )


def floor(x0, y0, x1, y1):
    return mesh([[[x0, y0, 0], [x1, y0, 0], [x1, y1, 0]], [[x0, y0, 0], [x1, y1, 0], [x0, y1, 0]]])


def wall(x, low, high):
    return mesh([[[x, low, 0], [x, high, 0], [x, high, 2]], [[x, low, 0], [x, high, 2], [x, low, 2]]])


def test_path_detours_around_wall_and_all_segments_clear():
    grid = NavigationMap.from_meshes([floor(-4, -4, 4, 4), wall(0, -1, 1)], floor_z=0)
    plan = grid.plan([-2, 0], [2, 0, math.pi / 2])
    assert plan["goal"] == [2, 0, math.pi / 2]
    assert plan["path_length_m"] > 4
    previous = [-2, 0]
    for point in plan["waypoints"]:
        assert grid.segment_clear(previous, point)
        assert math.dist(previous, point) <= 0.600001
        previous = point
    assert previous == pytest.approx([2, 0])


def test_solid_wall_and_unsupported_floor_are_unreachable():
    grid = NavigationMap.from_meshes([floor(-3, -3, 3, 3), wall(0, -3, 3)], floor_z=0)
    with pytest.raises(ValueError, match="no_path"):
        grid.plan([-2, 0], [2, 0, 0])
    with pytest.raises(ValueError, match="blocked_or_unsupported"):
        grid.plan([-2, 0], [10, 0, 0])
    grid = NavigationMap.from_meshes([floor(-3, -3, -0.3, 3), floor(0.3, -3, 3, 3)], floor_z=0)
    assert not grid.clear([0, 0])
    with pytest.raises(ValueError, match="no_path"):
        grid.path([-2, 0], [2, 0])


def test_object_goal_stands_outside_footprint_and_faces_center():
    grid = NavigationMap.plane([0, 0])
    # Block the object's interior even though this is a synthetic test map.
    grid.free[90:110, 110:130] = False
    bounds = [[1, -1, 0], [3, 1, 1]]
    plan = grid.plan([-2, 0], bounds=bounds, stand_off_m=0.4)
    x, y, yaw = plan["goal"]
    assert x == pytest.approx(1 - grid.radius - 0.4)
    assert yaw == pytest.approx(math.atan2(-y, 2 - x))
    assert plan["waypoints"][-1] == pytest.approx([x, y])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "0"])
def test_nonfinite_goals_and_invalid_standoff_rejected(bad):
    grid = NavigationMap.plane([0, 0])
    with pytest.raises(ValueError):
        grid.plan([0, 0], [bad, 1, 0])
    with pytest.raises(ValueError):
        grid.plan([0, 0], bounds=[[1, 1, 0], [2, 2, 1]], stand_off_m=bad)


def test_batched_small_faces_never_remove_a_reference_obstacle():
    rng = np.random.default_rng(17)
    triangles = rng.uniform(-1, 5, (2000, 1, 3)) + rng.uniform(-0.03, 0.03, (2000, 3, 3))
    reference = np.zeros((40, 40), dtype=bool)
    batched = reference.copy()
    origin = np.array([0.0, 0.0])
    for triangle in triangles:
        _paint(reference, origin, 0.1, triangle, 0.1 / math.sqrt(2))
    _paint_obstacles(batched, origin, 0.1, triangles)
    assert np.all(batched[reference])


@pytest.fixture
def mobile():
    state = {
        "position_m": [0.0, 0.0, 0.2],
        "body_yaw_rad": math.pi / 2,
        "linear_velocity_m_s": [0, 0, 0],
        "angular_velocity_rad_s": [0, 0, 0],
    }
    calls = []
    preview = SimpleNamespace(
        status=lambda: {"state": "ready"}, acquire_motion=Mock(return_value="owner"), release_motion=Mock()
    )

    def query(operation, params, **kwargs):
        result = {
            "source": "simulation_ground_truth",
            "scene_instance_id": "a",
            "reset_generation": 0,
            "captured_at": time.monotonic(),
            "robot": deepcopy(state),
        }
        if operation == "plan_navigation":
            result["plan"] = NavigationMap.plane([0, 0]).plan(
                state["position_m"], [params["x_m"], params["y_m"], params["yaw_rad"]]
            )
        return result

    def move(owner, dx, dy, yaw, **kwargs):
        calls.append((dx, dy, yaw))
        state["body_yaw_rad"] += yaw
        c, s = math.cos(state["body_yaw_rad"]), math.sin(state["body_yaw_rad"])
        state["position_m"][0] += c * dx - s * dy
        state["position_m"][1] += s * dx + c * dy
        return {"ok": True, "settled": True}

    preview.query_scene = Mock(side_effect=query)
    preview.navigate_relative = Mock(side_effect=move)
    session = make_session(preview, observation_mode="ground_truth")
    session.connect()
    yield session, preview, calls, state
    session.disconnect()


def test_world_goal_uses_measured_body_frame_and_exact_final_heading(mobile):
    session, preview, calls, state = mobile
    result = session.api.navigate_to_pose(1.2, 0.6, -math.pi / 2)
    assert result["ok"] and result["goal_reached"] and result["settled"]
    assert result["stop_confirmation"] == "measured"
    assert state["position_m"][:2] == pytest.approx([1.2, 0.6])
    assert state["body_yaw_rad"] == pytest.approx(-math.pi / 2)
    assert all(math.hypot(dx, dy) <= 1 for dx, dy, _ in calls)
    assert calls[0][0] > 0 and calls[0][1] < 0  # World +X is body-right at pi/2.


def test_successful_command_with_wrong_measured_position_is_not_arrival(mobile):
    session, preview, calls, state = mobile
    preview.navigate_relative.side_effect = lambda *a, **k: {"ok": True, "settled": True}
    result = session.api.navigate_to_pose(1, 0, 0)
    assert not result["ok"] and not result["goal_reached"]
    assert result["reason"] == "navigation_waypoint_error"
    assert preview.navigate_relative.call_count == 1
    assert session.env.low_level.results[-1] == result
    assert result["final_state"]["robot"]["position_m"] == state["position_m"]


def test_stopped_timeout_does_not_execute_rest_of_route(mobile):
    session, preview, calls, state = mobile
    preview.navigate_relative.side_effect = lambda *a, **k: {"ok": False, "settled": True, "reason": "motion_timeout"}
    result = session.api.navigate_to_pose(2, 1, 0)
    assert not result["goal_reached"] and result["settled"] and result["recoverable"]
    assert preview.navigate_relative.call_count == 1
    with pytest.raises(RuntimeError, match="sim_get_robot_state"):
        session.api.navigate_to_pose(2, 1, 0)


def test_cancel_between_waypoints_never_sends_another_command(mobile):
    session, preview, calls, state = mobile
    move = preview.navigate_relative.side_effect

    def cancel(*args, **kwargs):
        result = move(*args, **kwargs)
        session.env.low_level.cancelled.set()
        return result

    preview.navigate_relative.side_effect = cancel
    with pytest.raises(RuntimeError, match="取消"):
        session.api.navigate_to_pose(2, 0, 0)
    assert preview.navigate_relative.call_count == 1


@pytest.mark.parametrize("goal_x", [0, 2])
@pytest.mark.parametrize("fault", ["velocity", "unconfirmed"])
def test_new_velocity_after_reported_stop_cannot_certify_navigation_or_release(mobile, goal_x, fault):
    session, preview, calls, state = mobile
    move = preview.navigate_relative.side_effect

    def drifting(*args, **kwargs):
        result = move(*args, **kwargs)
        if fault == "velocity":
            state["linear_velocity_m_s"] = [0.1, 0, 0]
        else:
            result["settled"] = False
        return result

    preview.navigate_relative.side_effect = drifting
    preview.status = lambda: {"state": "ready"}
    result = session.api.navigate_to_pose(goal_x, 0, 0)
    assert not result["ok"] and not result["settled"] and result["stop_confirmation"] == "unknown"
    assert session.env.low_level.cancelled.is_set()
    assert preview.navigate_relative.call_count == 1
    with pytest.raises(RuntimeError, match="保留控制权"):
        session.env.low_level.close()
    assert session.env.low_level.owner == "owner"
    preview.release_motion.assert_not_called()
    preview.status = lambda: {"state": "stopped"}


def box(size, position, name):
    trimesh = pytest.importorskip("trimesh")
    mesh = trimesh.creation.box(extents=size)
    mesh.apply_translation(position)
    return RoomMesh(name, mesh)


def test_spawn_on_raised_floor_avoids_furniture():
    floor = box((4, 4, 0.14), (0, 0, 0.07), "floor")
    furniture = box((0.8, 0.8, 1.5), (0, 0, 0.89), "cupboard")
    x, y, z = supported_spawn([floor, furniture])
    assert z == pytest.approx(0.14)
    assert np.linalg.norm(np.maximum(np.abs([x, y]) - 0.4, 0)) >= 0.42 - 1e-8


def test_no_invented_floor_in_unsupported_or_crowded_room():
    with pytest.raises(ValueError, match="出生位置"):
        supported_spawn([box((0.5, 0.5, 0.1), (0, 0, 0.05), "too_small")])
    with pytest.raises(ValueError, match="出生位置"):
        supported_spawn([box((3, 3, 0.1), (0, 0, 0.05), "floor"), box((3, 3, 2), (0, 0, 1.1), "blocked")])


def test_collision_mesh_bakes_y_up_centimeters_and_parent_transform(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("trimesh")
    from pxr import Usd, UsdGeom

    path = tmp_path / "room.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, "Y")
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    parent = UsdGeom.Xform.Define(stage, "/Room")
    parent.AddTranslateOp().Set((100, 200, 300))
    mesh = UsdGeom.Mesh.Define(stage, "/Room/Floor")
    mesh.CreatePointsAttr([(0, 0, 0), (100, 0, 0), (0, 0, 100)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.GetRootLayer().Save()
    original = path.read_bytes()
    result = read_room_meshes(path)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].mesh.bounds, [[1, -4, 2], [2, -3, 2]])
    assert path.read_bytes() == original


def test_composite_requires_background_and_mobile_mode():
    with pytest.raises(ValueError):
        PreviewSettings(robot_id="library://robots/moz1")
    with pytest.raises(ValueError):
        PreviewSettings(scene_id="library://rooms/home", robot_id="library://robots/moz1")
    assert PreviewSettings(
        scene_id="library://rooms/home", robot_id="library://robots/moz1", robot_mode="moz1_wheels"
    ).robot_id


@pytest.fixture
def occupancy():
    pytest.importorskip("cv2", reason="Occupancy rasterization requires OpenCV")
    return build_occupancy


def cell(result, x, y):
    column, row = np.floor((np.asarray([x, y]) - result.origin) / result.resolution).astype(int)
    return result.cells[row, column]


def test_support_obstacles_ceiling_and_outside_remain_distinct(occupancy):
    meshes = [
        box((4, 4, 0.1), (0, 0, -0.05), "floor"),
        box((0.6, 0.6, 3), (1, 0, 1.5), "tall_cabinet"),
        box((4, 4, 0.1), (0, 0, 2.5), "ceiling"),
        box((0.01, 1, 2), (-1, 0, 1), "thin_wall"),
    ]
    rooms = [{"polygon": [[-2, -2], [2, -2], [2, 2], [-2, 2]]}]
    result = occupancy(meshes, rooms)
    assert result.floor_z == pytest.approx(0)
    assert cell(result, 0, 0) == 0
    assert cell(result, 1, 0) == 100  # solid interior, despite its top being above the height band
    assert cell(result, -1, 0) == 100
    assert cell(result, 2.2, 0) == -1
    assert set(np.unique(result.cells)) == {-1, 0, 100}


def test_room_polygon_cannot_invent_floor_and_world_y_is_not_flipped(occupancy):
    meshes = [box((2, 2, 0.1), (0, 1, 0.95), "floor")]
    rooms = [{"polygon": [[-2, -2], [2, -2], [2, 2], [-2, 2]]}]
    result = occupancy(meshes, rooms)
    assert result.floor_z == pytest.approx(1)
    assert cell(result, 0, 1) == 0
    assert cell(result, 0, -1) == -1


def test_sloped_triangle_is_clipped_before_projection(occupancy):
    trimesh = pytest.importorskip("trimesh")
    meshes = [
        box((4, 4, 0.1), (0, 0, -0.05), "floor"),
        RoomMesh("slope", trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 3], [1, 1, 3]], faces=[[0, 1, 2]])),
    ]
    rooms = [{"polygon": [[-2, -2], [2, -2], [2, 2], [-2, 2]]}]
    result = occupancy(meshes, rooms, min_height=0.3, max_height=1.5)
    assert cell(result, 0.3, 0.15) == 100
    assert cell(result, 0.8, 0.4) == 0


def test_missing_authored_floor_fails_closed(occupancy):
    with pytest.raises(ValueError, match="floor"):
        occupancy(
            [box((1, 1, 1), (0, 0, 0.5), "table")],
            [{"polygon": [[-2, -2], [2, -2], [2, 2], [-2, 2]]}],
        )


def test_large_underlying_slab_does_not_override_finished_floor(occupancy):
    meshes = [
        box((4, 4, 0.5), (0, 0, -0.3), "floor_slab"),
        box((3.8, 3.8, 0.01), (0, 0, -0.005), "floor_finish"),
    ]
    rooms = [{"polygon": [[-2, -2], [2, -2], [2, 2], [-2, 2]]}]
    result = occupancy(meshes, rooms)
    assert result.floor_z == pytest.approx(0)
    assert cell(result, 0, 0) == 0


def test_free_space_agrees_with_the_runtime_navigation_map(occupancy):
    meshes = [
        box((4, 4, 0.1), (0, 0, -0.05), "floor"),
        box((0.6, 0.6, 3), (1, 0, 1.5), "tall_cabinet"),
    ]
    rooms = [{"polygon": [[-2, -2], [2, -2], [2, 2], [-2, 2]]}]
    exported = occupancy(meshes, rooms)
    from jiuwensymbiosis.simulators.genesis.navigation import NavigationMap

    runtime = NavigationMap.from_meshes(meshes, floor_z=exported.floor_z, radius=0)
    for world_x, world_y in ((-1, -1), (0, 1), (-1.4, 1.4)):
        assert cell(exported, world_x, world_y) == 0
        assert runtime.clear((world_x, world_y))
    # The cabinet's wall footprint blocks both maps. Their interior semantics
    # deliberately differ: the export marks the whole solid as occupied, while
    # the runtime map blocks the band-crossing faces' perimeter (an enclosed
    # interior cell reads free but is unreachable) — free REACHABILITY is what
    # the two must agree on.
    assert cell(exported, 0.7, 0) == 100
    assert not runtime.clear((0.7, 0))
