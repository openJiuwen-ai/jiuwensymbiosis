# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Ground-truth visual_pick end-to-end test: real perception pipeline vs mock scene.

Verifies the full perception → projection → motion closed loop against known
ground truth, using ``SceneMockApi`` which runs the real ``detect_and_centroid``
+ ``pixel_and_depth_to_camera_xyz`` pipeline against a ``MockScene``'s rendered
frames. No hardware, no detector subprocess — purely synthetic and deterministic.
"""

from __future__ import annotations

import pytest

from jiuwensymbiosis.env.mock import MockArmEnv
from tests.mocks.mock_scene import MockObject, MockScene
from tests.mocks.scene_api import SceneMockApi


def _make_scene_api(obj: MockObject) -> tuple[MockArmEnv, SceneMockApi]:
    """Build a MockArmEnv + SceneMockApi with one object in the scene."""
    scene = MockScene(objects=[obj])
    env = MockArmEnv(scene=scene)
    api = SceneMockApi(env)
    return env, api


def _run_visual_pick_flow(api: SceneMockApi, object_name: str) -> dict:
    """Drive the parallel-gripper sequence from ``skills/visual_pick/SKILL.md``.

    Home, release, detect, approach, descend, grasp, and lift. On a miss,
    release and return home without approaching the target.
    """
    api.home()
    api.open_gripper()
    detection = api.get_grasp_info_simple(object_name)
    if not detection["ok"]:
        api.open_gripper()
        api.home()
        return detection

    x, y, grasp_z = detection["grasp_position"]
    api.goto_xyzr(x, y, grasp_z + 40.0)
    api.goto_xyzr(x, y, grasp_z)
    api.close_gripper()
    api.goto_xyzr(x, y, grasp_z + 60.0)
    return detection


class TestGroundTruthProjection:
    """The real pipeline recovers the object's base-frame XYZ from rendered pixels."""

    def test_single_object_position_matches_ground_truth(self):
        obj = MockObject(
            name="red box",
            base_xy_mm=(230.0, 0.0),
            size_mm=(40.0, 40.0, 30.0),
            color=(255, 0, 0),
        )
        env, api = _make_scene_api(obj)
        det = api.get_grasp_info_simple("red box")
        assert det["ok"] is True
        # position = [x, y, top_z] must match the object's base_xy + height
        assert det["position"][0] == pytest.approx(230.0, abs=2.0)
        assert det["position"][1] == pytest.approx(0.0, abs=2.0)
        assert det["position"][2] == pytest.approx(30.0, abs=2.0)

    def test_object_off_center_y(self):
        obj = MockObject(
            name="blue block",
            base_xy_mm=(180.0, 80.0),
            size_mm=(40.0, 40.0, 25.0),
            color=(0, 0, 255),
        )
        env, api = _make_scene_api(obj)
        det = api.get_grasp_info_simple("blue block")
        assert det["ok"] is True
        assert det["position"][0] == pytest.approx(180.0, abs=2.0)
        assert det["position"][1] == pytest.approx(80.0, abs=2.0)
        assert det["position"][2] == pytest.approx(25.0, abs=2.0)

    def test_grasp_position_is_position_with_grasp_z(self):
        obj = MockObject(
            name="green cube",
            base_xy_mm=(200.0, -50.0),
            size_mm=(40.0, 40.0, 20.0),
            color=(0, 255, 0),
        )
        env, api = _make_scene_api(obj)
        det = api.get_grasp_info_simple("green cube")
        assert det["ok"] is True
        # grasp_z = top_z + offset(0) = top_z; grasp_position = [x, y, grasp_z]
        assert det["grasp_z"] == pytest.approx(det["position"][2])
        assert det["grasp_position"] == pytest.approx([det["position"][0], det["position"][1], det["grasp_z"]])

    def test_pixel_to_base_xyz_recovers_ground_truth(self):
        obj = MockObject(
            name="red box",
            base_xy_mm=(230.0, 0.0),
            size_mm=(40.0, 40.0, 30.0),
            color=(255, 0, 0),
        )
        env, api = _make_scene_api(obj)
        det = api.get_grasp_info_simple("red box")
        u, v = det["pixel_uv"]
        depth_m = det["depth_m"]
        xyz = api.pixel_to_base_xyz(u, v, depth_m)
        assert xyz["x"] == pytest.approx(230.0, abs=2.0)
        assert xyz["y"] == pytest.approx(0.0, abs=2.0)
        assert xyz["z"] == pytest.approx(30.0, abs=2.0)


class TestGroundTruthVisualPickFlow:
    """End-to-end: visual_pick workflow descends to the object's ground-truth position."""

    def test_descend_step_matches_object_position(self):
        obj = MockObject(
            name="red box",
            base_xy_mm=(230.0, 0.0),
            size_mm=(40.0, 40.0, 30.0),
            color=(255, 0, 0),
        )
        env, api = _make_scene_api(obj)
        det = _run_visual_pick_flow(api, "red box")
        assert det["ok"] is True
        home, approach, descend, lift = env._move_log
        assert home["x"] == pytest.approx(env._home["x"])
        assert home["z"] == pytest.approx(env._home["z"])
        # descend x,y must match the object's base_xy (within pixel-quantization tolerance)
        assert descend["x"] == pytest.approx(230.0, abs=3.0)
        assert descend["y"] == pytest.approx(0.0, abs=3.0)
        # descend z must match grasp_z = object height + offset(0)
        assert descend["z"] == pytest.approx(30.0, abs=3.0)
        assert approach["z"] == pytest.approx(descend["z"] + 40.0)
        assert lift["z"] == pytest.approx(descend["z"] + 60.0)
        assert env._pose["x"] == pytest.approx(230.0, abs=3.0)
        assert env._pose["y"] == pytest.approx(0.0, abs=3.0)
        assert env._pose["z"] == pytest.approx(descend["z"] + 60.0)


class TestMultiObjectScene:
    """Multiple objects: text_prompt selects the right target."""

    def test_selects_named_object_among_several(self):
        scene = MockScene(
            objects=[
                MockObject("red box", (230.0, 0.0), (40.0, 40.0, 30.0), (255, 0, 0)),
                MockObject("blue box", (180.0, 80.0), (40.0, 40.0, 25.0), (0, 0, 255)),
            ]
        )
        env = MockArmEnv(scene=scene)
        api = SceneMockApi(env)

        det_red = api.get_grasp_info_simple("red box")
        assert det_red["ok"] is True
        assert det_red["position"][0] == pytest.approx(230.0, abs=3.0)
        assert det_red["position"][1] == pytest.approx(0.0, abs=3.0)

        det_blue = api.get_grasp_info_simple("blue box")
        assert det_blue["ok"] is True
        assert det_blue["position"][0] == pytest.approx(180.0, abs=3.0)
        assert det_blue["position"][1] == pytest.approx(80.0, abs=3.0)

    def test_unknown_object_returns_no_detection(self):
        scene = MockScene(objects=[MockObject("red box", (230.0, 0.0), (40.0, 40.0, 30.0), (255, 0, 0))])
        env = MockArmEnv(scene=scene)
        api = SceneMockApi(env)
        det = _run_visual_pick_flow(api, "yellow sphere")
        assert det["ok"] is False
        assert det.get("reason") == "no_detection"
        assert len(env._move_log) == 2
        assert all(move["x"] == pytest.approx(env._home["x"]) for move in env._move_log)


class TestAnalyzeScene:
    def test_analyze_scene_counts_detections(self):
        scene = MockScene(
            objects=[
                MockObject("red box", (230.0, 0.0), (40.0, 40.0, 30.0), (255, 0, 0)),
                MockObject("blue box", (180.0, 80.0), (40.0, 40.0, 25.0), (0, 0, 255)),
            ]
        )
        env = MockArmEnv(scene=scene)
        api = SceneMockApi(env)
        result = api.analyze_scene("box")
        assert result["ok"] is True
        # "box" is a substring of both "red box" and "blue box"
        assert result["n_detections"] == 2
        assert len(result["top_scores"]) == 2
