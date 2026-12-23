# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""PR3's Piper binding under the live executor's TIP and RGB-D contracts."""

from types import SimpleNamespace

import numpy as np
import pytest

from jiuwensymbiosis.adapters.piper.geometry import FlangePose
from jiuwensymbiosis.agent.live.belief import scene_from_located
from jiuwensymbiosis.agent.live.decide import can_hold
from jiuwensymbiosis.perception.inventory import parse_inventory


def test_inventory_projects_only_depth_backed_masks_from_the_described_frame(piper_factory, monkeypatch):
    robot = piper_factory(calibration="basic", home_use_init_pose=True)
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    depth = np.full((100, 100), 0.5)
    mask = np.zeros(depth.shape, dtype=bool)
    mask[10:20, 10:20] = True
    grabbed = []
    pose = robot.env.get_flange_pose()
    projected_from = []

    def grab():
        grabbed.append(rgb)
        return rgb, depth

    def describe(frame):
        assert frame is rgb
        return parse_inventory(
            '[{"name":"pen","box":[100,100,200,200]},{"name":"box","box":[500,500,800,800]}]', 100, 100
        )

    def segment(frame, *, text_prompt):
        assert frame is rgb and text_prompt == "pen . box"
        return [{"box": [10, 10, 20, 20], "mask": mask, "score": 0.8}]

    def project(_driver, flange, _mask, _depth, sample):
        assert sample[2] == 0.5
        projected_from.append(flange.as_tuple())
        return np.array([210.0, 30.0, 110.0]), None

    monkeypatch.setattr(robot.env.low_level, "grab_frames", grab)
    monkeypatch.setattr(robot.api, "_seg_fn", segment)
    monkeypatch.setattr(robot.api, "_inventory_geometry", project)
    pen, box = robot.api.locate_inventory(describe)

    assert len(grabbed) == 1
    assert projected_from == [pose.as_tuple()]
    assert pen["source"] == "detector" and pen["ok"] and pen["grasp_position"] == pytest.approx([210, 30, 85])
    assert not box["ok"] and box["reason"] == "no_detection" and "place_position" not in box


@pytest.mark.parametrize(
    ("raw_box", "detector_box", "expected_box", "cut_edges"),
    [
        ([110, 250, 480, 490], (120, 255, 470, 470), (110, 250, 480, 480), ["bottom"]),
        ([100, 100, 900, 900], (64, 48, 576, 432), (64, 48, 576, 432), []),
    ],
)
def test_inventory_crop_follows_the_matched_coordinate_interpretation(
    piper_factory, monkeypatch, raw_box, detector_box, expected_box, cut_edges
):
    robot = piper_factory(calibration="basic", home_use_init_pose=True)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full(rgb.shape[:2], 0.4)
    mask = np.zeros(depth.shape, dtype=bool)
    left, top, right, bottom = detector_box
    mask[top:bottom, left:right] = True
    detection = {"box": detector_box, "mask": mask, "score": 0.9}
    monkeypatch.setattr(robot.env.low_level, "grab_frames", lambda: (rgb, depth))
    monkeypatch.setattr(robot.api, "_seg_fn", lambda *_args, **_kwargs: [detection])

    (record,) = robot.api.locate_inventory(
        lambda _frame: parse_inventory(f'[{{"name":"box","box":{raw_box}}}]', 640, 480)
    )

    assert record["ok"]
    assert record["box"] == expected_box
    assert record["cut_edges"] == cut_edges


@pytest.mark.parametrize(
    ("raw_box", "expected_box", "position"),
    [
        ([100, 100, 900, 900], (64, 48, 576, 432), "middle center"),
        ([110, 250, 480, 490], (70.4, 120, 307.2, 235.2), "middle left"),
        ([400, 300, 450, 350], None, "unknown"),
    ],
)
def test_unmatched_inventory_only_hides_box_when_both_units_fit_the_frame(
    piper_factory, monkeypatch, raw_box, expected_box, position
):
    robot = piper_factory(calibration="basic", home_use_init_pose=True)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full(rgb.shape[:2], 0.4)
    monkeypatch.setattr(robot.env.low_level, "grab_frames", lambda: (rgb, depth))
    monkeypatch.setattr(robot.api, "_seg_fn", lambda *_args, **_kwargs: [])

    (record,) = robot.api.locate_inventory(
        lambda _frame: parse_inventory(f'[{{"name":"box","box":{raw_box}}}]', 640, 480)
    )

    assert not record["ok"] and record["reason"] == "no_detection"
    assert record["cut_edges"] == []
    assert record["box"] == expected_box and record["image_position"] == position


def test_inventory_extent_rejects_the_small_container(piper_factory, monkeypatch):
    robot = piper_factory(calibration="basic", home_use_init_pose=True, initial_pose=(200, 20, 500, 180, 0, 0))
    driver = robot.env.low_level
    driver.calibration["intrinsics"] = np.array([[300.0, 0.0, 100.0], [0.0, 300.0, 80.0], [0.0, 0.0, 1.0]])
    rgb = np.zeros((160, 200, 3), dtype=np.uint8)
    depth = np.full(rgb.shape[:2], 0.3)
    rectangles = [(10, 15, 120, 40), (145, 18, 173, 41), (45, 85, 178, 146)]
    detections = []
    for xmin, ymin, xmax, ymax in rectangles:
        mask = np.zeros(depth.shape, dtype=bool)
        mask[ymin:ymax, xmin:xmax] = True
        detections.append({"box": [xmin, ymin, xmax, ymax], "mask": mask, "score": 0.9})
    monkeypatch.setattr(driver, "grab_frames", lambda: (rgb, depth))
    monkeypatch.setattr(robot.api, "_seg_fn", lambda *_args, **_kwargs: detections)
    hints = [
        {"id": f"o{idx}", "name": name, "color": "", "box": box, "position": "center"}
        for idx, (name, box) in enumerate(zip(("banana", "charger", "box"), rectangles, strict=True), 1)
    ]

    scene = scene_from_located(robot.api.locate_inventory(lambda _: hints))
    assert len(scene) == 3 and all(item.extent_mm is not None for item in scene)
    containers = {scene[1].id, scene[2].id}
    assert not can_hold(scene[1], scene, containers)
    assert can_hold(scene[2], scene, containers)


def test_exact_servo_pose_and_reach_judge_share_orientation_and_driver_bounds(piper_factory, monkeypatch):
    robot = piper_factory(home_use_init_pose=True)
    tested = []

    def reaches(target, seed):
        tested.append((target, seed))
        return None  # a non-converging solve is still unknown

    model = SimpleNamespace(reaches=reaches, reach_ball_mm=None)
    monkeypatch.setattr(robot.api, "_reach_model", lambda: model)
    monkeypatch.setattr(robot.env, "get_angles", lambda: SimpleNamespace(as_tuple=lambda: (0.0,) * 6))
    pose = {"x": 270.0, "y": 20.0, "z": 300.0, "rx": 170.0, "ry": 40.0, "rz": 20.0}

    assert robot.api.tip_reachable([pose, {**pose, "x": -1000.0}]) == [None, False]
    assert len(tested) == 1 and not robot.arm.commands
    robot.api.servo_to_tip(pose)
    raw = FlangePose(*(v / 1000.0 for v in robot.arm.commands[-1]))
    assert raw.as_tuple()[3:] == pytest.approx((170.0, 40.0, 20.0))
    np.testing.assert_allclose(raw.to_tf_base_flange(), tested[0][0], atol=0.001)
