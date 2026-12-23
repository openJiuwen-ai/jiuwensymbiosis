# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""PR3's Piper binding under the live executor's TIP and RGB-D contracts."""

from types import SimpleNamespace

import numpy as np
import pytest

from jiuwensymbiosis.adapters.piper.geometry import FlangePose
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

    def project(_driver, flange, _u, _v, depth_m):
        assert depth_m == 0.5
        projected_from.append(flange.as_tuple())
        return np.array([210.0, 30.0, 110.0])

    monkeypatch.setattr(robot.env.low_level, "grab_frames", grab)
    monkeypatch.setattr(robot.api, "_seg_fn", segment)
    monkeypatch.setattr(robot.api, "_project_inventory_point", project)
    pen, box = robot.api.locate_inventory(describe)

    assert len(grabbed) == 1
    assert projected_from == [pose.as_tuple()]
    assert pen["source"] == "detector" and pen["ok"] and pen["grasp_position"] == pytest.approx([210, 30, 85])
    assert not box["ok"] and box["reason"] == "no_detection" and "place_position" not in box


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
