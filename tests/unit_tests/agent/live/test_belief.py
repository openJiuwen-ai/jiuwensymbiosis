# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The scene the live mode acts on, as the body reports it."""

from __future__ import annotations

from jiuwensymbiosis.agent.live import SceneObject, scene_from_located


def test_scene_descriptions_never_repeat_the_colour():
    assert SceneObject("o1", "yellow tape roll", "yellow", "p").description == "yellow tape roll"
    assert SceneObject("o1", "tape roll", "yellow", "p").description == "yellow tape roll"


def test_an_object_the_body_could_not_locate_keeps_no_geometry():
    located = [
        {
            "ok": True,
            "id": "o1",
            "name": "box",
            "color": "brown",
            "image_position": "top left",
            "grasp_position": [360, -150, 28],
            "place_position": [360, -150, 190],
            "cut_edges": ["right"],
            "extent_mm": [207.6, 155.2, 66.2],
        },
        {"ok": False, "id": "o2", "name": "pen", "grasp_position": [1, 2, 3], "place_position": [1, 2, 3]},
    ]
    box, pen = scene_from_located(located)
    assert box.grasp == (360.0, -150.0, 28.0) and box.place == (360.0, -150.0, 190.0)
    assert box.cut_edges == frozenset({"right"}) and box.extent_mm == (207.6, 155.2, 66.2)
    assert pen.grasp is None and pen.place is None
