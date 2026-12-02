"""Synthetic waist camera inputs for Cruzr scene perception tests."""

from types import SimpleNamespace

import numpy as np

from jiuwensymbiosis.adapters.cruzr.api import CruzrApi

WAIST_IMAGE_SHAPE = (360, 640)
GRASP_BOX = (300, 160, 340, 200)


def waist_frame(*boxes):
    rgb = np.zeros((*WAIST_IMAGE_SHAPE, 3), dtype=np.uint8)
    depth = np.zeros(WAIST_IMAGE_SHAPE, dtype=np.float32)
    for x1, y1, x2, y2 in boxes:
        depth[y1:y2, x1:x2] = 0.5
    intrinsics = np.array([[345.0, 0, 320.0], [0, 345.0, 180.0], [0, 0, 1]])
    return rgb, depth, intrinsics, np.eye(4)


def box_segment(box, *, label, score):
    x1, y1, x2, y2 = box
    mask = np.zeros(WAIST_IMAGE_SHAPE, dtype=bool)
    mask[y1:y2, x1:x2] = True
    return {"score": score, "label": label, "box": list(box), "mask": mask}


def make_perception_api(monkeypatch, frame):
    env = SimpleNamespace(
        cfg=SimpleNamespace(default_arm="left"),
        low_level=SimpleNamespace(grab_frames=lambda camera="waist": frame),
    )
    api = CruzrApi(env)
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    return api
