# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Cruzr sensing api tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from jiuwensymbiosis.adapters.cruzr.api import CruzrApi
from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
from jiuwensymbiosis.adapters.cruzr.env import CruzrEnv
from jiuwensymbiosis.perception import object_geometry as og
from jiuwensymbiosis.perception import scene3d, vision
from jiuwensymbiosis.perception.frame import CameraFrame
from jiuwensymbiosis.tools.builder import list_tool_meta

from .perception_helpers import GRASP_BOX, box_segment, make_perception_api, waist_frame


class _FakeLowLevel:
    def __init__(self, frames):
        self._frames = frames

    def grab_frames(self, camera="waist"):
        return self._frames


def _env_with(frames) -> CruzrEnv:
    env = CruzrEnv(CruzrConfig())
    env._inner = _FakeLowLevel(frames)
    env._connected = True
    return env


_K = np.array([[100.0, 0.0, 4.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]])


def _detection():
    mask = np.zeros((8, 8), dtype=bool)
    mask[3:6, 3:6] = True
    return [{"mask": mask, "box": [3.0, 3.0, 6.0, 6.0], "score": 0.9, "label": "box"}]


def _frames(depth=True, k=_K, tf=None):
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    d = np.ones((8, 8), dtype=np.float32) if depth else None
    return rgb, d, k, tf


def _detection_api(env, *, calib_path=None):
    api = CruzrApi(env, camera_calib_path=calib_path)
    api._seg_fn = lambda image, text_prompt: _detection()  # 绕过真实检测服务
    return api


def test_detect_is_a_debug_view_not_a_tool():
    """``detect`` shows what the detector saw, for a human at a bring-up script. The
    plannable answer is ``locate_for_grasp``, so it is deliberately not emitted."""
    api = _detection_api(_env_with(_frames()))
    names = {m["name"] for m in list_tool_meta(api)}
    assert "detect" not in names
    assert callable(api.detect)


def test_detect_success_with_live_k_and_identity_extrinsic(tmp_path):
    calib = tmp_path / "c.json"
    calib.write_text(json.dumps({"tf_base_cam": np.eye(4).tolist()}))
    api = _detection_api(_env_with(_frames()), calib_path=str(calib))
    out = api.detect("box")
    assert out["ok"] is True
    assert out["object"] == "box"
    assert out["camera_name"] == "waist_rgbd"
    assert out["score"] == pytest.approx(0.9)
    assert out["box_2d"] == [3.0, 3.0, 6.0, 6.0]
    assert out["depth_m"] == pytest.approx(1.0)
    # 质心 ~ (4,4) == 主点 → x=y=0, z=1000mm
    np.testing.assert_allclose(out["position"], [0.0, 0.0, 1000.0], atol=1e-6)


def test_detect_no_camera():
    out = _detection_api(_env_with(None)).detect("box")
    assert out == {"ok": False, "reason": "no_camera", "camera_name": "waist_rgbd"}


def test_detect_no_detection():
    api = _detection_api(_env_with(_frames()))
    api._seg_fn = lambda image, text_prompt: []
    out = api.detect("box")
    assert out["ok"] is False
    assert out["reason"] == "no_detection"
    assert out["camera_name"] == "waist_rgbd"


def test_detect_no_depth():
    out = _detection_api(_env_with(_frames(depth=False))).detect("box")
    assert out["ok"] is False
    assert out["reason"] == "no_depth"


def test_detect_no_intrinsics_keeps_2d(tmp_path):
    calib = tmp_path / "c.json"
    calib.write_text(json.dumps({"tf_base_cam": np.eye(4).tolist()}))
    api = _detection_api(_env_with(_frames(k=None)), calib_path=str(calib))  # 无 live K
    out = api.detect("box")
    assert out["ok"] is True
    assert out["position"] is None
    assert out["position_reason"] == "no_intrinsics"


def test_detect_no_extrinsics_keeps_2d():
    api = _detection_api(_env_with(_frames()))  # 无 calib → 无 tf_base_cam
    out = api.detect("box")
    assert out["ok"] is True
    assert out["position"] is None
    assert out["position_reason"] == "no_extrinsics"


def test_unimplemented_vision_stubs_not_exposed():
    api = _detection_api(_env_with(_frames()))
    names = {m["name"] for m in list_tool_meta(api)}
    assert "get_image" in names
    assert "pixel_to_base_xyz" in names
    assert "get_grasp_info_simple" not in names
    # analyze_scene is now implemented (multi-instance scene scan, P2 phase B) → exposed.
    assert "analyze_scene" in names


def test_locate_for_grasp_ok(monkeypatch):
    api = make_perception_api(monkeypatch, waist_frame(GRASP_BOX))
    segment = box_segment(GRASP_BOX, label="box", score=0.9)
    api._seg_fn = lambda rgb, text_prompt="box": [segment]
    out = api.locate_for_grasp("box")
    assert out["ok"]
    assert out["width_mm"] > 0  # base-Y extent of the 40-pixel patch
    # height_mm (base-Z extent) ≈ 0 for a fronto-parallel patch at constant depth
    assert out["center_mm"][2] > 0
    assert abs(out["center_mm"][2] - 500.0) < 2.0


def test_locate_for_grasp_no_camera(monkeypatch):
    api = make_perception_api(monkeypatch, None)
    out = api.locate_for_grasp("box")
    assert out["ok"] is False
    assert out["reason"] == "no_camera"


def test_locate_for_grasp_no_detection(monkeypatch):
    api = make_perception_api(monkeypatch, waist_frame(GRASP_BOX))
    api._seg_fn = lambda rgb, text_prompt="box": []
    out = api.locate_for_grasp("box")
    assert out["ok"] is False
    assert out["reason"] == "no_detection"


def test_locate_for_grasp_no_depth(monkeypatch):
    rgb, _, intrinsics, transform = waist_frame()
    api = make_perception_api(monkeypatch, (rgb, None, intrinsics, transform))
    out = api.locate_for_grasp("box")
    assert out["ok"] is False
    assert out["reason"] == "no_depth"
    assert out["object"] == "box"


def test_locate_for_grasp_no_intrinsics(monkeypatch):
    rgb, depth, _, transform = waist_frame(GRASP_BOX)
    api = make_perception_api(monkeypatch, (rgb, depth, None, transform))
    monkeypatch.setattr(api, "_calib_intrinsics", lambda: None)
    out = api.locate_for_grasp("box")
    assert out["ok"] is False
    assert out["reason"] == "no_intrinsics"
    assert out["object"] == "box"


def test_locate_for_grasp_requires_live_tf(monkeypatch):
    """Pose-dependent extrinsics: no live TF -> fail loudly, do NOT use static calib.

    Falling back to the static calib after the body moves gives wrong box
    coordinates, so locate_for_grasp must reject a frame with no live TF even when
    a static calib is configured.
    """
    rgb, depth, intrinsics, _ = waist_frame(GRASP_BOX)
    api = make_perception_api(monkeypatch, (rgb, depth, intrinsics, None))
    # even with a static calib available, missing live TF must fail loudly
    monkeypatch.setattr(api, "_calib_extrinsics", lambda: np.eye(4))
    out = api.locate_for_grasp("box")
    assert out["ok"] is False
    assert out["reason"] == "no_live_tf"
    assert out["object"] == "box"


def test_locate_for_grasp_tool_tagged_vision(monkeypatch):
    from jiuwensymbiosis.tools.builder import list_tool_meta

    api = make_perception_api(monkeypatch, waist_frame(GRASP_BOX))
    meta = {m["name"]: m for m in list_tool_meta(api)}
    assert "locate_for_grasp" in meta
    assert "vision" in meta["locate_for_grasp"].get("tags", [])


_EMPTY_FRAME = CameraFrame(rgb=None)  # these tests stub the detector; no pixels are read


def _surface_detection_api():
    env = CruzrEnv.__new__(CruzrEnv)
    env.cfg = CruzrConfig()
    api = CruzrApi(env)
    api._ensure_detector = lambda: None  # type: ignore[method-assign]
    api._seg_fn = lambda rgb, text_prompt=None: [
        {"mask": np.ones((4, 4), bool), "score": 0.8},
        {"mask": np.ones((4, 4), bool), "score": 0.7},
    ]
    return api


# reference: brown table footprint x∈[400,900], y-centre 0, width 600, top z 600mm
_REF = {
    "ok": True,
    "surface_z_mm": 600.0,
    "center_mm": [650.0, 0.0, 600.0],
    "front_x_mm": 400.0,
    "back_x_mm": 900.0,
    "width_mm": 600.0,
}


def _geo(center):
    return og.ObjectGeometry3D(
        ok=True,
        reason="",
        center_mm=center,
        width_mm=200,
        height_mm=100,
        front_x_mm=center[0] - 50,
        top_z_mm=center[2] + 50,
        n_points=500,
        back_x_mm=center[0] + 50,
    )


def _patch_geoms(monkeypatch, geoms):
    it = iter(geoms)
    monkeypatch.setattr(og, "object_geometry_from_mask", lambda *a, **k: next(it))
    monkeypatch.setattr(vision, "region_color_matches", lambda *a, **k: True)
    monkeypatch.setattr(vision, "extract_color_word", lambda n: "white")


def test_picks_the_target_on_the_reference(monkeypatch):
    api = _surface_detection_api()
    monkeypatch.setattr(scene3d, "_sense_surface_plain", lambda _surface_detection_api, name, *a, **k: _REF)
    # cand A on the table (x,y inside footprint, above top); cand B off the table (x too far)
    _patch_geoms(monkeypatch, [_geo((650.0, 50.0, 650.0)), _geo((1500.0, 800.0, 650.0))])
    monkeypatch.setattr(scene3d, "_calibrated_frame_or_reason", lambda *a: (_EMPTY_FRAME, None))
    r = scene3d.locate_for_grasp(api, "white box", "brown table", "on")
    assert r["ok"] is True
    assert r["center_mm"] == [650.0, 50.0, 650.0]  # the on-surface one
    assert api._last_detection is r  # cached for dual_arm_grasp


def test_no_candidate_on_reference_fails(monkeypatch):
    api = _surface_detection_api()
    monkeypatch.setattr(scene3d, "_sense_surface_plain", lambda _surface_detection_api, name, *a, **k: _REF)
    # both candidates are off the table (x beyond back_x + margin)
    _patch_geoms(monkeypatch, [_geo((1500.0, 0.0, 650.0)), _geo((1600.0, 0.0, 650.0))])
    r = scene3d._detect_related(api, "white box", "brown table", "on", _EMPTY_FRAME)
    assert r["ok"] is False and r["reason"] == "no_target_matching_reference"


def test_reference_not_found_fails(monkeypatch):
    api = _surface_detection_api()
    monkeypatch.setattr(
        scene3d,
        "_sense_surface_plain",
        lambda _surface_detection_api, name, *a, **k: {"ok": False, "reason": "surface_not_found"},
    )
    r = scene3d._detect_related(api, "white box", "brown table", "on", _EMPTY_FRAME)
    assert r["ok"] is False and r["reason"].startswith("reference_not_found")


def test_detect_on_surface_grabs_frame_once(monkeypatch):
    """Grounded locate_for_grasp(reference=...) reuses the single grabbed frame for the reference surface
    (via _sense_surface_plain) instead of re-grabbing through locate_for_place — one grab, not two."""
    api = _surface_detection_api()
    grabs = {"n": 0}

    class _LL:
        def grab_frames(self, camera="waist"):
            grabs["n"] += 1
            return (np.ones((4, 4, 3), np.uint8), np.ones((4, 4)), np.eye(3), np.eye(4))

    api._ll = lambda: _LL()  # type: ignore[method-assign]
    monkeypatch.setattr(scene3d, "_sense_surface_plain", lambda _surface_detection_api, name, *a, **k: _REF)
    # _seg_fn yields two masks, so provide one geometry per mask (both on-surface).
    _patch_geoms(monkeypatch, [_geo((650.0, 50.0, 650.0)), _geo((650.0, 50.0, 650.0))])
    r = api.locate_for_grasp("white box", reference="brown table")
    assert r["ok"] is True
    assert grabs["n"] == 1  # exactly one grab (was 2 before the dedup)


# ---- place-side mirror: locate_for_place(relation="under") picks the surface holding the reference ----


def _surf(center, front_x, back_x, width):
    return og.ObjectGeometry3D(
        ok=True,
        reason="",
        center_mm=center,
        width_mm=width,
        height_mm=50,
        front_x_mm=front_x,
        top_z_mm=center[2] + 25,
        n_points=800,
        back_x_mm=back_x,
    )


def test_picks_the_surface_holding_the_reference(monkeypatch):
    api = _surface_detection_api()
    cup = _geo((600.0, 0.0, 650.0))  # water cup at x=600, y=0, above the surfaces
    table_a = _surf((650.0, 0.0, 600.0), 400.0, 900.0, 600.0)  # footprint contains the cup
    table_b = _surf((650.0, 900.0, 600.0), 400.0, 900.0, 600.0)  # y-centre 900 → cup not on it
    # _candidate_geometries returns (geometry, detection) pairs; _sense_surface_related uses the geometry.
    monkeypatch.setattr(
        scene3d,
        "_candidate_geometries",
        lambda _surface_detection_api, name, *a, **k: (
            [(cup, {})] if name == "water cup" else [(table_a, {}), (table_b, {})]
        ),
    )
    monkeypatch.setattr(scene3d, "_calibrated_frame_or_reason", lambda *a: (_EMPTY_FRAME, None))
    r = scene3d.locate_for_place(api, "table", "water cup", "under")
    assert r["ok"] is True
    assert r["center_mm"][1] == 0.0  # the table that has the cup
    assert api._last_surface is r


def test_no_surface_has_the_reference_fails(monkeypatch):
    api = _surface_detection_api()
    cup = _geo((600.0, 0.0, 650.0))
    far_table = _surf((650.0, 2000.0, 600.0), 400.0, 900.0, 600.0)  # cup nowhere near it
    monkeypatch.setattr(
        scene3d,
        "_candidate_geometries",
        lambda _surface_detection_api, name, *a, **k: [(cup, {})] if name == "water cup" else [(far_table, {})],
    )
    r = scene3d._sense_surface_related(api, "table", "water cup", "under", _EMPTY_FRAME)
    assert r["ok"] is False and r["reason"] == "no_surface_matching_reference"


def test_reference_object_not_detected_fails(monkeypatch):
    api = _surface_detection_api()
    surf = _surf((650.0, 0.0, 600.0), 400.0, 900.0, 600.0)
    monkeypatch.setattr(
        scene3d,
        "_candidate_geometries",
        lambda _surface_detection_api, name, *a, **k: [] if name == "water cup" else [(surf, {})],
    )
    r = scene3d._sense_surface_related(api, "table", "water cup", "under", _EMPTY_FRAME)
    assert r["ok"] is False and r["reason"].startswith("reference_not_found")


# ---- the relation is a parameter, not a hard-coded "on" ----------------------------------
def test_beside_picks_the_neighbour_not_the_stack(monkeypatch):
    """ "the box beside the hat": the reference is an ORDINARY object, so it is measured as one —
    a surface record states no thickness and `beside` compares z-extents."""
    api = _surface_detection_api()
    hat = _geo((650.0, 500.0, 650.0))
    monkeypatch.setattr(
        scene3d,
        "_candidate_geometries",
        lambda _surface_detection_api, name, *a, **k: (
            [(hat, {})] if name == "hat" else [(_geo((650.0, 350.0, 650.0)), {}), (_geo((650.0, -900.0, 650.0)), {})]
        ),
    )
    r = scene3d._detect_related(api, "box", "hat", "beside", _EMPTY_FRAME)
    assert r["ok"] is True
    assert r["center_mm"] == [650.0, 350.0, 650.0]  # the neighbour, not the far one
    assert (r["reference"], r["relation"]) == ("hat", "beside")


def test_a_relation_outside_the_closed_set_is_refused_before_sensing():
    """The schema advertises the enum but nothing enforces it at dispatch, so the action checks —
    an unknown relation must fail by name, never quietly behave like `on`."""
    api = _surface_detection_api()
    api._grab_calibrated_frame = lambda camera=None: pytest.fail("must not sense on a bad relation")
    r = api.locate_for_grasp("box", reference="hat", relation="left_of")
    assert r["ok"] is False and r["reason"] == "unknown_relation:left_of"
    assert r["known_relations"] == ["on", "under", "in", "beside", "near"]


def test_the_place_side_takes_the_relation_too(monkeypatch):
    api = _surface_detection_api()
    cup = _geo((650.0, 0.0, 650.0))
    tables = [_surf((650.0, 0.0, 600.0), 400.0, 900.0, 600.0), _surf((650.0, 900.0, 600.0), 400.0, 900.0, 600.0)]
    monkeypatch.setattr(
        scene3d,
        "_candidate_geometries",
        lambda _surface_detection_api, name, *a, **k: [(cup, {})] if name == "water cup" else [(t, {}) for t in tables],
    )
    r = scene3d._sense_surface_related(api, "table", "water cup", "under", _EMPTY_FRAME)
    assert r["ok"] is True and r["relation"] == "under"
    assert r["center_mm"][1] == 0.0  # the table the cup is actually on


class _LL:
    def __init__(self, depth_val=0.5):
        self._depth_val = depth_val

    def grab_frames(self, camera="waist"):
        h, w = 360, 640
        depth = np.zeros((h, w), dtype=np.float32)
        depth[150:210, 290:350] = self._depth_val  # a flat patch = the tabletop
        k = np.array([[345.0, 0, 320.0], [0, 345.0, 180.0], [0, 0, 1]])
        return np.zeros((h, w, 3), np.uint8), depth, k, np.eye(4)  # tf=eye -> base==cam


class _EnvCfg:
    urdf_path = "/nonexistent.urdf"


class _Env:
    def __init__(self, ll):
        self.low_level = ll
        self.cfg = _EnvCfg()


def _surface_height_api(monkeypatch, ll):
    env = _Env(ll)
    api = CruzrApi(env)
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    mask = np.zeros((360, 640), dtype=bool)
    mask[150:210, 290:350] = True
    api._seg_fn = lambda rgb, text_prompt="table": [
        {"score": 0.9, "label": "table", "box": [290, 150, 350, 210], "mask": mask}
    ]
    return api, env


def test_locate_for_place_returns_backprojected_top_z(monkeypatch):
    api, env = _surface_height_api(monkeypatch, _LL(depth_val=0.5))
    out = api.locate_for_place()
    assert out["ok"] is True
    # tf=eye, depth 0.5 m -> all masked points at z=500 mm -> surface_z_mm ~ 500
    assert abs(out["surface_z_mm"] - 500.0) < 1.0
    assert out["n_points"] > 0
    # also returns the base-frame XY footprint dual_arm_place uses to land ON the table
    assert len(out["center_mm"]) == 3
    assert out["front_x_mm"] <= out["back_x_mm"]  # near edge <= far edge
    assert out["width_mm"] >= 0.0
    assert api._last_surface is out  # cached for a no-arg dual_arm_place()


def test_locate_for_place_includes_footprint_and_edge_fields(monkeypatch):
    # approach_for_place squares to the table edge using yaw_rad / edge_normal — the sense output MUST
    # carry them (the grounded path dropping these silently disabled squaring, the bug this fixes).
    api, env = _surface_height_api(monkeypatch, _LL(depth_val=0.5))
    out = api.locate_for_place()
    assert out["ok"] is True
    for k in (
        "yaw_rad",
        "long_mm",
        "short_mm",
        "face_normal",
        "edge_midpoint_mm",
        "edge_normal",
        "edge_quality",
        "edge_len_mm",
    ):
        assert k in out, f"missing {k}"
    assert len(out["edge_normal"]) == 2 and len(out["edge_midpoint_mm"]) == 2


def test_surface_footprint_fields_parity_carries_edge_and_yaw():
    # Both sense paths (plain + grounded) spread _surface_footprint_fields, so they can never drift.
    from jiuwensymbiosis.adapters.cruzr.api import _surface_footprint_fields
    from jiuwensymbiosis.perception.object_geometry import ObjectGeometry3D

    surf = ObjectGeometry3D(
        True,
        "",
        (700.0, 50.0, 600.0),
        800.0,
        20.0,
        400.0,
        620.0,
        5000,
        back_x_mm=900.0,
        yaw_rad=0.1,
        long_mm=800.0,
        short_mm=500.0,
        face_normal_x=0.0,
        face_normal_y=0.0,
        face_flatness=1.0,
        edge_mid_x_mm=400.0,
        edge_mid_y_mm=50.0,
        edge_normal_x=-1.0,
        edge_normal_y=0.0,
        edge_quality=0.03,
        edge_len_mm=760.0,
    )
    f = _surface_footprint_fields(surf)
    assert f["yaw_rad"] == 0.1  # the grounded-path omission that broke squaring
    assert f["edge_normal"] == [-1.0, 0.0]
    assert f["edge_midpoint_mm"] == [400.0, 50.0]
    assert f["edge_quality"] == 0.03 and f["edge_len_mm"] == 760.0


def test_locate_for_place_no_depth(monkeypatch):
    class _NoDepth(_LL):
        def grab_frames(self, camera="waist"):
            return np.zeros((360, 640, 3), np.uint8), None, np.eye(3), np.eye(4)

    api, env = _surface_height_api(monkeypatch, _NoDepth())
    assert api.locate_for_place()["reason"] == "no_depth"


def test_locate_for_place_no_detection(monkeypatch):
    api, env = _surface_height_api(monkeypatch, _LL())
    api._seg_fn = lambda rgb, text_prompt="table": []  # detector finds nothing
    assert api.locate_for_place()["ok"] is False


LEFT_BOX = (100, 160, 140, 200)


def _two_boxes(rgb, text_prompt="box"):
    return [
        box_segment(GRASP_BOX, label=text_prompt, score=0.9),
        box_segment(LEFT_BOX, label=text_prompt, score=0.8),
    ]


def test_analyze_scene_multi(monkeypatch):
    api = make_perception_api(monkeypatch, waist_frame(GRASP_BOX, LEFT_BOX))
    api._seg_fn = _two_boxes
    out = api.analyze_scene("box")
    assert out["ok"] and out["count"] == 2
    assert len(out["objects"]) == 2
    assert all("distance_mm" in o and o["distance_mm"] > 0 for o in out["objects"])


def test_analyze_scene_no_camera(monkeypatch):
    api = make_perception_api(monkeypatch, None)
    out = api.analyze_scene("box")
    assert out["ok"] is False and out["reason"] == "no_camera"


class _NoCamLL:
    def grab_frames(self, camera="waist"):
        return None


class _NoCamEnv:
    low_level = _NoCamLL()

    class cfg:
        default_arm = "left"


def test_locate_for_grasp_clears_stale_detection_on_failure(monkeypatch):
    api = CruzrApi(_NoCamEnv())
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    api._last_detection = {"ok": True, "center_mm": [1.0, 2.0, 3.0]}  # stale
    out = api.locate_for_grasp("box")
    assert out["ok"] is False
    assert out["reason"] == "no_camera"
    assert api._last_detection is None


def test_locate_for_place_clears_stale_surface_on_failure(monkeypatch):
    # The place-side twin of the check above. approach_target_for_place skips its search
    # on a cached ok=True surface and dual_arm_place lands on it, so a surface left behind
    # by a FAILED sense is how "put it on the white table" ends up on the previous one.
    api = CruzrApi(_NoCamEnv())
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    api._last_surface = {"ok": True, "object": "purple table", "surface_z_mm": 700.0}  # stale
    out = api.locate_for_place("white table")
    assert out["ok"] is False
    assert out["reason"] == "no_camera"
    assert api._last_surface is None


class _UrdfEnv:
    low_level = None

    class cfg:
        urdf_path = "unused-mocked"
        left_arm_leaf = "L_leaf"
        right_arm_leaf = "R_leaf"


def test_dual_arm_grasp_clears_stale_grasp_when_no_detection(monkeypatch):
    # parse_chain is called before the no-detection guard; stub it so we reach
    # the guard without a real URDF.
    monkeypatch.setattr(
        "jiuwensymbiosis.kinematics.urdf_chain.parse_chain",
        lambda *a, **k: object(),
    )
    api = CruzrApi(_UrdfEnv())
    api._last_grasped_box = {"center_mm": [1.0, 2.0, 3.0]}  # stale, from a prior grasp
    api._last_detection = None  # no fresh detection this run
    out = api.dual_arm_grasp()
    assert out["ok"] is False
    assert out["reason"] == "no_detection"
    assert api._last_grasped_box is None
