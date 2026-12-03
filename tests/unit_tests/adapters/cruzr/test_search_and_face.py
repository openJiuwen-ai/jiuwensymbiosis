# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Cruzr search and face tests."""

import math

import numpy as np
import pytest

from jiuwensymbiosis.adapters.cruzr.api import CruzrApi
from jiuwensymbiosis.adapters.cruzr.config import CruzrConfig
from jiuwensymbiosis.motion import approach


class _Cfg:
    default_arm = "left"
    head_hfov_rad = 1.2


class _HeadLL:
    def __init__(self, rgb):
        self._rgb = rgb

    def grab_frames(self, camera="waist"):
        # search_target looks through EVERY camera now; both of cruzr's serve the same
        # rendered scene here, so which one hits is not what these tests are about.
        assert camera in ("head", "waist")
        return self._rgb, None, None, None


class _SearchEnv:
    cameras = ("head",)

    def __init__(self, rgb):
        self.low_level = _HeadLL(rgb)
        self.cfg = _Cfg()


def _search_api(rgb):
    return CruzrApi(_SearchEnv(rgb))


def test_search_target_found_centered(monkeypatch):
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    api = _search_api(rgb)
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    # box centered horizontally: x in [80,120] -> u=100 == w/2
    # mask is a dummy non-empty array: search_target reads only box/score, but
    # the shared _run_detect_pick_best logs mask.shape/.sum() for every
    # candidate, so a None mask would crash that (unrelated) logging line.
    api._seg_fn = lambda rgb, text_prompt="box": [
        {"score": 0.9, "label": "box", "box": [80, 40, 120, 60], "mask": np.ones((20, 40), dtype=bool)}
    ]
    out = api.search_target("box")
    assert out["ok"] and out["found"]
    assert out["camera"] == "head"  # the result names the camera that answered
    assert out["image_w"] == 200 and out["image_h"] == 100
    assert abs(out["u_center"] - 100.0) < 1e-6
    assert abs(out["u_error_frac"]) < 1e-6
    assert abs(out["bearing_rad"]) < 1e-6


def test_search_target_found_left_turns_left(monkeypatch):
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    api = _search_api(rgb)
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    # box on the LEFT: x in [20,60] -> u=40, u_error_frac=(40-100)/200=-0.3
    api._seg_fn = lambda rgb, text_prompt="box": [
        {"score": 0.8, "label": "box", "box": [20, 40, 60, 60], "mask": np.ones((20, 40), dtype=bool)}
    ]
    out = api.search_target("box")
    assert out["found"]
    assert abs(out["u_error_frac"] + 0.3) < 1e-6
    # target left -> positive bearing (turn left): -(-0.3)*1.2 = 0.36
    assert abs(out["bearing_rad"] - 0.36) < 1e-6


def test_search_target_not_found(monkeypatch):
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    api = _search_api(rgb)
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    api._seg_fn = lambda rgb, text_prompt="box": []
    out = api.search_target("box")
    assert out["ok"] is True
    assert out["found"] is False
    assert out["reason"] == "no_detection"


def test_search_target_no_camera(monkeypatch):
    class _NoCamEnv:
        class low_level:
            @staticmethod
            def grab_frames(camera="waist"):
                return None

        cfg = _Cfg()

    api = CruzrApi(_NoCamEnv())
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    out = api.search_target("box")
    assert out["ok"] is False
    assert out["found"] is False
    assert out["reason"] == "no_camera"


def test_search_target_grayscale_is_stacked(monkeypatch):
    # A 2-D (mono) head frame must be promoted to 3-channel before detection.
    rgb = np.zeros((100, 200), dtype=np.uint8)
    api = _search_api(rgb)
    monkeypatch.setattr(api, "_ensure_detector", lambda: None)
    seen = {}

    def _seg(img, text_prompt="box"):
        seen["ndim"] = img.ndim
        return [{"score": 0.7, "label": "box", "box": [90, 40, 110, 60], "mask": np.ones((20, 20), dtype=bool)}]

    api._seg_fn = _seg
    out = api.search_target("box")
    assert out["found"]
    assert seen["ndim"] == 3


def test_search_target_tool_tagged_vision():
    from jiuwensymbiosis.tools.builder import list_tool_meta

    api = _search_api(np.zeros((100, 200, 3), dtype=np.uint8))
    meta = {m["name"]: m for m in list_tool_meta(api)}
    assert "search_target" in meta
    assert "vision" in meta["search_target"].get("tags", [])


TABLE_BOX = [4, 20, 35, 38]  # reference (table) bbox: x 4..35, y 20..38
BOX_X = (14, 26)  # target bbox x-span, centred in the 40-wide frame → bearing ≈ 0


class _SearchDriver:
    """Fake low-level: the head grab is a fixed RGB frame (no depth/cloud/TF)."""

    def __init__(self, rgb):
        self._rgb = rgb

    def grab_frames(self, camera="waist"):
        # search_target looks through EVERY camera now; both of cruzr's serve the same
        # rendered scene here, so which one hits is not what these tests are about.
        assert camera in ("head", "waist")
        return self._rgb, None, None, None


class _GroundedSearchEnv:
    def __init__(self, rgb, **cfg_over):
        self.low_level = _SearchDriver(rgb)
        self.cfg = CruzrConfig()
        for k, v in cfg_over.items():
            setattr(self.cfg, k, v)


def _target_bbox(kind):
    """Target (box) bbox for each relation kind — its overlap over the fixed table bbox drives the
    2-D judgement (the mask is incidental, only for the shared colour check / viz):
      'on'      box y 22..30 fully inside the table bbox → overlap 1.0
      'partial' box y 14..26 straddling the table's top edge (y=20) → overlap 0.5 (≥ default 0.15)
      'off'     box y  2..10 above the table bbox → overlap 0.0
    The x-span is always centred → bearing ≈ 0.
    """
    y = {"on": (22, 30), "partial": (14, 26), "off": (2, 10)}.get(kind, (22, 30))
    return [BOX_X[0], y[0], BOX_X[1], y[1]]


def _seg_factory(kind):
    """A ``_seg_fn`` returning the table detection for a table-ish prompt, else the box detection.
    ``kind='no_table'`` → the reference prompt returns nothing (undetected); ``'degenerate_table'``
    → the reference returns a zero-area bbox (unusable footprint → degrade)."""
    tbox = _target_bbox(kind)
    box_mask = np.zeros((40, 40), dtype=bool)
    box_mask[int(tbox[1]) : int(tbox[3]), int(tbox[0]) : int(tbox[2])] = True  # non-empty → not skipped
    table_mask = np.zeros((40, 40), dtype=bool)
    table_mask[TABLE_BOX[1] : TABLE_BOX[3], TABLE_BOX[0] : TABLE_BOX[2]] = True

    def _seg(img, text_prompt="box"):
        if "table" in text_prompt:
            if kind == "no_table":
                return []
            ref_box = [10, 10, 10, 10] if kind == "degenerate_table" else TABLE_BOX
            return [{"score": 0.9, "label": "table", "box": ref_box, "mask": table_mask}]
        return [{"score": 0.9, "label": "box", "box": tbox, "mask": box_mask}]

    return _seg


def _grounded_search_api(kind, **cfg_over):
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    api = CruzrApi(_GroundedSearchEnv(rgb, **cfg_over))
    api._ensure_detector = lambda: None  # type: ignore[method-assign]
    api._seg_fn = _seg_factory(kind)  # type: ignore[method-assign]
    return api


def test_search_target_grounded_on_surface_pass():
    # Target bbox fully inside the table bbox (overlap 1.0 ≥ threshold) → verified on-surface.
    api = _grounded_search_api("on")
    out = api.search_target("box", reference="table")
    assert out["ok"] and out["found"] is True
    assert out["verified"] is True
    assert out["reference"] == "table"
    assert out["overlap"] >= 0.99
    assert abs(out["bearing_rad"]) < 1e-6  # box bbox centred → zero bearing
    assert "note" not in out  # a real 2-D evaluation, not a degrade


def test_search_target_grounded_partial_overlap_passes_threshold():
    # Target bbox straddles the table edge (overlap 0.5 ≥ default 0.15) → still verified on-surface.
    api = _grounded_search_api("partial")
    out = api.search_target("box", reference="table")
    assert out["ok"] and out["found"] is True and out["verified"] is True
    assert 0.15 <= out["overlap"] < 1.0
    assert "note" not in out


@pytest.mark.parametrize(
    ("relation", "config"),
    [
        pytest.param("off", {}, id="off-surface"),
        pytest.param("partial", {"head_on_overlap_min": 0.9}, id="below-threshold"),
        pytest.param("off", {"head_grounded_strict": True}, id="strict-off-surface"),
    ],
)
def test_search_rejects_insufficient_overlap(relation, config):
    out = _grounded_search_api(relation, **config).search_target("box", reference="table")
    assert out["ok"] and out["found"] is False
    assert out["verified"] is True and out["reason"] == "no_target_on_reference"
    assert "note" not in out


@pytest.mark.parametrize("scene", ["no_table", "degenerate_table"])
def test_unusable_reference_degrades_to_bearing(scene):
    out = _grounded_search_api(scene).search_target("box", reference="table")
    assert out["ok"] and out["found"] is True
    assert out.get("note") == "head_reference_undetected_degraded"
    assert "verified" not in out


def test_search_target_strict_reference_undetected_refuses_bearing():
    # head_grounded_strict (fail-closed): reference undetected → can't verify → NOT found, so the
    # caller refuses to advance on bearing alone (unlike the fail-open degrade above).
    api = _grounded_search_api("no_table", head_grounded_strict=True)
    out = api.search_target("box", reference="table")
    assert out["ok"] and out["found"] is False
    assert out["reason"] == "head_reference_undetected_strict"
    assert out["verified"] is False
    assert out.get("note") == "head_reference_undetected_degraded"


def test_search_target_strict_still_passes_when_verified_on_surface():
    # Strict only gates the UNVERIFIABLE case: a real overlap pass is unaffected → found.
    api = _grounded_search_api("on", head_grounded_strict=True)
    out = api.search_target("box", reference="table")
    assert out["ok"] and out["found"] is True and out["verified"] is True
    assert "note" not in out  # a real evaluation, not a strict degrade


def test_head_ground_verify_false_forces_bearing():
    # Global kill-switch off → grounded path skipped entirely even with on= set.
    api = _grounded_search_api("on", head_ground_verify=False)
    out = api.search_target("box", reference="table")
    assert out["ok"] and out["found"] is True
    assert "verified" not in out  # plain bearing, no 2-D grounding
    assert "reference" not in out
    assert "note" not in out  # not grounded → not a degrade either


def test_search_target_no_on_is_plain_bearing():
    # No reference → always the plain bearing path (no grounding).
    api = _grounded_search_api("on")
    out = api.search_target("box")
    assert out["ok"] and out["found"] is True
    assert "verified" not in out
    assert "note" not in out


def test_camera_worker_parses_pointcloud_args():
    # The worker's arg surface still accepts the (legacy) head point-cloud flags (no rclpy import).
    from jiuwensymbiosis.adapters.cruzr.ros2.camera_worker import _build_parser

    args = _build_parser().parse_args(
        [
            "--color-topic",
            "/head/color",
            "--output-dir",
            "/tmp/x",
            "--pointcloud-topic",
            "/sensor/camera/stereo/pointcloud/jazzy",
            "--pointcloud-msg-type",
            "sensor_msgs/msg/PointCloud2",
            "--camera-optical-frame",
            "stereo_left_rgb_optical_link",
            "--rectify-cruzr-stereo-left",
            "--sync-tolerance-s",
            "0.08",
            "--ensure-rgb",
        ]
    )
    assert args.pointcloud_topic == "/sensor/camera/stereo/pointcloud/jazzy"
    assert args.pointcloud_msg_type == "sensor_msgs/msg/PointCloud2"
    assert args.camera_optical_frame == "stereo_left_rgb_optical_link"
    assert args.rectify_cruzr_stereo_left is True
    assert args.sync_tolerance_s == 0.08
    assert args.ensure_rgb is True


class _FaceSurfaceDriver:
    """Fake low-level: real rotate_base path (navigate_relative, recorded raw). ``start_base_spin``
    is present but must NEVER be called — the head pan-scan replaced the old continuous base spin."""

    def __init__(self):
        self.nav_calls = []
        self.spin_started = 0

    def navigate_relative(self, dx, dy, dyaw):
        self.nav_calls.append((dx, dy, dyaw))
        return {"ok": True, "yaw_reached": dyaw}

    def start_base_spin(self, direction=1.0):
        self.spin_started += 1  # asserted 0: the pan-scan must not spin the base
        return object()


class _FaceSurfaceEnv:
    def __init__(self):
        self.low_level = _FaceSurfaceDriver()
        self.cfg = CruzrConfig()  # real defaults: tol=0.10


def _api_with_senses(senses):
    """CruzrApi whose locate_for_place yields `senses` in order (rotate_base is the fake LL).

    The head detector (``search_target``) always reports not-found here so these tests exercise the
    pure waist path; head+waist coordination is covered in the head-assist cases below."""
    env = _FaceSurfaceEnv()
    api = CruzrApi(env)
    it = iter(senses)
    api.locate_for_place = lambda object_name="table": next(it)  # type: ignore[method-assign]
    _miss = {"ok": True, "found": False, "reason": "no_detection", "image_h": 100, "image_w": 200}
    api.look_for = lambda object_name="table", on=None, camera=None: _miss  # type: ignore[method-assign]
    api.set_head = lambda yaw_rad, pitch_rad: {"ok": True}  # type: ignore[method-assign]
    return api, env


def _ok(cx, cy):
    return {"ok": True, "center_mm": [cx, cy, 0.0], "surface_z_mm": 700.0}


_NF = {"ok": False, "reason": "no_detection"}


def test_acquire_in_view_does_not_turn():
    # surface centred ahead, already in view → acquire + cache, no rotation, no head scan, no spin.
    api, env = _api_with_senses([_ok(1000.0, 50.0)])
    out = approach._face_surface(api, "table")
    assert out["ok"] and out["status"] == "acquired"
    assert out["turned_rad"] == 0.0
    assert env.low_level.nav_calls == []  # never rotated
    assert env.low_level.spin_started == 0  # in view → never spun


def test_offcentre_surface_in_view_does_not_align_turn():
    # Centroid facing removed: an off-centre surface already in view is acquired + cached WITHOUT a
    # rotate — approach_for_place owns all base alignment. The bearing is still reported for info.
    api, env = _api_with_senses([_ok(1000.0, 500.0)])
    out = approach._face_surface(api, "table")
    assert out["ok"] and out["status"] == "acquired"
    assert math.isclose(out["bearing_rad"], math.atan2(500.0, 1000.0), rel_tol=1e-6)
    assert env.low_level.spin_started == 0
    assert env.low_level.nav_calls == []  # off-centre, but no centroid-align turn


def test_not_found_after_panscan_and_180_fails_safe():
    # never in the waist view and the head never sees it (front pan-scan miss → 180° → back
    # pan-scan miss) → fail safe; caller must not blind-place. The ONLY base motion is the single
    # 180° fallback (no continuous spin).
    api, env = _api_with_senses([_NF])
    out = approach._face_surface(api, "table")
    assert out["ok"] is False and out["reason"] == "surface_not_found"
    assert out.get("note") == "panscan_exhausted"
    assert env.low_level.spin_started == 0
    assert env.low_level.nav_calls == [(0.0, 0.0, math.pi)]  # only the 180° fallback
    assert math.isclose(out["turned_rad"], math.pi, rel_tol=1e-6)


class _HeadAssistDriver:
    """Fake low-level: records nav commands + a mock continuous-drive worker (reports ``running``
    for ``drive_polls`` polls, then finishes on its own). ``start_base_spin`` is present but must
    NEVER be called — the head pan-scan replaced the old continuous base spin."""

    def __init__(self, drive_polls=0):
        self.nav_calls = []
        self.spin_started = 0
        self.frames_asked = []  # cameras the look-around actually read
        self._drive_polls = drive_polls
        self._drive_count = 0
        self.drive_started = 0
        self.drive_stopped = 0
        self.steer_calls = []  # head bearings fed to the forward worker during the creep
        self.hold_calls = 0  # times the creep was paused because the head lost the anchor

    def grab_frames(self, camera="waist"):
        """No image: these tests script the SEARCH RESULT, so the look-around must fail open
        to whatever the test stubbed rather than depend on a rendered frame."""
        self.frames_asked.append(camera)
        return None

    def navigate_relative(self, dx, dy, dyaw):
        self.nav_calls.append((round(dx, 4), round(dy, 4), round(dyaw, 4)))
        return {"ok": True, "yaw_reached": dyaw}

    def start_base_spin(self, direction=1.0):
        self.spin_started += 1  # asserted 0 everywhere: pan-scan must not spin
        return object()

    def start_base_drive(self):
        self.drive_started += 1
        self._drive_count = 0
        return object()

    def base_drive_running(self, handle):
        self._drive_count += 1
        return self._drive_count <= self._drive_polls

    def steer_base_drive(self, handle, bearing_rad):
        self.steer_calls.append(round(float(bearing_rad), 4))

    def hold_base_drive(self, handle):
        self.hold_calls += 1

    def stop_base_drive(self, handle):
        self.drive_stopped += 1
        return {"ok": True, "dist_traveled": 1.0}


class _HeadAssistEnv:
    def __init__(self, drive_polls=0):
        self.low_level = _HeadAssistDriver(drive_polls=drive_polls)
        self.cfg = CruzrConfig()  # real defaults: face tol 0.10, lost_max 3
        self.cfg.head_search_yaw_positions_rad = (0.6, -0.6)  # deployed 2-look (left + right once)


def _head_assist_api(waist_seq, head_seq, *, side="object", drive_polls=0):
    """CruzrApi with the waist detector (locate_for_grasp / locate_for_place) and the head detector
    (search_target) each yielding a fixed sequence; nav + drive are the fake LL."""
    env = _HeadAssistEnv(drive_polls=drive_polls)
    api = CruzrApi(env)
    wit = iter(waist_seq)
    hit = iter(head_seq)
    if side == "object":
        api.locate_for_grasp = lambda object_name="box", reference=None, relation="on": next(wit)  # type: ignore[method-assign]
    else:
        api.locate_for_place = lambda object_name="table", reference=None, relation="on": next(wit)  # type: ignore[method-assign]
    api.look_for = lambda object_name="box", on=None, camera=None: next(hit)  # type: ignore[method-assign]
    api.set_head = lambda yaw_rad, pitch_rad: {"ok": True}  # type: ignore[method-assign]
    return api, env


def _wok(cx, cy):
    return {"ok": True, "center_mm": [cx, cy, 0.0], "surface_z_mm": 700.0}


_WNF = {"ok": False, "reason": "no_detection"}


def _hfound(bearing=0.0):
    return {
        "ok": True,
        "found": True,
        "bearing_rad": bearing,
        "image_h": 100,
        "image_w": 200,
        "bbox": [0, 0, 50, 50],
        "score": 0.9,
    }


_HNF = {"ok": True, "found": False, "reason": "no_detection", "image_h": 100, "image_w": 200}

# Grounded head reject: reference resolves but no target overlaps it. ``_grnd_miss_seen`` additionally
# carries where the (colour-verified) target WAS seen, off the reference, so the drive loop re-aims
# the head toward it (base held) to recover the on-reference overlap next poll.
_GRND_MISS = {
    "ok": True,
    "found": False,
    "verified": True,
    "reason": "no_target_on_reference",
    "image_h": 100,
    "image_w": 200,
}


def _grnd_miss_seen(seen_bearing):
    return {**_GRND_MISS, "seen_bearing_rad": seen_bearing}


_PI4 = round(math.pi, 4)  # the 180° fallback as recorded by the (4-dp-rounded) fake nav


def test_waist_current_view_hits_no_head_scan():
    # The waist resolves the box centred in the current view → align immediately; the head is never
    # panned and the base never rotates 180°.
    api, env = _head_assist_api(waist_seq=[_wok(1000, 0)], head_seq=[])
    out = approach._face_object(api, "box")
    assert out["ok"] and out["status"] == "acquired"
    assert env.low_level.spin_started == 0
    assert env.low_level.drive_started == 0
    assert env.low_level.nav_calls == []  # acquire only → never rotates (approach owns alignment)


def test_front_panscan_found_then_coarse_approach():
    # Waist blind up front; the FRONT head pan-scan sees the box (bearing 0.3) → coarse-approach
    # (turn once, drive forward) until the waist acquires → align. No 180°.
    api, env = _head_assist_api(
        waist_seq=[
            _WNF,  # step1 current-view waist miss
            _WNF,  # drive poll1 waist miss → keep creeping
            _wok(1000, 0),  # drive poll2 waist ACQUIRED → handoff (drive halts)
            _wok(1000, 200),
        ],  # fresh re-detect for align
        head_seq=[
            _hfound(bearing=0.3),  # front scan look1: found → coarse approach
            _hfound(),
        ],  # drive poll1 head: still sees anchor
        side="object",
        drive_polls=5,
    )
    out = approach._face_object(api, "box")
    assert out["ok"] and out["status"] == "acquired"
    assert env.low_level.spin_started == 0
    assert env.low_level.drive_started == 1  # one continuous forward creep
    navs = env.low_level.nav_calls
    assert navs == [(0.0, 0.0, 0.9)]  # ONLY the coarse turn (head_yaw 0.6 + bearing 0.3):
    assert (0.0, 0.0, _PI4) not in navs  # no 180°, and NO centroid-align turn after acquire


def test_coarse_approach_is_waist_only_no_head_steer():
    # Waist-only creep (head detection removed 2026-07-28): after the initial turn the base drives
    # STRAIGHT and polls ONLY the waist — the worker is never steered, and the head is not consulted
    # mid-creep. head_seq carries JUST the one pan-scan hit; if the creep still polled the head it would
    # exhaust the iterator (StopIteration) — this test passing proves the creep does not.
    api, env = _head_assist_api(
        waist_seq=[
            _WNF,  # step1 current-view waist miss
            _WNF,  # drive poll1 waist miss → keep creeping (no head consulted)
            _wok(1000, 0),  # drive poll2 waist ACQUIRED → handoff
            _wok(1000, 200),
        ],  # fresh re-detect at handoff
        head_seq=[_hfound(bearing=0.3)],  # ONLY the pan-scan uses the head; the creep never does
        side="object",
        drive_polls=5,
    )
    out = approach._face_object(api, "box")
    assert out["ok"] and out["status"] == "acquired"
    assert env.low_level.drive_started == 1 and env.low_level.drive_stopped == 1
    assert env.low_level.steer_calls == []  # drives straight on the initial bearing — never steered


def test_front_miss_then_180_then_back_found():
    # Front pan-scan finds nothing → rotate 180° ONCE → the BACK pan-scan finds it (bearing 0.4) →
    # coarse-approach until the waist acquires → align.
    api, env = _head_assist_api(
        waist_seq=[
            _WNF,  # step1 current-view waist miss
            _WNF,  # drive poll1 waist miss
            _wok(1000, 0),  # drive poll2 waist ACQUIRED
            _wok(1000, 150),
        ],  # fresh for align
        head_seq=[
            _HNF,
            _HNF,  # front scan: 2 looks, both miss
            _hfound(bearing=0.4),  # back scan look1: found
            _hfound(),
        ],  # drive poll1 head keep
        side="surface",
        drive_polls=5,
    )
    out = approach._face_surface(api, "table")
    assert out["ok"] and out["status"] == "acquired"
    assert env.low_level.spin_started == 0
    assert env.low_level.drive_started == 1
    navs = env.low_level.nav_calls
    assert navs[0] == (0.0, 0.0, _PI4)  # the 180° fallback comes first
    assert navs[1] == (0.0, 0.0, 1.0)  # coarse turn = head_yaw 0.6 + in-image bearing 0.4
    assert len(navs) == 2  # ...and nothing after — no centroid-align turn
    assert out["turned_rad"] >= math.pi  # includes the 180° turn


def test_all_miss_returns_not_found():
    # Waist blind and both head pan-scans (front + 180° + back) find nothing → fail safe with
    # ``panscan_exhausted``; caller must NOT grasp.
    api, env = _head_assist_api(
        waist_seq=[_WNF],  # step1 waist miss; no coarse approach (head misses)
        head_seq=[_HNF, _HNF, _HNF, _HNF],  # 2 front looks + 2 back looks, all miss
        side="object",
        drive_polls=0,
    )
    out = approach._face_object(api, "box")
    assert out["ok"] is False
    assert out["reason"] == "object_not_found"
    assert out.get("note") == "panscan_exhausted"
    assert math.isclose(out["turned_rad"], math.pi, rel_tol=1e-6)
    assert env.low_level.spin_started == 0
    assert env.low_level.drive_started == 0
    assert env.low_level.nav_calls == [(0.0, 0.0, _PI4)]  # only the 180° fallback


def test_front_head_seen_but_waist_never_acquires_fails_safe():
    # The FRONT head-scan sees the box, but the waist-only creep can't get it into the waist view (bad
    # open-loop turn / target beyond reach) → fail safe with a note; NO 180° (we already drove toward
    # it). Waist-only: the base drives straight until the worker self-stops (no head-lost hold/abort),
    # then ONE final post-stop waist look also misses → give up.
    api, env = _head_assist_api(
        waist_seq=[
            _WNF,  # step1 waist miss
            _WNF,
            _WNF,
            _WNF,  # 3 drive polls: waist never acquires
            _WNF,
        ],  # final post-stop look: still misses
        head_seq=[_hfound(bearing=0.2)],  # front scan look1: found → coarse (creep consults head no more)
        side="object",
        drive_polls=3,
    )
    out = approach._face_object(api, "box")
    assert out["ok"] is False
    assert out["reason"] == "object_not_found"
    assert out.get("note") == "head_seen_no_waist_acquire"
    assert math.isclose(out["turned_rad"], 0.0, abs_tol=1e-9)
    assert env.low_level.spin_started == 0
    assert env.low_level.drive_started == 1 and env.low_level.drive_stopped == 1
    assert env.low_level.hold_calls == 0  # waist-only: never pauses on a head-lost poll
    assert env.low_level.steer_calls == []  # drives straight — never steered
    assert (0.0, 0.0, _PI4) not in env.low_level.nav_calls  # no 180° after a front head hit


def test_final_waist_detect_rescues_after_worker_selfstop():
    # The worker self-stops (lidar standoff / generous safety cap) with the head STILL tracking but
    # the in-loop waist polls all missed. The base closed the last stretch after the final poll, so
    # ONE final waist look after stopping now acquires → handoff succeeds instead of a false give-up.
    api, env = _head_assist_api(
        waist_seq=[
            _WNF,  # step1 current-view waist miss
            _WNF,
            _WNF,  # 2 drive polls: waist misses (head keeps tracking)
            _wok(1000, 0),  # FINAL post-stop waist look: ACQUIRED
            _wok(1000, 120),
        ],  # fresh re-detect for align
        head_seq=[
            _hfound(bearing=0.2),  # front scan: found → coarse approach
            _hfound(),
            _hfound(),
        ],  # both drive polls: head still tracking (never lost)
        side="object",
        drive_polls=2,
    )  # worker self-stops after 2 polls
    out = approach._face_object(api, "box")
    assert out["ok"] and out["status"] == "acquired"
    assert env.low_level.drive_started == 1 and env.low_level.drive_stopped == 1
    assert env.low_level.hold_calls == 0  # head never lost → never paused
    assert env.low_level.nav_calls == [(0.0, 0.0, 0.8)]  # ONLY the coarse turn; no centroid-align turn


def test_grounded_grasp_head_searches_target_verified_on_reference():
    # _face_object(target, on=reference), S2: the head now has a point cloud, so its COARSE search
    # targets the REAL target (white box) and 3-D-verifies it on the reference surface (threaded as
    # on="brown table") — no longer a reference-surface proxy. The waist keeps testing the full
    # grounded relation → acquisition = target. BOTH the head pan-scan AND every coarse-approach
    # drive poll re-detect target + reference and depth-verify target-on-reference before advancing
    # (on="brown table" threaded all the way into the creep) — never a bare bearing-only head check.
    env = _HeadAssistEnv(drive_polls=5)
    api = CruzrApi(env)
    wit = iter(
        [
            _WNF,  # step1 grounded waist miss (ref color-rejected up close)
            _WNF,  # drive poll1 waist miss → head-steered creep
            _wok(1000, 0),  # drive poll2 waist: target-on-surface ACQUIRED
            _wok(1000, 0),
        ]
    )  # fresh for align
    api.locate_for_grasp = lambda object_name="white box", reference=None, relation="on": next(wit)  # type: ignore[method-assign]
    head_calls = []

    def _head(object_name="x", on=None, camera=None):
        head_calls.append((object_name, on))
        return _hfound(bearing=0.2)

    api.look_for = _head  # type: ignore[method-assign]
    api.set_head = lambda yaw_rad, pitch_rad: {"ok": True}  # type: ignore[method-assign]
    out = approach._face_object(api, "white box", reference="brown table")
    assert out["ok"]
    names = [n for (n, _o) in head_calls]
    ons = [o for (_n, o) in head_calls]
    assert names  # the head was actually consulted
    assert all(n == "white box" for n in names)  # S2: head searches the REAL target
    assert "brown table" not in names  # never chased the bare surface
    assert env.low_level.drive_started == 1  # the coarse-approach creep ran
    assert len(ons) >= 1  # head consulted in the pan-scan (creep is waist-only)
    assert all(o == "brown table" for o in ons)  # ...grounded-verified on the reference (on set)


def test_grounded_grasp_hands_off_only_on_grounded_confirm():
    # Grounded handoff (grounded grasp): the coarse-creep WAIST trigger is the GROUNDED "on surface"
    # detection — never a plain one, which at range can land on the bare reference box (the detector
    # can't separate the target noun from the reference noun without depth). So the base head-steers
    # closer until the target is confirmed ON its reference. Here the grounded detection misses the
    # first polls and resolves mid-creep → handoff; the grounded result carries the reference.
    env = _HeadAssistEnv(drive_polls=5)
    api = CruzrApi(env)

    def _detect(object_name="white box", reference=None, relation="on"):
        assert reference is not None, "coarse handoff must use the GROUNDED detection, never plain"
        _detect.n += 1  # grounded acquires on the 3rd call (2nd creep poll)
        return {**_wok(1000, 0), "reference": reference} if _detect.n >= 3 else _WNF

    _detect.n = 0

    api.locate_for_grasp = _detect  # type: ignore[method-assign]
    api.look_for = lambda object_name="x", on=None, camera=None: _hfound(bearing=0.2)  # type: ignore[method-assign]
    api.set_head = lambda yaw_rad, pitch_rad: {"ok": True}  # type: ignore[method-assign]
    out = approach._face_object(api, "white box", reference="brown table")
    assert out["ok"]
    assert env.low_level.drive_started == 1 and env.low_level.drive_stopped == 1
    # the grounded handoff detection is cached (carries its reference) for approach_for_grasp.
    assert api._last_detection is not None
    assert api._last_detection.get("reference") == "brown table"


def test_grounded_place_head_searches_reference_object_verified_on_surface():
    # _face_surface(surface, has=reference), S2: the head coarse-searches the reference OBJECT (has)
    # — which sits ON the surface, so its bearing ≈ the surface's — and 3-D-verifies it on the
    # surface (threaded as on="white table"). Symmetric to the grasp side; the waist does the final
    # "surface holds reference" grounding. Never chases the colour-qualified surface noun directly.
    # BOTH the head pan-scan AND every drive-loop poll carry on="white table" (grounded to the creep).
    env = _HeadAssistEnv(drive_polls=5)
    api = CruzrApi(env)
    wit = iter([_WNF, _WNF, _wok(1000, 0), _wok(1000, 0)])
    api.locate_for_place = lambda object_name="white table", reference=None, relation="on": next(wit)  # type: ignore[method-assign]
    head_calls = []

    def _head(object_name="x", on=None, camera=None):
        head_calls.append((object_name, on))
        return _hfound(bearing=0.2)

    api.look_for = _head  # type: ignore[method-assign]
    api.set_head = lambda yaw_rad, pitch_rad: {"ok": True}  # type: ignore[method-assign]
    out = approach._face_surface(api, "white table", reference="water cup", relation="under")
    assert out["ok"]
    names = [n for (n, _o) in head_calls]
    ons = [o for (_n, o) in head_calls]
    assert names  # the head was actually consulted
    assert all(n == "water cup" for n in names)  # head searches the reference OBJECT
    assert "white table" not in names  # never chased the bare surface noun
    assert env.low_level.drive_started == 1  # the coarse-approach creep ran
    assert len(ons) >= 1  # head consulted in the pan-scan (creep is waist-only)
    assert all(o == "white table" for o in ons)  # ...grounded-verified on the surface (on set)


def test_grounded_place_hands_off_only_on_grounded_confirm():
    # Symmetric to the grasp grounded-handoff: the coarse-creep WAIST trigger is the GROUNDED "surface
    # has reference" sense — never a plain surface sense, which at range can face a bare wrong surface.
    # So the base head-steers closer until the surface is confirmed to hold the reference. Here the
    # grounded sense misses the first polls and resolves mid-creep → handoff; the grounded surface
    # carries the reference and is routed to the PLACE cache (_last_surface), not the grasp cache.
    env = _HeadAssistEnv(drive_polls=5)
    api = CruzrApi(env)

    def _sense(object_name="white table", reference=None, relation="on"):
        assert reference is not None, "coarse handoff must use the GROUNDED surface sense, never plain"
        _sense.n += 1  # grounded acquires on the 3rd call (2nd creep poll)
        return {**_wok(1000, 0), "reference": reference} if _sense.n >= 3 else _WNF

    _sense.n = 0

    api.locate_for_place = _sense  # type: ignore[method-assign]
    api.look_for = lambda object_name="x", on=None, camera=None: _hfound(bearing=0.2)  # type: ignore[method-assign]
    api.set_head = lambda yaw_rad, pitch_rad: {"ok": True}  # type: ignore[method-assign]
    out = approach._face_surface(api, "white table", reference="water cup", relation="under")
    assert out["ok"]
    assert env.low_level.drive_started == 1 and env.low_level.drive_stopped == 1
    # the grounded handoff surface is cached (carries its reference) for approach_for_place, routed to
    # the PLACE cache (_last_surface), leaving the grasp cache untouched.
    assert api._last_surface is not None
    assert api._last_surface.get("reference") == "water cup"
    assert api._last_detection is None
