# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Mock API for testing — mirrors examples/run_task._MockPiperApi."""

from __future__ import annotations

from typing import Any

from jiuwensymbiosis.api.actions import (
    ANALYZE_SCENE,
    CLOSE_GRIPPER,
    GET_GRASP_INFO_SIMPLE,
    GET_HOME_POSE,
    GET_IMAGE,
    GET_POSE,
    GOTO_XYZR,
    HOME,
    OPEN_GRIPPER,
    PIXEL_TO_BASE_XYZ,
    implements,
)
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.env.mock import MockArmEnv


class MockApi(BaseRobotApi):
    """In-memory mock of a Piper-like API for tests."""

    # Tests always construct MockApi with a MockArmEnv, which exposes the
    # simplified move()/set_suction() helpers used below. Narrow the base's
    # BaseRobotEnv annotation so those calls type-check.
    env: MockArmEnv

    # A mock has no physics to measure a close against; declaring trust keeps its pick
    # flows on the same command-success semantics piper uses.
    trust_command_grasp = True

    # Marker no action advertises. The planner filters on ``api.capabilities``,
    # and a session's effective set is api ∩ env. The default mock camera is
    # top-down and fixed, so this side does not declare vision.eye_in_hand and
    # does not authorize track_detect. motion.servo stays: the env can stream,
    # and the marker is what lets the planner see that. Wrist-camera tests use
    # EyeInHandMockApi.
    capability = {"motion.servo"}

    def __init__(self, env, *, detection_result: dict | None = None, pixel_result: dict | None = None) -> None:
        super().__init__(env)
        self._call_log: list[str] = []
        self._detection_result = detection_result or {
            "ok": True,
            "position": [230.0, 0.0, 50.0],
            "score": 0.9,
            "pixel_uv": [320, 240],
            "depth_m": 0.20,
        }
        self._pixel_result = pixel_result or {"x": 230.0, "y": 0.0, "z": 50.0}

    # Overrides bind to the SAME ActionSpec the real bodies implement, so this mock
    # exercises the sequence validator against the real contract rather than a
    # hand-restated copy that could drift from it.
    # -- motion --
    @implements(HOME)
    def home(self) -> None:
        self._call_log.append("home")
        self.env.home()

    @implements(GET_POSE)
    def get_pose(self) -> dict:
        self._call_log.append("get_pose")
        return self.env.get_observation().pose or {}

    @implements(GET_HOME_POSE)
    def get_home_pose(self) -> dict:
        hp = self.env.home_pose
        if isinstance(hp, dict):
            return hp
        return {
            "x": hp.x,
            "y": hp.y,
            "z": hp.z,
            "rx": getattr(hp, "rx", 0),
            "ry": getattr(hp, "ry", 0),
            "rz": getattr(hp, "rz", 0),
        }

    @implements(GOTO_XYZR)
    def goto_xyzr(
        self, x: float, y: float, z: float, r: float | None = None, orientation_policy: str = "top_down"
    ) -> None:
        self._call_log.append(f"goto_xyzr({x},{y},{z},{r})")
        self.env.move(x, y, z, r)

    # -- gripper --
    # -- suction --
    def activate_suction(self) -> dict:
        self._call_log.append("activate_suction")
        self.env.set_suction(True)
        return {"ok": True, "state": "on"}

    def deactivate_suction(self) -> dict:
        self._call_log.append("deactivate_suction")
        self.env.set_suction(False)
        return {"ok": True, "state": "off"}

    @implements(CLOSE_GRIPPER)
    def close_gripper(self, force_n: float | None = None) -> dict:
        self._call_log.append("close_gripper")
        self.env.set_suction(True)
        return {"ok": True, "state": "closed"}

    @implements(OPEN_GRIPPER)
    def open_gripper(self, width_mm: float = 70.0) -> dict:
        self._call_log.append("open_gripper")
        self.env.set_suction(False)
        return {"ok": True, "state": "open"}

    # -- vision --
    @implements(GET_GRASP_INFO_SIMPLE)
    def get_grasp_info_simple(self, object_name: str) -> dict:
        self._call_log.append(f"get_grasp_info_simple({object_name!r})")
        return dict(self._detection_result)

    @implements(PIXEL_TO_BASE_XYZ)
    def pixel_to_base_xyz(self, u: float, v: float, depth_m: float) -> dict:
        return dict(self._pixel_result)

    @implements(GET_IMAGE)
    def get_image(self) -> Any:
        obs = self.env.get_observation()
        return obs.rgb

    @implements(ANALYZE_SCENE)
    def analyze_scene(self, object_name: str | None = None) -> dict:
        return {"ok": True, "objects": []}


class EyeInHandMockApi(MockApi):
    """Wrist-camera test double for the track_detect gate. Not the default top-down mock.

    Declare ``vision.eye_in_hand`` on this side as well as on
    ``EyeInHandMockArmEnv``. ``get_grasp_info_simple`` reports a fixed scene
    point minus the flange's XY travel since construction, so the coordinates
    change when the wrist moves and ``track_detect``'s ``(latest - first)``
    correction is not identically zero. The default ``MockApi`` detection stays
    a constant base point.
    """

    # Same shape as the piper/so101 marker block: a class attr, because no
    # action advertises this. motion.servo is repeated so this fixture still
    # claims it if a caller reads the attr directly.
    capability = {"motion.servo", "vision.eye_in_hand"}

    def __init__(self, env, *, detection_result: dict | None = None, pixel_result: dict | None = None) -> None:
        if "vision.eye_in_hand" not in set(getattr(env, "capabilities", ())):
            raise TypeError(
                "EyeInHandMockApi is the wrist-camera test double and requires an env that "
                "declares vision.eye_in_hand (EyeInHandMockArmEnv)"
            )
        super().__init__(env, detection_result=detection_result, pixel_result=pixel_result)
        flange = env.get_flange_pose()
        self._flange_xy0 = (float(flange.x), float(flange.y))
        raw = self._detection_result.get("position") or [230.0, 0.0, 50.0]
        self._scene_xyz = (
            float(raw[0]),
            float(raw[1]) if len(raw) > 1 else 0.0,
            float(raw[2]) if len(raw) > 2 else 0.0,
        )

    @implements(GET_GRASP_INFO_SIMPLE)
    def get_grasp_info_simple(self, object_name: str) -> dict:
        self._call_log.append(f"get_grasp_info_simple({object_name!r})")
        flange = self.env.get_flange_pose()
        ox, oy, oz = self._scene_xyz
        dx = float(flange.x) - self._flange_xy0[0]
        dy = float(flange.y) - self._flange_xy0[1]
        result = dict(self._detection_result)
        result["ok"] = True
        result["position"] = [ox - dx, oy - dy, oz]
        return result
