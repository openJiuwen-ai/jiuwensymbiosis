# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Mock API for testing — mirrors examples/run_task._MockPiperApi."""

from __future__ import annotations

from typing import Any

from jiuwensymbiosis.api.actions import (
    ANALYZE_SCENE,
    CLOSE_ACCESS,
    CLOSE_GRIPPER,
    GET_GRASP_INFO_SIMPLE,
    GET_HOME_POSE,
    GET_IMAGE,
    GET_POSE,
    GOTO_XYZR,
    HOME,
    OPEN_ACCESS,
    OPEN_GRIPPER,
    PIXEL_TO_BASE_XYZ,
    SIM_GET_ENTITY_STATE,
    SIM_GET_ROBOT_STATE,
    SIM_LIST_ENTITIES,
    implements,
)
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.env.mock import MockArmEnv


def _access_name(object_name: Any) -> str | dict:
    """A barrier name, or a failure result. Non-strings are not coerced."""
    if not isinstance(object_name, str):
        return {"ok": False, "object_name": "", "state": "closed", "reason": "bad object_name"}
    name = object_name.strip()
    if not name:
        return {"ok": False, "object_name": "", "state": "closed", "reason": "missing object_name"}
    return name


class _MockArmApi(BaseRobotApi):
    """Motion and vision for an in-memory arm, with no end-effector actions.

    Gripper and suction doubles subclass this and add only their own verbs.
    Inheriting ``MockApi`` would keep ``close_gripper`` / ``open_gripper`` on
    the MRO and advertise ``grasp.parallel`` on a cup.
    """

    # Tests construct this with a MockArmEnv (or a suction subclass), which
    # exposes the simplified move()/set_suction() helpers used below.
    env: MockArmEnv

    # A mock has no physics to measure a close against; declaring trust keeps its pick
    # flows on the same command-success semantics piper uses.
    trust_command_grasp = True

    def __init__(
        self,
        env: MockArmEnv,
        *,
        detection_result: dict | None = None,
        pixel_result: dict | None = None,
    ) -> None:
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
        return self.env.get_observation().rgb

    @implements(ANALYZE_SCENE)
    def analyze_scene(self, object_name: str | None = None) -> dict:
        return {"ok": True, "objects": []}

    @property
    def access_open(self) -> dict[str, bool]:
        """The env's test latch. Cleared when the env homes or resets."""
        return self.env.access_open

    @implements(OPEN_ACCESS)
    def open_access(self, object_name: str) -> dict:
        self._call_log.append(f"open_access({object_name!r})")
        named = _access_name(object_name)
        if isinstance(named, dict):
            return named
        self.env.access_open[named] = True
        return {"ok": True, "object_name": named, "state": "open"}

    @implements(CLOSE_ACCESS)
    def close_access(self, object_name: str) -> dict:
        self._call_log.append(f"close_access({object_name!r})")
        named = _access_name(object_name)
        if isinstance(named, dict):
            return named
        if self.env.access_open.get(named) is not True:
            return {"ok": False, "object_name": named, "state": "closed", "reason": "not open"}
        self.env.access_open[named] = False
        return {"ok": True, "object_name": named, "state": "closed"}


class MockApi(_MockArmApi):
    """In-memory mock of a Piper-like API for tests."""

    # Marker no action advertises. The planner filters on ``api.capabilities``,
    # and a session's effective set is api ∩ env. The default mock camera is
    # top-down and fixed, so this side does not declare vision.eye_in_hand.
    # That marker is not the track_detect gate. Servo plus detection authorizes
    # the op unless vision.eye_to_hand is set. Wrist-camera tests use
    # EyeInHandMockApi. The suction double does not inherit this marker.
    # ``motion.servo`` is a skill-filter marker. This mock has no ``servo_to_tip``;
    # ServoBinding falls back to the env sink.
    capability = {"motion.servo"}

    # -- gripper --
    # Undecorated suction helpers stay on the gripper double so RecoveryRail can
    # release through ``deactivate_suction`` before ``open_gripper``. They are not
    # ``@implements`` bindings, so they do not advertise ``grasp.suction``.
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


class EyeInHandMockApi(MockApi):
    """Wrist-camera test double for the track_detect gate. Not the default top-down mock.

    Declare ``vision.eye_in_hand`` on this side as well as on
    ``EyeInHandMockArmEnv``. ``get_grasp_info_simple`` reports the object as a
    base-frame point. Moving the flange does not change it: a stationary
    object stays put, so ``track_detect`` adds nothing and holds the entry
    pose. ``set_object_xyz`` moves the object in the base frame; tracking adds
    that displacement to the entry pose.

    ``pixel_to_base_xyz`` returns the same base-frame point. It does not
    back-project ``(u, v, depth_m)`` through the wrist camera, and a separate
    ``pixel_result`` does not override it. The default ``MockApi`` detection
    stays a constant base point and does not declare this marker.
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
        stored = detection_result
        if detection_result is not None:
            stored = dict(detection_result)
            position = stored.get("position")
            if position is not None:
                stored["position"] = list(position)
        super().__init__(env, detection_result=stored, pixel_result=pixel_result)
        raw = self._detection_result.get("position") or [230.0, 0.0, 50.0]
        self.set_object_xyz(
            float(raw[0]),
            float(raw[1]) if len(raw) > 1 else 0.0,
            float(raw[2]) if len(raw) > 2 else 0.0,
        )

    def set_object_xyz(self, x: float, y: float, z: float) -> None:
        """Move the detected object in the base frame.

        The flange pose is not an input. ``get_grasp_info_simple`` and
        ``pixel_to_base_xyz`` both report this point afterwards.
        """
        point = (float(x), float(y), float(z))
        self._scene_xyz = point
        self._pixel_result = {"x": point[0], "y": point[1], "z": point[2]}
        self._detection_result["position"] = [point[0], point[1], point[2]]

    @implements(GET_GRASP_INFO_SIMPLE)
    def get_grasp_info_simple(self, object_name: str) -> dict:
        self._call_log.append(f"get_grasp_info_simple({object_name!r})")
        ox, oy, oz = self._scene_xyz
        result = dict(self._detection_result)
        result.setdefault("ok", True)
        result["position"] = [ox, oy, oz]
        return result


class MockSceneTruthApi(MockApi):
    """Tests-only pairing for ``simulation.truth`` on a Mock arm.

    Not used by production ``--mock``, which builds a bare ``MockArmEnv``.
    Tools stay gated by the env. Truth is declared only when the scene
    exposes ``objects``.
    """

    @implements(SIM_LIST_ENTITIES)
    def sim_list_entities(
        self, query: str = "", kind: str = "", limit: int = 20, offset: int = 0, snapshot_id: str = ""
    ) -> dict:
        self._call_log.append("sim_list_entities")
        return self.env.query_truth(
            "list_entities",
            {"query": query, "kind": kind, "limit": limit, "offset": offset, "snapshot_id": snapshot_id},
        )

    @implements(SIM_GET_ROBOT_STATE)
    def sim_get_robot_state(self, snapshot_id: str = "") -> dict:
        self._call_log.append("sim_get_robot_state")
        return self.env.query_truth("robot_state", {"snapshot_id": snapshot_id})

    @implements(SIM_GET_ENTITY_STATE)
    def sim_get_entity_state(self, entity_id: str, frame: str = "world", snapshot_id: str = "") -> dict:
        self._call_log.append("sim_get_entity_state")
        return self.env.query_truth(
            "entity_state",
            {"entity_id": entity_id, "frame": frame, "snapshot_id": snapshot_id},
        )
