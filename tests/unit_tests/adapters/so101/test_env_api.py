# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for jiuwensymbiosis.adapters.so101.env and api (no LeRobot).

Covers:
- So101Env capabilities, read-only property setters (AttributeError), joint_limits
  ordering over ARM_JOINT_ORDER, observation extra.
- So101Api structure: every declared action present and carrying its contract.
- So101Api delegates: open/close_gripper -> set_end_effector, goto_pose(pose) ->
  move_to_flange(So101Pose), goto_xyzr preserves r.
- build_robot_tools gating: SO-101 tools emitted only for the milestone-A caps.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from jiuwensymbiosis.adapters.so101.api import So101Api
from jiuwensymbiosis.adapters.so101.config import So101Config
from jiuwensymbiosis.adapters.so101.env import So101Env
from jiuwensymbiosis.adapters.so101.geometry import So101Pose
from jiuwensymbiosis.adapters.so101.lowlevel import ARM_JOINT_ORDER, So101PreDispatchError
from jiuwensymbiosis.env.protocol import MotionSample
from jiuwensymbiosis.errors import PreDispatchRefusal, error_code

_ARM_LIMITS = {
    "shoulder_pan": (-90.0, 90.0),
    "shoulder_lift": (-90.0, 90.0),
    "elbow_flex": (-90.0, 90.0),
    "wrist_flex": (-90.0, 90.0),
    "wrist_roll": (-180.0, 180.0),
}


def _make_env(*, camera_serial: str | None = None) -> So101Env:
    return So101Env(
        So101Config(
            port="/dev/fake",
            home_joints_deg=[0.0, 0.0, 0.0, 0.0, 0.0],
            joint_limits=_ARM_LIMITS,
            safety_validated=True,
            camera_serial=camera_serial,
        )
    )


class _SpyDriver:
    """Satisfies what So101Api/So101Env delegate to via the public verbs."""

    def __init__(self) -> None:
        self.log: list = []
        self.last_gripper_result: dict | None = None
        self.last_motion_result: dict | None = {
            "ok": True,
            "classification": "soft",
        }
        self.servo_dispatched = True
        self.holding_payload = True
        self.z_min_safe = 30.0
        self.tool_offset_mm = 0.0
        self.home_pose = So101Pose(10.0, 20.0, 30.0, 0.0, 0.0, 0.0)
        # Eye-to-hand vision surface (milestone B): a fake constant T_base_cam +
        # intrinsics + calibration so vision tools run without real hardware.
        self.tf_base_cam = np.eye(4, dtype=np.float64)
        self.intrinsics = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.calibration: dict | None = None

    def grab_frames(self):
        """Return a tiny (rgb, depth_m) pair so vision tools have a frame."""
        return (
            np.zeros((8, 8, 3), dtype=np.uint8),
            np.full((8, 8), 0.5, dtype=np.float32),
        )

    def home(self) -> None:
        self.log.append("home")

    def get_pose(self) -> So101Pose:
        return So101Pose(1.0, 2.0, 3.0, 135.0, -8.0, 7.0)

    def move_to_pose_blocking(self, pose, *args, **kwargs) -> None:
        self.log.append(("move", pose))

    def servo_to_pose(self, pose) -> bool:
        self.log.append(("servo", pose))
        return self.servo_dispatched

    def move_joint_blocking(self, q, *, timeout_s=30.0) -> None:
        self.log.append(("joint", list(q)))

    def set_gripper(self, on: bool) -> None:
        self.log.append(("gripper", on))

    def get_angles(self) -> list[float]:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    def get_gripper_position(self) -> float:
        return 50.0


def _build_api():
    # The API/tool emission tests exercise the milestone-B surface explicitly.
    env = _make_env(camera_serial="test-camera")
    driver = _SpyDriver()
    env._inner = driver  # bind without LeRobot connect
    return So101Api(env), env, driver


# ====================================================================== ENV
class TestSo101EnvCapabilities:
    def test_capability_set(self):
        env = _make_env()
        assert env.capabilities == frozenset(
            {
                "motion.cartesian",
                "motion.joint",
                "grasp.parallel",
                "motion.servo",
                # planning.reachability is NOT here: it is derived from shipping a URDF +
                # arm_chains (BaseRobotEnv.effective_capabilities), and this Env exposes
                # neither — so the judge could only ever have answered "unknown".
            }
        )

    def test_vision_capabilities_present(self):
        env = _make_env(camera_serial="test-camera")
        for cap in ("vision.camera", "vision.depth", "vision.detection", "vision.eye_to_hand"):
            assert cap in env.capabilities

    def test_failed_camera_start_removes_vision_capabilities(self):
        env = _make_env(camera_serial="test-camera")
        env.capabilities = env._capabilities_for_driver(SimpleNamespace(camera_available=False))
        assert not any(cap.startswith("vision.") for cap in env.capabilities)


class TestSo101EnvReadOnlyProperties:
    """Each read-only property setter must raise AttributeError (no either/or)."""

    @pytest.mark.parametrize(
        "prop,val",
        [
            ("z_min_safe", 50.0),
            ("workspace_bounds", (0.0, 0.0, 100.0, 100.0)),
            ("joint_limits", None),
            ("joint_names", None),
            ("home_pose", So101Pose(1, 2, 3, 0, 0, 0)),
            ("tool_offset_mm", 10.0),
        ],
    )
    def test_setter_raises_attribute_error(self, prop, val):
        env = _make_env()
        with pytest.raises(AttributeError, match="read-only"):
            setattr(env, prop, val)


class TestSo101EnvLowLevelBinding:
    """``low_level`` is bindable exactly once — the seam a smoke test or simulator uses.

    The invariant is not "never settable" but "connect/disconnect owns rebinding": a driver
    may be bound while none is, and never swapped out from under a bound one.
    """

    def test_binds_while_unbound(self):
        env = _make_env()
        driver = object()
        env.low_level = driver
        assert env.low_level is driver

    def test_refuses_to_rebind_once_bound(self):
        env = _make_env()
        env.low_level = object()
        with pytest.raises(AttributeError, match="already bound"):
            env.low_level = object()


class TestSo101EnvJointLimits:
    def test_joint_limits_keyed_over_arm_order(self):
        env = _make_env()
        limits = env.joint_limits
        assert list(limits.keys()) == list(ARM_JOINT_ORDER)
        assert len(limits) == 5

    def test_joint_limits_resists_dict_mutation(self):
        env = _make_env()
        limits1 = env.joint_limits
        limits2 = env.joint_limits
        # Fresh dict each access (stable indexing even if source dict order drifts).
        assert limits1 == limits2
        assert limits1 is not limits2


class TestSo101EnvHandGuiding:
    def test_forwards_the_flag_to_the_driver(self):
        # A real class, not a MagicMock: runtime_checkable isinstance resolves
        # members with getattr_static, which cannot see synthesised mock attributes.
        class _Driver:
            calls: list[bool] = []

            def hand_guiding(self, *, include_end_effector: bool = False):
                self.calls.append(include_end_effector)
                return nullcontext()

        env = _make_env()
        driver = _Driver()
        env._inner = driver

        env.hand_guiding(include_end_effector=True)

        assert driver.calls == [True]

    def test_driver_without_the_port_is_rejected_by_name(self):
        env = _make_env()
        env._inner = SimpleNamespace()

        with pytest.raises(NotImplementedError, match="HandGuidingDriver"):
            env.hand_guiding()

    def test_disconnected_env_is_rejected(self):
        with pytest.raises(RuntimeError, match="not connected"):
            _make_env().hand_guiding()


class TestSo101EnvObservation:
    def test_disconnected_payload_state_is_unavailable(self):
        env = _make_env()
        assert env.holding_payload is None

    def test_extra_contains_gripper_and_z_floor(self):
        env = _make_env()
        env._inner = _SpyDriver()
        obs = env.get_observation()
        assert obs.extra is not None
        assert obs.extra["z_min_safe"] == 30.0
        assert obs.extra["gripper_state"] == 50.0
        assert obs.extra["holding_payload"] is True
        assert obs.extra["motion_settle"] == {
            "ok": True,
            "classification": "soft",
        }

    def test_observation_pose_is_mm_deg(self):
        env = _make_env()
        env._inner = _SpyDriver()
        obs = env.get_observation()
        assert obs.pose == {"x": 1.0, "y": 2.0, "z": 3.0, "rx": 135.0, "ry": -8.0, "rz": 7.0}

    def test_observation_rgb_depth_none_without_camera(self):
        """A driver without grab_frames yields rgb/depth=None (camera read is best-effort)."""

        class _NoCamDriver(_SpyDriver):
            # Hide the camera method so the env's best-effort read falls back.
            grab_frames = None

        env = _make_env()
        env._inner = _NoCamDriver()
        obs = env.get_observation()
        assert obs.rgb is None
        assert obs.depth is None

    def test_observation_rgb_depth_from_camera(self):
        """A driver exposing grab_frames feeds rgb/depth into the observation."""
        env = _make_env()
        env._inner = _SpyDriver()
        obs = env.get_observation()
        assert obs.rgb is not None
        assert obs.depth is not None


# ====================================================================== API
class TestSo101ApiStructure:
    def test_api_has_action_methods(self):
        expected = [
            "home",
            "get_pose",
            "get_home_pose",
            "goto_xyzr",
            "goto_pose",
            "close_gripper",
            "open_gripper",
            "move_joint",
        ]
        for name in expected:
            method = getattr(So101Api, name, None)
            assert method is not None, f"So101Api.{name} not found"
            assert hasattr(method, "__tool_meta__"), f"So101Api.{name} missing @implements"

    def test_vision_methods_present(self):
        """Milestone B: the body declares the vision actions itself, off its own calibration."""
        for name in ("get_grasp_info_simple", "pixel_to_base_xyz", "get_image", "analyze_scene"):
            assert hasattr(So101Api, name), f"So101Api missing vision method {name}"

    def test_api_capabilities(self):
        # api.capabilities is what the api can DO: the capability of every action it
        # implements, plus the marker `capability` attrs it claims explicitly.
        api, _env, _driver = _build_api()
        assert api.capabilities == frozenset(
            {
                "motion.cartesian",
                "motion.joint",
                "grasp.parallel",
                "vision.detection",
                # Derived from the actions this api implements: get_image /
                # pixel_to_base_xyz are gated on vision.camera, not on the detector.
                "vision.camera",
                # Markers no action carries, so the api must claim them or the api ∩ env
                # gate silently drops them: motion.servo is what allows the fast path to
                # FOLLOW a moving target, eye_to_hand says a detection is already absolute.
                "motion.servo",
                "vision.eye_to_hand",
                "vision.depth",
                # It ships a URDF, so it gets the generic reach judge — proprioception
                # follows from having a kinematic model, not from being a given robot.
                "planning.reachability",
            }
        )

    def test_open_gripper_advertises_the_shared_contract(self):
        # The shared action declares width_mm; this body accepts and ignores it. The CONTRACT
        # calls it a hint, so no per-body caveat is needed and one skill drives either gripper.
        meta = So101Api.open_gripper.__tool_meta__
        assert set(meta.input_params["properties"]) == {"width_mm", "effector"}
        assert "HINT" in meta.description

    def test_close_gripper_advertises_the_shared_contract(self):
        meta = So101Api.close_gripper.__tool_meta__
        assert set(meta.input_params["properties"]) == {"force_n", "effector"}
        assert "HINT" in meta.description

    def test_private_fast_tracking_hook_is_not_an_action(self):
        assert hasattr(So101Api, "get_grasp_tracking_sample")
        assert not hasattr(So101Api.get_grasp_tracking_sample, "__tool_meta__")

    def test_goto_pose_input_params_exposes_nested_pose(self):
        meta = So101Api.goto_pose.__tool_meta__
        top = meta.input_params
        assert top.get("type") == "object"
        assert top.get("required") == ["pose"]
        pose_schema = top.get("properties", {}).get("pose")
        assert isinstance(pose_schema, dict)
        assert pose_schema.get("type") == "object"
        pose_props = pose_schema.get("properties", {})
        for key in ("x", "y", "z", "rx", "ry", "rz"):
            assert key in pose_props, f"goto_pose pose.properties missing {key}"
        assert set(pose_schema.get("required", [])) == {"x", "y", "z", "rx", "ry", "rz"}


class TestSo101ApiDelegates:
    def test_fast_tracking_sample_adds_mask_without_changing_public_result(self, monkeypatch):
        api, _env, _driver = _build_api()
        mask = np.zeros((8, 8), dtype=bool)
        mask[2:6, 2:6] = True
        api._seg_fn = lambda _image, *, text_prompt: [
            {
                "score": 0.9,
                "label": text_prompt,
                "mask": mask,
                "box": [2.0, 2.0, 6.0, 6.0],
            }
        ]
        monkeypatch.setattr(
            "jiuwensymbiosis.adapters.so101.api.dump_grasp_debug",
            lambda **_kwargs: None,
        )
        tracking_metadata = MagicMock(wraps=api._tracking_metadata)
        monkeypatch.setattr(api, "_tracking_metadata", tracking_metadata)

        public = api.get_grasp_info_simple("box")
        tracking_metadata.assert_not_called()
        private = api.get_grasp_tracking_sample("box")

        tracking_metadata.assert_called_once()
        assert public.get("ok") is True
        assert set(public) == {
            "ok",
            "object",
            "position",
            "grasp_z",
            "grasp_position",
            "place_z",
            "place_position",
            "score",
            "pixel_uv",
            "depth_m",
        }
        assert np.array_equal(private["_tracking_mask"], mask)
        assert private["_tracking_depth_span_mm"] == pytest.approx(0.0)
        assert private["_tracking_valid_depth_ratio"] == pytest.approx(1.0)

    def test_open_gripper_calls_set_end_effector_false(self):
        api, env, _driver = _build_api()
        env.set_end_effector = MagicMock()
        result = api.open_gripper()
        env.set_end_effector.assert_called_once_with(False)
        assert result["state"] == "open"

    def test_close_gripper_calls_set_end_effector_true(self):
        api, env, _driver = _build_api()
        env.set_end_effector = MagicMock()
        result = api.close_gripper()
        env.set_end_effector.assert_called_once_with(True)
        assert result["state"] == "closed"

    def test_close_gripper_exposes_contact_result(self):
        api, _env, driver = _build_api()
        driver.last_gripper_result = {
            "ok": True,
            "state": "contact",
            "position": 30.0,
            "target": 10.0,
            "hold_target": 29.0,
        }
        result = api.close_gripper()
        assert result == {
            "ok": True,
            "state": "contact",
            "position": 30.0,
            "target": 10.0,
            "hold_target": 29.0,
        }

    def test_grasp_confirmation_requires_contact_state(self):
        api, _env, _driver = _build_api()

        assert api.is_grasp_confirmed({"ok": True, "state": "contact"}) is True
        assert api.is_grasp_confirmed({"ok": True, "state": "closed"}) is False
        assert api.is_grasp_confirmed({"ok": False, "state": "contact"}) is False
        assert api.is_grasp_confirmed(None) is False

    def test_grasp_confirmation_hook_is_not_an_action(self):
        assert not hasattr(So101Api.is_grasp_confirmed, "__tool_meta__")

    def test_open_gripper_ignores_width_mm(self):
        api, env, _driver = _build_api()
        env.set_end_effector = MagicMock()
        # width_mm accepted for parity, ignored — no unit conversion happens.
        api.open_gripper(width_mm=999.0)
        env.set_end_effector.assert_called_once_with(False)

    def test_close_gripper_ignores_force_n(self):
        api, env, _driver = _build_api()
        env.set_end_effector = MagicMock()
        api.close_gripper(force_n=42.0)
        env.set_end_effector.assert_called_once_with(True)

    def test_goto_pose_routes_to_move_to_flange_so101pose(self):
        api, _env, driver = _build_api()
        assert api.goto_pose(So101Pose(100.0, 200.0, 300.0, 180.0, 0.0, 45.0)) is None
        assert any(c[0] == "move" for c in driver.log)
        move = [c for c in driver.log if c[0] == "move"][0]
        pose = move[1]
        assert isinstance(pose, So101Pose)
        assert pose.x == 100.0 and pose.z == 300.0 and pose.rz == 45.0

    def test_goto_pose_accepts_dict_from_llm_json_object(self):
        # The LLM / RobotControlTool delivers pose as a JSON object (dict at
        # runtime); goto_pose must coerce it to So101Pose before delegating.
        api, _env, driver = _build_api()
        api.goto_pose({"x": 100.0, "y": 200.0, "z": 300.0, "rx": 180.0, "ry": 0.0, "rz": 45.0})
        move = [c for c in driver.log if c[0] == "move"][0]
        pose = move[1]
        assert isinstance(pose, So101Pose)
        assert pose.x == 100.0 and pose.z == 300.0 and pose.rz == 45.0

    def test_goto_xyzr_defaults_to_configured_preserve_policy(self):
        api, _env, driver = _build_api()
        # The SO-101 default preserves the complete live orientation, avoiding
        # an accidental 5-DoF top-down constraint during a translation.
        api.goto_xyzr(10.0, 20.0, 30.0)
        move = [c for c in driver.log if c[0] == "move"][0]
        pose = move[1]
        assert pose.rz == 7.0
        assert pose.rx == 135.0
        assert pose.ry == -8.0

    def test_goto_xyzr_explicit_r_overrides(self):
        api, _env, driver = _build_api()
        api.goto_xyzr(10.0, 20.0, 30.0, 45.0)
        pose = [c for c in driver.log if c[0] == "move"][0][1]
        assert pose.rz == 45.0
        assert pose.rx == 135.0
        assert pose.ry == -8.0

    def test_goto_xyzr_reports_measured_pose_with_best_effort_orientation(self):
        api, _env, driver = _build_api()
        actual = So101Pose(10.0, 20.0, 30.5, 177.0, 1.0, 37.0)
        driver.move_to_pose_blocking = MagicMock(return_value=MotionSample(actual, goal_reached=True, dispatched=True))
        driver.get_pose = MagicMock(side_effect=AssertionError("the receipt must reuse the convergence sample"))

        result = api.goto_xyzr(10.0, 20.0, 30.0, r=45.0, orientation_policy="top_down")

        driver.move_to_pose_blocking.assert_called_once_with(So101Pose(10.0, 20.0, 30.0, 180.0, 0.0, 45.0))
        driver.get_pose.assert_not_called()
        assert result is not None and result["ok"] and result["goal_reached"]
        assert result["evidence"] == "measured" and result["dispatched"] is True
        assert result["actual_pose"] == {"x": 10.0, "y": 20.0, "z": 30.5, "rx": 177.0, "ry": 1.0, "rz": 37.0}

    @pytest.mark.parametrize("sample", [OSError("read failed"), None, So101Pose(1, 2, 3, 4, 5, float("nan"))])
    def test_goto_xyzr_refuses_unavailable_orientation_before_motion(self, sample):
        api, _env, driver = _build_api()
        driver.get_pose = MagicMock(side_effect=[sample])
        with pytest.raises(PreDispatchRefusal) as refused:
            api.goto_xyzr(10.0, 20.0, 30.0)
        assert refused.value.code == "pose_feedback_unavailable"
        assert refused.value.skip_recovery and refused.value.pre_dispatch_only
        driver.get_pose.assert_called_once_with()
        assert not driver.log

    def test_goto_xyzr_explicit_top_down_policy_keeps_legacy_pose(self):
        api, _env, driver = _build_api()
        api.goto_xyzr(10.0, 20.0, 30.0, orientation_policy="top_down")
        pose = [c for c in driver.log if c[0] == "move"][0][1]
        assert (pose.rx, pose.ry, pose.rz) == (180.0, 0.0, 7.0)

    def test_goto_xyzr_grasp_policy_uses_calibrated_orientation(self):
        api, env, driver = _build_api()
        driver.get_pose = MagicMock(side_effect=AssertionError("calibrated orientation needs no pose read"))
        env.cfg.grasp_orientation = {"rx": 150.0, "ry": -12.0, "rz": 80.0}
        api.goto_xyzr(10.0, 20.0, 30.0, orientation_policy="grasp")
        pose = [c for c in driver.log if c[0] == "move"][0][1]
        assert (pose.rx, pose.ry, pose.rz) == (150.0, -12.0, 80.0)

    def test_goto_xyzr_rejects_nonnumeric_orientation_before_motion(self):
        api, _env, driver = _build_api()
        driver.get_pose = MagicMock(side_effect=AssertionError("invalid overrides must be rejected first"))
        with pytest.raises(So101PreDispatchError, match="orientation overrides must be numeric") as exc_info:
            api.goto_xyzr(10.0, 20.0, 30.0, r="bad")
        assert error_code(exc_info.value) == ""
        assert not any(call[0] == "move" for call in driver.log)

    def test_goto_xyzr_grasp_policy_requires_calibration(self):
        api, _env, _driver = _build_api()
        with pytest.raises(So101PreDispatchError, match="requires cfg.grasp_orientation") as exc_info:
            api.goto_xyzr(10.0, 20.0, 30.0, orientation_policy="grasp")
        assert exc_info.value.skip_recovery is True

    def test_servo_to_tip_preserves_live_orientation_when_missing(self):
        api, _env, driver = _build_api()
        assert api.servo_to_tip({"x": 10.0, "y": 20.0, "z": 30.0}) is True
        pose = [c for c in driver.log if c[0] == "servo"][0][1]
        assert pose == {"x": 10.0, "y": 20.0, "z": 30.0, "rx": 135.0, "ry": -8.0, "rz": 7.0}

    def test_fast_completion_is_position_only_but_command_orientation_is_preserved(self):
        api, _env, _driver = _build_api()
        assert api.servo_reached_angular_keys == ()

    def test_servo_to_tip_propagates_explicit_rate_gate_skip(self):
        api, _env, driver = _build_api()
        driver.servo_dispatched = False
        assert api.servo_to_tip({"x": 10.0, "y": 20.0, "z": 30.0}) is False

    def test_servo_to_tip_honours_explicit_orientation(self):
        api, _env, driver = _build_api()
        driver.get_pose = MagicMock(side_effect=AssertionError("explicit orientation needs no pose read"))
        api.servo_to_tip({"x": 10.0, "y": 20.0, "z": 30.0, "rx": 140.0, "ry": -5.0, "rz": 45.0})
        pose = [c for c in driver.log if c[0] == "servo"][0][1]
        assert pose == {"x": 10.0, "y": 20.0, "z": 30.0, "rx": 140.0, "ry": -5.0, "rz": 45.0}

    def test_home_reaches_driver(self):
        api, _env, driver = _build_api()
        api.home()
        assert "home" in driver.log

    def test_move_joint_reaches_driver(self):
        """Named in, vector out in the driver's explicit ARM_JOINT_ORDER."""
        api, _env, driver = _build_api()
        driver.get_angles = MagicMock(side_effect=AssertionError("full targets need no readback"))
        api.move_joint(
            {
                "shoulder_pan": 1.0,
                "shoulder_lift": 2.0,
                "elbow_flex": 3.0,
                "wrist_flex": 4.0,
                "wrist_roll": 5.0,
            }
        )
        assert ("joint", [1.0, 2.0, 3.0, 4.0, 5.0]) in driver.log

    def test_move_direction_routes_so101pose_not_namespace(self):
        """The generic defaults.move_direction hands a SimpleNamespace to
        env.move_to_flange; So101Env must normalize it to a So101Pose so the real
        driver (which requires So101Pose) doesn't raise TypeError. The spy driver
        accepts any object, so this test pins the normalization explicitly."""
        api, _env, driver = _build_api()
        # get_flange_pose returns So101Pose(1, 2, 3, rx=180, ry=0, rz=7).
        api.move_direction("up", 50.0)
        move = [c for c in driver.log if c[0] == "move"][0]
        pose = move[1]
        # Must be a So101Pose (not a SimpleNamespace) — the real driver enforces this.
        assert isinstance(pose, So101Pose), f"expected So101Pose, got {type(pose).__name__}"
        # up = +z, so z went 3.0 -> 53.0; orientation preserved from current.
        assert pose.z == pytest.approx(53.0, abs=1e-9)
        assert pose.rx == 135.0 and pose.ry == -8.0 and pose.rz == 7.0

    @pytest.mark.parametrize(
        "pose",
        [
            SimpleNamespace(z=50.0, rx=180.0, ry=0.0, rz=0.0),
            {"z": 50.0, "rx": 180.0, "ry": 0.0, "rz": 0.0},
        ],
    )
    def test_move_to_flange_rejects_missing_coordinates(self, pose):
        _api, env, driver = _build_api()
        with pytest.raises(TypeError, match="missing required fields.*x.*y"):
            env.move_to_flange(pose)
        assert not any(entry[0] == "move" for entry in driver.log if isinstance(entry, tuple))

    def test_move_to_flange_accepts_complete_mapping_and_r_alias(self):
        _api, env, driver = _build_api()
        env.move_to_flange({"x": 10, "y": 20, "z": 50, "rx": 180, "ry": 0, "r": 15})
        pose = [entry[1] for entry in driver.log if entry[0] == "move"][0]
        assert pose == So101Pose(10.0, 20.0, 50.0, 180.0, 0.0, 15.0)


# ============================================================ TOOL EMISSION
class TestToolEmission:
    def test_tools_gated_by_capabilities(self):
        """build_robot_tools emits motion + grasp + vision tools (capabilities intersect)."""
        from jiuwensymbiosis.tools.builder import build_robot_tools

        api, env, _driver = _build_api()
        tools = build_robot_tools(api, env=env)
        names = {t.card.name for t in tools}
        # Motion + grasp tools present.
        assert "goto_xyzr" in names
        assert "goto_pose" in names
        assert "open_gripper" in names
        assert "close_gripper" in names
        assert "home" in names
        # Vision tools present (env declares vision.* capabilities).
        assert "get_grasp_info_simple" in names
        assert "pixel_to_base_xyz" in names
        assert "analyze_scene" in names


class TestSo101ReverseProjection:
    """_project_base_to_pixel marks the true grasp point on the GUI overlay."""

    def test_round_trips_pixel_through_base(self):
        api, _env, _driver = _build_api()
        u, v, depth = 300.0, 200.0, 0.5
        base = api.pixel_to_base_xyz(u, v, depth)
        uv = api._project_base_to_pixel([base["x"], base["y"], base["z"]])
        assert uv is not None
        assert uv[0] == pytest.approx(u, abs=1e-6)
        assert uv[1] == pytest.approx(v, abs=1e-6)

    def test_none_when_point_behind_camera(self):
        api, _env, _driver = _build_api()
        # tf_base_cam = eye → base z<=0 ⇒ camera-frame z<=0 ⇒ not projectable.
        assert api._project_base_to_pixel([10.0, 20.0, -5.0]) is None
