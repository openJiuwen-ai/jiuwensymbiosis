# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""So101 config tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from jiuwensymbiosis.adapters.so101.config import DetectorServerConfig, So101Config
from jiuwensymbiosis.adapters.so101.env import So101Env

from .lowlevel_helpers import ARM_LIMITS


def test_legacy_detector_constructor_keeps_remote_default():
    default = DetectorServerConfig()
    assert default.spawn is False
    assert default.url == "http://127.0.0.1:8114"
    remote = DetectorServerConfig(url="http://gpu-server:8114")
    assert remote.mode == "remote"
    assert remote.local is None
    assert remote.url == "http://gpu-server:8114"
    assert DetectorServerConfig.from_dict({"url": "http://gpu-server:8114"}).spawn is False
    assert DetectorServerConfig(spawn=True).mode == "local"


def _base_kwargs(**overrides) -> dict:
    base: dict = {
        "port": "/dev/ttyUSB0",
        "home_joints_deg": [0.0, 0.0, 0.0, 0.0, 0.0],
        "joint_limits": ARM_LIMITS,
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    ("field", "overrides", "expected"),
    [
        pytest.param("max_relative_target", {"max_relative_target": None}, None, id="max_relative_target-none"),
        pytest.param(
            "cartesian_orientation_policy",
            {"cartesian_orientation_policy": " TOP_DOWN "},
            "top_down",
            id="cartesian_orientation_policy-top_down",
        ),
        pytest.param("place_z_offset_mm", {}, 75.0, id="place_z_offset_mm-default"),
        pytest.param("place_z_offset_mm", {"place_z_offset_mm": 20.0}, 20.0, id="place_z_offset_mm-20.0"),
        pytest.param("home_use_init_pose", {}, False, id="home_use_init_pose-default"),
        pytest.param("safety_validated", {}, False, id="safety_validated-default"),
        pytest.param("z_max_safe_mm", {}, None, id="z_max_safe_mm-default"),
        pytest.param("z_max_safe_mm", {"z_max_safe_mm": None}, None, id="z_max_safe_mm-none"),
        pytest.param("gripper_settle_s", {"gripper_settle_s": 0.0}, 0.0, id="gripper_settle_s-0.0"),
        pytest.param(
            "ik_orientation_tolerance_deg",
            {"ik_orientation_tolerance_deg": None},
            None,
            id="ik_orientation_tolerance_deg-none",
        ),
        pytest.param(
            "ik_orientation_tolerance_deg",
            {"ik_orientation_tolerance_deg": 5.0},
            5.0,
            id="ik_orientation_tolerance_deg-5.0",
        ),
        pytest.param("servo_goal_tolerance_mm", {}, 1.0, id="servo_goal_tolerance_mm-default"),
    ],
)
def test_config_scalar_field(field, overrides, expected):
    cfg = So101Config(**_base_kwargs(**overrides))
    actual = getattr(cfg, field)
    assert type(actual) is type(expected)
    assert actual == expected


class TestMaxRelativeTarget:
    """The high-priority sync from §A3: float-only, dict rejected, int normalised."""

    def test_float_passes_through(self):
        cfg = So101Config(**_base_kwargs(max_relative_target=5.0))
        assert cfg.max_relative_target == 5.0
        assert isinstance(cfg.max_relative_target, float)

    def test_int_normalised_to_float_via_loader(self):
        # Int normalisation happens in the loader (from_dict), per plan §A3.
        cfg = So101Config.from_dict(_base_kwargs(max_relative_target=5))
        assert isinstance(cfg.max_relative_target, float)
        assert cfg.max_relative_target == 5.0

    def test_none_is_the_default_with_overcompensation(self):
        cfg = So101Config(**_base_kwargs())
        assert cfg.max_relative_target is None
        assert cfg.settle_overcompensate is True


class TestCartesianOrientationPolicy:
    def test_defaults_to_preserve(self):
        cfg = So101Config(**_base_kwargs())
        assert cfg.cartesian_orientation_policy == "preserve"
        assert cfg.grasp_orientation is None

    @pytest.mark.parametrize("value", ["free", "", 1, None])
    def test_invalid_policy_rejected(self, value):
        with pytest.raises(ValueError, match="cartesian_orientation_policy"):
            So101Config(**_base_kwargs(cartesian_orientation_policy=value))

    def test_grasp_orientation_is_normalised(self):
        cfg = So101Config(**_base_kwargs(grasp_orientation={"rx": 145, "ry": -10.0, "rz": 90}))
        assert cfg.grasp_orientation == {"rx": 145.0, "ry": -10.0, "rz": 90.0}

    @pytest.mark.parametrize(
        "value",
        [
            [145.0, -10.0, 90.0],
            {"rx": 145.0, "ry": -10.0},
            {"rx": 145.0, "ry": -10.0, "rz": float("nan")},
        ],
    )
    def test_invalid_grasp_orientation_rejected(self, value):
        with pytest.raises(ValueError, match="grasp_orientation"):
            So101Config(**_base_kwargs(grasp_orientation=value))


class TestPlaceZOffsetMigration:
    def test_deprecated_alias_is_accepted_and_logged(self, caplog):
        caplog.set_level("WARNING", logger="jiuwensymbiosis.adapters.so101.config")

        cfg = So101Config.from_dict(_base_kwargs(chip_thickness_mm=20.0))

        assert cfg.place_z_offset_mm == 20.0
        assert "chip_thickness_mm is deprecated" in caplog.text
        assert "place_z_offset_mm" in caplog.text


class TestMotionConfig:
    def test_direct_defaults_separate_normal_and_fast_rates(self):
        cfg = So101Config(**_base_kwargs())
        assert cfg.trajectory_hz == 20.0
        assert cfg.max_joint_vel_dps == 35.0
        assert cfg.max_cartesian_vel_mm_s == 60.0
        assert cfg.fast_control_hz == 20.0
        assert cfg.servo_max_joint_vel_dps == 35.0
        assert cfg.servo_max_cartesian_vel_mm_s == 60.0
        assert cfg.tracking_error_deg == 4.0
        assert cfg.max_joint_step_deg == pytest.approx(1.75)
        assert cfg.servo_max_joint_step_deg == pytest.approx(3.5)
        assert cfg.tracking_error_deg > cfg.servo_max_joint_step_deg
        assert cfg.servo_min_send_period_s == pytest.approx(0.05)
        assert cfg.cartesian_interp_step_mm == pytest.approx(3.0)
        assert cfg.servo_max_cartesian_step_mm == pytest.approx(6.0)
        assert cfg.fast_move_timeout_s == pytest.approx(20.0)
        assert cfg.fast_absolute_timeout_s == pytest.approx(60.0)

    def test_explicit_normal_rate_recomputes_inherited_fast_steps(self):
        cfg = So101Config(**_base_kwargs(trajectory_hz=10.0))
        assert cfg.max_joint_step_deg == pytest.approx(3.5)
        assert cfg.cartesian_interp_step_mm == pytest.approx(6.0)
        assert cfg.servo_max_joint_step_deg == pytest.approx(7.0)
        assert cfg.servo_max_cartesian_step_mm == pytest.approx(12.0)
        assert cfg.servo_min_send_period_s == pytest.approx(0.05)

    def test_explicit_fast_rate_only_recomputes_send_period(self):
        cfg = So101Config(**_base_kwargs(fast_control_hz=10.0))
        assert cfg.max_joint_step_deg == pytest.approx(1.75)
        assert cfg.cartesian_interp_step_mm == pytest.approx(3.0)
        assert cfg.servo_max_joint_step_deg == pytest.approx(3.5)
        assert cfg.servo_max_cartesian_step_mm == pytest.approx(6.0)
        assert cfg.servo_min_send_period_s == pytest.approx(0.1)

    def test_explicit_fast_steps_override_normal_inheritance(self):
        cfg = So101Config(
            **_base_kwargs(
                servo_max_joint_step_deg=0.8,
                servo_max_cartesian_step_mm=1.5,
            )
        )
        assert cfg.servo_max_joint_step_deg == pytest.approx(0.8)
        assert cfg.servo_max_cartesian_step_mm == pytest.approx(1.5)

    def test_grouped_motion_block_is_normalised(self):
        cfg = So101Config.from_dict(
            {
                **_base_kwargs(),
                "motion": {
                    "trajectory_hz": 10.0,
                    "max_joint_vel_dps": 20.0,
                    "max_cartesian_vel_mm_s": 40.0,
                    "fast_control_hz": 4.0,
                    "servo_max_joint_vel_dps": 20.0,
                    "servo_max_cartesian_vel_mm_s": 30.0,
                    "tracking_error_deg": 2.5,
                },
            }
        )
        assert cfg.trajectory_hz == 10.0
        assert cfg.max_joint_step_deg == pytest.approx(2.0)
        assert cfg.cartesian_interp_step_mm == pytest.approx(4.0)
        assert cfg.fast_control_hz == pytest.approx(4.0)
        assert cfg.servo_max_joint_step_deg == pytest.approx(4.0)
        assert cfg.servo_max_cartesian_step_mm == pytest.approx(8.0)
        assert cfg.servo_min_send_period_s == pytest.approx(0.25)
        assert cfg.servo_max_cartesian_vel_mm_s == pytest.approx(30.0)
        assert cfg.tracking_error_deg == pytest.approx(2.5)

    def test_grouped_motion_conflict_is_rejected(self):
        with pytest.raises(ValueError, match=r"conflicting motion\.trajectory_hz"):
            So101Config.from_dict({**_base_kwargs(trajectory_hz=20.0), "motion": {"trajectory_hz": 30.0}})

    def test_removed_grouped_profile_is_rejected(self):
        with pytest.raises(ValueError, match="unknown motion field 'profile'"):
            So101Config.from_dict({**_base_kwargs(), "motion": {"profile": "balanced"}})

    def test_runtime_steps_are_derived_from_velocity_and_rate(self):
        cfg = So101Config(**_base_kwargs())
        assert cfg.max_joint_step_deg == pytest.approx(cfg.max_joint_vel_dps / cfg.trajectory_hz)
        assert cfg.cartesian_interp_step_mm == pytest.approx(cfg.max_cartesian_vel_mm_s / cfg.trajectory_hz)
        assert cfg.servo_max_joint_step_deg == pytest.approx(2.0 * cfg.max_joint_step_deg)
        assert cfg.servo_max_cartesian_step_mm == pytest.approx(2.0 * cfg.cartesian_interp_step_mm)
        assert cfg.servo_min_send_period_s == pytest.approx(1.0 / cfg.fast_control_hz)
        assert cfg.joint_tolerance_deg == pytest.approx(1.5)
        assert cfg.settle_soft_tolerance_deg == pytest.approx(3.0)
        assert cfg.settle_soft_samples == 5
        assert cfg.settle_max_z_undershoot_mm == pytest.approx(10.0)
        assert cfg.settle_z_only_lift_enabled is True
        assert cfg.settle_z_only_lift_step_mm == pytest.approx(2.0)
        assert cfg.settle_z_only_lift_max_joint_offset_deg == pytest.approx(4.0)
        assert "normal=20Hz/35deg/s/60mm/s" in cfg.motion_summary()
        assert "fast=20Hz/3.5deg/6mm-step" in cfg.motion_summary()
        assert "source=direct" in cfg.motion_summary()
        assert "settle=1.5/3deg" in cfg.motion_summary()

    def test_grouped_soft_settle_values_are_loaded(self):
        cfg = So101Config.from_dict(
            {
                **_base_kwargs(),
                "motion": {
                    "settle_soft_tolerance_deg": 2.5,
                    "settle_soft_samples": 4,
                    "settle_max_z_undershoot_mm": 2.0,
                },
            }
        )
        assert cfg.settle_soft_tolerance_deg == pytest.approx(2.5)
        assert cfg.settle_soft_samples == 4
        assert cfg.settle_max_z_undershoot_mm == pytest.approx(2.0)

    def test_grouped_safety_and_grasp_values_are_normalised(self):
        cfg = So101Config.from_dict(
            {
                **_base_kwargs(),
                "safety": {
                    "table_z_mm": -15.0,
                    "gripper_lowest_offset_mm": 20.0,
                    "minimum_floor_margin_mm": 9.0,
                },
                "grasp": {"payload_protrusion_mm": 30.0},
            }
        )
        assert cfg.table_z_mm == -15.0
        assert cfg.gripper_lowest_offset_mm == 20.0
        assert cfg.payload_protrusion_mm == 30.0
        assert cfg.minimum_floor_margin_mm == 9.0

    def test_grouped_safety_conflict_is_rejected(self):
        with pytest.raises(ValueError, match=r"conflicting safety\.table_z_mm"):
            So101Config.from_dict(
                {
                    **_base_kwargs(table_z_mm=-15.0),
                    "safety": {"table_z_mm": -20.0},
                }
            )


class TestDetectorConfig:
    def test_api_servers_detector_extracted(self, monkeypatch):
        monkeypatch.setenv("GDINO_MODEL_ID", "env-gdino")
        server = {
            "_target_": "jiuwensymbiosis.serving.grounding_dino_sam2_server.main",
            "host": "localhost",
            "port": 9123,
            "gdino_model_id": "config-gdino",
        }
        cfg = So101Config.from_dict({**_base_kwargs(camera_serial="camera"), "api_servers": [server]})
        assert cfg.detector.spawn is True
        assert cfg.detector.url == "http://localhost:9123"
        assert cfg.detector.host == "localhost"
        assert cfg.detector.port == 9123
        assert cfg.detector.gdino_model_id == "env-gdino"

    def test_no_api_servers_yields_fail_closed_default(self, monkeypatch):
        monkeypatch.setenv("GDINO_MODEL_ID", "env-gdino")
        monkeypatch.setenv("SAM2_MODEL_ID", "env-sam2")
        cfg = So101Config.from_dict({**_base_kwargs(camera_serial="camera")})
        assert cfg.detector.url is None
        assert cfg.detector.mode == "disabled"
        assert cfg.detector.spawn is False
        assert cfg.detector.local is None

    def test_unknown_detector_field_is_rejected(self):
        # DetectorServerConfig.from_dict still rejects unknown keys — the
        # extractor does not go through from_dict, but the class contract holds.
        from jiuwensymbiosis.adapters.so101.config import DetectorServerConfig

        with pytest.raises(ValueError, match="unknown detector fields.*spwan"):
            DetectorServerConfig.from_dict({"spwan": True})

    def test_spawn_rejects_non_http_url(self):
        # __post_init__ rejects https (non-http) url when spawn=True.
        from jiuwensymbiosis.adapters.so101.config import DetectorServerConfig

        with pytest.raises(ValueError, match="http loopback origin"):
            DetectorServerConfig(url="https://localhost:9123", spawn=True)


def test_invalid_legacy_detector_port_is_reported_by_adapter_config():
    servers = [{"_target_": "x.grounding_dino_sam2_server", "port": True}]
    with pytest.raises(ValueError, match=r"detector\.local\.port"):
        So101Config.from_dict({**_base_kwargs(), "api_servers": servers})


class TestMaxRelativeTargetDirectConstruction:
    """Direct So101Config(...) bypasses from_dict; post_init must enforce too."""

    def test_int_normalised_to_float_on_direct_construction(self):
        # LeRobot's ensure_safe_goal_position does isinstance(mrt, float); an int
        # is NOT a float subclass and would raise TypeError on the first motion.
        # __post_init__ must normalise int -> float so direct construction is safe.
        cfg = So101Config(**_base_kwargs(max_relative_target=3))
        assert cfg.max_relative_target == 3.0
        assert isinstance(cfg.max_relative_target, float), (
            "max_relative_target must be a float, not int — LeRobot's "
            "ensure_safe_goal_position rejects non-float values."
        )


class TestJointLimits:
    def test_exact_keys_required(self):
        bad = dict(ARM_LIMITS)
        bad.pop("wrist_roll")
        with pytest.raises(ValueError, match="missing"):
            So101Config(**_base_kwargs(joint_limits=bad))

    def test_extra_key_rejected(self):
        bad = dict(ARM_LIMITS)
        bad["extra_joint"] = (-10.0, 10.0)
        with pytest.raises(ValueError, match="unexpected"):
            So101Config(**_base_kwargs(joint_limits=bad))

    def test_unordered_pair_rejected(self):
        bad = dict(ARM_LIMITS)
        bad["shoulder_pan"] = (90.0, -90.0)  # lo > hi
        with pytest.raises(ValueError, match="ordered"):
            So101Config(**_base_kwargs(joint_limits=bad))


class TestHomeUseInitPose:
    def test_init_pose_allows_missing_home_joints(self):
        # home_use_init_pose=True: home_joints_deg may be omitted entirely.
        kw = _base_kwargs()
        kw.pop("home_joints_deg")
        cfg = So101Config(home_use_init_pose=True, **kw)
        assert cfg.home_use_init_pose is True
        assert cfg.home_joints_deg is None  # filled at connect() time

    def test_init_pose_still_validates_given_home(self):
        # A caller may still pass home_joints_deg alongside the flag; it must be
        # length/finite-checked (the flag doesn't relax validation of an explicit list).
        with pytest.raises(ValueError, match="5 arm joints"):
            So101Config(home_use_init_pose=True, **_base_kwargs(home_joints_deg=[0.0, 0.0, 0.0]))

    def test_missing_home_without_flag_rejected(self):
        kw = _base_kwargs()
        kw.pop("home_joints_deg")
        with pytest.raises(ValueError, match="home_use_init_pose"):
            So101Config(**kw)

    @pytest.mark.parametrize("value", [1, "true", None])
    def test_non_bool_rejected(self, value):
        with pytest.raises(ValueError, match="home_use_init_pose must be bool"):
            So101Config(**_base_kwargs(home_use_init_pose=value))


class TestSafetyValidated:
    @pytest.mark.parametrize("value", [1, "true", None])
    def test_non_bool_rejected(self, value):
        with pytest.raises(ValueError, match="safety_validated must be bool"):
            So101Config(**_base_kwargs(safety_validated=value))


class TestZMaxSafe:
    """Upper Z bound on the control frame: optional ceiling symmetric to z_min."""

    def test_float_normalised_and_kept(self):
        cfg = So101Config(**_base_kwargs(z_max_safe_mm=121))
        assert cfg.z_max_safe_mm == 121.0
        assert isinstance(cfg.z_max_safe_mm, float)


class TestGripperContactDetection:
    def test_defaults(self):
        cfg = So101Config(**_base_kwargs())
        assert cfg.gripper_contact_min_travel == 5.0
        assert cfg.gripper_contact_stall_tolerance == 0.5
        assert cfg.gripper_contact_stall_samples == 5
        assert cfg.gripper_contact_hold_offset == 1.0

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("gripper_contact_min_travel", 0.0),
            ("gripper_contact_min_travel", float("nan")),
            ("gripper_contact_stall_tolerance", 0.0),
            ("gripper_contact_stall_tolerance", float("inf")),
            ("gripper_contact_hold_offset", -0.1),
            ("gripper_contact_hold_offset", float("nan")),
            ("gripper_contact_stall_samples", 0),
            ("gripper_contact_stall_samples", 1.5),
            ("gripper_contact_stall_samples", True),
        ],
    )
    def test_invalid_values_rejected(self, field, value):
        with pytest.raises(ValueError, match=field):
            So101Config(**_base_kwargs(**{field: value}))


class TestServoGoalTolerance:
    @pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
    def test_non_positive_or_non_finite_rejected(self, value):
        with pytest.raises(ValueError, match="servo_goal_tolerance_mm"):
            So101Config(**_base_kwargs(servo_goal_tolerance_mm=value))


class TestFromDictNested:
    def test_legacy_nested_layout(self):
        data = {
            "env": {
                "cfg": {
                    "low_level": {
                        "port": "/dev/ttyUSB0",
                        "home_joints_deg": [0, 0, 0, 0, 0],
                        "joint_limits": ARM_LIMITS,
                        "max_relative_target": 3,
                    },
                    "prompt": "pick the cup",
                }
            }
        }
        cfg = So101Config.from_dict(data)
        assert cfg.port == "/dev/ttyUSB0"
        assert cfg.max_relative_target == 3.0
        assert isinstance(cfg.max_relative_target, float)
        assert cfg.task_prompt == "pick the cup"


class TestFromYamlPathResolution:
    """from_yaml must resolve relative urdf_path/calibration_dir against the
    YAML directory unconditionally (not only when the target exists), and must
    expand ``~``."""

    def _write_yaml(self, tmp_path, **paths) -> Path:
        path = tmp_path / "so101.yaml"
        path.write_text(yaml.safe_dump({"env": {"cfg": {"low_level": _base_kwargs(**paths)}}}), encoding="utf-8")
        return path

    def test_relative_calibration_dir_resolved_even_when_absent(self, tmp_path):
        """A relative calibration_dir that does NOT yet exist must still be
        resolved against the YAML dir — LeRobot creates it during calibrate,
        so only-when-exists resolution would leave a cwd-relative path."""
        p = self._write_yaml(tmp_path, calibration_dir="calib/")
        cfg = So101Config.from_yaml(p)
        assert cfg.calibration_dir == str((tmp_path / "calib").resolve())
        # The dir does not exist — resolution is unconditional.
        assert not (tmp_path / "calib").exists()

    def test_relative_urdf_path_resolved_against_yaml_dir(self, tmp_path):
        (tmp_path / "robot.urdf").write_text("<robot/>", encoding="utf-8")
        p = self._write_yaml(tmp_path, urdf_path="robot.urdf")
        cfg = So101Config.from_yaml(p)
        assert cfg.urdf_path == str((tmp_path / "robot.urdf").resolve())

    def test_absolute_path_passed_through(self, tmp_path):
        abs_urdf = tmp_path / "abs.urdf"
        abs_urdf.write_text("<robot/>", encoding="utf-8")
        p = self._write_yaml(tmp_path, urdf_path=str(abs_urdf))
        cfg = So101Config.from_yaml(p)
        assert cfg.urdf_path == str(abs_urdf.resolve())


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        pytest.param(
            {"joint_tolerance_deg": 2.0, "settle_soft_tolerance_deg": 1.5},
            "settle_soft_tolerance_deg",
            id="soft_settle_must_not_be_tighter_than_strict_settle",
        ),
        pytest.param(
            {"settle_max_z_undershoot_mm": -0.1},
            "settle_max_z_undershoot_mm",
            id="z_undershoot_tolerance_must_be_non_negative",
        ),
        pytest.param(
            {"max_relative_target": {"shoulder_pan.pos": 1.0}}, "must be a float, not a dict", id="relative-target-dict"
        ),
        pytest.param({"max_relative_target": -1.0}, "must be > 0", id="relative-target-negative"),
        pytest.param({"max_relative_target": float("nan")}, "finite", id="relative-target-nan"),
        pytest.param({"max_relative_target": True}, "must be a number|finite", id="relative-target-bool"),
        pytest.param({"max_relative_target": 0.0}, "must be > 0", id="relative-target-zero"),
        pytest.param({"home_joints_deg": [0.0, 0.0, 0.0]}, "5 arm joints", id="HomeJoints-wrong_length"),
        pytest.param({"home_joints_deg": [0, 0, 0, 0, float("inf")]}, "finite", id="HomeJoints-non_finite"),
        pytest.param(
            {"z_min_safe_mm": 30.0, "z_max_safe_mm": 30.0},
            "z_max_safe_mm .* must be > z_min_safe_mm",
            id="ZMaxSafe-below_floor",
        ),
        pytest.param({"z_max_safe_mm": float("inf")}, "z_max_safe_mm must be finite", id="ZMaxSafe-non_finite"),
        pytest.param({"gripper_settle_s": -0.1}, "gripper_settle_s", id="GripperSettleS-negative"),
        pytest.param({"gripper_settle_s": float("nan")}, "finite", id="GripperSettleS-non_finite"),
        pytest.param(
            {"ik_orientation_tolerance_deg": -1.0}, "ik_orientation_tolerance_deg", id="OrientationTolerance-negative"
        ),
    ],
)
def test_direct_config_rejects_invalid_fields(fields, message):
    with pytest.raises(ValueError, match=message):
        So101Config(**_base_kwargs(**fields))


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        pytest.param(
            {"max_relative_target": {"shoulder_pan.pos": 1.0}},
            "must be a float, not a dict",
            id="MaxRelativeTarget-dict_form_in_from_dict",
        ),
        pytest.param({"max_relative_target": float("nan")}, "finite", id="MaxRelativeTarget-non_finite"),
        pytest.param(
            {"place_z_offset_mm": 20.0, "chip_thickness_mm": 20.0},
            "cannot both be configured",
            id="PlaceZOffsetMigration-new_and_deprecated_names_conflict_even_when_values_match",
        ),
        pytest.param({"motion_profile": "balanced"}, "motion_profile was removed", id="removed_flat_profile_rejected"),
    ],
)
def test_loaded_config_rejects_invalid_fields(fields, message):
    with pytest.raises(ValueError, match=message):
        So101Config.from_dict(_base_kwargs(**fields))


def _repo_root() -> Path:
    import jiuwensymbiosis

    return Path(jiuwensymbiosis.__file__).resolve().parent.parent


def _load_shipped_config() -> dict:
    path = _repo_root() / "configs" / "so101" / "so101.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_shipped_config_builds_via_from_dict():
    cfg = So101Config.from_dict(_load_shipped_config())
    assert cfg.name == "so101"
    assert cfg.port  # 串口必填
    assert cfg.place_z_offset_mm is not None  # upstream 放置偏移字段可加载


def test_shipped_config_camera_enables_vision_capabilities():
    cfg = So101Config.from_dict(_load_shipped_config())
    caps = So101Env(cfg).capabilities
    assert "grasp.parallel" in caps
    assert any(c.startswith("vision.") for c in caps)  # 真实配置带相机 → 暴露视觉能力
