# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for jiuwensymbiosis.adapters.piper.config."""

from __future__ import annotations

import pytest
import yaml

from jiuwensymbiosis.adapters.piper.config import PiperConfig


class TestPiperConfigDefaults:
    def test_from_dict_flat(self):
        cfg = PiperConfig.from_dict({"can_port": "can_right", "move_speed": 80})
        assert cfg.can_port == "can_right"
        assert cfg.move_speed == 80
        assert cfg.tool_offset_mm == 135.8

    def test_from_dict_nested(self):
        data = {
            "env": {
                "cfg": {
                    "low_level": {
                        "can_port": "can_left",
                        "move_speed": 30,
                        "tool_offset_mm": 100.0,
                    },
                    "prompt": "pick the box",
                },
            },
        }
        cfg = PiperConfig.from_dict(data)
        assert cfg.can_port == "can_left"
        assert cfg.move_speed == 30
        assert cfg.tool_offset_mm == 100.0
        assert cfg.task_prompt == "pick the box"

    def test_from_dict_defaults(self):
        cfg = PiperConfig.from_dict({})
        assert cfg.can_port == "can_left"
        assert cfg.z_min_safe_mm == 50.0
        assert cfg.joint_limits is None
        assert cfg.detector.url is None
        assert cfg.detector.mode == "disabled"

    def test_from_dict_joint_limits_normalises_tuples(self):
        """YAML loads inner bounds as lists; from_dict must coerce to tuples."""
        cfg = PiperConfig.from_dict({"joint_limits": {"J1": [-360.0, 360.0], "J2": [-135.0, 135.0]}})
        assert cfg.joint_limits == {"j1": (-360.0, 360.0), "j2": (-135.0, 135.0)}
        # inner bounds are tuples, not lists (matches the dataclass annotation)
        assert all(isinstance(v, tuple) for v in cfg.joint_limits.values())

    @pytest.mark.parametrize(
        "raw",
        [
            [-360.0, 360.0],
            "not-a-dict",
            5,
            {"J1": 5},
            {"J1": [1, 2, 3]},
            {"J1": ["a", "b"]},
            {"J1": [0, float("inf")]},
            {"J1": [float("nan"), 2]},
            {"J1": [False, 2]},
            {"J1": [2, -2]},
            {"J7": [0, 2]},
            {"j1": [0, 2], "J1": [-2, 0]},
        ],
    )
    def test_from_dict_rejects_invalid_joint_limits(self, raw):
        with pytest.raises(ValueError, match="joint_limits"):
            PiperConfig.from_dict({"joint_limits": raw})

    def test_nested_invalid_limit_names_the_joint_and_rejects_the_whole_config(self):
        low_level = {"joint_limits": {"j1": [-2, 2], "j2": [0, "bad"]}}
        with pytest.raises(ValueError, match="joint_limits.*j2"):
            PiperConfig.from_dict({"env": {"cfg": {"low_level": low_level}}})

    def test_optional_partial_limits_use_the_piper_driver_names(self):
        assert PiperConfig.from_dict({"joint_limits": None}).joint_limits is None
        assert PiperConfig.from_dict({"joint_limits": {"J2": [-1, 2]}}).joint_limits == {"j2": (-1.0, 2.0)}


class TestDetectorConfig:
    def test_with_grounding_dino(self):
        servers = [
            {
                "_target_": "jiuwensymbiosis.serving.grounding_dino_sam2_server",
                "host": "192.168.1.10",
                "spawn": False,
                "port": 9000,
            }
        ]
        cfg = PiperConfig.from_dict({"api_servers": servers}).detector
        assert cfg.url == "http://192.168.1.10:9000"
        assert cfg.spawn is False

    def test_no_matching_server(self):
        servers = [{"_target_": "other_server", "host": "1.2.3.4", "port": 9999}]
        cfg = PiperConfig.from_dict({"api_servers": servers}).detector
        assert cfg.url is None
        assert cfg.mode == "disabled"

    def test_invalid_boolean_names_field(self):
        servers = [{"_target_": "x.grounding_dino_sam2_server", "use_sam2": "false"}]
        with pytest.raises(ValueError, match=r"detector\.local\.use_sam2"):
            PiperConfig.from_dict({"api_servers": servers})


class TestPiperConfigFromYaml:
    def test_from_yaml(self, tmp_path):
        data = {
            "can_port": "can_left",
            "move_speed": 40,
            "tool_offset_mm": 135.8,
        }
        p = tmp_path / "test.yaml"
        p.write_text(yaml.dump(data), encoding="utf-8")
        cfg = PiperConfig.from_yaml(p)
        assert cfg.can_port == "can_left"
        assert cfg.move_speed == 40

    def test_from_yaml_joint_limits(self, tmp_path):
        data = {"joint_limits": {"J1": [-360.0, 360.0], "J2": [-135.0, 135.0]}}
        p = tmp_path / "limits.yaml"
        p.write_text(yaml.dump(data), encoding="utf-8")
        cfg = PiperConfig.from_yaml(p)
        assert cfg.joint_limits == {"j1": (-360.0, 360.0), "j2": (-135.0, 135.0)}
        assert isinstance(cfg.joint_limits["j1"], tuple)


class TestEnvVarOverrides:
    """Environment variable overrides for detector model IDs and camera serial."""

    def test_sam2_model_id_env_override(self, monkeypatch):
        monkeypatch.setenv("SAM2_MODEL_ID", "my-org/custom-sam2")
        servers = [
            {
                "_target_": "jiuwensymbiosis.serving.grounding_dino_sam2_server",
                "sam2_model_id": "facebook/sam2.1-hiera-large",
            }
        ]
        cfg = PiperConfig.from_dict({"api_servers": servers}).detector
        assert cfg.sam2_model_id == "my-org/custom-sam2"

    def test_env_override_no_yaml_value(self, monkeypatch):
        """Env var should apply even when YAML doesn't set the field (defaults are used)."""
        monkeypatch.setenv("GDINO_MODEL_ID", "env-only-dino")
        monkeypatch.setenv("SAM2_MODEL_ID", "env-only-sam2")
        cfg = PiperConfig.from_dict({"api_servers": []}).detector
        assert cfg.url is None
        assert cfg.mode == "disabled"
        assert cfg.local is None  # Model environment variables never enable inference.

    def test_camera_serial_env_override(self, monkeypatch):
        monkeypatch.setenv("CAMERA_SERIAL", "999999999999")
        cfg = PiperConfig.from_dict({"camera_serial": "123456789012"})
        assert cfg.camera_serial == "999999999999"

    def test_camera_serial_env_override_no_yaml(self, monkeypatch):
        monkeypatch.setenv("CAMERA_SERIAL", "999999999999")
        cfg = PiperConfig.from_dict({})
        assert cfg.camera_serial == "999999999999"


class TestPlaceZOffsetAlias:
    def test_default(self):
        assert PiperConfig.from_dict({}).place_z_offset_mm == 75.0

    def test_canonical_name(self):
        cfg = PiperConfig.from_dict({"place_z_offset_mm": 30.0})
        assert cfg.place_z_offset_mm == 30.0

    def test_deprecated_chip_thickness_mm_alias_maps_and_warns(self, caplog):
        with caplog.at_level("WARNING"):
            cfg = PiperConfig.from_dict({"chip_thickness_mm": 20.0})
        assert cfg.place_z_offset_mm == 20.0
        assert "chip_thickness_mm is deprecated" in caplog.text

    def test_both_names_conflict_raises(self):
        with pytest.raises(ValueError, match="cannot both be"):
            PiperConfig.from_dict({"place_z_offset_mm": 30.0, "chip_thickness_mm": 20.0})


class TestGraspGeometryFields:
    def test_geometry_changing_fields_are_off_by_default(self):
        cfg = PiperConfig.from_dict({})
        assert cfg.tip_floor_plane is None
        assert cfg.tool_tip_radius_mm == 0.0
        assert cfg.urdf_path is None

    def test_a_relative_urdf_path_is_read_next_to_the_yaml(self, tmp_path):
        p = tmp_path / "piper.yaml"
        p.write_text(yaml.dump({"urdf_path": "urdf/piper_no_gripper_description.urdf"}), encoding="utf-8")
        cfg = PiperConfig.from_yaml(p)
        assert cfg.urdf_path == str(tmp_path / "urdf" / "piper_no_gripper_description.urdf")
