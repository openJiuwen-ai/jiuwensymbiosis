"""Resolve calibration trajectory and output settings at the profile boundary."""

from pathlib import Path

import pytest

from jiuwensymbiosis.calibration.workflows.profile import resolve_out_path, resolve_space


class TestSpaceResolution:
    def test_space_no_inference_raises(self):
        # A profile without trajectory.space must NOT fall back to joint_limits guessing.
        with pytest.raises(ValueError, match="trajectory.space"):
            resolve_space({})

    def test_space_from_profile(self):
        assert resolve_space({"trajectory": {"space": "cartesian"}}) == "cartesian"
        assert resolve_space({"trajectory": {"space": "joint"}}) == "joint"


class TestOutPathResolution:
    def test_cli_out_wins(self, tmp_path):
        assert resolve_out_path(str(tmp_path / "cli.json"), None) == tmp_path / "cli.json"

    def test_profile_output_fallback(self, tmp_path):
        cfg_yaml = tmp_path / "calib.yaml"
        cfg_yaml.write_text("calibration:\n  output: tmp/from_profile.json\n", encoding="utf-8")
        assert resolve_out_path(None, str(cfg_yaml)) == Path("tmp/from_profile.json")
