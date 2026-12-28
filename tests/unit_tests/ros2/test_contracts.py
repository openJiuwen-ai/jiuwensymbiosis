# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Offline checks for the host and standalone navigation contracts."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jiuwensymbiosis.motion.exploration.options import SPEEDS
from jiuwensymbiosis.ros2 import _standalone
from jiuwensymbiosis.ros2.contracts import SettledStopTracker
from jiuwensymbiosis.ros2.image_decode import decode_image_msg


def test_standalone_contracts_without_site_packages(tmp_path):
    program = """
import runpy, sys
from pathlib import Path
root = Path(sys.argv[1])
load = runpy.run_path(str(root / "ros2/_standalone.py"))["load_module_by_path"]
contracts = load("nav_contracts", root / "ros2/contracts.py")
assert contracts.DEFAULT_FASTDDS_PROFILE.is_file()
assert not contracts.SettledStopTracker().settled
assert load("nav_contracts", root / "ros2/contracts.py") is contracts
assert "standard" in load("nav_options", root / "motion/exploration/options.py").SPEEDS
assert not {"jiuwensymbiosis", "openjiuwen", "numpy", "rclpy"}.intersection(sys.modules)
"""
    root = Path(_standalone.__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-I", "-S", "-c", program, str(root)], cwd=tmp_path, check=True, timeout=15)


def test_failed_standalone_import_does_not_poison_retry(tmp_path):
    path = tmp_path / "broken.py"
    path.write_text("raise ImportError('missing dependency')", encoding="utf-8")
    with pytest.raises(ImportError, match="missing dependency"):
        _standalone.load_module_by_path("broken_ros_module", path)
    assert "broken_ros_module" not in sys.modules


def test_stop_window_requires_distinct_finite_samples():
    tracker = SettledStopTracker(stable_window_s=0.1)
    assert not tracker.update_speed(1.0, 0, 0, stamp_ns=1)
    assert not tracker.update_speed(1.05, 0, 0, stamp_ns=1)
    assert not tracker.update_speed(1.1, 0, 0, stamp_ns=0)
    assert not tracker.update_speed(1.2, 0, 0, stamp_ns=2)
    assert tracker.update_speed(1.3, 0, 0, stamp_ns=3)
    assert not tracker.update_speed(1.35, -0.2, 0, stamp_ns=4)
    assert not tracker.update_speed(1.4, 0, np.nan, stamp_ns=5)
    assert tracker.settled_stamp_ns == 0


@pytest.mark.parametrize("preset", SPEEDS.values())
def test_speed_presets_agree_with_smoother_and_scale_costmap_timeout(preset):
    params = preset.navigation(rate="4x")
    limits = params["controller_server"]
    assert limits["costmap_update_timeout"] == pytest.approx(1.2)
    assert [limits[f"FollowPath.{axis}_max"] for axis in ("vx", "vy", "wz")] == params["velocity_smoother"][
        "max_velocity"
    ]
    assert "costmap_update_timeout" not in preset.navigation(include_costmap_timeout=False)["controller_server"]


def test_float_depth_in_metres_ignores_padding_and_masks_invalid_pixels():
    data = np.array([[1.2, 0, np.inf, 42], [-1, 0.5, np.nan, 42]], dtype=np.float32)
    msg = SimpleNamespace(encoding="32FC1", height=2, width=3, step=16, data=data.tobytes())
    depth = decode_image_msg(msg, invalid_depth_as_nan=True)
    np.testing.assert_allclose(depth, [[1.2, np.nan, np.nan], [np.nan, 0.5, np.nan]])
    assert decode_image_msg(msg)[0, 1] == 0
