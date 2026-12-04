# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Direct tests for the default flange-to-tip conversion and its SafetyRail path."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.errors import PreDispatchRefusal, SafetyViolationError
from jiuwensymbiosis.rails.safety import SafetyRail
from jiuwensymbiosis.utils.geometry import tip_offset_in_base
from tests.helpers import FakeCtx


class _OffsetApi(BaseRobotApi):
    """Uses the base flange_to_tip default; no body-specific override."""


def _api(offset_mm: float = 95.0) -> _OffsetApi:
    return _OffsetApi(SimpleNamespace(tool_offset_mm=offset_mm))


class TestDefaultFlangeToTip:
    def _assert_hanging(self, tip: dict[str, float]) -> None:
        assert tip["x"] == pytest.approx(10.0, abs=1e-9)
        assert tip["y"] == pytest.approx(20.0, abs=1e-9)
        assert tip["z"] == pytest.approx(105.0, abs=1e-9)

    def test_hanging_tool_keeps_z_minus_offset(self):
        tip = _api().flange_to_tip(SimpleNamespace(x=10.0, y=20.0, z=200.0, rx=180.0, ry=0.0, rz=40.0))
        self._assert_hanging(tip)

    def test_mapping_flange_is_accepted(self):
        tip = _api().flange_to_tip({"x": 10.0, "y": 20.0, "z": 200.0, "rx": 180.0, "ry": 0.0, "rz": 0.0})
        self._assert_hanging(tip)

    def test_missing_orientation_defaults_to_hanging_tool(self):
        tip = _api().flange_to_tip({"x": 10.0, "y": 20.0, "z": 200.0})
        self._assert_hanging(tip)

    def test_missing_coordinate_raises_type_error(self):
        with pytest.raises(TypeError, match="missing numeric x"):
            _api().flange_to_tip({"y": 20.0, "z": 200.0})

    def test_tilted_tool_is_not_a_pure_z_subtraction(self):
        flange = SimpleNamespace(x=10.0, y=20.0, z=200.0, rx=0.0, ry=45.0, rz=0.0)
        tip = _api(95.0).flange_to_tip(flange)
        offset = tip_offset_in_base(0.0, 45.0, 0.0, 95.0)
        assert tip["x"] == pytest.approx(10.0 + float(offset[0]))
        assert tip["y"] == pytest.approx(20.0 + float(offset[1]))
        assert tip["z"] == pytest.approx(200.0 + float(offset[2]))
        assert tip["x"] != pytest.approx(10.0)
        assert tip["z"] != pytest.approx(105.0)


class TestToolOffsetNonFinite:
    def test_non_finite_tool_offset_is_refused(self):
        session = SimpleNamespace(
            env=SimpleNamespace(
                capabilities=frozenset({"motion.cartesian"}),
                tool_offset_mm=float("inf"),
                get_flange_pose=lambda: SimpleNamespace(x=0.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0),
            ),
            api=_api(float("inf")),
        )
        rail = SafetyRail(session, z_floor_mm=0.0)
        with pytest.raises(SafetyViolationError, match="tool_offset_mm is not a number"):
            rail.validate_motion("move_direction", {"direction": "up", "distance_mm": 5})


class TestPoseHelpers:
    def test_pose_coord_reports_missing_attribute(self):
        with pytest.raises(PreDispatchRefusal, match="missing x"):
            defaults.pose_coord(SimpleNamespace(y=1.0), "x")

    def test_pose_coord_reports_missing_mapping_key(self):
        with pytest.raises(PreDispatchRefusal, match="missing x"):
            defaults.pose_coord({"y": 1.0}, "x")

    def test_pose_to_dict_reads_a_mapping(self):
        assert defaults.pose_to_dict({"x": 1, "y": 2, "z": 3, "r": 9}) == {
            "x": 1.0,
            "y": 2.0,
            "z": 3.0,
            "r": 9.0,
        }


class TestRailWithBaseDefault:
    def test_nonzero_offset_on_a_real_api_uses_the_default_conversion(self):
        env = SimpleNamespace(
            capabilities=frozenset({"motion.cartesian"}),
            tool_offset_mm=95.0,
            z_min_safe=0.0,
            workspace_bounds=None,
            get_flange_pose=lambda: SimpleNamespace(x=0.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0),
        )
        api = _OffsetApi(env)
        rail = SafetyRail(SimpleNamespace(env=env, api=api), z_floor_mm=110.0)
        # Tip is at z=105, so down 10 mm would go to 95, under the 110 floor.
        with pytest.raises(SafetyViolationError, match="below z_floor"):
            rail.validate_motion("move_direction", {"direction": "down", "distance_mm": 10})

    @pytest.mark.asyncio
    async def test_mismatched_stash_makes_the_action_resample(self):
        class _Env:
            z_min_safe = 0.0
            workspace_bounds = None
            tool_offset_mm = 0.0
            capabilities = frozenset({"motion.cartesian"})

            def __init__(self) -> None:
                self.readings = [
                    SimpleNamespace(x=0.0, y=0.0, z=200.0, rx=180.0, ry=0.0, rz=0.0),
                    SimpleNamespace(x=0.0, y=0.0, z=150.0, rx=180.0, ry=0.0, rz=0.0),
                ]
                self.dispatched: list = []

            def get_flange_pose(self):
                return self.readings.pop(0)

            def move_to_flange(self, pose):
                self.dispatched.append(pose)

        env = _Env()
        api = _OffsetApi(env)
        rail = SafetyRail(SimpleNamespace(env=env, api=api), z_floor_mm=0.0)
        ctx = FakeCtx(tool_name="move_direction", tool_args={"direction": "down", "distance_mm": 15})
        await rail.before_tool_call(ctx)
        # A different request must not consume the stashed down/15 target.
        result = defaults.move_direction(api, "up", 15)
        await rail.after_tool_call(ctx)
        assert result["pose"]["z"] == 165.0
        assert env.dispatched[0].z == 165.0
        assert env.readings == []
