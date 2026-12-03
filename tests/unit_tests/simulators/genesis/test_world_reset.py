"""Reset admission, measured stopping, and state restoration without a GPU."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def world(monkeypatch):
    module = importlib.import_module("jiuwensymbiosis.simulators.genesis.scene_runtime")
    sample = {"linear_velocity_m_s": [0, 0, 0], "angular_velocity_rad_s": [0, 0, 0]}
    motion = SimpleNamespace(active=False)
    from jiuwensymbiosis.simulators.common import base_motion

    monkeypatch.setattr(base_motion, "measure", lambda _: sample)
    monkeypatch.setattr(base_motion, "RelativeMotion", lambda _: motion)
    runtime = module.RuntimeScene.__new__(module.RuntimeScene)
    runtime.info = {"instance_id": "old"}
    runtime.scene, runtime.renderer, runtime.robot = Mock(), object(), Mock()
    runtime.motion = SimpleNamespace(active=False)
    runtime.settings = SimpleNamespace(dt=0.01, planning_profile="")
    runtime._initial_state = object()
    runtime._initial_steps = 200
    runtime.steps, runtime.cycle = 300, 0
    runtime.selection = runtime.selected_entity = runtime.truth = object()
    return runtime, sample


def test_reset_retains_world_and_renderer_but_invalidates_observation_identity(world):
    runtime, _ = world
    physics, renderer = runtime.scene, runtime.renderer
    result = runtime.reset()
    assert runtime.scene is physics and runtime.renderer is renderer
    physics.reset.assert_called_once_with(runtime._initial_state)
    assert physics.step.call_count == 60
    runtime.robot.reset_controller.assert_called_once()
    assert runtime.steps == 200 and runtime.cycle == 1
    assert runtime.selection is runtime.selected_entity is runtime.truth is None
    assert result["scene_instance_id"] != "old" and result["stop_confirmation"] == "measured"


def test_reset_rejects_active_motion_without_teleporting(world):
    runtime, _ = world
    runtime.motion.active = True
    with pytest.raises(RuntimeError, match="任务"):
        runtime.reset()
    runtime.scene.reset.assert_not_called()


def test_unconfirmed_stop_never_restores_checkpoint(world):
    runtime, sample = world
    sample["linear_velocity_m_s"] = [0.1, 0, 0]
    with pytest.raises(RuntimeError, match="未确认停车"):
        runtime.reset()
    runtime.scene.reset.assert_not_called()
    assert runtime.info["instance_id"] == "old"


def test_shutdown_during_stopping_never_restores_checkpoint(world):
    runtime, _ = world
    with pytest.raises(RuntimeError, match="未确认停车"):
        runtime.reset(stopping=lambda: True)
    runtime.scene.reset.assert_not_called()


@pytest.mark.parametrize("mode, expected", [("robot_mobile", False), ("robot_preview", True), ("demo", True)])
def test_physics_preserves_existing_robot_self_collision_policy(world, monkeypatch, mode, expected):
    runtime, _ = world
    options = SimpleNamespace(SimOptions=lambda **kw: kw, RigidOptions=lambda **kw: kw)
    scene = Mock(side_effect=RuntimeError("options captured"))
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "genesis", SimpleNamespace(options=options, Scene=scene))
    monkeypatch.setitem(sys.modules, "gs_nyx", SimpleNamespace(nyx_py_sdk=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "gs_nyx.nyx_py_sdk", SimpleNamespace())
    runtime.source = None
    runtime.info = {"mode": mode}
    with pytest.raises(RuntimeError, match="options captured"):
        runtime._build_physics()
    assert scene.call_args.kwargs["rigid_options"]["enable_self_collision"] is expected


def test_reset_rebuilds_arm_evidence_but_never_bypasses_unknown_stop(world, monkeypatch):
    runtime, _ = world
    old = Mock(active=False, follower=SimpleNamespace(terminal=False))
    old.effectors.evidence = {}
    runtime.arm_motion = old
    runtime._planning_profile = {}
    runtime._evidence_directory = Path("/unused")
    replacement = Mock()
    factory = Mock(return_value=replacement)
    monkeypatch.setattr("jiuwensymbiosis.simulators.genesis.arm_motion.ArmMotion", factory)
    factory.side_effect = ValueError("invalid model")
    with pytest.raises(ValueError, match="invalid model"):
        runtime.reset()
    runtime.scene.reset.assert_not_called()
    old.close.assert_not_called()
    assert runtime.arm_motion is old and runtime.info["instance_id"] == "old"
    factory.side_effect = None
    runtime.reset()
    old.close.assert_called_once()
    assert runtime.arm_motion is replacement
    assert runtime.info["instance_id"] in str(factory.call_args.args[2])
    runtime.arm_motion = old
    old.follower.terminal = True
    runtime.scene.reset.reset_mock()
    with pytest.raises(RuntimeError, match="stopping unconfirmed"):
        runtime.reset()
    runtime.scene.reset.assert_not_called()
