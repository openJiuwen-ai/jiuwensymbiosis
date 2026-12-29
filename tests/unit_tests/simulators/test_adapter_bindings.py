"""Body-specific tool admission and worker dispatch without engine SDKs."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from jiuwensymbiosis.simulators.adapters._common.manipulation import SimulationManipulationApi
from jiuwensymbiosis.simulators.common.agent import make_session, simulation_tools
from jiuwensymbiosis.simulators.common.preview import SimulationPreview
from jiuwensymbiosis.simulators.genesis.preview import GenesisPreview
from jiuwensymbiosis.tools.builder import list_tool_meta


def ready(mode, **robot):
    preview = Mock(spec=SimulationPreview)
    preview.status.return_value = {"state": "ready", "settings": {"robot_mode": mode}, "robot": robot}
    return preview


def test_moz1_binding_uses_one_snapshot_and_keeps_legacy_preview():
    assert GenesisPreview is SimulationPreview
    preview = ready("moz1_wheels", policy_actions=["jump", "set_gripper"])
    preview.status.return_value["scene"] = {"arm_planning_ready": True, "effectors_ready": True}
    session = make_session(preview, observation_mode="ground_truth")
    preview.status.assert_called_once_with()
    assert isinstance(session.api, SimulationManipulationApi)
    assert {"motion.tool_pose", "grasp.parallel"} <= session.env.effective_capabilities
    assert simulation_tools(session.api) == []


def test_inspection_does_not_lease_motion_or_bind_reported_actions():
    preview = ready("inspection", policy_actions=["jump", "set_gripper"])
    with make_session(preview) as session:
        assert not session.env.effective_capabilities
        assert simulation_tools(session.api) == []
        with pytest.raises(RuntimeError, match="控制已关闭"):
            session.env.low_level.policy_action("jump")
    preview.acquire_motion.assert_not_called()
    preview.policy_action.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "expected", "rejected"), [("jumper", "jump", "mouth"), ("microduck", "mouth", "jump")]
)
def test_policy_tools_use_only_the_selected_body(mode, expected, rejected):
    preview = ready(
        mode, policy_actions=["jump", "set_gripper", "mouth", "mouth", "unknown"], relative_navigation=False
    )
    with make_session(preview) as session:
        assert [tool.card.name for tool in simulation_tools(session.api)] == [expected]
        names = {tool["name"] for tool in list_tool_meta(session.api, env=session.env)}
        assert names.isdisjoint({"navigate_relative", "rotate_base"})
        assert ("open_gripper" in names) is (mode == "jumper")
        with pytest.raises(ValueError, match="policy action"):
            session.env.low_level.policy_action(rejected)
        with pytest.raises(ValueError, match="navigation"):
            session.env.low_level.navigate_relative(0.1)
    preview.policy_action.assert_not_called()
    preview.navigate_relative.assert_not_called()


@pytest.mark.parametrize("actions", ["jump", ["jump", {}]])
def test_invalid_worker_policy_list_fails_before_connect(actions):
    preview = ready("jumper", policy_actions=actions)
    with pytest.raises(ValueError, match="policy action list"):
        make_session(preview)
    preview.acquire_motion.assert_not_called()


def test_mismatched_controller_fails_before_connect():
    preview = ready("moz1_wheels")
    preview.status.return_value["backend"] = "mujoco"
    with pytest.raises(ValueError, match="not supported"):
        make_session(preview)
    preview.acquire_motion.assert_not_called()


@pytest.mark.parametrize(("engine", "other"), [("genesis", "mujoco"), ("mujoco", "genesis")])
def test_worker_resolves_body_factories_without_core_or_other_engine(tmp_path, engine, other):
    worker = Path(__file__).resolve().parents[3] / "jiuwensymbiosis/simulators/common/worker.py"
    probe = """
import importlib, runpy, sys
from types import SimpleNamespace
from unittest.mock import patch

path, engine, other = sys.argv[1:]
blocked = ("jiuwensymbiosis", "openjiuwen", "torch", "genesis", "mujoco", "onnxruntime", "bam")
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
runpy.run_path(path)
package = "_jiuwensymbiosis_simulators"
backend = importlib.import_module(package + ".common.runtime").backend_for(engine)
if engine == "mujoco":
    for mode, module, cls in (
        ("inspection", "backends.mujoco.scene_runtime", "RuntimeScene"),
        ("jumper", "adapters.jumper.runtime", "JumperRuntime"),
        ("microduck", "adapters.microduck.runtime", "MicroduckRuntime"),
    ):
        with patch(package + "." + module + "." + cls) as factory:
            settings = SimpleNamespace(robot_mode=mode)
            assert backend.create_world(settings, ".") is factory.return_value
            factory.assert_called_once_with(settings, ".", 0, startup=None)
else:
    assert package + ".adapters.moz1.omni_base" not in sys.modules
    modes = importlib.import_module(package + ".common.preview_backends").MODES
    with patch(package + ".adapters.moz1.omni_base.Moz1Base") as controller:
        assert modes["moz1_wheels"].mobile_factory("scene", "robot", ".") is controller.return_value
        controller.assert_called_once_with("scene", "robot", ".")
    with patch(package + ".backends.genesis.scene_runtime.RuntimeScene") as factory:
        settings = SimpleNamespace(scene_id="demo")
        assert backend.create_world(settings, ".") is factory.return_value
assert package + ".backends." + other not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(worker), engine, other],
        text=True,
        capture_output=True,
        cwd=tmp_path,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("reported", "tools"),
    [(["mouth", "roller_skate"], ["mouth", "roller_skate"]), (["jump", "set_gripper"], ["jump"])],
)
def test_legacy_worker_binds_advertised_actions_and_respects_base_limits(reported, tools):
    preview = ready(None, policy_actions=reported, relative_navigation=False)
    preview.status.return_value["settings"] = {"backend": "mujoco"}
    with make_session(preview) as session:
        assert [tool.card.name for tool in simulation_tools(session.api)] == tools
        assert "motion.base" not in session.env.capabilities
        assert not session.env.supports_lateral
        with pytest.raises(ValueError, match="Relative navigation"):
            session.env.low_level.navigate_relative(0.1)
    preview.navigate_relative.assert_not_called()


def test_legacy_without_actions_honors_explicit_navigation_limits():
    preview = ready(None, relative_navigation=False)
    del preview.status.return_value["settings"]
    preview.status.return_value["runtime_backend"] = "mujoco"
    with make_session(preview) as session:
        assert not session.env.low_level.relative_navigation
        assert "motion.base" not in session.env.capabilities


def test_independent_lateral_limit_does_not_cancel_forward_motion():
    preview = ready(None, policy_actions=["mouth"], supports_lateral=False)
    preview.navigate_relative.return_value = {"ok": True, "settled": True}
    with make_session(preview) as session:
        assert "motion.base" in session.env.capabilities and not session.env.supports_lateral
        driver = session.env.low_level
        with pytest.raises(ValueError, match="Lateral"):
            driver.navigate_relative(0, 0.1)
        preview.navigate_relative.assert_not_called()
        assert driver.navigate_relative(0.1)["ok"]
        assert not driver.cancelled.is_set()


@pytest.mark.parametrize("reported", [["jump"], ["jump", "set_gripper", "mouth"], ["unrecognized"]])
def test_legacy_ambiguous_or_incomplete_policy_is_rejected(reported):
    preview = ready(None, policy_actions=reported)
    with pytest.raises(ValueError):
        make_session(preview)
    preview.acquire_motion.assert_not_called()


@pytest.mark.parametrize(
    "mode, backend", [(None, "invalid"), ("invalid", "genesis"), ("jumper", "genesis"), ("", "genesis"), (None, "")]
)
def test_settings_backend_is_checked_before_acquiring_motion(mode, backend):
    preview = ready(mode)
    preview.status.return_value["settings"]["backend"] = backend
    with pytest.raises(ValueError):
        make_session(preview)
    preview.acquire_motion.assert_not_called()


def test_legacy_policy_does_not_override_reported_genesis_runtime():
    preview = ready(None, policy_actions=["mouth"])
    preview.status.return_value["runtime_backend"] = "genesis_nyx"
    with pytest.raises(ValueError, match="not supported"):
        make_session(preview)
    preview.acquire_motion.assert_not_called()


@pytest.mark.parametrize("measured", [None, float("nan"), 96.0, 101.0])
def test_stale_open_gripper_cannot_authorize_jump_or_home(monkeypatch, measured):
    preview = ready("jumper", policy_actions=["jump", "set_gripper"], gripper={"closed_command": False})
    preview.status.return_value["measured_at"] = measured
    monkeypatch.setattr("jiuwensymbiosis.simulators.adapters.jumper.env.time.monotonic", lambda: 100.0)
    with make_session(preview) as session:
        assert session.env.holding_payload is None
        with pytest.raises(RuntimeError, match="回位"):
            session.env.home()
        with pytest.raises(RuntimeError, match="跳跃"):
            session.api.jump()
    preview.policy_action.assert_not_called()
    preview.navigate_relative.assert_not_called()


def test_legacy_model_and_policy_imports_forward_to_canonical_implementations():
    import importlib
    import warnings

    for old, new, symbol in (
        ("genesis.robot_model", "backends.genesis.robot_model", "prepare_robot_model"),
        ("genesis.collision_audit", "backends.genesis.collision_audit", "audit_loaded_model"),
        ("mujoco.policy_actions", "common.policy_actions", "validate_action"),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            previous = importlib.import_module("jiuwensymbiosis.simulators." + old)
        current = importlib.import_module("jiuwensymbiosis.simulators." + new)
        assert getattr(previous, symbol) is getattr(current, symbol)
