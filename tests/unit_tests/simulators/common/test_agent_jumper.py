"""Jumper policy tools, observation modes and recovery at the shared Agent boundary."""

import pytest


def test_shared_agent_accepts_policy_locomotion_without_video(tmp_path, monkeypatch):
    import time

    from jiuwensymbiosis.simulators.common.agent import make_session
    from jiuwensymbiosis.simulators.common.preview import SimulationPreview
    from jiuwensymbiosis.tools.builder import list_tool_meta

    preview = SimulationPreview(state_dir=tmp_path)
    state = {
        "state": "ready",
        "measured_at": time.monotonic(),
        "scene": {"instance_id": "jumper"},
        "robot": {"control_mode": "policy_locomotion"},
    }
    monkeypatch.setattr(preview, "status", lambda: state)
    with make_session(preview) as session:
        assert {tool["name"] for tool in list_tool_meta(session.api, env=session.env)} >= {
            "navigate_relative",
            "rotate_base",
        }
        assert session.env.supports_lateral
        assert session.env.capabilities == {"motion.base"}
        assert preview._motion_owner
    assert preview._motion_owner is None


@pytest.mark.parametrize("enabled", [False, True])
def test_policy_actions_are_capability_gated_and_do_not_claim_payload(tmp_path, monkeypatch, enabled):
    import time

    from jiuwensymbiosis.api.actions import ACTIONS
    from jiuwensymbiosis.simulators.common.agent import make_session, simulation_tools
    from jiuwensymbiosis.simulators.common.preview import SimulationPreview
    from jiuwensymbiosis.tools.builder import list_tool_meta
    from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool

    preview = SimulationPreview(state_dir=tmp_path)
    state = {
        "state": "ready",
        "measured_at": time.monotonic(),
        "scene": {"instance_id": "jumper"},
        "robot": {"control_mode": "policy_locomotion", "policy_actions": ["jump", "set_gripper"]},
    }
    monkeypatch.setattr(preview, "status", lambda: state)
    with make_session(preview, actions_enabled=enabled) as session:
        names = {tool["name"] for tool in list_tool_meta(session.api, env=session.env)}
        extra_names = {tool.card.name for tool in simulation_tools(session.api)}
        assert ({"open_gripper", "close_gripper"} <= names) is enabled
        assert ("jump" in extra_names) is enabled
        assert {"jump", "set_gripper"}.isdisjoint(names)
        assert "jump" not in RobotControlTool(session.api, env=session.env).available_actions
    assert {"jump", "set_gripper"}.isdisjoint(ACTIONS)


@pytest.mark.parametrize(("action", "closed"), [("open_gripper", False), ("close_gripper", True)])
@pytest.mark.parametrize("side", [None, "left", "right"])
@pytest.mark.parametrize("ok", [False, True])
async def test_shared_gripper_dispatch_preserves_side_and_never_invents_payload(action, closed, side, ok):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.simulators.common.agent import JumperApi, JumperEnv
    from jiuwensymbiosis.tools.robot_control_tool import RobotControlTool, read_grasp_confirmation

    driver = SimpleNamespace(
        actions_enabled=True,
        observation_mode="visual",
        policy_action=Mock(return_value={"ok": ok, "settled": ok, "grasp_verified": False}),
    )
    env = JumperEnv(driver)
    api = JumperApi(env)
    tool = RobotControlTool(api, env=env)
    assert "set_gripper" not in tool.available_actions
    meta = getattr(api, action).__tool_meta__
    assert meta.input_params["properties"]["effector"]["enum"] == ["left", "right"]
    assert meta.input_params["properties"]["effector"]["default"] is None
    # Width/force are accepted hints; no force/width controller is invented.
    params = {"width_mm": 42.0} if not closed else {"force_n": 5.0}
    if side is not None:
        params["effector"] = side
    result = await tool.invoke({"action": action, "params": params})
    assert result.success
    returned = result.data["result"]
    assert returned["ok"] is ok
    assert returned["state"] == (("closed" if closed else "open") if ok else "unconfirmed")
    driver.policy_action.assert_called_once_with("set_gripper", side=side or "left", closed=closed)
    assert "payload.held" not in api.memory.self_state
    if closed:
        assert read_grasp_confirmation(api, returned) is None
        assert not api.trust_command_grasp
    elif ok:
        assert (f"payload.clear:{side}" if side is not None else "payload.clear") in api.memory.self_state


@pytest.mark.parametrize("action", ["open_gripper", "close_gripper"])
@pytest.mark.parametrize("side", ["default", "middle", None])
def test_jumper_gripper_rejects_invalid_side_before_dispatch(action, side):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.simulators.common.agent import JumperApi, JumperEnv

    driver = SimpleNamespace(actions_enabled=True, observation_mode="visual", policy_action=Mock())
    api = JumperApi(JumperEnv(driver))
    with pytest.raises(ValueError, match="left/right"):
        getattr(api, action)(side=side)
    driver.policy_action.assert_not_called()


@pytest.mark.parametrize(
    ("mode", "state"),
    [
        ("ground_truth", {"runtime_backend": "mujoco"}),
        ("perception", {"runtime_backend": "mujoco"}),
        ("perception", {"runtime_backend": "genesis_raster"}),
    ],
)
def test_unimplemented_observation_backends_fail_before_exposing_tools(tmp_path, monkeypatch, mode, state):
    from jiuwensymbiosis.simulators.common.agent import make_session
    from jiuwensymbiosis.simulators.common.preview import SimulationPreview

    preview = SimulationPreview(state_dir=tmp_path)
    monkeypatch.setattr(preview, "status", lambda: {"state": "ready", **state})
    with pytest.raises(ValueError, match="尚未接入"):
        make_session(preview, observation_mode=mode)
    assert preview._motion_owner is None


def test_policy_feedback_keeps_physical_measurements_private():
    from jiuwensymbiosis.simulators.common.visual_policy import policy_feedback

    result = policy_feedback(
        {
            "kind": "jump",
            "ok": True,
            "settled": True,
            "flight_s": 0.2,
            "max_height_m": 123.456,
            "after": {"position_m": [1, 2, 3]},
        }
    )
    assert result["airborne"]
    assert "123.456" not in str(result) and "position_m" not in str(result)


@pytest.mark.parametrize(
    "state",
    [
        {"state": "stopped"},
        {"state": "starting"},
        {"state": "reconfiguring"},
        {"state": "ready", "settings": {"robot_mode": "jumper"}},
        {"state": "ready", "settings": {"robot_mode": "jumper"}, "robot": {"policy_actions": ["jump"]}},
    ],
)
def test_session_never_silently_drops_unconfirmed_policy_tools(state):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.simulators.common.agent import make_session

    preview = SimpleNamespace(status=lambda: state, acquire_motion=Mock())
    with pytest.raises(ValueError, match="后台"):
        make_session(preview)
    preview.acquire_motion.assert_not_called()


@pytest.mark.parametrize("side", ["left", "right", None])
@pytest.mark.parametrize("failure", ["close_gripper", "navigate_relative"])
async def test_jumper_failure_blocks_shared_recovery_before_any_release(side, failure):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.rails.recovery import RecoveryRail, recover_session
    from jiuwensymbiosis.simulators.common.agent import JumperApi, JumperEnv, SimulationDriver
    from tests.helpers import FakeCtx

    gripper = {} if side is None else {"side": side, "closed_command": True}
    failed = {"ok": False, "settled": True, "reason": "gripper_requires_open"}
    preview = SimpleNamespace(
        status=lambda: {"state": "ready", "robot": {"gripper": gripper}},
        policy_action=Mock(return_value=failed),
        navigate_relative=Mock(return_value=failed),
    )
    driver = SimulationDriver(preview)
    driver.owner = "test-owner"
    env = JumperEnv(driver)
    api = JumperApi(env)
    session = SimpleNamespace(api=api, env=env)
    assert env.holding_payload is None
    from jiuwensymbiosis.api.world_state import current_tokens

    assert "payload.held" not in current_tokens(session)
    if failure == "close_gripper":
        assert not api.close_gripper(effector=side or "left")["ok"]
    else:
        assert not api.navigate_relative(0.1)["ok"]
    assert driver.cancelled.is_set()
    preview.policy_action.reset_mock()
    preview.navigate_relative.reset_mock()
    assert recover_session(session, release=True, home=True, log_prefix="test") == (False, False)
    await RecoveryRail(session).on_tool_exception(FakeCtx(tool_name=failure, tool_args={}))
    preview.policy_action.assert_not_called()
    preview.navigate_relative.assert_not_called()


@pytest.mark.parametrize("closed", [None, True, False])
async def test_simulation_jump_tool_requires_open_claw_and_invalidates_sensing(closed):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jiuwensymbiosis.api.actions import ACTIONS
    from jiuwensymbiosis.env.base import KNOWN_CAPABILITIES
    from jiuwensymbiosis.simulators.common.agent import JumperApi, JumperEnv, SimulationDriver, simulation_tools

    gripper = {} if closed is None else {"closed_command": closed}
    result = {"ok": True, "settled": True, "kind": "jump", "flight_s": 0.12, "reason": "reached"}
    preview = SimpleNamespace(
        status=lambda: {"state": "ready", "robot": {"gripper": gripper}},
        policy_action=Mock(return_value=result),
    )
    driver = SimulationDriver(preview)
    driver.owner = "test-owner"
    api = JumperApi(JumperEnv(driver))
    api.memory.record_location("box", "locate_target", {"ok": True})
    api.memory.self_state = frozenset({"body.home", "payload.clear"})
    api.last_detection = {"label": "box"}
    (tool,) = simulation_tools(api)
    assert tool.card.name == "jump" and "jump" not in ACTIONS
    assert "motion.jump" not in KNOWN_CAPABILITIES
    if closed is False:
        feedback = await tool.invoke({})
        assert feedback["ok"] and feedback["settled"] and feedback["airborne"]
        assert "flight_s" not in feedback
        assert not api.memory.locations and api.last_detection is None
        assert "body.home" not in api.memory.self_state
        assert "payload.held" not in api.memory.self_state
        preview.policy_action.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match="夹爪闭合或状态未知"):
            await tool.invoke({})
        preview.policy_action.assert_not_called()
    driver.cancelled.set()
    with pytest.raises(RuntimeError, match="任务已取消"):
        await tool.invoke({})
    driver.cancelled.clear()
    driver.actions_enabled = False
    assert not simulation_tools(api)
    with pytest.raises(RuntimeError, match="仿真控制已关闭"):
        await tool.invoke({})
