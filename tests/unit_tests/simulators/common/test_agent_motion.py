"""Shared Agent motion tools, cancellation, measured stopping and visual recovery."""

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.simulators.common import base_motion
from jiuwensymbiosis.simulators.common.agent import SimulationDriver, make_session, run_agent_query, simulation_tools
from jiuwensymbiosis.simulators.common.agent_camera import CameraObservation
from jiuwensymbiosis.simulators.common.preview import SimulationPreview
from jiuwensymbiosis.simulators.common.visual_policy import OBSERVATION_POLICY
from jiuwensymbiosis.tools.builder import list_tool_meta
from tests.model_server import model_server, tool_call


@pytest.fixture
def preview(monkeypatch, tmp_path):
    p = SimulationPreview(state_dir=tmp_path)
    state = {
        "state": "ready",
        "measured_at": time.monotonic(),
        "scene": {"instance_id": "scene"},
        "robot": {"control_mode": "wheel_velocity_physics"},
        "base_motion": {},
    }
    monkeypatch.setattr(p, "status", lambda: state)
    monkeypatch.setattr(p, "_send_control", Mock())
    return p, state


def test_only_one_owner_no_video_required_and_manual_cannot_override(preview):
    p, _ = preview
    assert not p._streaming
    owner = p.acquire_motion()
    with pytest.raises(RuntimeError, match="另一个"):
        p.acquire_motion()
    with pytest.raises(RuntimeError, match="Agent"):
        p.base_command(vx=0.1, vy=0, wz=0, scene_instance_id="scene", config_revision=0)
    p.release_motion("other-owner")
    assert p._motion_owner == owner
    p.release_motion(owner)
    assert p._motion_owner is None


def test_stale_observation_or_scene_rejects_motion(preview):
    p, state = preview
    state["measured_at"] -= 3
    with pytest.raises(RuntimeError, match="过期"):
        p.acquire_motion()
    state["measured_at"] = time.monotonic()
    owner = p.acquire_motion()
    state["scene"]["instance_id"] = "changed"
    with pytest.raises(RuntimeError, match="切换"):
        p.navigate_relative(owner, 0.1, 0, 0)
    with pytest.raises(RuntimeError, match="切换"):
        p.motion_state(owner)
    p.release_motion(owner)


def test_no_overlap_even_when_status_contains_previous_completion(preview):
    p, state = preview
    owner = p.acquire_motion()
    p._motion_request = {"id": "pending", "cancelled": False}
    state["base_motion"] = {"id": "previous", "status": "completed", "settled": True}
    with pytest.raises(RuntimeError, match="尚未完成"):
        p.navigate_relative(owner, 0.1, 0, 0)
    assert p._motion_request["id"] == "pending"


def test_cancelled_session_cannot_send_new_motion(preview):
    p, _ = preview
    event = threading.Event()
    session = make_session(p, cancelled=event)
    session.env.connect()
    event.set()
    with pytest.raises(RuntimeError, match="取消"):
        session.api.navigate_relative(0, 0.2)
    session.env.disconnect()


@pytest.mark.parametrize("completed_action", [False, True])
def test_manual_stop_revokes_owner_between_actions_until_release(preview, monkeypatch, completed_action):
    p, state = preview
    sent = []

    def worker():
        request = p._motion_request
        if request and not request["cancelled"]:
            sent.append(request["id"])
            state["base_motion"] = {"id": request["id"], "status": "completed", "ok": True, "settled": True}

    monkeypatch.setattr(p, "_send_control", worker)
    owner = p.acquire_motion()
    if completed_action:
        assert p.navigate_relative(owner, 0.1, 0, 0)["ok"]
    before_stop = len(sent)
    p.base_command(vx=0, vy=0, wz=0, scene_instance_id="scene", config_revision=0)

    with pytest.raises(RuntimeError, match="取消"):
        p.navigate_relative(owner, 0.1, 0, 0)
    assert len(sent) == before_stop
    with pytest.raises(RuntimeError, match="另一个"):
        p.acquire_motion()

    p.release_motion(owner)
    new_owner = p.acquire_motion()
    assert p.navigate_relative(new_owner, 0.1, 0, 0)["ok"]
    assert len(sent) == before_stop + 1
    p.release_motion(new_owner)


def test_shared_tool_metadata_and_body_commands_include_lateral():
    preview = SimpleNamespace(
        status=lambda: {"state": "ready"}, navigate_relative=Mock(return_value={"ok": True, "settled": True})
    )
    session = make_session(preview)
    session.env.low_level.owner = "owner"
    meta = {m["name"]: m for m in list_tool_meta(session.api, env=session.env)}
    assert {"navigate_relative", "rotate_base"} <= meta.keys()
    assert session.describe()["base_motion"]["supports_lateral"] is True
    session.api.navigate_relative(0, 0.2)
    assert preview.navigate_relative.call_args.args[:4] == ("owner", 0.0, 0.2, 0.0)
    session.api.rotate_base(0.5)
    assert preview.navigate_relative.call_args.args[:4] == ("owner", 0.0, 0.0, 0.5)


@pytest.mark.parametrize("enabled", [True, False])
async def test_roller_policy_tools_connect_without_relative_navigation(preview, monkeypatch, enabled):
    p, state = preview
    state["settings"] = {"robot_mode": "microduck"}
    state["robot"] = {
        "control_mode": "policy_locomotion",
        "relative_navigation": False,
        "supports_lateral": False,
        "policy_actions": ["roller_skate", "mouth"],
    }
    action = Mock(return_value={"kind": "roller_skate", "ok": True, "settled": True, "reason": "reached"})
    monkeypatch.setattr(p, "policy_action", action)
    session = make_session(p, actions_enabled=enabled)
    session.strict_capabilities = True
    with session:
        names = {m["name"] for m in list_tool_meta(session.api, env=session.env)}
        assert {"navigate_relative", "rotate_base"}.isdisjoint(names)
        tools = {tool.card.name: tool for tool in simulation_tools(session.api)}
        assert tools.keys() == ({"roller_skate", "mouth"} if enabled else set())
        if enabled:
            owner = p._motion_owner
            assert owner
            assert (await tools["roller_skate"].invoke({"forward": 0.6}))["ok"]
            assert action.call_args.args == (owner, "roller_skate")
        else:
            assert p._motion_owner is None
            action.assert_not_called()
    assert p._motion_owner is None


def test_failed_action_blocks_followup_in_the_same_session(preview, monkeypatch):
    p, _ = preview
    session = make_session(p)
    session.env.connect()
    original = p.navigate_relative
    monkeypatch.setattr(p, "navigate_relative", Mock(return_value={"ok": False, "settled": True}))
    assert session.api.navigate_relative(0.1)["ok"] is False
    monkeypatch.setattr(p, "navigate_relative", original)
    with pytest.raises(RuntimeError, match="取消"):
        session.api.navigate_relative(0.1)
    session.env.disconnect()


@pytest.mark.parametrize("settled", [True, False])
def test_missed_kick_replans_only_after_fresh_head_image(preview, monkeypatch, settled):
    p, _ = preview
    session = make_session(p)
    driver = session.env.low_level
    kick = Mock(return_value={"kind": "kick_left", "ok": False, "settled": settled, "reason": "kick_unconfirmed"})
    move = Mock(return_value={"ok": True, "settled": True, "reason": "reached"})
    monkeypatch.setattr(p, "policy_action", kick)
    monkeypatch.setattr(p, "navigate_relative", move)

    with session:
        before_kick = time.monotonic()
        feedback = driver.policy_action("kick_left")
        assert feedback["reason"] == "kick_unconfirmed"
        assert feedback["recoverable"] is settled
        if settled:
            assert feedback["next_observation"] == "capture_camera(head_cam)"
            driver.accept_camera_observation("head_cam", before_kick)
            driver.accept_camera_observation("observer", time.monotonic())
            with pytest.raises(RuntimeError, match="capture_camera"):
                driver.navigate_relative(0.1)
            move.assert_not_called()
            driver.accept_camera_observation("head_cam", time.monotonic())
            assert driver.navigate_relative(0.1)["ok"]
        else:
            driver.accept_camera_observation("head_cam", time.monotonic())
            with pytest.raises(RuntimeError, match="取消"):
                driver.navigate_relative(0.1)
            move.assert_not_called()


def test_settled_short_sprint_returns_measured_failure_to_agent(preview, monkeypatch):
    p, _ = preview
    session = make_session(p)
    driver = session.env.low_level
    monkeypatch.setattr(
        p,
        "policy_action",
        Mock(
            return_value={
                "kind": "sprint_2m",
                "ok": False,
                "settled": True,
                "reason": "sprint_short",
                "forward_displacement_m": 1.999,
                "after": {"position_m": [1.999, 0, 0.116]},
            }
        ),
    )
    with session:
        feedback = driver.policy_action("sprint_2m")
        assert feedback["reason"] == "sprint_short" and not feedback["ok"]
        assert feedback["settled"] and feedback["forward_displacement_m"] == 1.999
        assert "after" not in feedback and not driver.cancelled.is_set()


def test_timeout_reports_recoverable_stop_only_after_measured_stability(monkeypatch):
    state = {
        "position_m": [0.0, 0.0, 0.25],
        "body_yaw_rad": 0.0,
        "linear_velocity_m_s": [0.1, 0.0, 0.0],
        "angular_velocity_rad_s": [0.0, 0.0, 0.0],
    }
    monkeypatch.setattr(base_motion, "measure", lambda robot: state)
    robot = SimpleNamespace(command=Mock(), stop=Mock())
    motion = base_motion.RelativeMotion(robot)
    motion.start("timeout", 0.25, 0, 0, step=0)
    motion.elapsed = 39.99
    motion.tick(0.02, 1)
    assert motion.failure == "motion_timeout" and motion.phase == "brake"
    for step in range(2, 22):
        motion.tick(0.05, step)
    assert motion.active and not motion.result.get("settled")
    state["linear_velocity_m_s"] = [0.0, 0.0, 0.0]
    for step in range(22, 33):
        motion.tick(0.05, step)
    assert motion.active  # 0.55 seconds is not the required 0.6-second stop window.
    motion.tick(0.05, 33)
    assert not motion.active
    assert motion.result["settled"] and not motion.result["ok"]
    assert motion.result["reason"] == "motion_timeout"
    robot.command.assert_not_called()


def make_driver(result):
    preview = SimpleNamespace(
        acquire_motion=Mock(return_value="owner"),
        navigate_relative=Mock(return_value=result),
        status=lambda: {
            "state": "ready",
            "scene": {"instance_id": "room"},
            "config_revision": 1,
            "cameras": [{"name": "head_cam"}],
        },
    )
    driver = SimulationDriver(preview)
    driver.connect()
    return driver, preview


async def test_stopped_timeout_requires_delivered_head_image_before_next_motion(tmp_path):
    driver, preview = make_driver({"ok": False, "settled": True, "reason": "motion_timeout"})
    result = driver.navigate_relative(0.25)
    assert not driver.cancelled.is_set()
    assert result["recoverable"] is True
    with pytest.raises(RuntimeError, match="head_cam"):
        driver.navigate_relative(-0.1)
    assert preview.navigate_relative.call_count == 1
    preview.capture_image = Mock(
        side_effect=lambda name, **kw: {
            "camera_name": name,
            "captured_at": time.monotonic(),
            "jpeg": b"head-pixels",
        }
    )
    camera = CameraObservation(
        preview, driver.cancelled, tmp_path, "recovery", None, on_observation=driver.accept_camera_observation
    )
    await camera.capture("head_cam")
    # Capturing alone is insufficient: the model has not received the image yet.
    with pytest.raises(RuntimeError, match="head_cam"):
        driver.navigate_relative(-0.1)
    ctx = SimpleNamespace(context=SimpleNamespace(add_messages=AsyncMock()), request_force_finish=Mock())
    await camera.before_model_call(ctx)
    assert camera.frames[0]["injected"]
    preview.navigate_relative.return_value = {"ok": True, "settled": True}
    assert driver.navigate_relative(-0.1)["ok"]
    assert not driver.cancelled.is_set()


def test_old_or_non_head_observation_does_not_unlock_recovery():
    driver, preview = make_driver({"ok": False, "settled": True, "reason": "motion_timeout"})
    old = time.monotonic()
    driver.navigate_relative(0.25)
    driver.accept_camera_observation("head_cam", old)
    driver.accept_camera_observation("observer", time.monotonic())
    with pytest.raises(RuntimeError, match="head_cam"):
        driver.navigate_relative(0.1)
    assert preview.navigate_relative.call_count == 1


@pytest.mark.parametrize(
    "result",
    [
        {"ok": False, "settled": False, "reason": "motion_timeout"},
        {"ok": False, "reason": "motion_timeout"},
        {"ok": False, "settled": True, "reason": "cancelled_or_lease_expired"},
        {"ok": False, "settled": True, "reason": "unknown"},
    ],
)
def test_unconfirmed_stop_or_other_failure_cancels(result):
    driver, preview = make_driver(result)
    driver.navigate_relative(0.25)
    assert driver.cancelled.is_set()
    with pytest.raises(RuntimeError, match="取消"):
        driver.navigate_relative(0.1)
    assert preview.navigate_relative.call_count == 1


def test_user_cancel_cannot_be_cleared_by_stopped_timeout():
    driver, preview = make_driver({"ok": False, "settled": True, "reason": "motion_timeout"})

    def cancel_during_motion(*args, **kwargs):
        driver.cancelled.set()
        return {"ok": False, "settled": True, "reason": "motion_timeout"}

    preview.navigate_relative.side_effect = cancel_during_motion
    result = driver.navigate_relative(0.25)
    assert driver.cancelled.is_set()
    assert not result.get("recoverable")
    assert driver.motion_abort is None


@pytest.mark.parametrize("settled", [True, False])
def test_unstable_turn_keeps_specific_abort_reason_and_blocks_sprint(settled):
    driver, preview = make_driver({"ok": False, "settled": settled, "reason": "recovery_required"})
    preview.policy_action = Mock()
    feedback = driver.navigate_relative(0, dyaw_rad=3.14)
    assert feedback["reason"] == "recovery_required"
    assert driver.motion_abort == (
        "转身时检测到机器人姿态不稳，需要恢复站姿，本轮已中止。"
        + ("机器人已停稳。" if settled else "尚未确认机器人停稳。")
    )
    with pytest.raises(RuntimeError, match="取消"):
        driver.policy_action("sprint_2m")
    preview.policy_action.assert_not_called()


@pytest.mark.parametrize("error", [TimeoutError("unknown stop"), RuntimeError("ownership lost")])
def test_unknown_outcome_exception_prevents_retries(error, caplog):
    driver, preview = make_driver({})
    preview.navigate_relative.side_effect = error
    with pytest.raises(type(error)):
        driver.navigate_relative(0.25)
    assert driver.cancelled.is_set()
    assert "genesis.motion.failed" in caplog.text
    assert type(error).__name__ in caplog.text
    assert str(error) not in caplog.text


async def test_failed_image_delivery_keeps_recovery_locked(tmp_path):
    driver, preview = make_driver({"ok": False, "settled": True, "reason": "motion_timeout"})
    driver.navigate_relative(0.25)
    preview.capture_image = Mock(
        side_effect=lambda name, **kw: {
            "camera_name": name,
            "captured_at": time.monotonic(),
            "jpeg": b"head-pixels",
        }
    )
    camera = CameraObservation(
        preview, driver.cancelled, tmp_path, "failed", None, on_observation=driver.accept_camera_observation
    )
    await camera.capture("head_cam")
    ctx = SimpleNamespace(
        context=SimpleNamespace(add_messages=AsyncMock(side_effect=RuntimeError())), request_force_finish=Mock()
    )
    await camera.before_model_call(ctx)
    with pytest.raises(RuntimeError, match="head_cam"):
        driver.navigate_relative(0.1)
    assert preview.navigate_relative.call_count == 1


@pytest.mark.parametrize("turn_unstable", [False, True])
def test_agent_tool_loop_handles_recoverable_timeout_and_unstable_turn(tmp_path, turn_unstable):
    """A local model fixture drives the real Agent/SDK, not direct driver calls."""
    _, preview = make_driver({})
    preview.navigate_relative.side_effect = [
        {
            "ok": False,
            "settled": True,
            "reason": "recovery_required" if turn_unstable else "motion_timeout",
            "before": "PRIVATE_BEFORE",
            "target_world": "PRIVATE_TARGET",
        },
        {"ok": True, "settled": True, "reason": "reached", "after": "PRIVATE_AFTER", "position_error_m": 123.456789},
    ]
    preview.release_motion = Mock()
    preview.motion_state = lambda owner: {
        **preview.status(),
        "measured_at": time.monotonic(),
        "base_observation": {"position_m": [123.456789, 987.654321, 0]},
        "scene_contacts": {"object": "PRIVATE_CONTACT"},
        "steps": 1,
        "sim_time": 1,
    }
    preview.capture_image = Mock(
        side_effect=lambda name, **kw: {
            "camera_name": name,
            "captured_at": time.monotonic(),
            "jpeg": b"new-head-image",
            "camera": {"T_world_camera": "PRIVATE_EXTRINSICS"},
            "scene_instance_id": "PRIVATE_ROOM",
        }
    )
    requests = []

    def respond(_path, request):
        requests.append(request)
        count = sum(m["role"] == "tool" for m in request["messages"])
        sequence = [
            ("rotate_base", {"dyaw_rad": 3.14}) if turn_unstable else ("navigate_relative", {"dx_m": 0.25}),
            ("capture_camera", {"camera_name": "head_cam"}),
            ("navigate_relative", {"dx_m": -0.1, "dy_m": 0.1}),
        ]
        if count < len(sequence):
            return tool_call(f"step-{count}", *sequence[count])
        return {"role": "assistant", "content": "已重新观察并调整移动，尚未宣称到达。"}

    with model_server("test", respond) as api_base:
        result = run_agent_query(
            preview,
            ModelSpec(api_base=api_base, model_name="test"),
            "转身后跑四米" if turn_unstable else "靠近目标；超时停车后重新看图，调整路线继续。",
            output_dir=tmp_path,
            history=[
                {"role": "assistant", "content": "PRIVATE_LEGACY_STATE"},
                {"role": "user", "content": "SAFE_VISUAL_GOAL", "observation_policy": OBSERVATION_POLICY},
            ],
        )
    if turn_unstable:
        assert result["execution_status"] == "cancelled" and result["control_released"]
        assert result["reply"] == result["motion_abort"]
        assert "转身时检测到机器人姿态不稳" in result["reply"] and "机器人已停稳" in result["reply"]
        assert "PRIVATE_" not in result["reply"]
        assert sum(bool(request.get("tools")) for request in requests) == 1
        preview.navigate_relative.assert_called_once()
        preview.release_motion.assert_called_once()
        return
    assert result["execution_status"] == "completed"
    assert len(result["actions"]) == 2
    assert result["actions"][0]["recoverable"] and result["actions"][1]["ok"]
    assert result["frames"][0]["injected"]
    assert preview.navigate_relative.call_args_list[1].args[1:] == (-0.1, 0.1, 0.0)
    assert any(
        isinstance(m.get("content"), list) and any(c.get("type") == "image_url" for c in m["content"])
        for r in requests[2:]
        for m in r["messages"]
    )
    wire = json.dumps(requests)
    for forbidden in (
        "PRIVATE_",
        "position_m",
        "target_world",
        "position_error_m",
        "scene_contacts",
        "123.456789",
        "T_world_camera",
        "scene_instance_id",
    ):
        assert forbidden not in wire
    assert "SAFE_VISUAL_GOAL" in wire
    assert {t["function"]["name"] for t in next(r["tools"] for r in requests if r.get("tools"))} == {
        "navigate_relative",
        "rotate_base",
        "capture_camera",
    }
    assert result["actions"][0]["target_world"] == "PRIVATE_TARGET"
    assert result["before"]["position_m"][0] == 123.456789
    preview.release_motion.assert_called_once()


@pytest.mark.parametrize(
    "result",
    [
        {"ok": True, "settled": True, "reason": "reached", "after": "PRIVATE_WORLD_POSE"},
        {"ok": False, "settled": True, "reason": "PRIVATE_MESH_COLLISION"},
    ],
)
def test_motion_outcome_allowlist_does_not_forward_private_fields(result):
    driver, _ = make_driver(result)
    feedback = driver.navigate_relative(0.1)
    assert "PRIVATE_" not in json.dumps(feedback)
    assert driver.results[0] == {**result, **({"recoverable": False} if not result["ok"] else {})}
