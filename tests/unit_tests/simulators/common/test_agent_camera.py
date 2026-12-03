"""Camera delivery to the shared Agent and freshness of RGB-D observations."""

import asyncio
import base64
import copy
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.perception.frame import CameraFrame
from jiuwensymbiosis.simulators.common.agent import SimulationEnv, make_session, run_agent_query
from jiuwensymbiosis.simulators.common.agent_camera import CameraObservation
from jiuwensymbiosis.simulators.common.chat import SimulationChat
from jiuwensymbiosis.tools.builder import list_tool_meta
from tests.model_server import model_server, tool_call


@pytest.fixture
def preview():
    state = {
        "state": "ready",
        "scene": {"instance_id": "PRIVATE_SCENE_42", "id": "PRIVATE_ASSET_HOME"},
        "config_revision": 1,
        "cameras": [{"name": "head_cam"}, {"name": "left_gripper_cam"}],
    }

    def capture(name, **kwargs):
        return {
            "jpeg": b"exact-camera-jpeg",
            "camera_name": name,
            "captured_at": time.monotonic(),
            "captured_utc": "2026-10-19T00:00:00Z",
            "scene_instance_id": "PRIVATE_SCENE_42",
            "config_revision": 1,
            "step": 120,
            "width": 640,
            "height": 480,
            "camera": {"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "T_world_camera": "PRIVATE_EXTRINSICS"},
        }

    return SimpleNamespace(
        status=lambda: {**state, "measured_at": time.monotonic()},
        state=state,
        capture_image=Mock(side_effect=capture),
        acquire_motion=Mock(),
        release_motion=Mock(),
    )


def test_readonly_session_has_no_base_capability_or_motion_lease(preview):
    with make_session(preview, actions_enabled=False) as session:
        assert not session.api.capabilities
        assert {m["name"] for m in list_tool_meta(session.api, env=session.env)} == {"home"}
        assert session.env.get_observation().extra == {}
    preview.acquire_motion.assert_not_called()
    preview.release_motion.assert_not_called()


@pytest.mark.parametrize("backend", ["gdino", "gdino_sam2"])
def test_perception_session_checks_actual_backend_and_closes_client(preview, monkeypatch, backend):
    from jiuwensymbiosis.errors import InferenceServiceError
    from jiuwensymbiosis.perception.config import DetectorConfig
    from jiuwensymbiosis.perception.detector_client import create_detector_client
    from jiuwensymbiosis.utils.service_http import HttpEndpointConfig

    cfg = DetectorConfig(mode="remote", endpoint=HttpEndpointConfig(url="http://vision.test"))
    client = create_detector_client(cfg, required_backend="gdino_sam2")
    monkeypatch.setattr(client, "readiness", lambda: {"backend": backend})
    monkeypatch.setattr("jiuwensymbiosis.perception.detector_client.create_detector_client", lambda _, **kwargs: client)
    session = make_session(preview, actions_enabled=False, observation_mode="perception", detector_config=cfg)
    if backend == "gdino":
        with pytest.raises(InferenceServiceError, match="gdino_sam2"):
            session.connect()
    else:
        with session:
            names = {m["name"] for m in list_tool_meta(session.api, env=session.env)}
            assert "locate_target" in names and "approach_target" not in names
            assert not any(name.startswith("sim_") for name in names)
    assert client._http.closed
    assert session.cleanup_report().released
    preview.acquire_motion.assert_not_called()


@pytest.mark.parametrize("changed", [{"camera_name": "observer"}, {"captured_at": 0}])
async def test_mismatched_or_stale_frame_is_not_saved(preview, tmp_path, changed):
    original = preview.capture_image.side_effect
    preview.capture_image.side_effect = lambda name, **kwargs: {**original(name), **changed}
    camera = CameraObservation(preview, threading.Event(), tmp_path, "run", Mock())
    with pytest.raises(RuntimeError, match="不匹配或已过期"):
        await camera.capture("head_cam")
    assert not camera.frames and not camera.pending and not list(tmp_path.iterdir())


async def test_exact_pixels_staged_until_tool_reply_and_bounded(preview, tmp_path):
    shown = Mock()
    camera = CameraObservation(preview, threading.Event(), tmp_path, "run", shown)
    ctx = SimpleNamespace(context=SimpleNamespace(add_messages=AsyncMock()), request_force_finish=Mock())
    result = await camera.capture("head_cam")
    assert set(result) == {"camera_name", "id", "image_sha256", "image_delivery"}
    shown.assert_not_called()
    ctx.context.add_messages.assert_not_awaited()
    await camera.before_model_call(ctx)
    message = ctx.context.add_messages.call_args.args[0]
    url = message.content[1]["image_url"]["url"]
    assert base64.b64decode(url.split(",", 1)[1]) == b"exact-camera-jpeg"
    assert shown.call_args.args[0]["image_url"] == url
    assert camera.frames[0]["injected"]
    assert (tmp_path / "run-1.jpg").read_bytes() == b"exact-camera-jpeg"
    for _ in range(6):
        camera.record_capture(preview.capture_image.side_effect("head_cam"), replace_pending=True)
    for _ in range(3):
        assert "error" not in await camera.capture("head_cam")
    assert "error" in await camera.capture("head_cam")
    assert preview.capture_image.call_count == 4


@pytest.mark.parametrize("change", ["cancel", "scene", "revision", "stopped"])
async def test_late_images_are_not_delivered_after_invalidation(preview, tmp_path, change):
    cancelled, shown = threading.Event(), Mock()
    camera = CameraObservation(preview, cancelled, tmp_path, "run", shown)
    await camera.capture("head_cam")
    if change == "cancel":
        cancelled.set()
    elif change == "scene":
        preview.state["scene"] = {"instance_id": "another"}
    elif change == "revision":
        preview.state["config_revision"] += 1
    else:
        preview.state["state"] = "stopped"
    ctx = SimpleNamespace(context=SimpleNamespace(add_messages=AsyncMock()), request_force_finish=Mock())
    await camera.before_model_call(ctx)
    ctx.context.add_messages.assert_not_awaited()
    shown.assert_not_called()
    ctx.request_force_finish.assert_called_once()
    assert not camera.pending


async def test_failed_delivery_stops_instead_of_claiming_vision(preview, tmp_path):
    shown = Mock()
    camera = CameraObservation(preview, threading.Event(), tmp_path, "run", shown)
    with pytest.raises(ValueError):
        await camera.capture("not-a-camera")
    preview.capture_image.assert_not_called()
    await camera.capture("head_cam")
    ctx = SimpleNamespace(
        context=SimpleNamespace(add_messages=AsyncMock(side_effect=RuntimeError())), request_force_finish=Mock()
    )
    await camera.before_model_call(ctx)
    assert camera.error and not camera.frames[0]["injected"]
    shown.assert_not_called()
    ctx.request_force_finish.assert_called_once()


async def test_internal_rgbd_frames_retain_evidence_and_deliver_only_latest_exact_rgb(preview, tmp_path):
    import io

    import numpy as np
    from PIL import Image

    shown = Mock()
    camera = CameraObservation(preview, threading.Event(), tmp_path, "run", shown)
    for index in range(2):
        raw = preview.capture_image("head_cam")
        rgb = np.full((8, 10, 3), 80 + 20 * index, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=95)
        raw.update(id=f"sensor-{index}", rgb=rgb, depth_m=np.ones((8, 10), np.float32), jpeg=buf.getvalue())
        raw["camera"]["T_base_camera_mm"] = np.eye(4).tolist()
        camera.record_capture(raw, replace_pending=True)
    mask = np.zeros((8, 10), bool)
    mask[2:6, 3:8] = True
    camera.record_detection("sensor-1", "chair", rgb, {"mask": mask, "box": [3, 2, 8, 6], "score": 0.9, "label": "bed"})
    assert len(camera.frames) == 2 and len(camera.pending) == 1
    assert (tmp_path / "run-1-rgbd.npz").exists() and (tmp_path / "run-2-mask.png").exists()
    with np.load(tmp_path / "run-2-rgbd.npz") as saved:
        np.testing.assert_array_equal(saved["rgb"], rgb)
    ctx = SimpleNamespace(context=SimpleNamespace(add_messages=AsyncMock()), request_force_finish=Mock())
    await camera.before_model_call(ctx)
    message = ctx.context.add_messages.call_args.args[0]
    url = message.content[1]["image_url"]["url"]
    assert base64.b64decode(url.split(",", 1)[1]) == raw["jpeg"]
    delivered = shown.call_args.args[0]
    assert delivered["image_url"] == url
    assert delivered["detection_image_url"] != url and delivered["sensor_frame_id"] == "sensor-1"
    assert message.content[3]["image_url"]["url"] == delivered["detection_image_url"]
    assert "高亮区域" in message.content[2]["text"]
    assert '"bed"' in message.content[2]["text"]
    assert camera.frames[1]["detection"]["label"] == "bed"
    assert not camera.frames[0]["injected"] and camera.frames[1]["injected"]
    assert "PRIVATE_EXTRINSICS" not in str(message)


async def test_readonly_chat_reuses_agent_and_discards_late_ui_callback(monkeypatch, preview):
    captured, shown = {}, Mock()

    def run(*args, **kwargs):
        captured.update(kwargs)
        kwargs["on_frame"]({"id": "first"})
        return {"reply": "看到了图片", "frames": [{"id": "first"}]}

    monkeypatch.setattr("jiuwensymbiosis.simulators.common.agent.run_agent_query", run)
    chat = SimulationChat(preview.status, preview=preview)
    assert await chat.send("看看头部画面", ModelSpec(), on_frame=shown) == "看到了图片"
    assert captured["actions_enabled"] is False
    shown.assert_called_once_with({"id": "first"})
    chat.reset()
    captured["on_frame"]({"id": "late"})
    await asyncio.sleep(0)
    assert shown.call_count == 1


@pytest.mark.parametrize(
    ("default_output", "turns"),
    [(False, 4), (True, 1)],
    ids=["explicit-output-repeated", "default-output"],
)
@pytest.mark.timeout(25)
def test_shared_agent_sends_camera_pixels_to_model_without_motion(
    preview, tmp_path, monkeypatch, default_output, turns
):
    """Local HTTP model drives a real tool call, then checks the next wire request."""
    monkeypatch.setenv("JIUWENSYMBIOSIS_SIMULATOR_HOME", str(tmp_path))
    expected_output = tmp_path / "outputs/genesis-agent" if default_output else tmp_path
    requests, tool_requests, shown = [], [], []

    def respond(_path, request):
        requests.append(request)
        # The SDK's concurrent image-support probe must not consume a tool call.
        if not request.get("tools"):
            return {"role": "assistant", "content": "red"}
        tool_requests.append(request)
        if not any(item.get("role") == "tool" for item in request["messages"]):
            return tool_call("capture-1", "capture_camera", {"camera_name": "head_cam"})
        return {"role": "assistant", "content": "已根据头部相机图片回答。"}

    with model_server("camera-test", respond) as api_base:
        run_ids = set()
        for _ in range(turns):
            result = run_agent_query(
                preview,
                ModelSpec(api_base=api_base, model_name="camera-test"),
                "看看头部画面",
                actions_enabled=False,
                output_dir=None if default_output else tmp_path,
                on_frame=shown.append,
            )
            run_id = result["id"]
            assert run_id not in run_ids
            run_ids.add(run_id)
            assert result["execution_status"] == "completed"
            assert (expected_output / f"{run_id}.json").is_file()
            assert not (expected_output / "workspace" / run_id / ".workspace").exists()
    assert len(tool_requests) >= 2
    assert all({t["function"]["name"] for t in request["tools"]} == {"capture_camera"} for request in tool_requests)
    messages = tool_requests[-1]["messages"]
    image_message = next(
        m
        for m in messages
        if isinstance(m.get("content"), list) and any(c.get("type") == "image_url" for c in m["content"])
    )
    image_index = messages.index(image_message)
    assert messages[image_index - 1]["role"] == "tool"
    image = next(c["image_url"]["url"] for c in image_message["content"] if c.get("type") == "image_url")
    assert base64.b64decode(image.split(",", 1)[1]) == b"exact-camera-jpeg"
    wire = json.dumps(requests)
    for forbidden in (
        "PRIVATE_SCENE_42",
        "PRIVATE_ASSET_HOME",
        "PRIVATE_EXTRINSICS",
        "scene_instance_id",
        "config_revision",
        "T_world_camera",
        "object_positions",
    ):
        assert forbidden not in wire
    assert tool_requests[0]["tools"][0]["function"]["parameters"]["properties"]["camera_name"]["enum"] == ["head_cam"]
    assert "PRIVATE_EXTRINSICS" in json.dumps(result["frames"])  # private audit stays available
    assert shown[0]["image_url"] == image
    assert result["frames"][0]["injected"] and not result["actions"]
    assert preview.capture_image.call_count == turns
    preview.acquire_motion.assert_not_called()


@pytest.mark.parametrize("name", ["observer", "left_gripper_cam", "right_gripper_cam"])
async def test_non_head_camera_cannot_be_requested(preview, tmp_path, name):
    camera = CameraObservation(preview, threading.Event(), tmp_path, "run", None)
    with pytest.raises(ValueError, match="仅允许 head_cam"):
        await camera.capture(name)
    preview.capture_image.assert_not_called()


async def test_missing_head_camera_does_not_fall_back(preview, tmp_path):
    preview.state["cameras"] = [{"name": "left_gripper_cam"}]
    camera = CameraObservation(preview, threading.Event(), tmp_path, "run", None)
    with pytest.raises(RuntimeError, match="头部相机不可用"):
        await camera.capture("head_cam")
    preview.capture_image.assert_not_called()


async def test_camera_error_does_not_expose_backend_diagnostics(preview, tmp_path):
    preview.capture_image.side_effect = RuntimeError("PRIVATE_ASSET_HOME at (123, 456)")
    camera = CameraObservation(preview, threading.Event(), tmp_path, "run", None)
    with pytest.raises(RuntimeError, match="^头部相机取图失败，请稍后重新取图。$"):
        await camera.capture("head_cam")


@pytest.mark.parametrize("stage", ["capture", "delivery"])
async def test_failure_diagnostics_are_actionable_without_private_payload(preview, tmp_path, caplog, stage):
    private_payload = "sensitive test payload: not-a-real-image"
    camera = CameraObservation(preview, threading.Event(), tmp_path, "run", None)
    if stage == "capture":
        preview.capture_image.side_effect = TimeoutError(private_payload)
        with pytest.raises(RuntimeError) as raised:
            await camera.capture("head_cam")
        assert private_payload not in str(raised.value)
        code = "genesis.camera.capture_failed"
    else:
        await camera.capture("head_cam")
        ctx = SimpleNamespace(
            context=SimpleNamespace(add_messages=AsyncMock(side_effect=TimeoutError(private_payload))),
            request_force_finish=Mock(),
        )
        await camera.before_model_call(ctx)
        assert camera.error and not camera.pending
        assert not camera.frames[0]["injected"]
        ctx.request_force_finish.assert_called_once()
        code = "genesis.camera.delivery_failed"
    assert code in caplog.text and "TimeoutError" in caplog.text
    assert "sensitive test payload" not in caplog.text and "not-a-real-image" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


async def test_vendor_exception_class_name_cannot_leak_credentials(preview, tmp_path, caplog):
    private_error = type("PRIVATE_API_KEY_and_image_payload", (Exception,), {})
    preview.capture_image.side_effect = private_error("PRIVATE_RAW_BODY")
    camera = CameraObservation(preview, threading.Event(), tmp_path, "run", None)
    with pytest.raises(RuntimeError):
        await camera.capture("head_cam")
    assert "genesis.camera.capture_failed (Exception)" in caplog.text
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize("enabled", [False, True])
def test_perception_requires_detector_before_connect(preview, enabled):
    with pytest.raises(ValueError, match="detector"):
        make_session(preview, actions_enabled=enabled, observation_mode="perception")
    preview.acquire_motion.assert_not_called()


def fixture():
    base = {
        "position_m": [0.0, 0.0, 0.24],
        "body_yaw_rad": 0.0,
        "linear_velocity_m_s": [0.0, 0.0, 0.0],
        "angular_velocity_rad_s": [0.0, 0.0, 0.0],
    }
    state = {
        "state": "ready",
        "measured_at": time.monotonic(),
        "scene": {"instance_id": "a"},
        "config_revision": 1,
        "base_motion": {"id": "stopped-1"},
        "base_observation": copy.deepcopy(base),
    }
    driver = SimpleNamespace(
        actions_enabled=False,
        observation_mode="perception",
        cancelled=threading.Event(),
        preview=SimpleNamespace(status=lambda: state),
    )
    frame = CameraFrame(
        np.zeros((4, 4, 3)),
        frame_id="frame",
        captured_monotonic_s=time.monotonic(),
        metadata={"scene_instance_id": "a", "config_revision": 1, "motion_id": "stopped-1", "base_sample": base},
    )
    return SimulationEnv(driver), frame, state


def test_unchanged_stationary_frame_is_usable():
    env, frame, _ = fixture()
    env.validate_frame(frame)


@pytest.mark.parametrize("change", ["reset", "revision", "age", "state_age", "pose", "speed", "moved_back", "cancel"])
def test_stale_or_intervening_movement_cannot_publish_a_location(change):
    env, frame, state = fixture()
    if change == "reset":
        state["scene"]["instance_id"] = "b"
    elif change == "revision":
        state["config_revision"] += 1
    elif change == "age":
        frame.captured_monotonic_s -= 6
    elif change == "state_age":
        state["measured_at"] -= 3
    elif change == "pose":
        state["base_observation"]["position_m"][0] += 0.02
    elif change == "speed":
        state["base_observation"]["linear_velocity_m_s"][0] = 0.1
    elif change == "moved_back":
        state["base_motion"]["id"] = "stopped-3"
    else:
        env.driver.cancelled.set()
    with pytest.raises(RuntimeError):
        env.validate_frame(frame)


def test_pure_rotation_cannot_bypass_the_shared_target_guard():
    from jiuwensymbiosis.motion.target_approach import TargetApproachTuning

    env, frame, _ = fixture()
    frame.metadata["body_bounds_m"] = [[-0.4, -0.3, -0.24], [0.4, 0.3, 1.9]]
    env._last_frame = frame
    assert env.check_target_step(0.0, 0.2, frame.frame_id, TargetApproachTuning()) == "turn_clearance_unobserved"


@pytest.mark.parametrize("action", ["rotate", "relative_turn", "turn_and_translate", "forward", "backward", "lateral"])
def test_agent_motion_tools_cannot_bypass_unobserved_turn(action):
    from jiuwensymbiosis.simulators.common.agent import SimulationPerceptionMotionApi

    env, frame, _ = fixture()
    frame.metadata["body_bounds_m"] = [[-0.4, -0.3, -0.24], [0.4, 0.3, 1.9]]
    commands = []

    def navigate(*args):
        commands.append(args)
        return {"ok": True, "settled": True, "stop_confirmation": "measured"}

    env.driver.navigate_relative = navigate
    env.grab_calibrated_frame = lambda: frame
    api = SimulationPerceptionMotionApi(env, lambda *a, **kw: [])
    if action == "rotate":
        result = api.rotate_base(0.2)
    elif action in {"forward", "backward", "lateral"}:
        result = api.navigate_relative(-0.25 if action == "backward" else 0.25, 0.2 if action == "lateral" else 0)
    else:
        result = api.navigate_relative(0.25 if action == "turn_and_translate" else 0.0, 0.0, 0.2)
    assert result["reason"] == (
        "clearance_unavailable"
        if action == "forward"
        else "translation_clearance_unobserved"
        if action in {"backward", "lateral"}
        else "turn_clearance_unobserved"
    )
    assert not result["ok"] and not result["motion_executed"]
    assert result["settled"] and result["stop_confirmation"] == "measured"
    assert commands == [(0.0, 0.0, 0.0)]


@pytest.mark.parametrize("turn", [float("nan"), float("inf"), True, 4.0])
def test_invalid_turn_is_rejected_before_stop_or_capture(turn):
    env, _, _ = fixture()
    commands = []
    env.driver.navigate_relative = lambda *a: commands.append(a)
    with pytest.raises(ValueError):
        env.navigate_relative(0.0, 0.0, turn)
    assert not commands
