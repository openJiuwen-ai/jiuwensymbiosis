"""Chat state, action-mode ownership, and camera-only model requests."""

import asyncio
import base64
import errno
import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.simulators.common import vision
from jiuwensymbiosis.simulators.common.chat import AgentIdleTimeout, ChatError, SimulationChat, state_snapshot
from tests.helpers import genesis_ready_state as ready
from tests.model_server import model_server


def test_snapshot_has_units_and_freshness_but_no_logs_or_session_secrets():
    raw = ready()
    snapshot = state_snapshot(raw)
    assert snapshot["fresh"] and snapshot["sample_age_s"] < 1
    assert snapshot["coordinate_frame"] == "world; metres; Z-up"
    assert snapshot["robot_actions_available"] is False
    assert not {"log_path", "message", "session_id", "measured_at"} & snapshot.keys()
    raw["object_positions"][0][0] = 9
    assert snapshot["object_positions"] == [[1, 2, 3]]


def test_static_background_is_distinguished_from_empty_dynamic_scene():
    raw = {
        **ready(),
        "object_positions": [],
        "scene": {
            "id": "library://geniesim/background/kitchen/kitchen_1/background",
            "mode": "static_background",
            "collision": False,
            "visible_meshes": 22,
            "source_path": "/private/asset",
            "missing_assets": ["/private/texture"],
        },
    }
    snapshot = state_snapshot(raw)
    assert snapshot["scene"] == {
        "id": "library://geniesim/background/kitchen/kitchen_1/background",
        "mode": "static_background",
        "collision": False,
        "visible_meshes": 22,
    }
    assert snapshot["object_positions"] == []
    assert "scene" not in state_snapshot({**raw, "state": "stopped"})


@pytest.mark.parametrize("state,age", [("ready", 5), ("starting", 0), ("failed", 0), ("stopped", 0)])
def test_old_or_unavailable_measurements_are_not_presented_as_current(state, age):
    snapshot = state_snapshot({**ready(), "state": state, "measured_at": time.monotonic() - age})
    assert not snapshot["fresh"]
    assert "object_positions" not in snapshot and "camera" not in snapshot


async def test_operator_snapshot_is_current_but_model_only_receives_visual_history():
    raw = ready()
    invoke = AsyncMock(return_value=SimpleNamespace(content="收到", tool_calls=[]))
    chat = SimulationChat(lambda: raw, model_factory=lambda _: SimpleNamespace(invoke=invoke))
    spec = ModelSpec()
    await chat.send("第一问", spec)
    raw["steps"] = 24
    await chat.send("第二问", spec)
    messages = invoke.call_args.args[0]
    assert len(messages) == 4
    assert "steps" not in json.dumps(messages)
    assert "object_positions" not in json.dumps(messages)
    assert chat.last_snapshot["steps"] == 24
    assert "第一问" == messages[1]["content"]
    assert "tools" not in invoke.call_args.kwargs
    await chat.send("新模型", replace(spec, model_name="other"))
    assert len(invoke.call_args.args[0]) == 2
    assert "第一问" not in json.dumps(invoke.call_args.args[0], ensure_ascii=False)


async def test_failure_is_safe_and_not_committed_to_history(caplog):
    invoke = AsyncMock(side_effect=RuntimeError("provider echoed private-key"))
    chat = SimulationChat(ready, model_factory=lambda _: SimpleNamespace(invoke=invoke))
    with pytest.raises(ChatError) as exc:
        await chat.send("失败的消息", ModelSpec(api_key="private-key"))
    assert "private-key" not in str(exc.value) + caplog.text
    assert not chat.busy
    invoke.side_effect = None
    invoke.return_value = SimpleNamespace(content="恢复", tool_calls=[])
    await chat.send("重试", ModelSpec(api_key="private-key"))
    assert len(invoke.call_args.args[0]) == 2


async def test_cancel_excludes_concurrent_send_and_keeps_chat_reusable():
    entered = asyncio.Event()

    async def slow(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    invoke = AsyncMock(side_effect=slow)
    chat = SimulationChat(ready, model_factory=lambda _: SimpleNamespace(invoke=invoke))
    task = asyncio.create_task(chat.send("慢请求", ModelSpec()))
    await entered.wait()
    with pytest.raises(ChatError, match="正在生成"):
        await chat.send("重复请求", ModelSpec())
    chat.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not chat.busy
    invoke.side_effect = None
    invoke.return_value = SimpleNamespace(content="新回复", tool_calls=[])
    await chat.send("新请求", ModelSpec())
    assert len(invoke.call_args.args[0]) == 2


async def test_reset_rejects_late_reply_even_if_transport_swallows_cancellation():
    entered = asyncio.Event()

    async def slow(*args, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return SimpleNamespace(content="迟到回复", tool_calls=[])

    chat = SimulationChat(ready, model_factory=lambda _: SimpleNamespace(invoke=slow))
    task = asyncio.create_task(chat.send("旧消息", ModelSpec()))
    await entered.wait()
    chat.reset()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not chat.busy and chat.last_snapshot is None


async def test_timeout_and_tool_request_fail_without_actions():
    async def slow(*args, **kwargs):
        await asyncio.Event().wait()

    chat = SimulationChat(ready, model_factory=lambda _: SimpleNamespace(invoke=slow), timeout=0.01)
    with pytest.raises(ChatError, match="超时"):
        await chat.send("问题", ModelSpec())
    assert not chat.busy
    invoke = AsyncMock(return_value=SimpleNamespace(content="", tool_calls=[{"name": "move"}]))
    chat = SimulationChat(ready, model_factory=lambda _: SimpleNamespace(invoke=invoke))
    with pytest.raises(ChatError, match="未开放"):
        await chat.send("执行动作", ModelSpec())


async def test_history_is_bounded_and_reply_redacts_key():
    invoke = AsyncMock(return_value=SimpleNamespace(content="private-key " + "字" * 16000, tool_calls=[]))
    chat = SimulationChat(ready, model_factory=lambda _: SimpleNamespace(invoke=invoke))
    for _ in range(10):
        reply = await chat.send("问题", ModelSpec(api_key="private-key"))
    assert len(reply) == 16000 and "private-key" not in reply
    messages = invoke.call_args.args[0]
    assert len(messages) <= 14
    assert sum(len(m["content"]) for m in messages[1:-1]) <= 48000


@pytest.mark.parametrize("changes", [{"api_base": "file:///tmp/private"}, {"model_name": ""}, {"api_key": ""}])
def test_incomplete_model_cannot_start(changes):
    with pytest.raises(ChatError):
        SimulationChat(ready).configure(replace(ModelSpec(), **changes))


@pytest.mark.parametrize("with_image", [False, True])
async def test_real_sdk_serializes_state_to_local_openai_compatible_endpoint(with_image, monkeypatch, tmp_path):
    """Exercise build_model and SDK parsing against HTTP, without a paid model/key."""
    requests = []

    def respond(path, request):
        requests.append((path, request))
        return {"role": "assistant", "content": "状态读取链路正常"}

    with model_server("test-model", respond) as api_base:
        from jiuwensymbiosis.simulators.common import vision

        monkeypatch.setattr(vision, "OUTPUT_DIR", tmp_path)
        preview = SimpleNamespace(capture_image=lambda: {"jpeg": b"exact-image-bytes"})
        chat = SimulationChat(ready, timeout=10, preview=preview if with_image else None)
        spec = ModelSpec(api_base=api_base, model_name="test-model")
        if with_image:
            assert (await chat.recognize(spec))["reply"] == "状态读取链路正常"
        else:
            assert await chat.send("当前坐标？", spec) == "状态读取链路正常"
        path, request = requests[0]
        assert path == "/v1/chat/completions"
        assert request["model"] == "test-model"
        if with_image:
            import base64

            parts = request["messages"][-1]["content"]
            assert parts[1]["type"] == "image_url"
            assert base64.b64decode(parts[1]["image_url"]["url"].split(",", 1)[1]) == b"exact-image-bytes"
            assert "object_positions" not in json.dumps(request)
        else:
            assert "object_positions" not in json.dumps(request)
        assert not request.get("tools")


def test_indoor_contact_evidence_is_fresh_and_does_not_enable_readonly_actions():
    raw = {
        **ready(),
        "base_observation": {"position_m": [0, 0, 0.24]},
        "scene": {
            "mode": "robot_mobile",
            "background_id": "library://rooms/home0",
            "collision": True,
            "spawn_support_verified": True,
            "source_path": "/private/room.usda",
        },
        "scene_contacts": {"count": 1, "surfaces": [{"path": "/World/floor", "force_n": 100}]},
    }
    snapshot = state_snapshot(raw)
    assert snapshot["scene"]["spawn_support_verified"]
    assert snapshot["scene_contacts"]["count"] == 1
    assert not snapshot["robot_actions_available"]
    assert "source_path" not in snapshot["scene"]
    assert "scene_contacts" not in state_snapshot({**raw, "measured_at": time.monotonic() - 5})


async def test_legacy_state_grounded_history_is_not_replayed():
    invoke = AsyncMock(return_value=SimpleNamespace(content="收到", tool_calls=[]))
    chat = SimulationChat(ready, model_factory=lambda _: SimpleNamespace(invoke=invoke))
    spec = ModelSpec()
    chat.configure(spec)
    chat._history = [{"role": "assistant", "content": "LEGACY_WORLD_POSE"}]
    await chat.send("看前方", spec)
    assert "LEGACY_WORLD_POSE" not in json.dumps(invoke.call_args.args[0])


def mobile_ready():
    return {**ready(), "base_observation": {"position_m": [0, 0, 0]}}


async def test_action_mode_uses_shared_runner_and_selected_model(monkeypatch):
    runner = Mock(return_value={"reply": "已停稳", "actions": [{"ok": True, "settled": True}]})
    monkeypatch.setattr("jiuwensymbiosis.simulators.common.agent.run_agent_query", runner)
    preview = object()
    direct_model = Mock(side_effect=AssertionError("must use shared agent"))
    chat = SimulationChat(mobile_ready, preview=preview, model_factory=direct_model)
    chat.actions_enabled = True
    model = ModelSpec(model_name="selected-model")
    assert await chat.send("左移 20 厘米", model) == "已停稳"
    assert runner.call_args.args == (preview, model, "左移 20 厘米")
    assert chat.last_execution["actions"][0]["settled"]
    direct_model.assert_not_called()


async def test_cancel_does_not_forget_running_thread_or_allow_second_turn(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    captured = {}

    def run(*args, cancelled, **kwargs):
        captured["cancelled"] = cancelled
        entered.set()
        assert release.wait(5)
        return {"reply": "已取消", "actions": []}

    monkeypatch.setattr("jiuwensymbiosis.simulators.common.agent.run_agent_query", run)
    chat = SimulationChat(mobile_ready, preview=object())
    chat.actions_enabled = True
    task = asyncio.create_task(chat.send("前进", ModelSpec()))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        chat.actions_enabled = False
        with pytest.raises(asyncio.CancelledError):
            await task
        assert captured["cancelled"].is_set() and chat.busy
        with pytest.raises(ChatError, match="等待"):
            chat.actions_enabled = True
        assert not chat.actions_enabled
        with pytest.raises(ChatError, match="正在"):
            chat.configure(ModelSpec())
    finally:
        release.set()
        if chat._action_task:
            await chat._action_task
    assert not chat.busy


async def test_inspection_mode_gives_actionable_error_without_calling_model(monkeypatch):
    runner = Mock()
    monkeypatch.setattr("jiuwensymbiosis.simulators.common.agent.run_agent_query", runner)
    chat = SimulationChat(ready, preview=object())
    chat.actions_enabled = True
    with pytest.raises(ChatError, match="MOZ1 底盘物理"):
        await chat.send("前进", ModelSpec())
    runner.assert_not_called()


async def test_workbench_reports_local_file_limit_when_the_resident_transport_fails(monkeypatch):
    def run(*args, **kwargs):
        raise RuntimeError("仿真连接中断") from OSError(errno.EMFILE, "private path")

    monkeypatch.setattr("jiuwensymbiosis.simulators.common.agent.run_agent_query", run)
    chat = SimulationChat(mobile_ready, preview=object())
    chat.actions_enabled = True
    with pytest.raises(ChatError, match="工作台打开文件数已达上限") as caught:
        await chat.send("前进", ModelSpec())
    assert "private path" not in str(caught.value)
    assert not chat.busy


def test_control_cannot_be_enabled_without_preview():
    chat = SimulationChat(ready)
    with pytest.raises(ChatError, match="控制接口"):
        chat.actions_enabled = True
    assert not chat.actions_enabled


async def test_progress_allows_an_agent_turn_to_run_past_the_idle_window(monkeypatch):
    def run(*args, on_progress, cancelled, **kwargs):
        for tool in ("capture_camera", None, "navigate_relative", None):
            on_progress(tool)
            time.sleep(0.07)
            assert not cancelled.is_set()
        return {"reply": "已完成"}

    monkeypatch.setattr("jiuwensymbiosis.simulators.common.agent.run_agent_query", run)
    chat = SimulationChat(mobile_ready, preview=object(), timeout=0.2)
    assert await chat.send("继续调整位置", ModelSpec()) == "已完成"


async def test_watchdog_allows_a_long_tool_then_expires_on_a_stalled_model(monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def run(*args, on_progress, cancelled, **kwargs):
        on_progress("dance_crab")
        time.sleep(0.25)
        assert not cancelled.is_set()
        on_progress(None)
        entered.set()
        assert cancelled.wait(5)
        assert release.wait(5)
        return {"reply": "已取消", "control_released": True}

    monkeypatch.setattr("jiuwensymbiosis.simulators.common.agent.run_agent_query", run)
    chat = SimulationChat(mobile_ready, preview=object(), timeout=0.18)
    try:
        with pytest.raises(AgentIdleTimeout, match="模型或 Agent"):
            await chat.send("跳舞", ModelSpec())
        assert entered.is_set() and chat.busy
        with pytest.raises(ChatError, match="正在"):
            await chat.send("重复", ModelSpec())
    finally:
        release.set()
        assert (await chat.wait_for_action_exit())["control_released"]
    assert not chat.busy


async def test_stopping_simulation_model_cancels_an_inflight_request(monkeypatch):
    from jiuwensymbiosis.simulators.common.agent import _simulation_model

    entered, cleaned_up = asyncio.Event(), asyncio.Event()
    cancelled = threading.Event()

    async def invoke(**kwargs):
        try:
            entered.set()
            await asyncio.Event().wait()
        finally:
            cleaned_up.set()

    monkeypatch.setattr(
        "jiuwensymbiosis.simulators.common.agent.build_model", lambda *args, **kwargs: SimpleNamespace(invoke=invoke)
    )
    model = _simulation_model(ModelSpec(), cancelled)
    request = asyncio.create_task(model.invoke())
    await asyncio.wait_for(entered.wait(), 1)
    cancelled.set()
    assert (await asyncio.wait_for(request, 1)).content == ""
    assert cleaned_up.is_set()


@pytest.fixture
def capture():
    return {
        "jpeg": b"jpeg-pixels",
        "captured_utc": "2026-10-17T12:00:00+00:00",
        "captured_at": time.monotonic(),
        "scene_instance_id": "private-scene-identity",
        "config_revision": 2,
        "camera_revision": 3,
        "width": 1280,
        "height": 720,
    }


@pytest.fixture
def setup_vision(monkeypatch, tmp_path, capture):
    monkeypatch.setattr(vision, "OUTPUT_DIR", tmp_path)
    invoke = AsyncMock(return_value=SimpleNamespace(content="桌子与椅子", tool_calls=[]))
    preview = SimpleNamespace(capture_image=Mock(return_value=capture))
    chat = SimulationChat(
        lambda: {"object_positions": [[999, 999, 999]], "scene": "private-scene-identity"},
        model_factory=lambda _: SimpleNamespace(invoke=invoke),
        preview=preview,
    )
    return chat, invoke


async def test_image_only_request_even_with_motion_permission(setup_vision, capture, tmp_path):
    chat, invoke = setup_vision
    chat.actions_enabled = True
    result = await chat.recognize(ModelSpec())
    messages = invoke.call_args.args[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "private-scene-identity" not in json.dumps(messages)
    assert "object_positions" not in json.dumps(messages)
    assert "tools" not in invoke.call_args.kwargs
    uri = messages[-1]["content"][1]["image_url"]["url"]
    assert base64.b64decode(uri.split(",", 1)[1]) == capture["jpeg"]
    assert (tmp_path / f"{result['id']}.jpg").read_bytes() == capture["jpeg"]
    assert vision.latest_result()["reply"] == "桌子与椅子"
    assert not chat.busy and not chat._history and chat.last_execution is None


async def test_capture_failure_does_not_call_model(setup_vision, tmp_path):
    chat, invoke = setup_vision
    chat.preview.capture_image.side_effect = RuntimeError("stale")
    with pytest.raises(ChatError, match="采样失败"):
        await chat.recognize(ModelSpec())
    invoke.assert_not_awaited()
    assert not chat.busy and vision.latest_result() is None


async def test_cancel_and_concurrent_request_do_not_publish_late_result(setup_vision):
    chat, invoke = setup_vision
    entered = asyncio.Event()

    async def slow(*args, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return SimpleNamespace(content="late", tool_calls=[])

    invoke.side_effect = slow
    task = asyncio.create_task(chat.recognize(ModelSpec()))
    await entered.wait()
    with pytest.raises(ChatError, match="正在生成"):
        await chat.recognize(ModelSpec())
    chat.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert vision.latest_result() is None and not chat.busy


async def test_credentials_are_not_saved_and_bad_image_digest_is_rejected(setup_vision, tmp_path):
    chat, invoke = setup_vision
    invoke.return_value.content = "credential-secret"
    result = await chat.recognize(ModelSpec(api_key="credential-secret"))
    assert "credential-secret" not in (tmp_path / "latest.json").read_text()
    (tmp_path / f"{result['id']}.jpg").write_bytes(b"different")
    assert vision.latest_result() is None
