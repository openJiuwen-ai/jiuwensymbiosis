"""Workbench maps shared runtime facts to labels and image presentation."""

import asyncio
import logging
import queue
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from jiuwensymbiosis.runtime import Runtime, worker
from jiuwensymbiosis.runtime.events import TaskEventRail
from jiuwensymbiosis_gui.workbench import registry
from jiuwensymbiosis_gui.workbench.run_engine import (
    QueueLogHandler,
    RunEngine,
    default_workspace,
    strip_vision_services,
)
from jiuwensymbiosis_gui.workbench.run_status import outcome_from_result
from tests.mocks.mock_session import make_mock_session


@pytest.fixture(autouse=True)
def temporary_resource_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(tmp_path / "locks"))


@dataclass
class Binding:
    workspace: str
    session: object
    binding_id: str = "binding"
    fingerprint: str = "fingerprint"
    adapter: str = "piper"
    resources: tuple = ("device:fake",)

    def config_data(self):
        return {"agent": {"execution": {"mode": "stepagent"}, "modules": {"tracing": {"enabled": False}}}}

    def build_session(self):
        return self.session

    def without_sidecars(self):
        return self


@pytest.fixture
def running_engine(tmp_path, monkeypatch):
    runtime = Runtime(tmp_path, resource_directory=tmp_path / "locks")
    binding = Binding(str(tmp_path), make_mock_session())

    def prepare(*args, **kwargs):
        runtime._bindings[binding.binding_id] = binding
        return binding

    monkeypatch.setattr(runtime, "prepare_binding", prepare)

    def run(session, query, config, **kwargs):
        rail = next(rail for rail in config.extra_rails if isinstance(rail, TaskEventRail))

        async def steps():
            for tool in ("home", "get_grasp_info_simple", "goto_xyzr", "close_gripper"):
                ctx = SimpleNamespace(
                    inputs=SimpleNamespace(tool_name=tool, tool_args={}, tool_result={"ok": True}), extra={}
                )
                await rail.before_tool_call(ctx)
                await rail.after_tool_call(ctx)

        asyncio.run(steps())
        return {"result_type": "answer", "output": "done"}

    monkeypatch.setattr(worker, "run_robot_task", run)
    engine = RunEngine(registry.get_task("pick_box"), {}, workspace=str(tmp_path), body_key="piper", runtime=runtime)
    engine.start()
    engine.join(3)
    yield engine
    runtime.close()
    runtime.store.close()


def test_runtime_facts_are_rendered_in_order(running_engine):
    events = running_engine.drain()
    steps = [data for kind, data in events if kind == "step_finished"]
    assert [step["tool"] for step in steps] == ["home", "get_grasp_info_simple", "goto_xyzr", "close_gripper"]
    assert all(step["label"] for step in steps)
    finished = [data for kind, data in events if kind == "run_finished"]
    assert finished[0]["ok"]
    assert isinstance(finished[0]["log_tail"], str)
    assert not running_engine.is_running()


def test_two_page_subscriptions_do_not_consume_each_others_events(running_engine):
    other_page = running_engine.subscribe()
    first = running_engine.drain()
    assert other_page.drain() == first
    assert running_engine.drain() == []
    assert other_page.drain() == []


def test_refresh_does_not_retry_a_rejected_submission(tmp_path):
    runtime = Mock()
    runtime.prepare_binding.side_effect = ValueError("invalid config")
    engine = RunEngine(registry.get_task("pick_box"), {}, workspace=str(tmp_path), body_key="piper", runtime=runtime)
    engine.start()
    refreshed = engine.subscribe()
    refreshed.start()
    runtime.prepare_binding.assert_called_once()
    assert refreshed.drain()[0][0] == "run_finished"


@pytest.mark.parametrize("prompt", [None, ""])
def test_prepare_freezes_the_default_query_for_an_unset_or_empty_prompt(tmp_path, prompt):
    runtime = Mock()
    runtime.submit_task.return_value = {"job_id": "job"}
    task = registry.get_task("pick_box")
    config = {} if prompt is None else {"env": {"cfg": {"prompt": prompt}}}
    engine = RunEngine(task, config, workspace=str(tmp_path), body_key="piper", runtime=runtime)
    assert engine.prepare()
    engine._config.set("env.cfg.prompt", "later edit")
    engine.start()
    assert runtime.submit_task.call_args.args[2] == task.default_query
    assert runtime.submit_task.call_args.kwargs == {}


def test_outcome_frozen_per_task_and_revalidated_on_rerun(tmp_path):
    runtime = Mock()
    runtime.submit_task.return_value = {"job_id": "job"}
    task = registry.get_task("pick_box")
    declaration = {"requires": ["payload.held"]}
    engine = RunEngine(task, {}, workspace=tmp_path, body_key="piper", runtime=runtime, outcome=declaration)
    assert engine.prepare()
    declaration["requires"].clear()
    engine.start()
    first = runtime.submit_task.call_args
    assert first.kwargs["outcome"]["requires"] == ["payload.held"]
    first.kwargs["outcome"]["requires"].clear()

    rerun = engine.rerun_with({"env": {"cfg": {"prompt": "edited"}}}, config_source=engine.config_source)
    rerun.start()
    second = runtime.submit_task.call_args
    assert second.args[1] != first.args[1] and second.args[2] == "edited"
    assert second.kwargs["outcome"]["requires"] == ["payload.held"]
    RunEngine(task, {}, workspace=tmp_path, body_key="piper", runtime=runtime).start()
    assert runtime.submit_task.call_args.kwargs == {}


def test_invalid_goal_precedes_binding_and_submission(tmp_path):
    runtime = Mock()
    engine = RunEngine(
        registry.get_task("pick_box"),
        {},
        workspace=tmp_path,
        body_key="piper",
        runtime=runtime,
        outcome={"sequence_ok": True},
    )
    assert not engine.prepare()
    engine.start()
    [(kind, failure)] = engine.drain()
    assert kind == "run_finished" and not failure["ok"] and failure["error"]
    runtime.check_new_task.assert_not_called()
    runtime.prepare_binding.assert_not_called()
    runtime.submit_task.assert_not_called()


def test_preparation_rejects_a_task_without_a_query_or_valid_default(tmp_path):
    runtime = Mock()
    engine = RunEngine(
        SimpleNamespace(default_query=" "), {}, workspace=str(tmp_path), body_key="piper", runtime=runtime
    )
    assert not engine.prepare()
    engine.start()
    assert "任务指令" in engine.drain()[0][1]["error"]
    runtime.submit_task.assert_not_called()


def test_preview_is_encoded_only_in_workbench(running_engine):
    events = running_engine.drain()
    frames = [data for kind, data in events if kind == "frame"]
    assert frames
    assert all(uri.startswith("data:image/jpeg;base64,") for uri in frames)


def test_step_frame_reference_is_rendered(running_engine):
    engine = running_engine
    ref = engine._runtime.artifacts.frame(engine.job_id, np.zeros((4, 4, 3), dtype=np.uint8), slot="1")
    engine._runtime.store.append_event(engine.job_id, "step_frame", {"index": 1, "artifact": ref})
    frame = [data for kind, data in engine.drain() if kind == "step_frame"][0]
    assert frame["index"] == 1
    assert frame["uri"].startswith("data:image/jpeg;base64,")


def test_rerun_with_keeps_body_and_task_but_takes_the_given_config(tmp_path):
    task = registry.get_task("pick_box")
    config = {"env": {"cfg": {"prompt": "把黑盒放到白盒上"}}, "agent": {"execution": {"stepagent": {"mode": "tool"}}}}
    engine = RunEngine(task, config, workspace=str(tmp_path), body_key="piper")

    edited = {"env": {"cfg": {"prompt": "改过的指令"}}, "agent": {"execution": {"stepagent": {"mode": "tool"}}}}
    twin = engine.rerun_with(edited, config_source=engine.config_source)

    assert twin is not engine
    assert twin._task is task and twin._workspace == str(tmp_path)
    assert twin._body_key == "piper"
    # 重跑用的是传进来的配置,不是引擎开跑时那份快照。
    assert twin._config.get("env.cfg.prompt") == "改过的指令"
    assert engine._config.get("env.cfg.prompt") == "把黑盒放到白盒上"
    twin._config.set("env.cfg.prompt", "又改了")  # 深拷贝:动新引擎不回写调用方的 dict
    assert edited["env"]["cfg"]["prompt"] == "改过的指令"


def test_engine_exposes_the_body_and_task_it_ran(tmp_path):
    task = registry.get_task("pick_box")
    engine = RunEngine(task, {}, workspace=str(tmp_path), body_key="piper")
    assert engine.body_key == "piper"
    assert engine.task_key == task.key


def test_drain_is_empty_before_start(tmp_path):
    engine = RunEngine(registry.get_task("pick_box"), {}, workspace=str(tmp_path), body_key="piper")
    assert engine.drain() == []
    assert engine.is_running() is False


def test_strip_vision_services_removes_detector_and_camera():
    cfg = {
        "api_servers": [{"_target_": "x.grounding_dino_sam2_server.main"}],
        "env": {"cfg": {"low_level": {"camera_serial": "123", "port": "/dev/ttyUSB0"}}},
    }
    out = strip_vision_services(cfg)
    assert "api_servers" not in out  # 检测器 sidecar 不再 spawn
    assert out["env"]["cfg"]["low_level"]["camera_serial"] is None
    assert out["env"]["cfg"]["low_level"]["port"] == "/dev/ttyUSB0"  # 非视觉字段保留
    assert "api_servers" in cfg  # 深拷贝:原配置不动


def test_strip_vision_overrides_remote_and_nested_legacy_detector():
    cfg = {
        "detector": {"mode": "remote", "endpoint": {"url": "https://inference.invalid"}},
        "env": {"cfg": {"api_servers": [{"_target_": "x.grounding_dino"}]}},
    }
    out = strip_vision_services(cfg)
    assert out["detector"] == {"mode": "disabled"}
    assert "api_servers" not in out["env"]["cfg"]
    assert cfg["detector"]["mode"] == "remote"


def test_disable_vision_strips_real_session_config(tmp_path):
    task = registry.get_task("pick_banana")
    config = {
        "gui": {"disable_vision": True},
        "api_servers": [{"_target_": "x.grounding_dino_sam2_server.main"}],
        "env": {"cfg": {"low_level": {"camera_serial": "123"}, "prompt": "抓香蕉"}},
    }
    engine = RunEngine(task, config, workspace=str(tmp_path), body_key="so101")
    real = engine._real_session_config()
    assert "api_servers" not in real
    assert real["env"]["cfg"]["low_level"]["camera_serial"] is None


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("disabled", [False, True])
def test_vision_switch_controls_the_bound_camera_despite_an_environment_override(
    tmp_path, monkeypatch, nested, disabled
):
    from jiuwensymbiosis.runtime import prepare_binding

    monkeypatch.setenv("CAMERA_SERIAL", "from-env")
    low_level = {"can_port": "isolated", "camera_serial": "from-file"}
    config = {"env": {"cfg": {"low_level": low_level}}} if nested else dict(low_level)
    config["gui"] = {"disable_vision": disabled}
    engine = RunEngine(registry.get_task("pick_box"), config, workspace=str(tmp_path), body_key="piper")
    binding = prepare_binding(engine.config_source, config_snapshot=engine._real_session_config(), workspace=tmp_path)
    assert ("camera:from-env" in binding.resources) is not disabled
    assert binding.build_session().env.cfg.camera_serial == (None if disabled else "from-env")
    assert low_level["camera_serial"] == "from-file"


def test_packaged_piper_config_allows_a_camera_environment_override(tmp_path, monkeypatch):
    from jiuwensymbiosis.runtime import prepare_binding

    monkeypatch.setenv("CAMERA_SERIAL", "from-env")
    monkeypatch.setattr(registry, "_source_configs_dir", lambda: None)
    monkeypatch.setattr(registry, "user_data_dir", lambda: tmp_path / "gui")
    binding = prepare_binding(registry.get_body("piper").config_path(), workspace=tmp_path)
    assert "camera:from-env" in binding.resources


def test_disable_vision_removes_the_so101_grouped_serial_alias():
    from jiuwensymbiosis.adapters.so101.config import ARM_JOINT_ORDER, So101Config

    cfg = {
        "port": "/dev/no-device",
        "home_use_init_pose": True,
        "joint_limits": dict.fromkeys(ARM_JOINT_ORDER, (-90.0, 90.0)),
        "camera": {"serial": "grouped", "fps": 15},
    }
    assert So101Config.from_dict(cfg).camera_serial == "grouped"
    hardware = So101Config.from_dict(strip_vision_services(cfg))
    assert hardware.camera_serial is None and hardware.camera_fps == 15


def test_default_workspace_under_home():
    assert default_workspace().endswith("gui_workspace")


def test_expired_event_cursor_restores_final_result_from_snapshot(running_engine, monkeypatch):
    runtime = running_engine._runtime
    final = runtime.get_job(running_engine.job_id)
    monkeypatch.setattr(runtime, "read_events", lambda *a, **kw: {"events": [], "gap": True, "next_seq": 10001})
    events = running_engine.drain()
    assert ("run_finished", final["result"]) in events
    assert any(kind == "log" and "保留窗口" in data["msg"] for kind, data in events)


@pytest.mark.parametrize("retained_finish", [False, True])
def test_expired_cursor_drains_remaining_pages_before_finishing(running_engine, monkeypatch, retained_finish):
    runtime = running_engine._runtime
    result = runtime.get_job(running_engine.job_id)["result"]
    logs = [{"kind": "log", "data": {"msg": str(i)}} for i in range(500)]
    safety = {"kind": "safety_event", "data": {"reason": "limit"}}
    tail = [safety]
    if retained_finish:
        tail.append({"kind": "run_finished", "data": result})
    read = Mock(
        side_effect=[
            {"gap": True, "next_seq": 600, "events": logs},
            {"gap": False, "next_seq": 600 + len(tail), "events": tail},
        ]
    )
    monkeypatch.setattr(runtime, "read_events", read)

    first = running_engine.drain()
    assert first[1:] == [("log", log["data"]) for log in logs]
    assert running_engine.drain() == [("safety_event", safety["data"]), ("run_finished", result)]
    read.assert_called_with(running_engine.job_id, 600, limit=500)
    assert running_engine.drain() == []
    assert read.call_count == 2


def test_outcome_event_and_snapshot_agree(running_engine, monkeypatch):
    reason = "结束时夹爪为空"
    check = {
        "check": "requires.payload.held",
        "status": "failed",
        "source": "device_observation",
        "expected": True,
        "actual": False,
        "code": "condition_unmet",
        "reason": reason,
    }
    task_outcome = {
        "run_id": "run",
        "environment": "mock",
        "execution_ok": True,
        "status": "failed",
        "task_success": False,
        "checks": [check],
    }
    wrapped = {
        "ok": True,
        "outcome_requested": True,
        "log_tail": "diagnostics",
        "result": {"ok": True, "steps_done": 1, "steps": [{"ok": True}], "outcome": task_outcome},
    }
    runtime = running_engine._runtime
    snapshot = {"cleanup": {"released": True}, "phase": "incomplete", "result": wrapped}
    monkeypatch.setattr(runtime, "get_job", lambda job_id: snapshot)
    event = {"kind": "run_finished", "data": wrapped}
    for gap, events in [(False, [event]), (True, []), (True, [event])]:
        page = running_engine.subscribe()
        batch = {"gap": gap, "next_seq": 17, "events": events}
        monkeypatch.setattr(runtime, "read_events", Mock(return_value=batch))
        [(kind, data)] = [(k, d) for k, d in page.drain() if k == "run_finished"]
        assert kind == "run_finished" and data == wrapped
        shown = outcome_from_result(data)
        assert shown.status == "未完成" and not shown.is_failure
        assert reason in shown.narration and reason in shown.detail
        # The retained event may arrive after a snapshot already supplied this result.
        batch.update(gap=False, events=[event])
        assert page.drain() == []
        assert ("run_finished", wrapped) in page.subscribe().drain()


def test_blocked_snapshot_defers_completion_until_release(running_engine, monkeypatch):
    runtime = running_engine._runtime
    wrapped = {"ok": True, "outcome_requested": True, "result": {"result_type": "stopped", "output": "cancelled"}}
    snapshot = {"cleanup": {"released": False}, "phase": "blocked", "result": wrapped}
    monkeypatch.setattr(runtime, "get_job", lambda job_id: snapshot)
    batch = {"gap": True, "events": [], "next_seq": 51}
    monkeypatch.setattr(runtime, "read_events", Mock(return_value=batch))
    items = running_engine.drain()
    assert all(k != "run_finished" for k, _ in items)
    assert any(k == "narration" and "收尾" in v for k, v in items)
    snapshot.update(cleanup={"released": True}, phase="cancelled")
    batch.update(gap=False, events=[{"kind": "run_finished", "data": wrapped}])
    assert running_engine.drain() == [("run_finished", wrapped)]
    assert "用户已停止" in outcome_from_result(wrapped).narration


def test_queue_log_handler_enqueues_and_keeps_tail():
    events: queue.Queue = queue.Queue()
    handler = QueueLogHandler(events)
    record = logging.LogRecord("jiuwensymbiosis", logging.WARNING, __file__, 1, "视觉检测未就绪", None, None)
    handler.emit(record)
    tag, payload = events.get_nowait()
    assert tag == "log"
    assert payload["level"] == "WARNING"
    assert "视觉检测未就绪" in payload["msg"]
    assert "视觉检测未就绪" in handler.log_tail()


def test_applied_model_reaches_frozen_binding_and_is_redacted(tmp_path):
    from jiuwensymbiosis.agent.config import ModelSpec
    from jiuwensymbiosis.runtime import prepare_binding

    source = tmp_path / "config.yaml"
    source.write_text("adapter: piper\ncan_port: isolated-test\n", encoding="utf-8")
    config = {"adapter": "piper", "can_port": "isolated-test"}
    spec = ModelSpec(api_base="https://test.example/v1", api_key="runtime-test-secret", max_tokens=321)
    engine = RunEngine(
        registry.get_task("pick_box"),
        config,
        workspace=str(tmp_path),
        body_key="piper",
        config_source=source,
        model_spec=spec,
    )
    spec.api_key = "later-change"
    snapshot = engine._real_session_config()
    binding = prepare_binding(source, config_snapshot=snapshot, include_sidecars=False)
    agent = worker.build_agent_config(binding, {})
    assert agent.model_spec.api_key == "runtime-test-secret"
    assert agent.model_spec.max_tokens == 321
    assert worker.Sanitizer(binding.config_data())("failure: runtime-test-secret") == "failure: [redacted]"
    snapshot["model"]["api_key"] = "snapshot-change"
    assert worker.build_agent_config(binding, {}).model_spec.api_key == "runtime-test-secret"
    assert "model" not in config
    assert "secret" not in source.read_text()
    assert "secret" not in engine._config.to_yaml()


def test_a_return_is_refused_before_it_takes_the_hardware_when_its_run_cannot_give_it(running_engine, tmp_path):
    """The layout asks before the conversation yields; the start refuses the same way, with the same words."""
    never_ran = RunEngine(registry.get_task("pick_box"), {}, workspace=str(tmp_path), body_key="piper")
    assert "没有开始" in never_ran.return_refusal([0.0] * 6)

    refusal = running_engine.return_refusal([9.9] * 6)  # not the pose the run started from
    assert "对不上" in refusal
    with pytest.raises(ValueError, match=refusal):
        running_engine.start_return_to([9.9] * 6)
