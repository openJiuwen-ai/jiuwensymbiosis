# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""app_state:配置装载/默认填充/一键修复沉淀(纯逻辑,无 UI 框架)。"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from jiuwensymbiosis_gui.workbench import registry
from jiuwensymbiosis_gui.workbench.app_state import AppState
from jiuwensymbiosis_gui.workbench.config_model import ConfigModel


@pytest.mark.parametrize("config_root", ["configs", "jiuwensymbiosis_gui/workbench/data/configs"])
@pytest.mark.parametrize("body, expected", [("so101", (20.0, 3.0)), ("piper", (10.0, 5.0))])
def test_workbench_preserves_shipped_body_servo_tuning(config_root, body, expected):
    root = Path(__file__).resolve().parents[4]
    state = AppState()
    state.current_config_file = str(root / config_root / "robots" / body / f"{body}.yaml")
    model = state.config_for(body, "pick_box")
    model.validate_agent()
    servo = model.get("agent.execution.fastagent.tracking.servo")
    assert (servo["control_hz"], servo["max_lin_step_mm"]) == expected


def test_config_for_task_preserves_framework_tracing_default():
    state = AppState()
    model = state.config_for("piper", "pick_box")
    assert model.get("agent.modules.tracing.enabled") is None  # 未覆盖框架默认 false
    assert model.get("agent.execution.mode") == "fastagent"  # 默认快速模式


def test_config_for_task_prefills_prompt_from_default_query():
    from jiuwensymbiosis_gui.workbench import registry

    state = AppState()
    model = state.config_for("piper", "pick_box")
    # piper.yaml 任务无关化后不含 prompt → 用任务默认指令预填「配置 → 任务指令」框
    default_query = registry.get_task("pick_box").default_query
    assert default_query and model.get("env.cfg.prompt") == default_query


def test_config_for_task_is_cached():
    state = AppState()
    first = state.config_for("piper", "pick_box")
    assert state.config_for("piper", "pick_box") is first  # 同一实例(带缓存)


def test_non_text_prompt_survives_loading_for_run_preflight(tmp_path):
    source = tmp_path / "task.yaml"
    source.write_text("env:\n  cfg:\n    prompt: false\n", encoding="utf-8")
    state = AppState()
    state.current_config_file = str(source)
    assert state.config_for("piper", "pick_box").get("env.cfg.prompt") is False


@pytest.mark.parametrize("configured_module", ["tracing", "diagnosis"])
def test_task_and_yaml_agent_dependencies_are_validated_after_merging(tmp_path, monkeypatch, configured_module):
    default_module = "diagnosis" if configured_module == "tracing" else "tracing"
    task = replace(registry.get_task("pick_box"), agent_defaults={"modules": {default_module: {"enabled": True}}})
    monkeypatch.setattr(registry, "get_task", lambda _key: task)
    data = {"agent": {"execution": {"mode": "stepagent"}, "modules": {configured_module: {"enabled": True}}}}
    source = tmp_path / "agent.yaml"
    source.write_text(yaml.safe_dump(data), encoding="utf-8")
    state = AppState()
    state.current_config_file = str(source)

    model = state.config_for("piper", "pick_box")
    model.validate_agent()
    assert model.get("agent.modules.tracing.enabled") is True
    assert model.get("agent.modules.diagnosis.enabled") is True
    assert model.get("env.cfg.prompt") == task.default_query
    assert state.config_for("piper", "pick_box") is model
    assert yaml.safe_load(source.read_text(encoding="utf-8")) == data
    assert task.agent_defaults == {"modules": {default_module: {"enabled": True}}}


def test_config_for_uses_selected_config_file(tmp_path):
    alt = tmp_path / "so101.alt.yaml"
    alt.write_text("env:\n  cfg:\n    low_level:\n      port: /dev/ttyACM9\n", encoding="utf-8")

    state = AppState()
    default_model = state.config_for("so101", "pick_box")
    state.current_config_file = str(alt)
    alt_model = state.config_for("so101", "pick_box")

    assert alt_model is not default_model  # 换配置文件 = 另一份独立可编辑配置
    assert alt_model.get("env.cfg.low_level.port") == "/dev/ttyACM9"
    assert alt_model.get("agent.modules.tracing.enabled") is None  # GUI 不另设默认
    state.current_config_file = None
    assert state.config_for("so101", "pick_box") is default_model  # 切回默认取回原缓存


def test_apply_fix_patches_detector_server():
    state = AppState()
    state.current_body = "piper"
    state.current_task = "pick_box"
    detector_cfg = ConfigModel.from_dict({"api_servers": [{"_target_": "x.grounding_dino.Detector"}]})
    state.set_config("piper", "pick_box", detector_cfg)
    state.apply_fix({"hf_endpoint": "https://hf-mirror.com"})
    servers = state.config_for("piper", "pick_box").data["api_servers"]
    assert servers[0]["hf_endpoint"] == "https://hf-mirror.com"


def test_apply_fix_noop_without_current_task():
    state = AppState()
    state.apply_fix({"hf_endpoint": "x"})  # 不应抛异常
    assert state.current_task is None


def test_start_pose_survives_within_the_same_body_and_config():
    state = AppState()
    state.current_body = "piper"
    state.remember_start_pose("piper", [1.0, 2.0])

    assert state.start_pose_joints() == [1.0, 2.0]


def test_start_pose_is_dropped_after_switching_body():
    """关节数与限位都可能对不上,拿 A 本体的姿态喂 B 本体是往硬件里塞垃圾。"""
    state = AppState()
    state.current_body = "piper"
    state.remember_start_pose("piper", [1.0, 2.0])

    state.current_body = "so101"

    assert state.start_pose_joints() is None


def test_start_pose_is_dropped_after_switching_config_file():
    state = AppState()
    state.current_body = "piper"
    state.remember_start_pose("piper", [1.0, 2.0])

    state.current_config_file = "/tmp/other.yaml"

    assert state.start_pose_joints() is None


def test_no_start_pose_before_any_run():
    state = AppState()
    state.current_body = "piper"

    assert state.start_pose_joints() is None


def test_start_pose_keeps_original_job_config_when_client_selected_another(tmp_path):
    state = AppState()
    original = tmp_path / "original.yaml"
    state.current_body = "piper"
    state.current_config_file = str(tmp_path / "other.yaml")
    state.remember_start_pose("piper", [1.0], config_source=original)
    assert state.start_pose_joints() is None
    state.current_config_file = str(original)
    assert state.start_pose_joints() == [1.0]


def test_nothing_holds_the_hardware_before_anything_ran():
    assert AppState().hardware_refusal("运行") is None


def _detector_config(use_sam2=True):
    return ConfigModel.from_dict(
        {"api_servers": [{"_target_": "x.grounding_dino_sam2_server.main", "use_sam2": use_sam2}]}
    )


def _make_gdino(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"x")


def test_prime_writes_config_for_found_model_and_reports_missing(tmp_path, monkeypatch):
    from jiuwensymbiosis_gui.workbench import local_models

    monkeypatch.setattr(local_models, "HF_HUB", tmp_path / "hf")
    monkeypatch.setattr(local_models, "MODELSCOPE", tmp_path / "ms")
    monkeypatch.delenv("GDINO_MODEL_ID", raising=False)
    monkeypatch.delenv("SAM2_MODEL_ID", raising=False)
    snap = tmp_path / "hf" / "models--IDEA-Research--grounding-dino-base" / "snapshots" / "abc"
    _make_gdino(snap)  # gdino present locally, sam2 absent

    state = AppState()
    cfg = _detector_config(use_sam2=True)
    state.set_config("piper", "pick_box", cfg)
    missing = state.prime_detector_models("piper", "pick_box")

    # 本地目录写进检测器配置项(离线加载),不再污染进程环境变量。
    assert cfg.data["api_servers"][0]["gdino_model_id"] == str(snap)
    assert "GDINO_MODEL_ID" not in os.environ
    assert missing == ["SAM2"]


def test_prime_respects_user_env(monkeypatch):
    # 环境变量显式指定(CLI export 场景)时 prime 不干预,与 config.py 的 env>yaml 一致。
    monkeypatch.setenv("GDINO_MODEL_ID", "/my/own/gdino")
    monkeypatch.setenv("SAM2_MODEL_ID", "/my/own/sam2")
    state = AppState()
    state.set_config("piper", "pick_box", _detector_config())
    assert state.prime_detector_models("piper", "pick_box") == []  # 已设则不干预
    assert os.environ["GDINO_MODEL_ID"] == "/my/own/gdino"


def test_prime_canonical_freezes_env_models_into_actual_sidecar_arguments(monkeypatch):
    from jiuwensymbiosis.adapters._common.builder import make_detector_sidecar
    from jiuwensymbiosis.adapters.piper.config import PiperConfig
    from jiuwensymbiosis_gui.workbench import local_models

    monkeypatch.setenv("GDINO_MODEL_ID", "/my/own/gdino")
    monkeypatch.setenv("SAM2_MODEL_ID", "/my/own/sam2")

    def forbidden(*args, **kwargs):
        raise AssertionError("explicit model paths need no cache search")

    monkeypatch.setattr(local_models, "detect_local_model", forbidden)
    cfg = ConfigModel.from_dict({"detector": {"mode": "disabled"}})
    cfg.set("detector.mode", "local")
    state = AppState()
    state.set_config("piper", "pick_box", cfg)
    assert state.prime_detector_models("piper", "pick_box") == []

    # The GUI export and the real sidecar factory must agree after env changes.
    restored = ConfigModel.from_yaml_text(cfg.to_yaml())
    monkeypatch.setenv("GDINO_MODEL_ID", "/later/gdino")
    monkeypatch.setenv("SAM2_MODEL_ID", "/later/sam2")
    assert state.prime_detector_models("piper", "pick_box") == []
    command = make_detector_sidecar()(PiperConfig.from_dict(restored.data))().command
    assert command[command.index("--gdino-model-id") + 1] == "/my/own/gdino"
    assert command[command.index("--sam2-model-id") + 1] == "/my/own/sam2"
    assert cfg.get("detector.local.gdino_model_id") == "/my/own/gdino"
    assert cfg.get("detector.local.sam2_model_id") == "/my/own/sam2"


@pytest.mark.parametrize("model_id", ["/configured/gdino", "IDEA-Research/grounding-dino-base"])
def test_prime_canonical_explicit_model_takes_precedence_over_env(model_id, monkeypatch):
    from jiuwensymbiosis.perception.config import parse_detector_config
    from jiuwensymbiosis_gui.workbench import local_models

    monkeypatch.setenv("GDINO_MODEL_ID", "/from/env/gdino")
    monkeypatch.setattr(local_models, "detect_local_model", lambda *args: None)
    cfg = ConfigModel.from_dict(
        {"detector": {"mode": "local", "local": {"gdino_model_id": model_id, "use_sam2": False}}}
    )
    state = AppState()
    state.set_config("piper", "pick_box", cfg)
    missing = state.prime_detector_models("piper", "pick_box")
    assert missing == (["GroundingDINO"] if model_id == local_models.GDINO_REPO else [])
    assert parse_detector_config(cfg.data).local.gdino_model_id == model_id


def test_prime_canonical_blank_env_does_not_claim_models_are_ready(monkeypatch):
    from jiuwensymbiosis_gui.workbench import local_models

    monkeypatch.setenv("GDINO_MODEL_ID", "  \t")
    monkeypatch.setenv("SAM2_MODEL_ID", "  \n")
    monkeypatch.setattr(local_models, "detect_local_model", lambda *args: None)
    cfg = ConfigModel.from_dict({"detector": {"mode": "local", "local": {}}})
    state = AppState()
    state.set_config("piper", "pick_box", cfg)
    assert state.prime_detector_models("piper", "pick_box") == ["GroundingDINO", "SAM2"]
    assert cfg.local_detector() == {}


def test_prime_respects_explicit_config_model_id(tmp_path, monkeypatch):
    from jiuwensymbiosis_gui.workbench import local_models

    # 配置里显式指定了非默认(本地)路径 → 即使本地缓存不存在也尊重:不覆盖、不报 missing。
    monkeypatch.setattr(local_models, "HF_HUB", tmp_path / "hf")
    monkeypatch.setattr(local_models, "MODELSCOPE", tmp_path / "ms")
    monkeypatch.delenv("GDINO_MODEL_ID", raising=False)
    monkeypatch.delenv("SAM2_MODEL_ID", raising=False)
    cfg = ConfigModel.from_dict(
        {
            "api_servers": [
                {
                    "_target_": "x.grounding_dino_sam2_server.main",
                    "gdino_model_id": "/my/local/gdino",
                    "sam2_model_id": "/my/local/sam2",
                }
            ]
        }
    )
    state = AppState()
    state.set_config("piper", "pick_box", cfg)
    assert state.prime_detector_models("piper", "pick_box") == []
    detector = cfg.data["api_servers"][0]
    assert detector["gdino_model_id"] == "/my/local/gdino"  # 未被自动探测覆盖
    assert detector["sam2_model_id"] == "/my/local/sam2"


def test_prime_treats_default_placeholder_as_not_explicit(tmp_path, monkeypatch):
    from jiuwensymbiosis_gui.workbench import local_models

    # 出厂占位符 == 默认 repo id,不算显式定制:仍应被探测到的本地快照替换。
    monkeypatch.setattr(local_models, "HF_HUB", tmp_path / "hf")
    monkeypatch.setattr(local_models, "MODELSCOPE", tmp_path / "ms")
    monkeypatch.delenv("GDINO_MODEL_ID", raising=False)
    monkeypatch.delenv("SAM2_MODEL_ID", raising=False)
    snap = tmp_path / "hf" / "models--IDEA-Research--grounding-dino-base" / "snapshots" / "abc"
    _make_gdino(snap)
    cfg = ConfigModel.from_dict(
        {
            "api_servers": [
                {
                    "_target_": "x.grounding_dino_sam2_server.main",
                    "gdino_model_id": local_models.GDINO_REPO,
                    "use_sam2": False,
                }
            ]
        }
    )
    state = AppState()
    state.set_config("piper", "pick_box", cfg)
    assert state.prime_detector_models("piper", "pick_box") == []
    assert cfg.data["api_servers"][0]["gdino_model_id"] == str(snap)


def test_prime_noop_without_detector():
    state = AppState()
    state.set_config("piper", "pick_box", ConfigModel.from_dict({"env": {"cfg": {"prompt": "hi"}}}))
    assert state.prime_detector_models("piper", "pick_box") == []


def test_prime_remote_never_searches_model_files(monkeypatch):
    from jiuwensymbiosis_gui.workbench import app_state, local_models

    state = AppState()
    state.set_config(
        "piper",
        "pick_box",
        ConfigModel.from_dict(
            {
                "detector": {"mode": "remote", "endpoint": {"url": "https://inference.invalid"}},
            }
        ),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("remote mode cannot probe local model files")

    monkeypatch.setattr(local_models, "detect_local_model", forbidden)
    monkeypatch.setattr(app_state, "os", SimpleNamespace(environ=SimpleNamespace(get=forbidden)))
    assert state.prime_detector_models("piper", "pick_box") == []


def test_prime_noop_when_vision_disabled():
    state = AppState()
    cfg = _detector_config()
    cfg.set("gui.disable_vision", True)  # 「禁用视觉服务」开关打开
    state.set_config("piper", "pick_box", cfg)
    assert state.prime_detector_models("piper", "pick_box") == []  # 不去喂检测器模型


@pytest.mark.parametrize("bad_agent", ["agent: [invalid]\n", "agent:\n  exec_mode: fastagent\n"])
def test_config_load_failure_keeps_source_and_does_not_cache_defaults(tmp_path, bad_agent):
    from jiuwensymbiosis_gui.workbench.app_state import ConfigLoadError

    source = tmp_path / "selected.yaml"
    source.write_text("env:\n  cfg:\n    low_level:\n      can_port: can_selected\n" + bad_agent)
    state = AppState()
    state.current_config_file = str(source)
    with pytest.raises(ConfigLoadError, match="selected.yaml") as caught:
        state.config_for("piper", "pick_box")
    assert caught.value.path == source
    assert state._configs == {}
    source.write_text("env:\n  cfg:\n    low_level:\n      can_port: can_selected\nagent: {}\n")
    assert state.config_for("piper", "pick_box").get("env.cfg.low_level.can_port") == "can_selected"


def test_missing_selected_config_does_not_fall_back(tmp_path):
    from jiuwensymbiosis_gui.workbench.app_state import ConfigLoadError

    state = AppState()
    state.current_config_file = str(tmp_path / "missing.yaml")
    with pytest.raises(ConfigLoadError, match="missing.yaml"):
        state.config_for("piper", "pick_box")
    assert state._configs == {}


class TestHardwareRefusal:
    """Who holds the hardware is named, so the operator knows where to end it (or that it is not here)."""

    @pytest.fixture
    def state(self, tmp_path, monkeypatch):
        monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(tmp_path / "runtime"))
        return AppState(workspace=str(tmp_path / "workspace"))

    @staticmethod
    def _hold(state, operation):
        runtime = state.host.runtime(state.workspace)
        return runtime, runtime.acquire_maintenance(SimpleNamespace(resources=("device:arm",)), operation)

    def test_an_ending_conversation_is_waited_for_not_ended_again(self, state):
        from tests.gui.workbench.host_chat import HostChat

        chat = state.host._chat = HostChat()
        chat.stopping = True
        notes: list[str] = []

        assert state.claim_hardware("运行", lambda message, **_kw: notes.append(message)) is False
        assert chat.shutdowns == [] and len(notes) == 1 and "正在结束" in notes[0]

    def test_a_conversation_whose_release_is_unconfirmed_is_named_as_such(self, state):
        from tests.gui.workbench.host_chat import HostChat

        chat = state.host._chat = HostChat()
        chat.released = False
        chat.end()
        state.host._tools.append(chat)

        assert "对话已结束，但机械臂未确认放开" in state.hardware_refusal("运行")

    @pytest.mark.parametrize(
        ("operation", "holder"),
        [("return_to_start", "「运行」页的回到起始位"), ("hardware_guiding", "「工具」页的硬件控制")],
    )
    def test_a_lease_of_this_process_is_named_by_its_operation(self, state, operation, holder):
        from jiuwensymbiosis.agent.lifecycle import CleanupReport

        runtime, lease = self._hold(state, operation)
        try:
            refusal = state.hardware_refusal("开始对话")
        finally:
            runtime.finish_maintenance(lease, CleanupReport())
        assert holder in refusal and "工具或上一段对话" not in refusal

    @pytest.mark.parametrize("pid", [os.getpid(), 1], ids=["this-pid", "pid-1"])
    def test_another_program_s_device_is_left_to_the_per_device_admission(self, state, pid):
        """The command line holds the left arm: the workbench may still take the right one.

        Its record may name any pid: this one (reused, or PID 1 in a container) or one this test cannot signal
        (PID 1 here); the gate neither counts it as this process's nor probes its owner.
        """
        from jiuwensymbiosis.agent.lifecycle import CleanupReport
        from tests.gui.workbench.other_program import OtherProgram

        runtime = state.host.runtime(state.workspace)
        other = OtherProgram(pid)
        other.hold(runtime.resources, ["can:left"])
        try:
            assert state.hardware_refusal("开始感知测试") is None
            lease = runtime.acquire_maintenance(SimpleNamespace(resources=("can:right",)), "perception_preview")
            runtime.finish_maintenance(lease, CleanupReport())
        finally:
            other.leave()

    def test_a_lease_of_this_process_whose_release_is_unconfirmed_says_so(self, state):
        from jiuwensymbiosis.agent.lifecycle import CleanupReport

        runtime, lease = self._hold(state, "perception_preview")
        runtime.finish_maintenance(lease, CleanupReport(connected=True))  # its cleanup was not confirmed
        try:
            refusal = state.hardware_refusal("运行")
        finally:
            runtime.finish_maintenance(lease, CleanupReport())  # confirmed after all: the process slot is free
        assert "「工具」页的感知测试" in refusal and "未确认" in refusal

    def test_a_record_naming_no_operation_is_not_shown_as_an_empty_name(self, state):
        record = {"operation_id": "op-x", "state": "reserved"}
        resources = SimpleNamespace(records=lambda: [record], held_operation_ids=lambda: frozenset({"op-x"}))
        state.host._runtimes["elsewhere"] = SimpleNamespace(resources=resources)

        refusal = state.hardware_refusal("运行")

        assert refusal is not None and "「」" not in refusal

    def test_a_record_left_with_this_process_s_pid_but_not_held_here_does_not_block_the_gate(self, state):
        """A crashed run left a reservation; its pid is this process's again (reused, or PID 1 in a container).

        Not this process's lease, so not this workbench's holder: the gate lets every entry point through, the
        Runtime admits the other device, and refuses that one saying its last holder never confirmed the release.
        """
        from jiuwensymbiosis.agent.lifecycle import CleanupReport
        from jiuwensymbiosis.runtime import ResourceBlockedError
        from jiuwensymbiosis_gui.workbench.maintenance import failure_reason

        runtime = state.host.runtime(state.workspace)
        record = runtime.resources._path("can:left", ".json")
        owner = {"operation_id": "crashed-run", "generation": "g", "pid": os.getpid(), "operation": "task"}
        record.write_text(json.dumps({"resource": "can:left", **owner, "state": "reserved"}))

        assert state.hardware_refusal("运行") is None and not state.host.is_busy()
        lease = runtime.acquire_maintenance(SimpleNamespace(resources=("can:right",)), "perception_preview")
        runtime.finish_maintenance(lease, CleanupReport())
        with pytest.raises(ResourceBlockedError) as refused:
            runtime.acquire_maintenance(SimpleNamespace(resources=("can:left",)), "perception_preview")
        shown = failure_reason(refused.value)
        assert "can:left" in shown and "没有确认放开" in shown and "本程序" not in shown

    def test_a_task_run_holding_no_lease_is_named(self, state):
        """A run that is starting (or winding down) holds no lease yet, but it is still this workbench's."""
        state.engine = SimpleNamespace(is_running=lambda: True)

        refusal = state.hardware_refusal("开始对话")

        assert refusal is not None and "「运行」页" in refusal

    def test_a_tool_winding_down_after_its_lease_is_named_as_winding_down(self, state):
        """A tool takes its lease inside ``start``: owned without one, it is past its lease."""
        tool = SimpleNamespace(can_dispose=lambda: False)
        state.host._tools.append(tool)

        refusal = state.hardware_refusal("运行")

        assert refusal is not None and "仍在收尾" in refusal

    def test_a_conversation_ended_by_the_claim_without_a_confirmed_release_is_named_as_such(self, state):
        """Its cleanup failed: it will not let go by waiting, so the operator is sent to the records."""
        from tests.gui.workbench.host_chat import HostChat

        chat = state.host._chat = HostChat()
        chat.released = False
        state.host._tools.append(chat)
        notes: list[str] = []

        assert state.claim_hardware("运行", lambda message, **_kw: notes.append(message)) is False
        assert chat.shutdowns == [True] and len(notes) == 1 and "未确认放开" in notes[0]

    def test_a_conversation_that_cannot_let_go_in_time_refuses_and_starts_nothing(self, state):
        from tests.gui.workbench.host_chat import HostChat

        chat = state.host._chat = HostChat()
        chat.holds_on = True  # its release does not come within the wait
        notes: list[str] = []

        assert state.claim_hardware("运行", lambda message, **_kw: notes.append(message)) is False
        assert chat.shutdowns == [True] and len(notes) == 1

    def test_a_conversation_that_lets_go_just_after_the_wait_does_not_refuse(self, state):
        """The wait gave up a moment before the release came: asked again, nothing holds the hardware."""
        from tests.gui.workbench.host_chat import HostChat

        chat = state.host._chat = HostChat()
        chat.holds_on = True
        shutdown = chat.shutdown

        def let_go_just_after_the_wait(**kwargs):
            still_holding = shutdown(**kwargs)
            chat.end()
            return still_holding

        chat.shutdown = let_go_just_after_the_wait
        notes: list[str] = []

        assert state.claim_hardware("运行", lambda message, **_kw: notes.append(message)) is True
        assert chat.shutdowns == [True] and notes == []

    def test_a_holder_that_appears_while_the_conversation_lets_go_refuses(self, state):
        """Ending the conversation takes a while; another page may start a tool meanwhile."""
        from unittest.mock import Mock

        from tests.gui.workbench.host_chat import HostChat

        chat = state.host._chat = HostChat()
        shutdown = chat.shutdown
        tool = Mock()
        tool.can_dispose.return_value = False

        def shutdown_while_a_tool_starts(**kwargs):
            state.host._tools.append(tool)
            return shutdown(**kwargs)

        chat.shutdown = shutdown_while_a_tool_starts
        notes: list[str] = []

        assert state.claim_hardware("运行", lambda message, **_kw: notes.append(message)) is False
        assert chat.shutdowns == [True]

    def test_a_conversation_that_let_go_between_two_reads_is_not_reported_unreleased(self, state):
        from tests.gui.workbench.host_chat import HostChat

        chat = state.host._chat = HostChat(running=False)
        chat.stopping = True  # an engine that has ended stays "stopping"
        answers = iter([False])  # the host still owned it, then its release was recorded
        chat.can_dispose = lambda: next(answers, True)

        assert state.hardware_refusal("运行") is None

    def test_a_closing_application_says_so(self, state):
        state.host._closing = True
        assert "退出或重启" in state.hardware_refusal("运行")
