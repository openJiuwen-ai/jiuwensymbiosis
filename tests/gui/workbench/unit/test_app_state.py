# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""app_state:配置装载/默认填充/一键修复沉淀(纯逻辑,无 UI 框架)。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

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
    state.current_config_file = str(root / config_root / body / f"{body}.yaml")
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


def test_not_busy_before_any_run():
    assert AppState().is_busy() is False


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
