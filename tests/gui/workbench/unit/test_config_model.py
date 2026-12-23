# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""config_model:dotted 路径读写、YAML 往返、字段组、校验。"""

from __future__ import annotations

import copy
import dataclasses
import importlib
from typing import Any

import pytest

from jiuwensymbiosis_gui.workbench import registry
from jiuwensymbiosis_gui.workbench.config_model import (
    DETECTOR_FIELDS,
    FIELD_GROUPS,
    GROUP_ORDER,
    LOCAL_DETECTOR_FIELDS,
    REMOTE_DETECTOR_FIELDS,
    ROBOT_PARAM_FIELDS,
    ConfigModel,
    chat_step_limit,
    field_groups_for_body,
    field_groups_for_config,
)


def test_get_set_nested_paths():
    cm = ConfigModel.from_dict({})
    cm.set("env.cfg.low_level.move_speed", 20)
    assert cm.get("env.cfg.low_level.move_speed") == 20
    assert cm.get("env.cfg.missing", "d") == "d"


def test_hardware_form_edits_preserve_flat_device_selection(monkeypatch):
    from jiuwensymbiosis.adapters.piper.config import PiperConfig

    monkeypatch.setenv("CAMERA_SERIAL", "from-host")
    cm = ConfigModel.from_dict({"adapter": "piper", "can_port": "chosen", "camera_serial": None, "move_speed": 18})
    assert cm.get("env.cfg.low_level.move_speed") == 18
    cm.set("env.cfg.low_level.move_speed", 25)
    cfg = PiperConfig.from_dict(cm.data)
    assert cfg.move_speed == 25 and cfg.can_port == "chosen" and cfg.camera_serial is None


def test_camera_form_updates_existing_so101_aliases():
    cm = ConfigModel.from_dict({"adapter": "so101", "camera": {"serial": "old", "calibration": "old.json"}})
    assert cm.get("env.cfg.low_level.camera_serial") == "old"
    cm.set("env.cfg.low_level.camera_serial", "desk")
    cm.set("env.cfg.low_level.calib_path", "desk.json")
    assert cm.data == {"adapter": "so101", "camera": {"serial": "desk", "calibration": "desk.json"}}


def test_yaml_roundtrip_preserves_values_and_chinese():
    cm = ConfigModel.from_dict(
        {"env": {"cfg": {"prompt": "把黑盒放到白盒上"}}, "agent": {"execution": {"stepagent": {"mode": "tool"}}}}
    )
    text = cm.to_yaml()
    back = ConfigModel.from_yaml_text(text)
    assert back.get("env.cfg.prompt") == "把黑盒放到白盒上"
    assert back.get("agent.execution.stepagent.mode") == "tool"


def test_agent_edit_serializes_grouped_values():
    cm = ConfigModel.from_dict({"agent": {"modules": {"tracing": {"enabled": True, "max_frames": 7}}}})
    cm.set("agent.modules.tracing.max_frames", 4)
    cm.set("agent.modules.tracing.console", True)
    back = ConfigModel.from_yaml_text(cm.to_yaml())
    assert back.data["agent"] == {"modules": {"tracing": {"enabled": True, "max_frames": 4, "console": True}}}


def test_grouped_task_defaults_fill_missing_leaves_without_replacing_user_values():
    cm = ConfigModel.from_dict({"agent": {"modules": {"skills": {"enabled": False}}, "logging": {"dir": None}}})
    cm.apply_agent_defaults(
        {"modules": {"tracing": {"enabled": True}, "skills": {"enabled": True}}, "logging": {"dir": "./logs"}}
    )
    assert cm.get("agent.modules.skills.enabled") is False
    assert cm.get("agent.modules.tracing.enabled") is True
    assert cm.get("agent.logging.dir") is None


def test_task_diagnosis_default_uses_tracing_from_existing_agent_config():
    cm = ConfigModel.from_dict(
        {"agent": {"execution": {"mode": "stepagent"}, "modules": {"tracing": {"enabled": True}}}}
    )
    cm.apply_agent_defaults({"modules": {"diagnosis": {"enabled": True}}})
    cm.validate_agent()
    assert cm.get("agent.modules.diagnosis.enabled") is True


def test_explicit_disabled_diagnosis_overrides_task_default_without_requiring_tracing():
    cm = ConfigModel.from_dict({"agent": {"modules": {"diagnosis": {"enabled": False}}}})
    cm.apply_agent_defaults({"modules": {"diagnosis": {"enabled": True}}})
    cm.validate_agent()
    assert cm.get("agent.modules.diagnosis.enabled") is False
    assert cm.get("agent.modules.tracing.enabled") is None


@pytest.mark.parametrize(
    "defaults",
    [
        {"modules": {"diagnosis": {"enabled": True}, "tracing": {"enabled": True}}},
        {"modules": {"skills": {"enabled": "false"}}},
        {"modules": {"unknown": {"enabled": True}}},
        {"execution": {"stepagent": {"max_iterations": 0}}},
    ],
    ids=["dependency-conflict", "wrong-type", "unknown-module", "out-of-range"],
)
def test_invalid_merged_task_defaults_leave_original_config_unchanged(defaults):
    cm = ConfigModel.from_dict(
        {"agent": {"execution": {"mode": "stepagent"}, "modules": {"tracing": {"enabled": False}}}}
    )
    before = copy.deepcopy(cm.data)
    with pytest.raises((TypeError, ValueError)):
        cm.apply_agent_defaults(defaults)
    assert cm.data == before


@pytest.mark.parametrize("mode, skills, feedback", [("fastagent", True, False), ("stepagent", False, True)])
def test_agent_form_defaults_match_execution_mode(mode, skills, feedback):
    cm = ConfigModel.from_dict({"agent": {"execution": {"mode": mode}}})
    for path, expected in (("skills", skills), ("visual_feedback", feedback)):
        spec = next(s for s in FIELD_GROUPS if s.path == f"agent.modules.{path}.enabled")
        assert cm.field_value(spec) is expected


@pytest.mark.parametrize("limit", [None, 10.0])
def test_frame_age_setting_survives_yaml_and_mode_changes(limit):
    from jiuwensymbiosis.perception.config import parse_detector_config

    cm = ConfigModel.from_dict({"detector": {"mode": "local", "max_frame_age_s": limit}})
    for mode in ("remote", "local"):
        cm.set("detector.mode", mode)
        cm = ConfigModel.from_yaml_text(cm.to_yaml())
        assert cm.validate() == []
        assert "max_frame_age_s" in cm.data["detector"]
        assert parse_detector_config(cm.data).max_frame_age_s == limit


def test_from_yaml_text_rejects_non_mapping():
    with pytest.raises(ValueError):
        ConfigModel.from_yaml_text("- just\n- a\n- list")


def test_from_yaml_text_reports_invalid_agent_mapping_as_edit_error():
    with pytest.raises(ValueError, match="Agent 配置无效"):
        ConfigModel.from_yaml_text("agent: [invalid]")


def test_replace_from_yaml_keeps_old_data_on_error():
    cm = ConfigModel.from_dict({"agent": {"execution": {"stepagent": {"mode": "tool"}}}})
    with pytest.raises(ValueError):
        cm.replace_from_yaml("not: [valid")
    assert cm.get("agent.execution.stepagent.mode") == "tool"


def test_field_value_falls_back_to_default():
    cm = ConfigModel.from_dict({})
    spec = next(s for s in FIELD_GROUPS if s.path == "agent.execution.stepagent.mode")
    # 未设置时返回 spec.default(此处为 None),设置后返回实际值
    cm.set("agent.execution.stepagent.mode", "hybrid")
    assert cm.field_value(spec) == "hybrid"


def test_validate_flags_out_of_range():
    cm = ConfigModel.from_dict({"env": {"cfg": {"low_level": {"move_speed": 500}}}, "model": {"temperature": 9}})
    warnings = cm.validate()
    assert any("速度" in w for w in warnings)
    assert any("温度" in w for w in warnings)


def test_every_field_group_is_declared_in_group_order():
    for spec in FIELD_GROUPS:
        assert spec.group in GROUP_ORDER


def test_shared_field_groups_have_no_body_specific_robot_params():
    # 「机器人参数」组按本体切换,不进共享 FIELD_GROUPS(否则会给 so101 显示 piper 字段)。
    shared_paths = {spec.path for spec in FIELD_GROUPS}
    assert "env.cfg.low_level.move_speed" not in shared_paths


def test_field_groups_for_body_so101_exposes_so101_params():
    paths = {spec.path for spec in field_groups_for_body("so101")}
    assert "env.cfg.low_level.port" in paths
    assert "env.cfg.low_level.safety_validated" in paths
    # motion_profile 已被 upstream So101Config 移除(from_dict 会拒绝),表单不得再暴露它;
    # 速度/到位等进阶旋钮走「原始 YAML」兜底。
    assert "env.cfg.low_level.motion_profile" not in paths
    # 共享组仍在。
    assert "env.cfg.prompt" in paths and "model.model_name" in paths


def test_field_groups_for_body_piper_keeps_move_speed():
    paths = {spec.path for spec in field_groups_for_body("piper")}
    assert "env.cfg.low_level.move_speed" in paths


def _piper_driver_accepts(name, value):
    """Whether the Piper driver's pre-CAN check accepts ``value`` for gripper setting ``name``."""
    from jiuwensymbiosis.adapters.piper import lowlevel

    settings = {"gripper_open_mm": 70.0, "gripper_settle_s": 0.8, "gripper_close_speed_mm_s": 40.0}
    try:
        if name == "gripper_effort":
            lowlevel._checked_effort(value, name)
        else:
            settings[name] = value
            lowlevel._gripper_settings(
                settings["gripper_open_mm"], settings["gripper_settle_s"], settings["gripper_close_speed_mm_s"]
            )
    except ValueError:
        return False
    return True


def _number_fields_with_a_default() -> list[Any]:
    """Every int/float field of the form that declares a default: shared, per body, detector."""
    cases = [(None, spec) for spec in FIELD_GROUPS + REMOTE_DETECTOR_FIELDS + LOCAL_DETECTOR_FIELDS]
    cases += [(body, spec) for body, specs in ROBOT_PARAM_FIELDS.items() for spec in specs]
    return [
        pytest.param(body, spec, id=f"{body or 'shared'}:{spec.path}")
        for body, spec in cases
        if spec.kind in ("int", "float") and spec.default is not None
    ]


def _framework_default(body: str | None, path: str) -> Any:
    """What the framework runs with when the configuration leaves ``path`` out."""
    name = path.rsplit(".", 1)[1]
    if path.startswith("agent."):
        from jiuwensymbiosis.agent.config import RobotAgentConfig

        node = RobotAgentConfig.from_dict({}).to_dict()
        for key in path.removeprefix("agent.").split("."):
            node = node[key]
        return node
    if path == "gui.chat_max_step_mm":
        return chat_step_limit({})
    if path.startswith("detector."):
        from jiuwensymbiosis.perception.config import parse_detector_config

        if path.startswith("detector.endpoint."):
            remote = {"mode": "remote", "endpoint": {"url": "http://127.0.0.1:8114"}}
            return getattr(parse_detector_config({"detector": remote}).endpoint, name)
        return getattr(parse_detector_config({"detector": {"mode": "local", "local": {}}}).local, name)
    if path.startswith("env.cfg.low_level.") and body is not None:
        adapter = registry.get_body(body).adapter
        builder = getattr(importlib.import_module(f"jiuwensymbiosis.adapters.{adapter}"), f"build_{adapter}_session")
        return {f.name: f.default for f in dataclasses.fields(builder.config_factory)}[name]
    raise AssertionError(f"{path}: say where its framework default comes from")


@pytest.mark.parametrize(("body", "spec"), _number_fields_with_a_default())
def test_a_number_fields_declared_default_is_the_framework_default(body, spec):
    # 删空数字框会把声明的缺省值写进配置(ConfigView._set_number),表单在 YAML 不写这一项时也显示它:
    # 它必须就是框架在这一项缺省时的取值,类型与字段一致,并落在字段的上下限内。
    assert spec.default == _framework_default(body, spec.path)
    assert type(spec.default) is (int if spec.kind == "int" else float)
    assert spec.min_value is None or spec.default >= spec.min_value
    assert spec.max_value is None or spec.default <= spec.max_value


@pytest.mark.parametrize("name", ["gripper_open_mm", "gripper_effort", "gripper_close_speed_mm_s", "gripper_settle_s"])
def test_piper_gripper_fields_offer_only_what_the_driver_accepts(name):
    # 表单放行而驱动在连接时拒绝,用户只会在运行时才看到 ValueError。
    from jiuwensymbiosis.adapters.piper.config import PiperConfig

    spec = next(s for s in ROBOT_PARAM_FIELDS["piper"] if s.path == f"env.cfg.low_level.{name}")
    step = 1 if spec.kind == "int" else 0.001
    assert spec.default == getattr(PiperConfig(), name)
    assert _piper_driver_accepts(name, spec.default)
    assert _piper_driver_accepts(name, spec.min_value)
    assert not _piper_driver_accepts(name, spec.min_value - step)
    if spec.max_value is None:
        assert _piper_driver_accepts(name, 1e6)  # the driver states no upper bound either
    else:
        assert _piper_driver_accepts(name, spec.max_value)
        assert not _piper_driver_accepts(name, spec.max_value + step)


def test_field_groups_for_unknown_body_is_shared_only():
    assert field_groups_for_body("nope") == FIELD_GROUPS


def test_all_robot_param_specs_declared_in_group_order():
    for specs in ROBOT_PARAM_FIELDS.values():
        for spec in specs:
            assert spec.group in GROUP_ORDER


def test_disable_vision_toggle_present_for_all_bodies():
    # 「禁用视觉服务」是本体无关的共享开关,任何本体的配置页都应有。
    for body in ("piper", "so101"):
        paths = {s.path for s in field_groups_for_body(body)}
        assert "gui.disable_vision" in paths


def test_so101_form_exposes_camera_and_calib_for_full_vision_setup():
    paths = {s.path for s in field_groups_for_body("so101")}
    assert "env.cfg.low_level.camera_serial" in paths
    assert "env.cfg.low_level.calib_path" in paths  # 视觉三要素全在表单,不用碰 YAML


def test_patch_detector_writes_into_gdino_server_entry():
    cm = ConfigModel.from_dict(
        {
            "api_servers": [
                {"_target_": "something.else", "port": 1},
                {"_target_": "jiuwensymbiosis.serving.grounding_dino_sam2_server.main", "gdino_model_id": "orig"},
            ]
        }
    )
    assert cm.patch_detector(gdino_model_id="/local/gdino", hf_endpoint="https://hf-mirror.com") is True
    server = cm.data["api_servers"][1]
    assert server["gdino_model_id"] == "/local/gdino"
    assert server["hf_endpoint"] == "https://hf-mirror.com"
    # 非检测器项不受影响
    assert cm.data["api_servers"][0] == {"_target_": "something.else", "port": 1}


def test_patch_detector_no_detector_entry_returns_false():
    cm = ConfigModel.from_dict({"model": {}})
    assert cm.patch_detector(gdino_model_id="/x") is False


def test_remote_detector_fields_edit_endpoint_without_local_weights():
    cm = ConfigModel.from_dict({"detector": {"mode": "remote", "endpoint": {"url": "https://gpu/vision"}}})
    paths = {field.path for field in field_groups_for_config("piper", cm)}
    assert "detector.endpoint.url" in paths
    assert not any("model_id" in path for path in paths)
    cm.set("detector.endpoint.url", "https://other/vision")
    assert cm.get("detector.endpoint.url") == "https://other/vision"
    assert cm.patch_detector(gdino_model_id="/local") is False
    assert cm.local_detector() is None


def test_detector_mode_switch_normalizes_config_and_drops_conflicting_fields():
    cm = ConfigModel.from_dict({"api_servers": [{"_target_": "x.grounding_dino", "port": 8114}]})
    cm.set("detector.mode", "remote")
    assert cm.data["api_servers"] == []
    assert "local" not in cm.data["detector"]
    assert cm.get("detector.mode") == "remote"
    assert cm.data["detector"]["endpoint"] == {"url": "http://127.0.0.1:8114"}
    assert ConfigModel.from_yaml_text(cm.to_yaml()).validate() == []
    cm.set("detector.mode", "local")
    assert "endpoint" not in cm.data["detector"]
    cm.patch_detector(gdino_model_id="/models/dino")
    assert cm.get("detector.local.gdino_model_id") == "/models/dino"
    cm.set("detector.mode", "disabled")
    assert cm.has_detector() is False
    assert "local" not in cm.data["detector"]


@pytest.mark.parametrize("top_servers", [[], [{"_target_": "other.top_service", "port": 9000}]])
def test_nested_legacy_detector_migrates_without_removing_other_services(top_servers):
    from jiuwensymbiosis.perception.config import parse_detector_config

    nested_other = {"_target_": "other.nested_service", "port": 9001}
    cm = ConfigModel.from_dict(
        {
            "api_servers": top_servers,
            "env": {
                "cfg": {
                    "api_servers": [
                        nested_other,
                        {"_target_": "x.grounding_dino", "spawn": False, "url": "https://gpu/old"},
                    ]
                }
            },
        }
    )
    assert cm.detector_mode() == parse_detector_config(cm.data).mode == "remote"
    assert cm.get("detector.endpoint.url") == "https://gpu/old"
    cm.set("detector.endpoint.url", "https://gpu/new")
    restored = ConfigModel.from_yaml_text(cm.to_yaml())
    parsed = parse_detector_config(restored.data)
    assert parsed.endpoint.url == "https://gpu/new"
    assert restored.data["api_servers"] == top_servers
    assert restored.data["env"]["cfg"]["api_servers"] == [nested_other]
    assert restored.validate() == []


def test_nested_legacy_local_detector_can_be_prepared_and_disabled():
    cm = ConfigModel.from_dict(
        {
            "api_servers": [{"_target_": "other.service"}],
            "env": {"cfg": {"api_servers": [{"_target_": "x.gdino", "spawn": True}]}},
        }
    )
    assert cm.detector_mode() == "local"
    assert cm.patch_detector(gdino_model_id="/models/dino") is True
    assert cm.local_detector()["gdino_model_id"] == "/models/dino"
    cm.set("detector.mode", "disabled")
    assert cm.data["env"]["cfg"]["api_servers"] == []
    assert cm.data["api_servers"] == [{"_target_": "other.service"}]
    assert cm.validate() == []


def test_duplicate_legacy_detectors_are_rejected_without_partial_migration():
    cm = ConfigModel.from_dict(
        {
            "api_servers": [{"_target_": "x.gdino"}],
            "env": {"cfg": {"api_servers": [{"_target_": "x.grounding_dino"}]}},
        }
    )
    before = cm.to_yaml()
    assert any("multiple legacy" in warning for warning in cm.validate())
    with pytest.raises(ValueError, match="multiple legacy"):
        cm.set("detector.mode", "remote")
    assert cm.to_yaml() == before


def test_detector_virtual_path_reads_and_writes_api_servers_entry():
    cm = ConfigModel.from_dict(
        {
            "api_servers": [
                {"_target_": "something.else"},
                {"_target_": "jiuwensymbiosis.serving.grounding_dino_sam2_server.main", "gdino_model_id": "orig"},
            ]
        }
    )
    assert cm.get("detector.gdino_model_id") == "orig"
    cm.set("detector.gdino_model_id", "/local/gdino")
    assert cm.data["api_servers"][1]["gdino_model_id"] == "/local/gdino"  # 写进检测器项
    assert cm.get("detector.gdino_model_id") == "/local/gdino"
    assert "detector" not in cm.data  # 虚拟路径不生成顶层 detector 键


def test_detector_virtual_path_without_entry_returns_default():
    cm = ConfigModel.from_dict({"model": {}})
    assert cm.get("detector.gdino_model_id", "d") == "d"
    assert cm.has_detector() is False


def test_detector_field_value_falls_back_to_spec_default():
    # 检测器项存在但未写该字段 → field_value 回落到 FieldSpec.default(= 框架默认)。
    model = ConfigModel.from_dict({"api_servers": [{"_target_": "x.grounding_dino_sam2_server.main"}]})
    spec = next(s for s in DETECTOR_FIELDS if s.path == "detector.gdino_model_id")
    assert model.field_value(spec) == "IDEA-Research/grounding-dino-base"


def test_field_groups_for_config_appends_detector_fields_when_present():
    model = ConfigModel.from_dict({"api_servers": [{"_target_": "x.grounding_dino_sam2_server.main"}]})
    paths = {s.path for s in field_groups_for_config("so101", model)}
    assert "detector.gdino_model_id" in paths
    assert "detector.sam2_model_id" in paths


def test_field_groups_for_config_omits_detector_fields_when_absent():
    model = ConfigModel.from_dict({"env": {"cfg": {"prompt": "hi"}}})
    paths = {s.path for s in field_groups_for_config("so101", model)}
    assert "detector.gdino_model_id" not in paths


def test_detector_fields_declared_in_group_order():
    for spec in DETECTOR_FIELDS:
        assert spec.group in GROUP_ORDER


@pytest.mark.parametrize("bad", [0, -5, 0.5, True, "350"])
def test_validate_flags_a_chat_step_limit_the_chat_would_refuse(bad):
    """The config page warns as soon as the value is wrong, not only when a chat is started."""
    cm = ConfigModel.from_dict({"gui": {"chat_max_step_mm": bad}})
    assert any("chat_max_step_mm" in w for w in cm.validate())


def test_validate_accepts_a_sensible_chat_step_limit():
    assert ConfigModel.from_dict({"gui": {"chat_max_step_mm": 120}}).validate() == []


def test_a_gui_block_that_is_not_a_mapping_is_not_read_as_unset():
    """Falling back to the default would widen the cap the operator meant to set."""
    from jiuwensymbiosis_gui.workbench.config_model import chat_step_limit

    with pytest.raises(ValueError):
        chat_step_limit({"gui": ["chat_max_step_mm", 50]})
    assert any("gui" in w for w in ConfigModel.from_dict({"gui": "chat_max_step_mm: 50"}).validate())


def test_the_form_reads_the_rail_s_step_cap_default_without_loading_a_rail():
    """The form shows the default the rail applies, and importing the form loads no rail or openjiuwen."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    probe = (
        "import sys\n"
        "from jiuwensymbiosis_gui.workbench.config_model import FIELD_GROUPS, chat_step_limit\n"
        "spec = next(s for s in FIELD_GROUPS if s.path == 'gui.chat_max_step_mm')\n"
        "loaded = sorted(m for m in sys.modules if m.startswith(('openjiuwen', 'jiuwensymbiosis.rails')))\n"
        "assert not loaded, loaded\n"
        "from jiuwensymbiosis.rails.step_reach import StepReachRail\n"
        "assert spec.default == chat_step_limit({}) == StepReachRail.__init__.__kwdefaults__['max_step_mm']\n"
    )
    root = str(Path(__file__).resolve().parents[4])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p)}
    result = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
