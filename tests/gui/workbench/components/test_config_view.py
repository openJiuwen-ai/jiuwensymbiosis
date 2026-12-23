# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""config_view:原始 YAML 的「下载」与「存储为可选配置」。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jiuwensymbiosis_gui.workbench import registry
from jiuwensymbiosis_gui.workbench.config_model import ConfigModel
from jiuwensymbiosis_gui.workbench.pages import config_view as config_view_module
from jiuwensymbiosis_gui.workbench.pages.config_view import ConfigView

_YAML = "env:\n  cfg:\n    low_level:\n      port: /dev/ttyACM7\n"


@pytest.fixture
def page(tmp_path, monkeypatch):
    """配置目录引到临时目录后建一个已载入的配置页;``saved`` 记录主页刷新回调。"""
    monkeypatch.setattr(registry, "configs_dir", lambda: tmp_path)
    body_key = registry.list_bodies()[0].key
    registry.get_body(body_key).config_path().parent.mkdir(parents=True, exist_ok=True)
    saved: list[bool] = []
    view = ConfigView(on_run=lambda: None, on_back=lambda: None, on_config_saved=lambda: saved.append(True))
    view.load("拾取盒子", ConfigModel.from_yaml_text(_YAML), body_key=body_key)
    return SimpleNamespace(view=view, body_key=body_key, saved=saved)


def test_number_fields_carry_their_bounds_to_the_input(tmp_path, monkeypatch):
    """上下箭头与失焦校正都以控件的 min/max 为界;整数字段也要带上上限。"""
    monkeypatch.setattr(registry, "configs_dir", lambda: tmp_path)
    registry.get_body("piper").config_path().parent.mkdir(parents=True, exist_ok=True)
    view = ConfigView(on_run=lambda: None, on_back=lambda: None, on_config_saved=lambda: None)
    view.load("拾取盒子", ConfigModel.from_yaml_text(_YAML), body_key="piper")

    effort = view._controls["env.cfg.low_level.gripper_effort"]
    speed = view._controls["env.cfg.low_level.gripper_close_speed_mm_s"]

    assert (effort._props.get("min"), effort._props.get("max")) == (1, 5000)
    assert (speed._props.get("min"), speed._props.get("max")) == (10.0, 100.0)


@pytest.mark.parametrize(
    "path",
    [
        "env.cfg.low_level.gripper_effort",
        "env.cfg.low_level.gripper_open_mm",
        "env.cfg.low_level.gripper_settle_s",
        "env.cfg.low_level.gripper_close_speed_mm_s",
    ],
)
def test_clearing_a_gripper_field_stores_its_default_not_a_zero_the_driver_refuses(tmp_path, monkeypatch, path):
    """删空一个夹爪数字框:存 0 会在连接时被驱动拒绝;存的应是字段缺省值(即 PiperConfig 的默认值)。"""
    from jiuwensymbiosis.adapters.piper import lowlevel
    from jiuwensymbiosis.adapters.piper.config import PiperConfig

    monkeypatch.setattr(registry, "configs_dir", lambda: tmp_path)
    registry.get_body("piper").config_path().parent.mkdir(parents=True, exist_ok=True)
    view = ConfigView(on_run=lambda: None, on_back=lambda: None, on_config_saved=lambda: None)
    yaml_text = "env:\n  cfg:\n    low_level:\n      gripper_effort: 1500\n      gripper_open_mm: 85.0\n"
    view.load("x", ConfigModel.from_yaml_text(yaml_text), body_key="piper")
    control = view._controls[path]

    control.set_value(None)  # 用户删空输入框;失焦时 sanitize 不会改动 None
    control.sanitize()

    name = path.rsplit(".", 1)[1]
    stored = view._model.get(path)
    assert stored == getattr(PiperConfig(), name)
    settings = {"gripper_open_mm": 70.0, "gripper_settle_s": 0.8, "gripper_close_speed_mm_s": 40.0}
    if name == "gripper_effort":
        lowlevel._checked_effort(stored, name)
    else:
        lowlevel._gripper_settings(*{**settings, name: stored}.values())
    control.set_value(1200 if name == "gripper_effort" else 50.0)  # 接着输入的新值照常写入
    assert view._model.get(path) == (1200 if name == "gripper_effort" else 50.0)


@pytest.mark.parametrize("name", ["tool_offset_mm", "move_speed"])
def test_a_piper_field_the_yaml_leaves_out_shows_and_stores_the_framework_default(tmp_path, monkeypatch, name):
    """YAML 不写这一项时运行用 PiperConfig 的默认值:表单应显示它,删空后存的也应是它,而不是 0。"""
    from jiuwensymbiosis.adapters.piper.config import PiperConfig

    monkeypatch.setattr(registry, "configs_dir", lambda: tmp_path)
    registry.get_body("piper").config_path().parent.mkdir(parents=True, exist_ok=True)
    view = ConfigView(on_run=lambda: None, on_back=lambda: None, on_config_saved=lambda: None)
    yaml_text = "env:\n  cfg:\n    low_level:\n      can_port: can0\n"  # as the packaged Piper config: neither set
    view.load("x", ConfigModel.from_yaml_text(yaml_text), body_key="piper")
    path = f"env.cfg.low_level.{name}"
    control = view._controls[path]
    framework = getattr(PiperConfig(), name)

    shown = control.value
    control.set_value(None)  # 用户删空输入框
    control.sanitize()

    assert shown == framework
    assert view._model.get(path) == framework


@pytest.mark.parametrize("path", ["env.cfg.low_level.gripper_effort", "env.cfg.low_level.move_speed"])
def test_an_int_field_stores_an_int_although_the_browser_sends_a_float(tmp_path, monkeypatch, path):
    """浏览器每次编辑都经 ui.number 的 _event_args_to_value 变成 float,整数字段也一样;存回的应是 int。"""
    monkeypatch.setattr(registry, "configs_dir", lambda: tmp_path)
    registry.get_body("piper").config_path().parent.mkdir(parents=True, exist_ok=True)
    view = ConfigView(on_run=lambda: None, on_back=lambda: None, on_config_saved=lambda: None)
    view.load("x", ConfigModel.from_yaml_text("env:\n  cfg:\n    low_level: {}\n"), body_key="piper")
    control = view._controls[path]

    control.set_value(control._event_args_to_value(SimpleNamespace(args="30")))

    stored = view._model.get(path)
    assert stored == 30 and type(stored) is int


def test_reveal_field_switches_to_the_group_that_holds_it(page):
    """别的页面把「这项没填」做成可点跳转,落点得是那一栏所在的分组,不是表单第一页。"""
    page.view._form_tabs.set_value("基础")

    assert page.view.reveal_field("env.cfg.low_level.camera_serial")
    assert page.view._form_tabs.value == "机器人参数"


def test_reveal_field_reports_paths_the_form_does_not_expose(page):
    """只在「原始 YAML」里能改的字段没有输入框,调用方据此改口而不是静默跳错地方。"""
    assert not page.view.reveal_field("env.cfg.low_level.not_a_form_field")


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("duplicate", [True, False])
def test_so101_form_uses_selected_body_after_applying_yaml_without_adapter(page, nested, duplicate):
    import yaml

    from jiuwensymbiosis.adapters.so101.config import ARM_JOINT_ORDER, So101Config
    from jiuwensymbiosis_gui.workbench.config_model import camera_settings, hardware_settings
    from jiuwensymbiosis_gui.workbench.run_engine import execution_config

    view = page.view
    model = ConfigModel.from_dict({"adapter": "so101"})
    view.load("SO-101", model, body_key="so101")
    hardware = {
        "port": "/dev/no-device",
        "home_use_init_pose": True,
        "joint_limits": dict.fromkeys(ARM_JOINT_ORDER, (-90.0, 90.0)),
        "camera": {"serial": "old", "calibration": "old.json"},
    }
    if duplicate:
        hardware.update(camera_serial="old", calib_path="old.json")
    view._yaml.value = yaml.safe_dump({"env": {"cfg": {"low_level": hardware}}} if nested else hardware)
    view._apply_yaml()

    serial = view._controls["env.cfg.low_level.camera_serial"]
    calibration = view._controls["env.cfg.low_level.calib_path"]
    assert (serial.value, calibration.value) == ("old", "old.json")
    serial.set_value("desk")
    calibration.set_value("desk.json")
    assert "adapter" not in model.data
    edited = hardware_settings(model.data)
    assert edited["camera"] == {"serial": "desk", "calibration": "desk.json"}
    assert ("camera_serial" in edited) == ("calib_path" in edited) == duplicate
    snapshot = execution_config(model.data, body_key="so101", model_spec=None, disable_vision=False)
    cfg = So101Config.from_dict(snapshot)
    assert camera_settings(edited, "so101") == (cfg.camera_serial, cfg.calib_path) == ("desk", "desk.json")


def test_piper_form_does_not_edit_so101_camera_aliases(page):
    model = ConfigModel.from_yaml_text("camera: {serial: original}")
    page.view.load("Piper", model, body_key="piper")
    serial = page.view._controls["env.cfg.low_level.camera_serial"]
    assert serial.value == ""
    serial.set_value("wrist")
    assert model.data == {"camera_serial": "wrist", "camera": {"serial": "original"}}


def test_so101_form_keeps_conflicting_aliases_for_yaml_correction(page, monkeypatch):
    model = ConfigModel.from_yaml_text("camera_serial: first\ncamera: {serial: second}")
    page.view.load("SO-101", model, body_key="so101")
    warnings = []
    monkeypatch.setattr(config_view_module.ui, "notify", lambda message, **kwargs: warnings.append(message))
    page.view._controls["env.cfg.low_level.camera_serial"].set_value("desk")
    assert model.data == {"camera_serial": "first", "camera": {"serial": "second"}}
    assert "camera_serial" in warnings[0] and "camera.serial" in warnings[0]


def test_switching_detector_mode_rebuilds_only_relevant_fields(page):
    page.view._set("detector.mode", "remote")
    assert {path for path in page.view._controls if path.startswith("detector.endpoint.")} == {
        "detector.endpoint.url",
        "detector.endpoint.request_timeout_s",
    }
    assert not any("model_id" in path for path in page.view._controls)
    page.view._set("detector.mode", "local")
    assert "detector.local.gdino_model_id" in page.view._controls
    assert "detector.local.startup_timeout_s" in page.view._controls
    assert "detector.endpoint.url" not in page.view._controls


def test_save_dialog_prefills_local_name_and_warns_on_overwrite(page):
    page.view._open_save()
    assert page.view._save_name.value == f"{page.body_key}.local"
    assert page.view._save_hint.text == ""  # 尚不存在 → 无覆盖提示

    registry.save_body_config(page.body_key, page.view._save_name.value, _YAML)
    page.view._refresh_overwrite_hint()
    assert "覆盖" in page.view._save_hint.text


def test_save_as_option_writes_into_body_config_dir(page):
    page.view._open_save()
    page.view._save_name.set_value("bench")
    page.view._yaml.value = _YAML
    page.view._save_as_option()

    assert registry.body_config_path(page.body_key, "bench").read_text(encoding="utf-8") == _YAML
    assert page.saved == [True]  # 通知主页刷新「配置文件」下拉


def test_save_skips_invalid_yaml(page):
    page.view._open_save()
    page.view._save_name.set_value("broken")
    page.view._yaml.value = "a: ["
    page.view._save_as_option()

    assert not registry.body_config_path(page.body_key, "broken").exists()
    assert page.saved == []


def test_download_sends_editor_text_and_skips_invalid_yaml(page, monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(
        config_view_module.ui, "download", SimpleNamespace(content=lambda *args, **kwargs: calls.append(args))
    )

    page.view._yaml.value = _YAML
    page.view._download_yaml()
    assert calls == [(_YAML, f"{page.body_key}.yaml")]

    page.view._yaml.value = "a: ["
    page.view._download_yaml()
    assert len(calls) == 1  # 非法 YAML 不下载


def test_execution_mode_refreshes_fields_and_unset_defaults(page):
    view = page.view
    mode = "agent.execution.stepagent.mode"
    skills = "agent.modules.skills.enabled"
    feedback = "agent.modules.visual_feedback.enabled"
    assert mode not in view._controls
    assert view._controls[skills].value is True
    view._set("agent.execution.mode", "stepagent")
    assert mode in view._controls
    assert view._controls[skills].value is False
    assert view._controls[feedback].value is True
    view._set(mode, "tool")
    view._set("agent.execution.mode", "fastagent")
    assert mode not in view._controls
    assert feedback not in view._controls
    view._set("agent.execution.mode", "stepagent")
    assert view._controls[mode].value == "tool"


def test_fast_mode_keeps_explicit_feedback_visible_until_disabled(page):
    view = page.view
    feedback = "agent.modules.visual_feedback.enabled"
    view._set("agent.execution.mode", "stepagent")
    view._set(feedback, True)
    view._set("agent.execution.mode", "fastagent")
    assert feedback in view._controls
    assert not view._run_button.enabled
    assert "only supported by stepagent" in view._warn.text
    view._set(feedback, False)
    assert feedback not in view._controls
    assert view._run_button.enabled
