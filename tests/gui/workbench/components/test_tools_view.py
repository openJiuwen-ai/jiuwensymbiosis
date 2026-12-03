# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""tools_view:工具挂载、面板切换与硬件释放。"""

from __future__ import annotations

import pytest

from jiuwensymbiosis_gui.workbench.app_state import AppState
from jiuwensymbiosis_gui.workbench.pages.tools_view import _TOOLS, ToolsView

pytestmark = pytest.mark.usefixtures("isolate_runtime_dir")


@pytest.fixture
def tools(tmp_path):
    return ToolsView(AppState(workspace=str(tmp_path)))


def test_every_tool_gets_its_own_panel(tools):
    assert {key for key, _ in _TOOLS} == set(tools._panels)
    assert tools._calibration is not None
    assert tools._hardware is not None


def test_calibration_uses_the_tools_configuration_callback(tmp_path):
    opened: list[str] = []
    tools = ToolsView(AppState(workspace=str(tmp_path)), on_open_config=opened.append)

    tools._calibration._on_open_config("env.cfg.low_level.camera_serial")

    assert opened == ["env.cfg.low_level.camera_serial"]


def test_only_the_selected_panel_is_visible(tools):
    assert tools._panels["perception"].visible
    assert not tools._panels["calibration"].visible

    tools._select_tool("calibration")

    assert tools._panels["calibration"].visible
    assert not tools._panels["perception"].visible


def test_switching_tools_releases_the_one_being_left(tools, monkeypatch):
    """相机与机械臂总线是单占用的:切走时必须先放手,否则下一个工具连不上。"""
    stopped: list[str] = []
    monkeypatch.setattr(tools, "stop_preview", lambda **_kw: stopped.append("perception"))
    monkeypatch.setattr(tools._calibration, "stop", lambda **_kw: stopped.append("calibration"))

    tools._select_tool("calibration")
    assert stopped == ["perception"]

    tools._select_tool("perception")
    assert stopped == ["perception", "calibration"]


def test_reselecting_the_current_tool_does_not_stop_it(tools, monkeypatch):
    stopped: list[str] = []
    monkeypatch.setattr(tools, "stop_preview", lambda **_kw: stopped.append("perception"))
    tools._select_tool("perception")
    assert stopped == []


def test_release_hardware_covers_every_tool(tools, monkeypatch):
    """离开工具页、重启和开始运行都要释放三个工具持有的资源。"""
    stopped: list[str] = []
    monkeypatch.setattr(tools, "stop_preview", lambda **_kw: stopped.append("perception"))
    monkeypatch.setattr(tools._calibration, "stop", lambda **_kw: stopped.append("calibration") or True)
    monkeypatch.setattr(tools._hardware, "stop", lambda **_kw: stopped.append("hardware") or True)

    assert tools.release_hardware()
    assert stopped == ["perception", "calibration", "hardware"]


@pytest.mark.parametrize("blocked_tool", ["calibration", "hardware"])
def test_release_hardware_reports_a_tool_that_would_not_let_go(tools, monkeypatch, blocked_tool):
    """工具未释放设备时，调用方应收到失败，其他工具仍应收到停止请求。"""
    stopped: list[str] = []

    def stop(name: str) -> bool:
        stopped.append(name)
        return name != blocked_tool

    monkeypatch.setattr(tools._calibration, "stop", lambda **_kw: stop("calibration"))
    monkeypatch.setattr(tools._hardware, "stop", lambda **_kw: stop("hardware"))

    assert not tools.release_hardware()
    assert stopped == ["calibration", "hardware"]
