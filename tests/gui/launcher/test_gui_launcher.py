# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Launcher entry points, plugin discovery, and dispatch."""

from __future__ import annotations

import subprocess
import sys
from importlib.machinery import ModuleSpec, SourceFileLoader
from importlib.util import module_from_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from jiuwensymbiosis_gui import launcher, startup
from jiuwensymbiosis_gui.plugin import GuiSpec, LaunchOptions, StartupError

_GUI_LAUNCHER = Path(__file__).resolve().parents[3] / "scripts" / "gui_launcher.py"


def _load_launcher():
    """把 scripts/gui_launcher.py 按文件路径加载成模块(它在 scripts/,不是可 import 的包)。"""
    file_loader = SourceFileLoader("jw_gui_launcher", str(_GUI_LAUNCHER))
    spec = ModuleSpec("jw_gui_launcher", file_loader, origin=str(_GUI_LAUNCHER))
    spec.has_location = True  # 让 module_from_spec 设好 __file__,供脚本内 os.path.abspath(__file__)
    launcher = module_from_spec(spec)
    file_loader.exec_module(launcher)
    return launcher


def test_launcher_file_exists():
    assert _GUI_LAUNCHER.is_file()


def test_import_failure_message_is_actionable():
    mod = _load_launcher()
    msg = mod._import_failure_message(ModuleNotFoundError("No module named 'jiuwensymbiosis'"))
    assert "conda activate" in msg
    assert ".[gui]" in msg
    assert "jiuwensymbiosis" in msg  # 透出异常摘要


def test_preferred_cjk_font_picks_first_available():
    available = {"fixed", "Noto Sans CJK SC", "SimHei"}
    assert startup._preferred_cjk_font(available) == "Noto Sans CJK SC"


def test_preferred_cjk_font_respects_priority():
    # 只装了较低优先级的:文泉驿优先于 SimHei
    assert startup._preferred_cjk_font({"SimHei", "WenQuanYi Micro Hei"}) == "WenQuanYi Micro Hei"


def test_preferred_cjk_font_falls_back_to_x11_core():
    # 无 Xft 的 Tk 只认得核心位图字体
    assert startup._preferred_cjk_font({"fixed", "gothic", "song ti"}) == "song ti"


def test_preferred_cjk_font_none_when_absent():
    assert startup._preferred_cjk_font({"fixed", "helvetica", "courier"}) is None


def test_nearest_native_px_picks_closest():
    # song ti 在目标 26 附近的原生位图字号
    assert startup._nearest_native_px(26, [16, 24, 25, 36]) == 25


def test_nearest_native_px_prefers_smaller_on_tie():
    # 距离相等时取较小的字号,避免弹窗过大
    assert startup._nearest_native_px(30, [24, 36]) == 24


def test_nearest_native_px_falls_back_to_target_when_no_bitmap():
    # TrueType/Xft:任意字号都平滑,没有"原生尺寸"约束,直接用目标像素
    assert startup._nearest_native_px(26, []) == 26


def test_old_module_entry_forwards_to_unified_launcher(monkeypatch):
    calls: list[str] = []
    launcher_module = ModuleType("jiuwensymbiosis_gui.__main__")
    launcher_module.main = lambda: calls.append("called") or 23
    monkeypatch.setitem(sys.modules, launcher_module.__name__, launcher_module)

    from jiuwensymbiosis.gui import __main__ as old_entry

    assert old_entry.main() == 23
    assert calls == ["called"]


def _entry(key, spec):
    return SimpleNamespace(name=key, load=lambda: lambda: spec)


def test_list_never_imports_framework_or_core():
    code = """
import sys
from jiuwensymbiosis_gui.launcher import main
assert main(["--list-guis"]) == 0
assert "nicegui" not in sys.modules
assert "jiuwensymbiosis" not in sys.modules
assert "jiuwensymbiosis_gui.workbench.app" not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "workbench" in result.stdout


def test_metadata_listing_does_not_load_targets(monkeypatch):
    spec = GuiSpec("example", "Example", 1, "missing_ui_dependency.app:main")
    monkeypatch.setattr(launcher, "entry_points", lambda **kw: [_entry("example", spec)])
    specs, errors = launcher.discover_guis()
    assert specs["example"] == spec
    assert errors == {}


def test_duplicate_key_is_rejected(monkeypatch):
    monkeypatch.setattr(launcher, "entry_points", lambda **kw: [_entry("workbench", None)])
    with pytest.raises(StartupError, match="重复"):
        launcher.discover_guis()


def test_incompatible_plugin_does_not_hide_other_plugins(monkeypatch):
    monkeypatch.setattr(
        launcher,
        "entry_points",
        lambda **kw: [
            _entry("broken", GuiSpec("broken", "Broken", 999, "broken:main")),
            _entry("example", GuiSpec("example", "Example", 1, "example:main")),
        ],
    )
    specs, errors = launcher.discover_guis()
    assert set(specs) == {"workbench", "example"}
    assert "版本" in errors["broken"]


def test_selected_plugin_receives_normalized_options(monkeypatch, tmp_path):
    config = tmp_path / "robot.yaml"
    config.write_text("adapter: piper\n")
    spec = GuiSpec("example", "Example", 1, "example:main")
    monkeypatch.setattr(launcher, "discover_guis", lambda: ({"example": spec}, {}))
    calls = []
    monkeypatch.setattr(launcher, "_load_target", lambda target: lambda options: calls.append((target, options)) or 0)
    assert launcher.main(["--gui", "example", "--config", str(config), "--port", "8811", "--no-browser"]) == 0
    target, options = calls[0]
    assert target == "example:main"
    assert options.config_path == config.resolve()
    assert options.gui == "example" and options.port == 8811 and not options.open_browser


def test_unknown_gui_never_falls_back(monkeypatch):
    monkeypatch.setattr(launcher, "entry_points", lambda **kw: [])
    monkeypatch.setattr(launcher, "_load_target", lambda target: pytest.fail("must not launch"))
    assert launcher.main(["--gui", "missing", "--no-browser"]) == 1


def test_restart_preserves_all_options(tmp_path):
    options = LaunchOptions(
        "example", tmp_path / "robot.yaml", tmp_path / "space", "127.0.0.2", 8899, True, tmp_path / "ui.yaml"
    )
    args = options.arguments(restart=True)
    assert args == [
        "--gui",
        "example",
        "--host",
        "127.0.0.2",
        "--port",
        "8899",
        "--config",
        str(tmp_path / "robot.yaml"),
        "--workspace",
        str(tmp_path / "space"),
        "--gui-config",
        str(tmp_path / "ui.yaml"),
        "--no-browser",
    ]
    assert options.open_browser
