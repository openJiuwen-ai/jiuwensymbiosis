# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""hardware_view:确认门文案、关节读数渲染与越限提示。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jiuwensymbiosis_gui.workbench.app_state import AppState
from jiuwensymbiosis_gui.workbench.pages.hardware_view import _DOUBLE_TAP_S, HardwareView

_LIMITS = [
    {"name": "shoulder_pan", "low": -110.0, "high": 110.0},
    {"name": "elbow_flex", "low": -96.83, "high": 96.83},
]


def _limits_with_values(values: list[float | None]) -> list[dict]:
    """生产载荷把读数按关节名放进行里,不靠与 ``joints`` 同下标。"""
    rows = []
    for entry, value in zip(_LIMITS, values, strict=True):
        rows.append({**entry, "value": value})
    return rows


@pytest.fixture(autouse=True)
def isolate_runtime_dir(tmp_path, monkeypatch):
    """Keep local resource locks and runtime state inside pytest's temporary directory."""
    monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(tmp_path / "runtime"))


@pytest.fixture
def view(tmp_path):
    return HardwareView(AppState(workspace=str(tmp_path)))


def _fake_engine(**extra):
    calls: list[str] = []
    defaults = {
        "drain": list,
        "is_running": lambda: True,
        "confirm_release": lambda: calls.append("confirm"),
        "request_restore": lambda: calls.append("restore"),
        "stop": lambda: calls.append("stop"),
        "join": lambda timeout=None: None,
    }
    return SimpleNamespace(**{**defaults, **extra}), calls


def _space(*, repeat: bool = False):
    return SimpleNamespace(
        action=SimpleNamespace(keydown=True, keyup=False, repeat=repeat),
        key=SimpleNamespace(name=" ", space=True, escape=False, enter=False),
    )


class TestModeGate:
    def test_supported_body_gets_the_falling_warning_and_the_gate(self, view):
        view._on_mode({"mode": "hand_guiding"})

        assert "失去力矩" in view._hint.text
        assert "夹爪也会松开" in view._hint.text, "全松与标定示教不同，必须说清楚"
        assert view._btn_confirm.visible

    def test_unsupported_body_is_not_told_torque_will_drop(self, view):
        view._on_mode({"mode": "unsupported"})

        assert "失去力矩" not in view._hint.text
        assert not view._btn_confirm.visible, "没有可松的力矩就不该给确认按钮"

    def test_unknown_mode_falls_back_to_the_harmless_wording(self, view):
        view._on_mode({"mode": "something-new"})

        assert not view._btn_confirm.visible


class TestDoubleTapSpace:
    def test_one_tap_only_arms_the_confirm(self, view):
        view._engine, calls = _fake_engine()
        view._on_mode({"mode": "hand_guiding"})

        view._on_key(_space())

        assert calls == []
        assert "再按一下" in view._key_hint.text

    def test_second_tap_confirms(self, view):
        view._engine, calls = _fake_engine()
        view._on_mode({"mode": "hand_guiding"})

        view._on_key(_space())
        view._on_key(_space())

        assert calls == ["confirm"]

    def test_a_slow_second_tap_does_not_count(self, view):
        view._engine, calls = _fake_engine()
        view._on_mode({"mode": "hand_guiding"})

        view._on_key(_space())
        view._space_at -= _DOUBLE_TAP_S * 2
        view._on_key(_space())

        assert calls == []

    def test_held_key_repeats_are_ignored(self, view):
        view._engine, calls = _fake_engine()
        view._on_mode({"mode": "hand_guiding"})

        view._on_key(_space())
        view._on_key(_space(repeat=True))

        assert calls == []

    def test_space_restores_torque_once_guiding(self, view):
        view._engine, calls = _fake_engine()
        view._on_phase({"phase": "guiding", "msg": "已松开力矩"})

        view._on_key(_space())
        view._on_key(_space())

        assert calls == ["restore"]

    def test_space_does_nothing_with_no_armed_action(self, view):
        view._engine, calls = _fake_engine()

        view._on_key(_space())
        view._on_key(_space())

        assert calls == []


class TestJointReadout:
    def test_rows_are_built_once_and_then_only_updated(self, view):
        view._on_state(
            {"limits": _limits_with_values([1.0, 2.0]), "joints": [9.0, 9.0], "violations": [], "pose": None}
        )
        rows = dict(view._joint_rows)

        view._on_state(
            {"limits": _limits_with_values([3.0, 4.0]), "joints": [9.0, 9.0], "violations": [], "pose": None}
        )

        assert view._joint_rows == rows, "5Hz 重建整张表会让页面一直闪"
        assert view._joint_rows["shoulder_pan"]["value"].text.strip() == "3.00"
        assert view._joint_rows["elbow_flex"]["value"].text.strip() == "4.00"

    def test_violating_joint_is_flagged(self, view):
        view._on_state(
            {
                "limits": _limits_with_values([150.0, 0.0]),
                "joints": [0.0, 150.0],
                "violations": [{"name": "shoulder_pan", "direction": "调小"}],
                "pose": None,
            }
        )

        bad = view._joint_rows["shoulder_pan"]
        good = view._joint_rows["elbow_flex"]
        assert bad["note"].text == "超出软限位"
        assert bad["value"].text.strip() == "150.00"
        assert good["note"].text == ""
        assert good["value"].text.strip() == "0.00"

    def test_named_value_is_not_taken_from_the_vector_index(self, view):
        """包线缺键、行序与观测向量不一致时,行内数值仍跟关节名。"""
        limits = [
            {"name": "elbow_flex", "low": -96.83, "high": 96.83, "value": 1.5},
            {"name": "shoulder_pan", "low": -110.0, "high": 110.0, "value": 150.0},
        ]
        view._on_state(
            {
                "limits": limits,
                "joints": [150.0, 1.5, 0.4],
                "violations": [{"name": "shoulder_pan", "direction": "调小"}],
                "pose": None,
            }
        )
        assert view._joint_rows["elbow_flex"]["value"].text.strip() == "1.50"
        assert view._joint_rows["shoulder_pan"]["value"].text.strip() == "150.00"
        assert view._joint_rows["shoulder_pan"]["note"].text == "超出软限位"
        assert view._joint_rows["elbow_flex"]["note"].text == ""

    def test_a_joint_coming_back_into_range_clears_the_flag(self, view):
        view._on_state(
            {
                "limits": _limits_with_values([150.0, 0.0]),
                "violations": [{"name": "shoulder_pan", "direction": "调小"}],
                "pose": None,
            }
        )
        view._on_state({"limits": _limits_with_values([10.0, 0.0]), "violations": [], "pose": None})

        assert view._joint_rows["shoulder_pan"]["note"].text == ""

    def test_missing_readings_leave_the_table_alone(self, view):
        view._on_state(
            {"limits": _limits_with_values([None, None]), "joints": [1.0, 2.0], "violations": [], "pose": None}
        )

        assert view._joint_rows["shoulder_pan"]["value"].text == "—"


class TestOutcomes:
    def test_blocked_names_the_joint_and_the_direction(self, view):
        view._on_blocked({"violations": [{"name": "elbow_flex", "direction": "调大"}]})

        assert "elbow_flex 调大" in view._status.text
        assert "力矩没有恢复" in view._status.text

    def test_fatal_error_tells_the_operator_to_catch_the_arm(self, view):
        view._on_error({"reason": "restore_all_torque failed", "fatal": True})

        assert "用手托住" in view._hint.text
        assert view._hint.visible
        assert not view._btn_restore.visible

    def test_ordinary_error_goes_to_the_banner_not_the_danger_box(self, view):
        view._on_error({"reason": "串口打不开", "fatal": False})

        assert "串口打不开" in view._blocker.text
        assert not view._hint.visible

    def test_done_reports_the_arm_stayed_where_it_was_put(self, view):
        view._on_phase({"phase": "guiding", "msg": "已松开力矩"})
        view._on_done({"phase": "guiding"})

        assert "力矩已恢复" in view._status.text
        assert not view._btn_restore.visible


class TestHardwareRelease:
    def test_idle_view_has_nothing_to_release(self, view):
        assert view.stop() is True

    def test_a_running_engine_that_will_not_let_go_reports_false(self, view):
        view._engine, _ = _fake_engine()

        assert view.stop(wait=True) is False, "越限时恢复被拒,硬件并没有归还"

    def test_a_stopped_engine_reports_true(self, view):
        running = [True]

        def stop() -> None:
            running[0] = False

        view._engine, _ = _fake_engine(is_running=lambda: running[0], stop=stop)

        assert view.stop(wait=True) is True


class TestHardwareHolder:
    """Hardware control takes the arm through the same gate as a run, judged at the click."""

    @pytest.fixture
    def chat(self, view):
        from jiuwensymbiosis_gui.workbench import registry
        from tests.gui.workbench.host_chat import HostChat

        state = view._state
        state.current_body = registry.list_bodies()[0].key
        state.current_task = registry.list_tasks()[0].key
        chat = HostChat()
        state.host._tools.append(chat)  # what AppHost.start_chat does
        state.host._chat = chat
        return chat

    def test_the_connect_button_is_not_held_off_by_a_conversation(self, view, chat):
        chat.stopping = True
        view.refresh()
        assert not view._blocker.visible and view._btn_connect.enabled

    def test_an_idle_conversation_yields_when_connecting(self, view, chat, monkeypatch):
        started: list[object] = []
        monkeypatch.setattr(view._state.host, "start_tool", lambda tool, start=None: started.append(tool))

        view._connect()

        assert chat.shutdowns == [True] and len(started) == 1

    def test_a_conversation_running_a_turn_keeps_the_arm(self, view, chat, monkeypatch):
        from nicegui import ui

        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
        started: list[object] = []
        monkeypatch.setattr(view._state.host, "start_tool", lambda tool, start=None: started.append(tool))
        chat.turn_active = True

        view._connect()

        assert chat.shutdowns == [] and started == []
        assert len(notes) == 1 and "「对话」页正在执行一轮指令" in notes[0]

    def test_a_connect_that_cannot_start_leaves_an_idle_conversation_alone(self, view, chat, monkeypatch):
        """Its own conditions come first: with no task chosen nothing would start, so nothing yields."""
        from nicegui import ui

        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
        view._state.current_task = None

        view._connect()

        assert chat.shutdowns == [] and len(notes) == 1 and "选择" in notes[0]

    def test_a_connect_whose_preparation_fails_leaves_an_idle_conversation_alone(self, view, chat, monkeypatch):
        """Its admission is prepared before an idle conversation yields; a closing application refuses it."""
        from nicegui import ui

        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
        started: list[object] = []
        monkeypatch.setattr(view._state.host, "start_tool", lambda tool, start=None: started.append(tool))

        def closing(_workspace):
            raise RuntimeError("application is closing")

        monkeypatch.setattr(view._state.host, "runtime", closing)

        view._connect()

        assert chat.shutdowns == [] and chat.is_ready() and started == [] and view._engine is None
        assert len(notes) == 1 and "application is closing" in notes[0]

    def test_a_connect_whose_binding_cannot_be_frozen_leaves_an_idle_conversation_alone(self, view, chat, monkeypatch):
        """The binding is frozen before the claim, touching no hardware: the reason is told, nothing yields."""
        from nicegui import ui

        from jiuwensymbiosis.runtime import bindings

        notes: list[str] = []
        monkeypatch.setattr(ui, "notify", lambda message, **_kw: notes.append(str(message)))
        started: list[object] = []
        monkeypatch.setattr(view._state.host, "start_tool", lambda tool, start=None: started.append(tool))

        def unbindable(*_args, **_kwargs):
            raise ValueError("adapter 配置无法解析")

        monkeypatch.setattr(bindings, "prepare_binding", unbindable)

        view._connect()

        assert chat.shutdowns == [] and chat.is_ready() and started == [] and view._engine is None
        assert len(notes) == 1 and "adapter 配置无法解析" in notes[0]

    def test_a_finished_session_gives_the_connect_button_back(self, view, chat):
        """The engine reports done before its thread lets go; the button must not wait for a page change."""
        view._engine, _calls = _fake_engine()  # still running when ``done`` arrives
        view._btn_connect.disable()

        view._on_done({})

        assert view._btn_connect.enabled

    def test_another_program_holding_the_device_is_named_by_its_device(self, view, chat, other_program):
        """Only this workbench's holders are gated; another program's device is refused by the admission."""
        chat.end()  # nothing in this workbench holds the hardware

        view._connect()
        view._drain()

        shown = view._blocker.text
        assert other_program.held and other_program.held[0] in shown and "Error" not in shown
        assert view._btn_connect.enabled

    def test_this_workbench_holding_the_hardware_is_not_called_another_program(
        self, view, chat, another_operation_here
    ):
        chat.end()

        view._connect()
        view._drain()

        shown = view._blocker.text
        assert "本程序的另一个操作" in shown and "命令行" not in shown

    def test_a_body_that_cannot_release_torque_gives_the_connect_button_back(self, view, chat):
        """Unsupported mode disconnects at once and sends neither ``done`` nor ``error``."""
        view._btn_connect.disable()

        view._on_mode({"mode": "unsupported"})

        assert view._btn_connect.enabled
