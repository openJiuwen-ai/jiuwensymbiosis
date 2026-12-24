# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""对话页:和机械臂说话,看着它一步步做。

版面照 codex 那种读法排,不是聊天软件那种:只有操作员说的话是右侧灰色胶囊,机械臂说的话
是整幅正文(没有气泡、没有头像、没有"谁说的"标签);中间那些"它去做了什么"压成一行灰字,
默认不占视觉重量,想看细节再点开。配色沿用本程序既有的那套(状态徽章取 ``STATUS_COLORS``,
灰阶取 Tailwind 的 gray-*)。

等模型的时候,流的末尾挂一条走秒的等待线,它分两段说:一个字都还没回来是 ``等待模型 12s``
(请求在服务端排队),开始吐思考才是 ``思考中 3s``。这两段时间差一个数量级且都会发生,混成
一个数会让一次 80 秒的排队读起来像「它想了 80 秒」。

思考与答话都逐 chunk 显示,整段落地时再换成定稿:思考换成一条可点开的 ``思考 3s``(只算它
真的在吐字的那段),答话换成渲染好的 markdown。一个字都没吐就把等待线撤掉 —— 不给一个点开
是空的箭头。一轮里模型被调用多次(想 → 调工具 → 再想),于是这些行也有多条,各自留在它发生
的位置上,被工具行隔开。

所有更新来自 ``ChatEngine`` 的事件队列,由 ``ui.timer`` 周期 ``drain()`` 后应用 ——
跨线程只经这一个队列,和运行页一样。
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import markdown2
from nicegui import ui

from jiuwensymbiosis.utils.logging import get_logger
from jiuwensymbiosis_gui.workbench.chat_engine import ChatEngine
from jiuwensymbiosis_gui.workbench.diagnostics import Diagnosis, diagnose
from jiuwensymbiosis_gui.workbench.run_status import STATUS_COLORS

logger = get_logger(__name__)

__all__ = ["ChatView"]

_CHECK_ICONS = {"running": "⏳", "ok": "✅", "fail": "❌", "stopped": "⏹"}
_CHECK_CLASSES = {
    "running": "text-gray-600",
    "ok": "text-green-700",
    "fail": "text-red-700",
    "stopped": "text-gray-600",
}

# Enter sends, Shift+Enter breaks the line; the Enter that confirms an IME candidate (Chinese
# input) is part of typing, not a send.
_ENTER_SENDS_JS = "(e) => { if (e.isComposing || e.keyCode === 229) return; e.preventDefault(); emit(); }"

# Model text may carry an image link (for example echoed from a tool result); rendering it
# would make the browser fetch an arbitrary URL on its own, so the image is replaced by a
# placeholder (its URL and alt text are dropped).
_RENDERED_IMAGE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_IMAGE_PLACEHOLDER = "[图片未加载]"

# 一行工具调用的灰度。正文是黑的,这些是"顺带发生的事",不该和答话抢注意力。
_MUTED = "text-sm text-gray-500"
_MUTED_FAIL = "text-sm text-red-600"

# 连着、没在动、可以说下一句 —— 相机下方那条叙述在这个状态下的说法,只此一份。
_IDLE = "已连接，等待指令"
# 本页没在显示宿主正进行的那段对话(被别的页面接回,或本页从没显示过它)时的说法。已显示的旧消息留在本页。
_ELSEWHERE = (
    "有一段对话正在进行，本页不再接收、显示它的新消息，也不能在此发话；仍可在此点「■ 结束对话」结束它，刷新本页可接回。"
)
# 对话已被要求结束、还在放开机械臂。
_STOPPING = "正在结束…"
_STOPPING_ELSEWHERE = "有一段对话正在结束并放开机械臂…"
# 对话已结束但机械臂没确认放开。宿主此时拒绝退出和重启,所以不提"重启程序"。
_UNRELEASED = "上一段对话已结束，但机械臂未确认放开，资源仍被保留，此时也不能重启或退出；请检查机械臂与连接的实际状态，核对占用记录。"
# 机械臂未确认放开时，诊断卡在原因之后附上的最近日志行数（含释放尝试记下的日志），和多出的一步。
_RELEASE_TAIL_LINES = 20
_CHECK_RELEASE = "检查机械臂与连接的实际状态，确认已停下、放开后，核对占用记录再开始。"
# 对话没有出错（停止、正常结束）、只是机械臂未确认放开时，诊断卡的标题。
_UNRELEASED_TITLE = "机械臂未确认放开"


class ChatView:
    """对话页视图。``on_start`` 请求开始一段对话(上层负责要回硬件)。

    ``on_stop`` 结束的是应用宿主手里那段对话,``host_chat`` 读出它;所以任何页面都能结束它,
    哪怕本页没在显示(被别的页面接回,或本页打开时还没有对话)。
    """

    def __init__(
        self,
        *,
        on_start: Callable[[], None],
        on_stop: Callable[[], None] = lambda: None,
        on_start_live: Callable[[], None] | None = None,
        host_chat: Callable[[], ChatEngine | None] = lambda: None,
    ) -> None:
        """搭建状态条、画面、对话流与输入框,并挂上拉取事件的定时器。"""
        self._on_start = on_start
        self._on_start_live = on_start_live
        self._on_stop = on_stop
        self._host_chat = host_chat
        self._engine: ChatEngine | None = None
        # The host's conversation this page mirrors while it shows none of its own, and the
        # (conversation, phase) last put on screen for it; see ``_follow_host``.
        self._followed: Any = None
        self._following: tuple[Any, str] | None = None
        # This page has shown that its conversation is ending (the controls are off until it ends).
        self._stopping_shown = False
        self._running = False
        self._t0 = 0.0
        self._rows: dict[int, Any] = {}
        self._details: dict[int, Any] = {}
        self._step_frames: dict[int, str] = {}
        self._latest_uri = ""
        self._viewing_past = False
        self._check_chips: dict[str, Any] = {}
        self._last_assistant = ""
        # 流末尾那条等待线:正在等一次模型调用。它一次只存在一条,走秒的抬头 + 流式思考
        # 边吐边填的正文。``_think_t0`` 在第一个思考碎片到达时才落,所以「排队等首字」与
        # 「真的在想」是两段时间,报出去的 ``思考 Ns`` 只算后者。
        self._pending: Any = None
        self._pending_head: Any = None
        self._pending_body: Any = None
        self._pending_t0 = 0.0
        self._think_t0: float | None = None
        self._think_last = 0.0
        # 正在流式落地的答话(纯文本);``assistant`` 到了换成渲染好的 markdown。
        self._live_answer: Any = None
        # The thought this model call already settled from its stream (an answer started); the
        # whole ``thinking`` that follows fills it in instead of adding a second one.
        self._streamed_thought: Any = None
        # The step whose picture is on the camera (None = live), and the step still owed its
        # post-action frame: ``step_finished`` arrives before that frame does.
        self._viewed_step: int | None = None
        self._frame_owed_to: int | None = None
        self._dedicated_frames: set[int] = set()
        # Whether this conversation got connected, so its end reads "stopped midway", not "never started".
        self._was_ready = False

        self._dispatch: dict[str, Callable[[Any], None]] = {
            "chat_started": self._on_chat_started,
            "check": self._on_check,
            "chat_ready": self._on_chat_ready,
            "turn_started": self._on_turn_started,
            "user_said": self._on_user_said,
            "live_status": self._on_live_status,
            "live_error": self._on_live_error,
            "live_done": lambda _: self._on_live_status({"text": "已完成，等待指令"}),
            "thinking_delta": self._on_thinking_delta,
            "thinking": self._on_thinking,
            "answer_delta": self._on_answer_delta,
            "assistant": self._on_assistant,
            "step_started": self._on_step_started,
            "step_finished": self._on_step_finished,
            "frame": self._on_frame,
            "step_frame": self._on_step_frame,
            "narration": self._on_narration,
            "safety_event": self._on_safety_event,
            "log": self._on_log,
            "turn_finished": self._on_turn_finished,
            "chat_finished": self._on_chat_finished,
            "cleanup_wait": self._on_cleanup_wait,
            "gap": self._on_gap,
        }

        self._build()
        ui.timer(0.1, self._drain)
        ui.timer(0.5, self._tick)
        # A dropped browser connection only stops this page from showing the conversation; the
        # application host keeps it, and a reopened page attaches to it again (resume). NiceGUI 2.x
        # calls this only once the page failed to reconnect in time (and then deletes the page);
        # NiceGUI 3 calls it on every drop, after which the same page may come back.
        ui.context.client.on_disconnect(self._detach)

    # ------------------------------------------------------------------ 布局
    def _build(self) -> None:
        with ui.row().classes("w-full items-center gap-3"):
            self._header = ui.label("对话").classes("text-base grow")
            self._badge = ui.label()
            self._set_badge("准备中")
            self._timer_label = ui.label("00:00").classes("font-mono")
            self._live_mode = ui.checkbox("实时指令") if self._on_start_live is not None else None
            self._start_btn = ui.button("▶ 开始对话", on_click=self._on_start_clicked).props("color=primary")
            self._stop_btn = ui.button("■ 结束对话", on_click=self._on_stop_clicked).props("color=negative")
            self._stop_btn.disable()

        self._banner = (
            ui.label().classes("w-full").style("background:#fff3cd; color:#7a5b00; padding:6px; border-radius:4px;")
        )
        self._banner.set_visibility(False)

        with ui.row().classes("w-full items-center gap-3") as self._checks_row:
            ui.label("运行前检查:").classes("text-sm text-gray-600")
            self._checks_host = ui.row().classes("items-center gap-3")
        self._checks_row.set_visibility(False)

        ui.add_head_html("<style>.jw-cam img{object-fit:contain;}</style>")
        with ui.row().classes("w-full no-wrap gap-4"):
            with ui.column().classes("w-1/3 gap-1"):
                self._camera = (
                    ui.interactive_image().classes("w-full rounded jw-cam").style("background:#111; height:38vh;")
                )
                self._live_btn = ui.button("↩ 回到最终画面", on_click=self._back_to_live).props("flat dense")
                self._live_btn.set_visibility(False)
                self._narration = (
                    ui.label("—").classes("w-full text-center font-bold").style("font-size:16px; padding:6px;")
                )
            with ui.column().classes("w-2/3 gap-3"):
                # 正文区不画边框:边框是给控件用的,这里是一篇越来越长的记录。
                with ui.scroll_area().classes("w-full") as self._scroll:
                    self._stream = ui.column().classes("w-full gap-3 pr-3")
                    with self._stream:
                        self._empty = ui.label("点「开始对话」连接机械臂。").classes(_MUTED)
                self._scroll.style("height:46vh")
                with ui.column().classes("w-full gap-1 border rounded-xl px-3 py-2"):
                    self._input = (
                        ui.textarea(placeholder="输入指令或问题")
                        .classes("w-full")
                        .props("borderless autogrow dense input-class=text-sm")
                    )
                    # ``.exact`` = 没有按任何修饰键:于是回车发送、Shift+回车换行;输入法选词的回车不算。
                    self._input.on("keydown.enter.exact", self._send, js_handler=_ENTER_SENDS_JS)
                    with ui.row().classes("w-full items-center justify-end"):
                        self._send_btn = (
                            ui.button("发送", on_click=self._send).props("dense color=primary").classes("w-28")
                        )
                self._set_input_enabled(False)

        self._drawer = ui.expansion("运行详情(原始日志 / 安全事件 / 错误诊断)", value=False).classes("w-full")
        with self._drawer:
            with ui.tabs() as self._tabs:
                log_tab = ui.tab("原始日志")
                safety_tab = ui.tab("安全事件")
                self._diag_tab = ui.tab("错误诊断")
            with ui.tab_panels(self._tabs, value=log_tab).classes("w-full"):
                with ui.tab_panel(log_tab):
                    self._log = ui.log(max_lines=1000).classes("w-full font-mono text-xs").style("height:15vh")
                with ui.tab_panel(safety_tab):
                    self._safety = ui.log(max_lines=400).classes("w-full font-mono text-xs").style("height:15vh")
                with ui.tab_panel(self._diag_tab):
                    self._diag_title = ui.label("").classes("text-red-700 font-bold text-base")
                    self._diag_cause = ui.label("").classes("whitespace-pre-wrap")
                    self._diag_steps = ui.html("").classes("whitespace-pre-wrap")

    # ------------------------------------------------------------------ 生命周期
    def attach(self, engine: ChatEngine) -> None:
        """接管一段新对话:清空视图、置「运行中」,然后启动引擎线程。"""
        self._reset()
        self._engine = engine
        self._was_ready = False
        self._running = True
        self._stopping_shown = False
        self._t0 = time.monotonic()
        self._set_badge("运行中")
        self._narration.set_text("正在连接机械臂…")
        self._start_btn.disable()
        self._stop_btn.enable()
        engine.viewer = self
        engine.start()

    def resume(self, engine: ChatEngine) -> None:
        """接回应用宿主仍持有的对话(页面刷新或重开后):之前的消息不再显示,之后的照常。

        接回的那一页成为唯一显示它的页面;先前显示它的页面随即停用输入,但仍能结束它(见 ``_drain``)。
        对话已结束、只是机械臂还没确认放开时不假装它还在进行,如实说明。
        """
        self._reset()
        if not engine.is_running():
            self._engine = None
            self._running = False
            self._followed, self._following = engine, (engine, "unreleased")
            self._show_followed(engine, "unreleased")
            return
        self._engine = engine
        self._was_ready = engine.is_ready()
        self._running = True
        self._stopping_shown = False
        self._t0 = time.monotonic()
        self._set_badge("运行中")
        self._narration.set_text("已接回进行中的对话（之前的消息不在此页显示）")
        self._start_btn.disable()
        self._stop_btn.enable()
        self._set_input_enabled(engine.accepts_text())
        engine.viewer = self
        if engine.is_stopping():
            self._show_stopping()

    def _detach(self) -> None:
        """浏览器断开:本页不再显示这段对话,对话本身由应用宿主继续持有。

        NiceGUI 2.x 只在页面超时未重连、随即被删除时调用这里;NiceGUI 3 每次断开都会调用,
        之后同一页可能回来 —— 那时 ``_still_viewing`` 把它认领回来,而不是当成被别的页面接管。
        """
        engine = self._engine
        if engine is not None and engine.viewer is self:
            engine.viewer = None

    def is_showing(self, engine: Any) -> bool:
        """本页是否正显示 ``engine`` 这段对话(只有它能因离开本页而结束对话)。"""
        return engine is not None and engine.viewer is self and self._engine is engine

    def _still_viewing(self, engine: ChatEngine) -> bool:
        """本页是否仍显示 ``engine``;被别的页面接回就停用本页并返回 False。

        ``viewer`` 为空说明是本页自己断开时清掉的,而本页又回来了(NiceGUI 3 的断开语义):认领回来。
        """
        if engine.viewer is None:
            engine.viewer = self
        elif engine.viewer is not self:
            self._lose_view()
            return False
        return True

    def _lose_view(self) -> None:
        """另一页接回了这段对话:本页不再显示它、也不再从这里发话,但仍能结束它(见 ``_follow_host``)。"""
        self._engine = None
        self._settle_pending()
        self._running = False
        self._set_input_enabled(False)
        self._following = None
        self._follow_host()

    def _follow_host(self) -> None:
        """While this page shows no conversation of its own, mirror the one the host owns.

        It is followed by identity, not by a running flag: one conversation can end and the next start
        between two polls. This page's own conversation does not count — its end event arrives before
        its thread exits, and that outcome stays as shown. Once the followed conversation has let go,
        its outcome is shown once and the page is left alone.
        """
        chat = self._host_chat()
        if chat is not None and chat is not self._engine:
            self._followed = chat
            phase = ("stopping" if chat.is_stopping() else "running") if chat.is_running() else "unreleased"
        elif self._followed is not None:
            chat, phase, self._followed = self._followed, "released", None
        else:
            return
        if self._following == (chat, phase):
            return
        self._following = (chat, phase)
        self._show_followed(chat, phase)

    def _show_followed(self, chat: Any, phase: str) -> None:
        """Put the followed conversation's ``phase`` on screen; only a running one can be ended from here."""
        self._set_input_enabled(False)
        self._stop_btn.set_enabled(phase == "running")
        self._start_btn.set_enabled(phase in ("unreleased", "released"))
        if phase in ("running", "stopping"):
            self._set_badge("已在别处")
            self._narration.set_text(_ELSEWHERE if phase == "running" else _STOPPING_ELSEWHERE)
            return
        outcome = getattr(chat, "outcome", None) or {}
        if phase == "unreleased" or outcome.get("cleanup_blocked"):
            self._set_badge("失败")
            self._narration.set_text(_UNRELEASED)
            if outcome.get("cleanup_blocked"):  # why, and what the release attempt logged, as the page that showed it
                self._show_diagnosis(_ending_card(outcome))
        elif outcome.get("ok"):
            self._set_badge("已停止")
            self._narration.set_text("对话已结束，机械臂已放开")
        else:
            self._set_badge("失败")
            self._narration.set_text("对话因出错结束，机械臂已放开；原因显示在显示它的页面上")

    def _show_stopping(self) -> None:
        """This page's conversation was asked to end (here or elsewhere): nothing more can be sent or ended."""
        self._stopping_shown = True
        self._set_input_enabled(False)
        self._stop_btn.disable()
        self._narration.set_text(_STOPPING)

    def _stopping(self) -> bool:
        engine = self._engine
        return engine is not None and engine.is_stopping()

    def _reset(self) -> None:
        self._rows.clear()
        self._details.clear()
        self._step_frames.clear()
        self._dedicated_frames.clear()
        self._viewed_step = None
        self._frame_owed_to = None
        self._latest_uri = ""
        self._viewing_past = False
        self._last_assistant = ""
        self._pending = None
        self._think_t0 = None
        self._live_answer = None
        self._streamed_thought = None
        self._check_chips.clear()
        self._checks_host.clear()
        self._checks_row.set_visibility(False)
        self._stream.clear()
        self._log.clear()
        self._safety.clear()
        self._banner.set_visibility(False)
        self._live_btn.set_visibility(False)
        self._narration.set_text("—")
        self._diag_title.set_text("")
        self._diag_cause.set_text("")
        self._diag_steps.set_content("")

    def _drain(self) -> None:
        engine = self._engine
        if engine is not None and self._still_viewing(engine):
            for tag, payload in engine.drain():
                handler = self._dispatch.get(tag)
                if handler is None:
                    continue
                try:
                    handler(payload)
                except Exception:  # one bad event must not drop the rest (``turn_finished`` among them)
                    logger.exception("chat view failed to apply %s", tag)
            # Ended from another page or by the host: show it here as well, before its end event comes.
            if self._running and not self._stopping_shown and engine.is_stopping():
                self._show_stopping()
        if not self._running:  # this page shows no running conversation; one may run elsewhere
            self._follow_host()

    # ------------------------------------------------------------------ 事件
    def _on_chat_started(self, meta: dict) -> None:
        self._header.set_text(f"对话 · {meta.get('body', '')}")
        self._set_badge("运行中")

    def _on_check(self, info: dict) -> None:
        key = str(info.get("key", ""))
        status = str(info.get("status", ""))
        self._checks_row.set_visibility(True)
        chip = self._check_chips.get(key)
        if chip is None:
            with self._checks_host:
                chip = ui.label()
            self._check_chips[key] = chip
        chip.set_text(f"{_CHECK_ICONS.get(status, '')} {info.get('label', '')}")
        chip.classes(replace=f"text-sm {_CHECK_CLASSES.get(status, 'text-gray-600')}")

    def _on_chat_ready(self, _info: dict) -> None:
        self._was_ready = True
        if not self._stopping():
            self._narration.set_text(_IDLE)
        self._stream.clear()
        # A stop may already be on its way (pressed while connecting): then the input stays off.
        self._set_input_enabled(self._accepts_text())

    def _on_turn_started(self, info: dict) -> None:
        self._set_input_enabled(False)
        self._last_assistant = ""
        self._live_answer = None  # a failed turn's partial reply stays visible; this turn streams anew
        self._on_user_said(info)
        self._arm_pending()

    def _on_user_said(self, info: dict) -> None:
        with self._stream, ui.row().classes("w-full justify-end"):
            ui.label(str(info.get("text", ""))).classes(
                "max-w-[85%] rounded-2xl bg-gray-100 px-4 py-2 text-sm whitespace-pre-wrap"
            )
        self._autoscroll()

    def _on_live_status(self, info: dict) -> None:
        self._settle_pending()
        text = str(info.get("text", ""))
        self._on_narration(text)
        if info.get("note"):
            with self._stream:
                ui.label(text).classes(_MUTED)
            self._autoscroll()

    def _on_live_error(self, info: dict) -> None:
        self._on_live_status({"text": info.get("error", ""), "note": True})

    def _arm_pending(self) -> None:
        """在流末尾挂一条走秒的「思考中」,等这一次模型调用出结果。

        叙述一并改口:上一步的动作已经做完了,机械臂此刻没在动。结束中不会再有模型调用,不挂。
        """
        if self._pending is not None or self._stopping():
            return
        self._pending_t0 = time.monotonic()
        self._think_t0 = None
        self._streamed_thought = None
        with self._stream:
            with ui.column().classes("w-full gap-0") as self._pending:
                self._pending_head = ui.label("等待模型 0s").classes(_MUTED)
                self._pending_body = ui.label("").classes(
                    "whitespace-pre-wrap text-xs text-gray-500 border-l-2 border-gray-200 pl-3 mt-1"
                )
        self._pending_body.set_visibility(False)
        self._narration.set_text("思考中…")
        self._autoscroll()

    def _settle_pending(self, *, superseded: bool = False) -> float | None:
        """收掉那条等待线,返回模型真正吐思考的时长;一个思考碎片都没到就是 ``None``(不知道)。

        流式吐过的字就地留成一条可点开的思考,除非整段马上要顶上来(``superseded``)。
        一个字都没吐就不留痕迹 —— 点开是空的箭头等于骗人。
        """
        if self._pending is None:
            return None
        # 排队等首字的那段不算思考:它是服务端的队列,不是模型在想。没有碎片就量不出思考时长,
        # 不能拿排队时长顶上(整段一次性返回的推理会被读成"想了 80 秒")。
        elapsed = self._think_last - self._think_t0 if self._think_t0 is not None else None
        streamed = self._pending_body.text
        self._stream.remove(self._pending)
        self._pending = None
        if streamed and not superseded:
            self._streamed_thought = self._add_thought(streamed, elapsed)
        return elapsed

    def _on_thinking_delta(self, piece: str) -> None:
        """流式思考的一个片段。整段由 ``thinking`` 收口,这里只是过程,所以摊开给人看。"""
        if self._pending is None:
            return
        self._think_last = time.monotonic()
        if self._think_t0 is None:
            self._think_t0 = self._think_last
        self._pending_body.set_text(self._pending_body.text + str(piece))
        self._pending_body.set_visibility(True)
        self._autoscroll()

    def _on_answer_delta(self, piece: str) -> None:
        """答话开始吐字:思考那一段到此为止,就地了结,然后边吐边写正文。"""
        self._settle_pending()
        if self._live_answer is None:
            with self._stream:
                self._live_answer = ui.label("").classes("w-full text-sm leading-relaxed whitespace-pre-wrap")
        self._live_answer.set_text(self._live_answer.text + str(piece))
        self._autoscroll()

    def _on_thinking(self, text: str) -> None:
        """一段思考整个落地,换掉流式过程里那份,留在它发生的位置上。

        答话先开始吐字时,流式的那份已就地留成一条思考;整段到了只补全它,不再加第二条。
        """
        elapsed = self._settle_pending(superseded=True)
        if self._streamed_thought is not None:
            self._streamed_thought.set_text(str(text))
            self._streamed_thought = None
            return
        self._add_thought(str(text), elapsed)

    def _add_thought(self, text: str, elapsed: float | None) -> Any:
        """Add a collapsed thought to the stream; returns its body label."""
        with self._stream:
            with ui.column().classes("w-full gap-0"):
                row = ui.row().classes("items-center gap-2 cursor-pointer")
                with row:
                    title = "⌄ 思考" if elapsed is None else f"⌄ 思考 {elapsed:.0f}s"
                    header = ui.label(title).classes(_MUTED)
                body = ui.label(text).classes(
                    "whitespace-pre-wrap text-xs text-gray-500 border-l-2 border-gray-200 pl-3 mt-1"
                )
        body.set_visibility(False)
        row.on("click", lambda _e: self._toggle_thought(header, body))
        self._autoscroll()
        return body

    def _on_assistant(self, text: str) -> None:
        """整段答话落地,换掉流式过程里那份纯文本 —— 两者是同一段,定稿才排版。"""
        self._settle_pending()
        if self._live_answer is not None:
            self._stream.remove(self._live_answer)
            self._live_answer = None
        self._last_assistant = str(text).strip()
        # Model text can echo tool or perception content, so raw HTML in it is escaped, not rendered
        # (ui.markdown passes it through); same rendering as the simulation page's replies.
        rendered = markdown2.markdown(self._last_assistant, safe_mode="escape", extras=["tables", "fenced-code-blocks"])
        # Raw HTML is escaped above, so any <img> left came from markdown image syntax.
        rendered = _RENDERED_IMAGE.sub(_IMAGE_PLACEHOLDER, str(rendered))
        with self._stream:
            ui.html(rendered).classes("nicegui-markdown w-full text-sm leading-relaxed")
        self._autoscroll()

    def _on_step_started(self, info: dict) -> None:
        self._settle_pending()
        idx = int(info.get("index", len(self._rows) + 1))
        label = info.get("label", info.get("tool", ""))
        with self._stream:
            with ui.column().classes("w-full gap-0"):
                row = ui.row().classes("items-center gap-2 cursor-pointer")
                with row:
                    header = ui.label(f"⊙ {label}").classes(_MUTED)
                detail = ui.label(self._format_detail(info, running=True)).classes(
                    "whitespace-pre-wrap font-mono text-xs text-gray-600 border-l-2 border-gray-200 pl-3 mt-1"
                )
        detail.set_visibility(False)
        row.on("click", lambda _e, i=idx: self._toggle_detail(i))
        self._rows[idx] = header
        self._details[idx] = detail
        self._autoscroll()

    def _on_step_finished(self, info: dict) -> None:
        idx = int(info.get("index", len(self._rows)))
        ok = bool(info.get("ok"))
        label = info.get("label", info.get("tool", ""))
        header = self._rows.get(idx)
        if header is not None:
            header.set_text(f"{'✓' if ok else '✕'} {label}   {info.get('duration_s', 0.0):.1f}s")
            header.classes(replace=_MUTED if ok else _MUTED_FAIL)
        detail = self._details.get(idx)
        if detail is not None:
            detail.set_text(self._format_detail(info, running=False))
        # 动作后的画面紧随其后才到;先用此刻的画面占位,到了再换(见 _on_frame)。
        self._step_frames.setdefault(idx, self._latest_uri)
        self._frame_owed_to = idx
        if info.get("live"):
            self._settle_pending()
        else:
            # 普通对话会把动作结果交回模型，由模型决定下一步。
            self._arm_pending()

    def _on_frame(self, uri: str) -> None:
        self._latest_uri = uri
        owed, self._frame_owed_to = self._frame_owed_to, None
        if owed is not None and owed not in self._dedicated_frames:
            self._show_step_frame(owed, uri)
        if not self._viewing_past:
            self._camera.set_source(uri)

    def _on_step_frame(self, payload: dict) -> None:
        """一步的专属画面(检测叠加图)优先于动作后的实时帧;正在看这一步就立即换上。"""
        idx = int(payload.get("index", -1))
        uri = payload.get("uri", "")
        if idx >= 0 and uri:
            self._dedicated_frames.add(idx)
            self._show_step_frame(idx, uri)

    def _show_step_frame(self, idx: int, uri: str) -> None:
        self._step_frames[idx] = uri
        if self._viewed_step == idx:
            self._camera.set_source(uri)

    def _on_narration(self, text: str) -> None:
        if not self._stopping():  # a step announced before the stop must not cover "正在结束…"
            self._narration.set_text(text)

    def _on_safety_event(self, info: dict) -> None:
        detail = info.get("detail", "")
        self._banner.set_text(f"⚠️ 安全护栏拦截:{detail}")
        self._banner.set_visibility(True)
        self._safety.push(f"[{info.get('rail', '')}/{info.get('kind', '')}] {detail}")

    def _on_log(self, record: dict) -> None:
        self._log.push(f"{record.get('level', '')} {record.get('name', '')}: {record.get('msg', '')}")

    def _on_turn_finished(self, info: dict) -> None:
        self._settle_pending()
        live, self._live_answer = self._live_answer, None
        if info.get("stopped"):
            if live is not None:  # the stop cut this reply off: it stays, but does not read as a full answer
                with self._stream:
                    ui.label("（对话已结束，这段回答没有说完）").classes(_MUTED)
            return
        # 叙述写的是"它正在做什么",最后停在这一轮最后一步上;轮次结束后那句话就不成立了。
        # 已在结束时它说的是"正在结束…",那句仍然成立。
        if not self._stopping():
            self._narration.set_text(_IDLE)
        if not info.get("ok"):
            error = str(info.get("error", ""))
            code = str(info.get("error_code") or "")
            with self._stream:
                ui.label(_brief(error, code=code)).classes("w-full text-sm text-red-600 whitespace-pre-wrap")
            self._log.push(f"ERROR 对话轮次失败: {error}")
            self._show_diagnosis(diagnose(error, code=code))
            self._autoscroll()
            self._set_input_enabled(self._accepts_text())
            return
        # 最后一次 LLM 文本通常就是最终回答;一模一样再排一遍是重复,不是强调。
        output = _final_output(info.get("result"))
        if output and output != self._last_assistant:
            self._on_assistant(output)
        # A stop may have landed while this turn was finishing: then the input stays off.
        self._set_input_enabled(self._accepts_text())

    def _on_cleanup_wait(self, info: dict) -> None:
        pending = "、".join(str(item) for item in info.get("pending_work", []))
        self._narration.set_text(f"正在等待进行中的硬件调用结束（{pending}），之后放开机械臂…")

    def _on_gap(self, payload: dict) -> None:
        """事件队列溢出丢了旧事件:如实提示,并按引擎此刻的状态重设输入框(可能丢了 chat_ready)。"""
        self._log.push(f"WARNING 界面事件流有缺口，已丢弃 {int(payload.get('dropped', 0))} 条旧事件。")
        if self._running:
            self._set_input_enabled(self._accepts_text())

    def _accepts_text(self) -> bool:
        engine = self._engine
        return engine is not None and engine.accepts_text()

    def _on_chat_finished(self, info: dict) -> None:
        self._settle_pending()
        self._finish_ui()
        if info.get("ok"):
            self._set_badge("已停止")
            self._narration.set_text("已结束，机械臂已放开")
            return
        self._set_badge("失败")
        error = str(info.get("error") or "")
        if info.get("cleanup_blocked"):
            self._narration.set_text("对话已结束，但机械臂未确认放开，原因见下方「错误诊断」")
        elif self._was_ready:
            self._narration.set_text("对话中途结束，机械臂已放开；原因见下方「错误诊断」")
        else:
            self._narration.set_text("对话未能开始，原因见下方「错误诊断」")
        self._show_diagnosis(_ending_card(info))
        if error:  # an unconfirmed release's reason is already in the log, logged before this event
            self._log.push(f"ERROR 对话失败: {error}")

    def _finish_ui(self) -> None:
        """把界面切回"未开始":这里是对话结束后唯一还能操作的状态。"""
        self._running = False
        self._followed = self._following = None
        self._set_input_enabled(False)
        self._stop_btn.disable()
        self._start_btn.enable()

    # ------------------------------------------------------------------ 交互
    def _on_start_clicked(self) -> None:
        self._start_btn.disable()
        if self._live_mode is not None and self._live_mode.value and self._on_start_live is not None:
            self._on_start_live()
        else:
            self._on_start()
        # 上层可能拒绝(硬件被占、没选本体),那时没有 attach,按钮要还回去。
        if self._engine is None or not self._engine.is_running():
            self._start_btn.enable()

    def _on_stop_clicked(self) -> None:
        if self._running:
            self._show_stopping()
        else:  # ending the host's conversation shown elsewhere: _follow_host takes it from here
            self._stop_btn.disable()
            self._narration.set_text(_STOPPING_ELSEWHERE)
        self._on_stop()

    def _send(self) -> None:
        engine = self._engine
        text = (self._input.value or "").strip()
        if engine is None or not text:
            return
        if not self._still_viewing(engine):
            return
        asked = engine.ask(text)
        if not asked:
            ui.notify(asked.reason, type="warning")
            return
        self._input.set_value("")

    @staticmethod
    def _toggle_thought(header: Any, body: Any) -> None:
        body.set_visibility(not body.visible)
        header.set_text(("⌃" if body.visible else "⌄") + header.text[1:])

    def _toggle_detail(self, idx: int) -> None:
        detail = self._details.get(idx)
        if detail is not None:
            detail.set_visibility(not detail.visible)
        frame = self._step_frames.get(idx)
        if frame:
            self._camera.set_source(frame)
            self._viewed_step = idx
            self._viewing_past = True
            self._live_btn.set_visibility(True)

    def _back_to_live(self) -> None:
        self._viewed_step = None
        self._viewing_past = False
        self._live_btn.set_visibility(False)
        if self._latest_uri:
            self._camera.set_source(self._latest_uri)

    # ------------------------------------------------------------------ 内部
    def _autoscroll(self) -> None:
        self._scroll.scroll_to(percent=1.0)

    def _set_input_enabled(self, enabled: bool) -> None:
        if enabled:
            self._input.enable()
            self._send_btn.enable()
        else:
            self._input.disable()
            self._send_btn.disable()

    def _set_badge(self, text: str) -> None:
        color = STATUS_COLORS.get(text, "#888")
        self._badge.set_text(text)
        self._badge.style(f"color:white; background:{color}; border-radius:8px; padding:2px 12px; font-weight:bold;")

    def _show_diagnosis(self, diag: Diagnosis) -> None:
        self._diag_title.set_text(f"❌ {diag.title}")
        self._diag_cause.set_text(diag.cause)
        steps = "".join(f"• {s}<br>" for s in diag.steps)
        self._diag_steps.set_content(f"<b>怎么办:</b><br>{steps}" if steps else "")
        self._drawer.open()
        self._tabs.set_value(self._diag_tab)

    def _tick(self) -> None:
        if not self._running:
            return
        elapsed = int(time.monotonic() - self._t0)
        self._timer_label.set_text(f"{elapsed // 60:02d}:{elapsed % 60:02d}")
        if self._pending is None:
            return
        # 一个字都还没回来 = 请求在服务端排队,不是模型在想。这两件事在界面上必须分得开,
        # 否则一次 80 秒的排队读起来像「它想了 80 秒」。
        if self._think_t0 is None:
            self._pending_head.set_text(f"等待模型 {time.monotonic() - self._pending_t0:.0f}s")
        else:
            self._pending_head.set_text(f"思考中 {time.monotonic() - self._think_t0:.0f}s")

    @staticmethod
    def _format_detail(info: dict, *, running: bool) -> str:
        lines = [
            f"工具:{info.get('tool', '')}",
            f"参数:{json.dumps(info.get('params', {}), ensure_ascii=False)}",
        ]
        if running:
            lines.append("状态:进行中…")
        else:
            lines.append(f"状态:{'成功' if info.get('ok') else '失败'}   用时:{info.get('duration_s', 0.0):.2f}s")
            lines.append(f"返回:{info.get('output', '')}" if info.get("ok") else f"错误:{info.get('error', '')}")
        return "\n".join(lines)


def _ending_card(info: dict) -> Diagnosis:
    """The card that explains how a conversation ended, from its ``chat_finished`` payload.

    A failure is diagnosed from its own text: a preflight's card, one looked up by error code, or one matched from
    the text. An unconfirmed release joins that card; with no failure (a stop, a normal end) the release is the card,
    not matched against the rules, which a cleanup reason naming a serial port or a refused connection would fool.
    """
    log_tail = str(info.get("log_tail") or "")
    error = str(info.get("error") or "")
    code = str(info.get("error_code") or "")
    preflight = info.get("preflight")
    if not info.get("cleanup_blocked"):
        return preflight if isinstance(preflight, Diagnosis) else diagnose(error, log_tail, code=code)
    card = preflight if isinstance(preflight, Diagnosis) else None
    if card is None and (error or code):
        card = diagnose(error, log_tail, code=code)
    return _with_unconfirmed_release(card, str(info.get("cleanup_reason") or ""), log_tail)


def _with_unconfirmed_release(diagnosis: Diagnosis | None, reason: str, log_tail: str) -> Diagnosis:
    """``diagnosis`` plus why the arm may still be held and the last records of the attempt to release it.

    Whichever card explains how the conversation ended (a preflight's, one looked up by error code, one matched
    from the text), an unconfirmed release is the more urgent fact, so it joins that card instead of being left
    to the raw log. With no such card (``None``: nothing failed) it makes a card of its own.
    """
    diagnosis = diagnosis or Diagnosis(title=_UNRELEASED_TITLE, cause="")
    cause = f"{diagnosis.cause}\n机械臂未确认放开：{reason or '原因未知'}".strip()
    tail = log_tail.strip().splitlines()[-_RELEASE_TAIL_LINES:]
    if tail:
        cause += "\n最近的日志：\n" + "\n".join(tail)
    return replace(diagnosis, cause=cause, steps=(*diagnosis.steps, _CHECK_RELEASE))


def _brief(error_text: str, *, code: str = "") -> str:
    """One-line hint for places that only fit one line: the first "what to do" step.

    Returns the raw error string when nothing matches — a nicer-sounding sentence
    with no basis behind it is worse than the honest text.
    """
    card = diagnose(error_text, code=code)
    if not card.steps and not card.cause:
        return (error_text or "").strip()
    return card.steps[0] if card.steps else card.title


def _final_output(result: Any) -> str:
    """The final answer text from one turn's result; empty when unavailable."""
    if isinstance(result, dict):
        output = result.get("output")
        if isinstance(output, str):
            return output.strip()
    return ""
