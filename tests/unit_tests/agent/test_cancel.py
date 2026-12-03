# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Cancellation propagation through blocking work, tracking and agent dispatch."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from jiuwensymbiosis.agent import run as run_module
from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled, cancellable_call, sleep_cancellable
from jiuwensymbiosis.agent.config import RobotAgentConfig


def _trip_after(token: CancelToken, delay: float) -> None:
    threading.Thread(target=lambda: (time.sleep(delay), token.set()), daemon=True).start()


def test_raise_if_set_and_is_set():
    token = CancelToken()
    assert not token.is_set()
    token.raise_if_set()  # no-op when unset
    token.set()
    assert token.is_set()
    with pytest.raises(RunCancelled):
        token.raise_if_set()


def test_set_fires_registered_closers():
    token = CancelToken()
    fired = []
    token.on_cancel(lambda: fired.append("a"))
    token.on_cancel(lambda: fired.append("b"))
    token.set()
    assert fired == ["a", "b"]


def test_on_cancel_after_set_fires_immediately():
    token = CancelToken()
    token.set()
    fired = []
    token.on_cancel(lambda: fired.append("late"))
    assert fired == ["late"]


def test_on_cancel_unregister_prevents_firing():
    token = CancelToken()
    fired = []
    unregister = token.on_cancel(lambda: fired.append("x"))
    unregister()
    token.set()
    assert fired == []


def test_failing_closer_does_not_break_cancellation():
    token = CancelToken()
    fired = []

    def boom():
        raise RuntimeError("closer blew up")

    token.on_cancel(boom)
    token.on_cancel(lambda: fired.append("after"))
    token.set()  # must not raise
    assert token.is_set()
    assert fired == ["after"]


def test_cancellable_call_none_token_is_passthrough():
    assert cancellable_call(lambda: 42, None) == 42


def test_cancellable_call_returns_value_and_reraises():
    token = CancelToken()
    assert cancellable_call(lambda: 7, token) == 7

    def boom():
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        cancellable_call(boom, token)


def test_cancellable_call_abandons_slow_fn_promptly():
    token = CancelToken()
    _trip_after(token, 0.1)
    start = time.monotonic()
    with pytest.raises(RunCancelled):
        cancellable_call(lambda: time.sleep(5.0), token, poll=0.02)
    assert time.monotonic() - start < 0.5


def test_cancellable_call_prefers_completion_when_both_ready():
    token = CancelToken()
    token.set()  # already set, but fn returns instantly
    assert cancellable_call(lambda: "done", token) == "done"


def test_sleep_cancellable_none_token_sleeps():
    start = time.monotonic()
    sleep_cancellable(0.05, None)
    assert time.monotonic() - start >= 0.04


def test_sleep_cancellable_raises_promptly_on_cancel():
    token = CancelToken()
    _trip_after(token, 0.1)
    start = time.monotonic()
    with pytest.raises(RunCancelled):
        sleep_cancellable(5.0, token, poll=0.02)
    assert time.monotonic() - start < 0.5


def test_register_work_returns_idempotent_finish_callback() -> None:
    token = CancelToken()
    finish = token.register_work("camera connect")

    assert token.pending_work == ("camera connect",)
    assert token.wait_for_idle(timeout=0) is False

    finish()
    finish()

    assert token.pending_work == ()
    assert token.wait_for_idle(timeout=0) is True


def test_wait_for_idle_times_out_until_registered_work_finishes() -> None:
    token = CancelToken()
    finish = token.register_work()

    assert token.wait_for_idle(timeout=0.01) is False

    finish()
    assert token.wait_for_idle(timeout=0) is True


def test_abandoned_cancellable_helper_remains_pending_until_it_finishes() -> None:
    token = CancelToken()
    helper_entered = threading.Event()
    release_helper = threading.Event()
    helper_finished = threading.Event()
    caller_finished = threading.Event()
    caller_errors: list[BaseException] = []

    def blocking_operation() -> None:
        helper_entered.set()
        try:
            release_helper.wait()
        finally:
            helper_finished.set()

    def call_and_capture_cancel() -> None:
        try:
            cancellable_call(blocking_operation, token, poll=0.005)
        except BaseException as exc:
            caller_errors.append(exc)
        finally:
            caller_finished.set()

    caller = threading.Thread(target=call_and_capture_cancel)
    caller.start()
    try:
        assert helper_entered.wait(timeout=1)
        assert token.pending_work == ("operation",)

        token.set()
        assert caller_finished.wait(timeout=1)
        assert len(caller_errors) == 1
        assert isinstance(caller_errors[0], RunCancelled)
        assert token.pending_work == ("operation",)
        assert token.wait_for_idle(timeout=0.01) is False

        release_helper.set()
        assert helper_finished.wait(timeout=1)
        assert token.wait_for_idle(timeout=1) is True
        assert token.pending_work == ()
    finally:
        release_helper.set()
        caller.join(timeout=1)


def test_cancellable_call_finishes_registration_on_normal_return_and_error() -> None:
    token = CancelToken()

    assert cancellable_call(lambda: "done", token) == "done"
    assert token.wait_for_idle(timeout=0) is True

    def fail() -> None:
        raise LookupError("helper failed")

    with pytest.raises(LookupError, match="helper failed"):
        cancellable_call(fail, token)
    assert token.pending_work == ()
    assert token.wait_for_idle(timeout=0) is True


def test_cancellable_call_rolls_back_registration_if_thread_start_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    token = CancelToken()

    def fail_start(_thread: threading.Thread) -> None:
        raise RuntimeError("thread start failed")

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    with pytest.raises(RuntimeError, match="thread start failed"):
        cancellable_call(lambda: "unreachable", token)

    assert token.pending_work == ()
    assert token.wait_for_idle(timeout=0) is True


def test_run_robot_task_exposes_the_token_on_the_session(monkeypatch):
    session = SimpleNamespace(cancel_token=None)
    token = object()
    captured: dict[str, object] = {}

    def fake_run(session_arg, query, config, *, conversation_id, cancel_token):
        captured["token"] = cancel_token
        return {"ok": True}

    monkeypatch.setattr(run_module, "run_fast_task", fake_run)

    result = run_module.run_robot_task(
        session,
        "go home",
        RobotAgentConfig(execution={"mode": "fastagent"}),
        cancel_token=token,
    )

    assert result == {"ok": True}
    assert session.cancel_token is token
    assert captured["token"] is token


def test_run_robot_task_leaves_the_session_untouched_without_a_token(monkeypatch):
    session = SimpleNamespace(cancel_token=None)
    monkeypatch.setattr(run_module, "run_fast_task", lambda *args, **kwargs: None)

    run_module.run_robot_task(
        session,
        "go home",
        RobotAgentConfig(execution={"mode": "fastagent"}),
    )

    assert session.cancel_token is None
