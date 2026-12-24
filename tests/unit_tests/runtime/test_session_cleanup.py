# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Session teardown evidence: never report a release while a helper can still drive the device."""

from __future__ import annotations

import threading

from jiuwensymbiosis.agent.cancel import CancelToken
from jiuwensymbiosis.agent.lifecycle import CleanupReport
from jiuwensymbiosis.runtime.session_cleanup import settle_deferred, settle_session, with_cleanup_errors


class _Session:
    """Records disconnects; reports whatever cleanup evidence the test hands it."""

    def __init__(self, report: CleanupReport | None = None) -> None:
        self.report = report or CleanupReport()
        self.disconnects = 0

    def disconnect(self) -> None:
        self.disconnects += 1

    def cleanup_report(self) -> CleanupReport:
        return self.report


def test_an_idle_session_is_disconnected_and_released():
    session = _Session()
    report = settle_session(session, CancelToken(), 0.1)
    assert report.released
    assert session.disconnects == 1


def test_a_session_never_built_is_released_unless_errors_say_otherwise():
    assert settle_session(None, CancelToken(), 0.1).released
    blocked = settle_session(None, CancelToken(), 0.1, errors=("rollback unconfirmed",) * 2)
    assert not blocked.released and blocked.errors == ("rollback unconfirmed",)


def test_in_flight_work_blocks_the_first_pass_and_the_deferred_pass_releases():
    token = CancelToken()
    finish = token.register_work("http:vision")
    session = _Session()

    first = settle_session(session, token, 0.05)
    assert not first.released and first.pending_work == ("http:vision",)

    threading.Timer(0.1, finish).start()
    second = settle_deferred(session, token)
    assert second.released
    assert session.disconnects == 2  # the deferred pass disconnects again once the helper returned


def test_errors_are_carried_into_both_passes():
    session = _Session()
    errors = ("hardware cleanup unconfirmed: rollback",)
    assert settle_session(session, CancelToken(), 0.1, errors=errors).errors == errors
    assert settle_deferred(session, CancelToken(), errors=errors).errors == errors
    assert not settle_deferred(None, CancelToken(), errors=errors).released


def test_with_cleanup_errors_keeps_the_report_when_there_is_nothing_to_add():
    report = CleanupReport(pending_work=("x",), connected=True)
    assert with_cleanup_errors(report, ()) is report
    merged = with_cleanup_errors(report, ["late"])
    assert merged.pending_work == ("x",) and merged.connected and merged.errors == ("late",)


def test_with_cleanup_errors_appends_only_new_evidence_in_order():
    report = CleanupReport(pending_work=("driver",), errors=("rollback", "disconnect"), connected=True)
    extra = ["disconnect", "timeout", "rollback", "timeout", "sidecar"]
    merged = with_cleanup_errors(report, extra)
    assert merged.errors == ("rollback", "disconnect", "timeout", "sidecar")
    assert merged.pending_work == report.pending_work and merged.connected
    assert with_cleanup_errors(merged, extra) is merged


class _SkippingSession:
    """Like ``RobotSession``: skips teardown while work is in flight. The helper returns meanwhile."""

    def __init__(self, token: CancelToken, finish_helper) -> None:
        self.token, self.finish_helper = token, finish_helper
        self.disconnects = 0
        self.connected = True

    def disconnect(self) -> None:
        self.disconnects += 1
        if self.token.pending_work:
            self.finish_helper()  # returns right after the bounded wait gave up on it
            return  # teardown skipped: the helper was still in flight when we looked
        self.connected = False

    def cleanup_report(self) -> CleanupReport:
        return CleanupReport(connected=self.connected)


def test_a_helper_returning_just_after_the_wait_still_gets_a_real_disconnect():
    """Otherwise the report is unreleased with no pending work, and no host would retry it."""
    token = CancelToken()
    session = _SkippingSession(token, token.register_work("http:vision"))

    report = settle_session(session, token, 0.01)

    assert report.released
    assert session.disconnects == 2
