# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""LogCapture / Sanitizer: shared by the runtime worker and the workbench conversation."""

from __future__ import annotations

import logging

from jiuwensymbiosis.runtime.log_capture import LogCapture, Sanitizer


def _record(msg: str, *, level: int = logging.INFO, exc_info=None) -> logging.LogRecord:
    return logging.LogRecord("jiuwensymbiosis.test", level, __file__, 1, msg, None, exc_info)


def test_a_secret_containing_another_is_fully_redacted():
    # A configured secret that contains another one (fake values: one is a prefix of the other).
    sanitize = Sanitizer({"model": {"api_key": "outer-inner-tail"}, "detector": {"token": "outer-inner"}})
    assert sanitize("key=outer-inner-tail") == "key=[redacted]"


def test_records_are_sanitized_before_they_are_published_or_kept():
    published: list[dict] = []
    capture = LogCapture(published.append, Sanitizer({"api_key": "s3cret"}), tail_lines=2)
    for text in ("one s3cret", "two", "three"):
        capture.emit(_record(text))
    assert [item["msg"] for item in published] == ["one [redacted]", "two", "three"]
    assert capture.log_tail() == "INFO jiuwensymbiosis.test: two\nINFO jiuwensymbiosis.test: three"


def test_a_traceback_is_captured_with_the_message():
    published: list[dict] = []
    capture = LogCapture(published.append, Sanitizer({}))
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        capture.emit(_record("failed", level=logging.ERROR, exc_info=sys.exc_info()))
    assert published[0]["msg"].startswith("failed\nTraceback")
    assert "RuntimeError: boom" in published[0]["msg"]


def test_a_failing_sink_never_raises_into_logging():
    def broken(_data):
        raise OSError("queue gone")

    LogCapture(broken, Sanitizer({})).emit(_record("still fine"))


def test_nothing_is_published_after_close():
    published: list[dict] = []
    capture = LogCapture(published.append, Sanitizer({}))
    capture.close()
    capture.emit(_record("late"))
    assert published == [] and capture.log_tail() == ""
