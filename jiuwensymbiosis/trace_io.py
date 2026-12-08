# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Shared on-disk trace JSON helpers.

``TraceRail`` in ``agent/trace.py`` owns the live schema. This module is the
single reader used by offline consumers (``--compare``, trace-feedback corpus
load, replay) so UTF-8 / JSON failure handling does not fork. It does not
import ``jiuwensymbiosis.agent``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_trace_json(path: str | Path) -> Any:
    """Read one UTF-8 JSON value. Does not decide whether the value is a trace.

    Raises ``OSError``, ``UnicodeDecodeError``, or ``json.JSONDecodeError``.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_failed_entry(entry: dict[str, Any]) -> bool:
    """Whether one step counts as a failure.

    Missing ``success`` defaults to True so a stale or hand-written trace
    without the field is not misread as all-failed. A non-empty ``error`` is
    also a failure, matching ``trace_feedback.analysis``.
    """
    return entry.get("success", True) is False or bool(entry.get("error"))
