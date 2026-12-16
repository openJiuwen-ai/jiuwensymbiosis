# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Shared on-disk trace JSON helpers.

``TraceRail`` in ``agent/trace.py`` owns the live schema. This module is the
single reader used by offline consumers (``--compare``, trace-feedback corpus
load, replay) so UTF-8 / JSON failure handling does not fork. It does not
import ``jiuwensymbiosis.agent``.

Non-finite floats are encoded as ``{"__float__": "NaN"|"Infinity"|"-Infinity"}``
so writers can use RFC 8259 JSON (``allow_nan=False``). Those objects are not
the strings ``"nan"`` / ``"inf"``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

NONFINITE_FLOAT_KEY = "__float__"
NONFINITE_NAN = "NaN"
NONFINITE_POS_INF = "Infinity"
NONFINITE_NEG_INF = "-Infinity"


class TraceFormatError(ValueError):
    """JSON loaded but is not a usable trace document."""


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


def _nonfinite_token(value: float) -> str:
    if math.isnan(value):
        return NONFINITE_NAN
    if value > 0.0:
        return NONFINITE_POS_INF
    return NONFINITE_NEG_INF


def encode_nonfinite_float(value: float) -> dict[str, str]:
    """RFC 8259 stand-in for a non-finite float. Distinct from ``"nan"`` / ``"inf"``."""
    return {NONFINITE_FLOAT_KEY: _nonfinite_token(value)}


def json_ready(value: Any) -> Any:
    """Replace non-finite floats so ``json.dumps(..., allow_nan=False)`` succeeds."""
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return encode_nonfinite_float(value)
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    return value


def _where(source: str) -> str:
    if source:
        return f": {source}"
    return ""


def load_trace_entries(data: Any, *, source: str = "") -> list[dict[str, Any]]:
    """Return the ``entries`` array. Raises ``TraceFormatError`` if it is not a trace."""
    where = _where(source)
    if not isinstance(data, dict):
        raise TraceFormatError(f"trace top level must be an object{where}")
    if "entries" in data:
        raw = data["entries"]
        if not isinstance(raw, list):
            raise TraceFormatError(f"trace entries must be an array{where}")
    elif "conversation_id" in data or "started_at" in data:
        raw = []
    else:
        raise TraceFormatError(f"not a trace object{where}")
    entries: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TraceFormatError(f"trace entries[{index}] must be an object{where}")
        entries.append(item)
    return entries


def load_trace_log(data: Any, *, source: str = "") -> list[dict[str, Any]]:
    """Return ``trace_log`` (missing means empty). Raises ``TraceFormatError`` if present but not an object array."""
    where = _where(source)
    if not isinstance(data, dict):
        raise TraceFormatError(f"trace top level must be an object{where}")
    if "trace_log" not in data:
        return []
    raw = data["trace_log"]
    if not isinstance(raw, list):
        raise TraceFormatError(f"trace_log must be an array{where}")
    events: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TraceFormatError(f"trace_log[{index}] must be an object{where}")
        events.append(item)
    return events


def _reject_json_constant(name: str) -> None:
    """Refuse NaN/Infinity tokens so corpus load stays RFC 8259-strict."""
    raise ValueError(f"non-finite JSON constant: {name}")


def read_trace_json_strict(path: str | Path) -> Any:
    """Like ``read_trace_json`` but reject NaN/Infinity.

    Used by trace-feedback corpus load so a non-finite value is skipped.
    ``read_trace_json`` keeps the permissive default for compare/replay.
    """
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )

