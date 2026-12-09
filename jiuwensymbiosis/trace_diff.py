# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Compare two recorded execution traces by tool-call sequence.

This module lives at the package root so ``--compare`` does not import
``jiuwensymbiosis.agent`` (and therefore openjiuwen). Schema authority stays in
``agent/trace.py``; file reading and failure detection stay in ``trace_io``.

Alignment is a two-pass longest common subsequence. Pass 1 pairs steps whose
``tool_name``, ``success``, ``error``, and ``input_params`` are equal. Pass 2
pairs leftover same-name steps inside each unmatched gap so a parameter change
is still ``changed`` rather than delete-plus-insert. Duration, observation,
output summary, rail events, log events, frames, and timestamps are ignored.

Exit status used by ``jiuwensymbiosis-replay --compare``:

- 0: query, robot name, and the aligned steps agree
- 2: at least one of those differs
- 1: a path is missing, unreadable, not a trace object, or too large to compare

``argparse`` still exits 2 on a malformed flag, including ``--compare`` combined
with ``--text`` or ``--open``. That overlaps the "traces differ" status; the
two are told apart by the payload (a diff report versus argparse's usage text).
A single-trace replay is unchanged: success stays 0 and a missing or invalid
file stays 1.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jiuwensymbiosis.trace_io import is_failed_entry, read_trace_json
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

# Hard cap so a huge hand-written file cannot allocate an (n+1)×(m+1) Python
# integer matrix. Recording's default ``max_entries`` is 200; compare may be
# pointed at any JSON, so the budget is explicit and fails with TraceDiffError.
MAX_TRACE_DIFF_STEPS = 4096
MAX_TRACE_DIFF_LCS_CELLS = 1_000_000


class TraceDiffError(ValueError):
    """A trace path cannot be compared because the file itself is unusable."""


@dataclass
class TraceDiffReport:
    """One comparison. ``differences`` lists only steps (and not equal pairs)."""

    left_path: str
    right_path: str
    left_query: str
    right_query: str
    left_robot: str
    right_robot: str
    left_steps: int
    right_steps: int
    left_failures: int
    right_failures: int
    identical: bool
    metadata_fields: list[str] = field(default_factory=list)
    first_divergence: dict[str, Any] | None = None
    differences: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _json_ready(
            {
                "left": {
                    "path": self.left_path,
                    "query": self.left_query,
                    "robot_name": self.left_robot,
                    "steps": self.left_steps,
                    "failures": self.left_failures,
                },
                "right": {
                    "path": self.right_path,
                    "query": self.right_query,
                    "robot_name": self.right_robot,
                    "steps": self.right_steps,
                    "failures": self.right_failures,
                },
                "identical": self.identical,
                "metadata_fields": list(self.metadata_fields),
                "first_divergence": self.first_divergence,
                "differences": self.differences,
            }
        )


def load_trace_file(path: str | Path) -> dict[str, Any]:
    """Read one trace object. Raises ``TraceDiffError`` with the path and cause."""
    source = Path(path)
    if not source.is_file():
        logger.debug("trace diff missing file: %s", source)
        raise TraceDiffError(f"trace file does not exist: {source}")
    try:
        data = read_trace_json(source)
    except (OSError, UnicodeDecodeError) as exc:
        raise TraceDiffError(f"cannot read trace: {source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise TraceDiffError(f"trace JSON is not valid: {source}: {exc}") from exc
    _require_trace_document(data, source=str(source))
    return data


def compare_traces(left_path: str | Path, right_path: str | Path) -> TraceDiffReport:
    """Load both files and return the alignment report. A bad file raises."""
    left = load_trace_file(left_path)
    right = load_trace_file(right_path)
    return diff_loaded(left, right, left_path=str(left_path), right_path=str(right_path))


def diff_loaded(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    left_path: str = "",
    right_path: str = "",
) -> TraceDiffReport:
    """Compare two already parsed traces. Does not catch structural mistakes quietly."""
    left_entries = _entries(left, source=left_path)
    right_entries = _entries(right, source=right_path)
    _check_lcs_budget(len(left_entries), len(right_entries), left_path=left_path, right_path=right_path)
    pairs = _align_pairs(left_entries, right_entries)
    differences = _walk(left_entries, right_entries, pairs)
    metadata = _metadata_fields(left, right)
    if differences:
        first: dict[str, Any] | None = differences[0]
    elif metadata:
        first = {
            "kind": "metadata",
            "fields": list(metadata),
            "tool_name": "",
            "left_step": None,
            "right_step": None,
        }
    else:
        first = None
    identical = not differences and not metadata
    return TraceDiffReport(
        left_path=left_path,
        right_path=right_path,
        left_query=_text_field(left, "query"),
        right_query=_text_field(right, "query"),
        left_robot=_text_field(left, "robot_name"),
        right_robot=_text_field(right, "robot_name"),
        left_steps=len(left_entries),
        right_steps=len(right_entries),
        left_failures=sum(1 for item in left_entries if is_failed_entry(item)),
        right_failures=sum(1 for item in right_entries if is_failed_entry(item)),
        identical=identical,
        metadata_fields=metadata,
        first_divergence=first,
        differences=differences,
    )


def render_text(report: TraceDiffReport) -> str:
    """A short human-readable report. Machine output is ``TraceDiffReport.to_dict``."""
    lines = [
        f"left:  {report.left_path}",
        f"right: {report.right_path}",
        f"query: {report.left_query!r}  vs  {report.right_query!r}",
        f"robot: {report.left_robot!r}  vs  {report.right_robot!r}",
        f"steps: {report.left_steps} vs {report.right_steps}",
        f"failures: {report.left_failures} vs {report.right_failures}",
        f"identical: {str(report.identical).lower()}",
    ]
    if report.metadata_fields:
        lines.append("metadata differs: " + ", ".join(report.metadata_fields))
    if report.first_divergence is not None:
        first = report.first_divergence
        lines.append(
            "first divergence: "
            f"{first.get('kind')} tool={first.get('tool_name') or '-'} "
            f"left_step={first.get('left_step')} right_step={first.get('right_step')}"
        )
    if not report.differences:
        lines.append("(no step differences)")
    for item in report.differences:
        fields = ",".join(item.get("fields") or []) or "-"
        lines.append(
            f"- {item['kind']} {item.get('tool_name')} "
            f"left_step={item.get('left_step')} right_step={item.get('right_step')} fields={fields}"
        )
    return "\n".join(lines) + "\n"


def _require_trace_document(data: Any, *, source: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise TraceDiffError(f"trace top level must be an object: {source}")
    _entries(data, source=source)
    return data


def _entries(data: Any, *, source: str = "") -> list[dict[str, Any]]:
    where = f": {source}" if source else ""
    if not isinstance(data, dict):
        raise TraceDiffError(f"trace top level must be an object{where}")
    if "entries" in data:
        raw = data["entries"]
        if not isinstance(raw, list):
            raise TraceDiffError(f"trace entries must be an array{where}")
    elif "conversation_id" in data or "started_at" in data:
        raw = []
    else:
        raise TraceDiffError(f"not a trace object{where}")
    entries: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TraceDiffError(f"trace entries[{index}] must be an object{where}")
        entries.append(item)
    return entries


def _text_field(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if value is None:
        return ""
    return str(value)


def _tool_name(entry: dict[str, Any]) -> str:
    value = entry.get("tool_name")
    if value is None:
        return ""
    return str(value)


def _step_number(entry: dict[str, Any], index: int) -> int:
    try:
        return int(entry.get("step") if entry.get("step") is not None else index + 1)
    except (TypeError, ValueError):
        return index + 1


def _error_value(entry: dict[str, Any]) -> Any:
    if "error" not in entry or entry.get("error") is None:
        return ""
    value = entry.get("error")
    if isinstance(value, str):
        return value.strip()
    return value


def _success_value(entry: dict[str, Any]) -> Any:
    if "success" not in entry or entry.get("success") is None:
        return True
    return entry.get("success")


def _params(entry: dict[str, Any]) -> Any:
    value = entry.get("input_params")
    if value is None:
        return {}
    return value


def _values_equal(left: Any, right: Any) -> bool:
    """Deep equality that keeps ints exact and does not treat bool as a number.

    ``1`` still equals ``1.0`` (JSON numbers), dict key order does not matter,
    and ``-0.0`` equals ``0.0``. ``True`` is not equal to ``1``. Integers above
    ``2**53`` are compared as ints, never coerced to float. Non-finite floats
    equal only the same non-finite value: ``NaN`` equals ``NaN``, ``+inf``
    equals ``+inf``, and ``-inf`` equals ``-inf``.
    """
    left_is_bool = isinstance(left, bool)
    right_is_bool = isinstance(right, bool)
    if left_is_bool or right_is_bool:
        return left_is_bool and right_is_bool and left is right
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(_values_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_values_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, float) and isinstance(right, float):
        if not math.isfinite(left) and not math.isfinite(right):
            if math.isnan(left) or math.isnan(right):
                return math.isnan(left) and math.isnan(right)
            return left == right
    return left == right


def _json_ready(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value


def _metadata_fields(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    fields: list[str] = []
    if _text_field(left, "query") != _text_field(right, "query"):
        fields.append("query")
    if _text_field(left, "robot_name") != _text_field(right, "robot_name"):
        fields.append("robot_name")
    return fields


def _check_lcs_budget(left_steps: int, right_steps: int, *, left_path: str, right_path: str) -> None:
    cells = (left_steps + 1) * (right_steps + 1)
    if left_steps > MAX_TRACE_DIFF_STEPS or right_steps > MAX_TRACE_DIFF_STEPS or cells > MAX_TRACE_DIFF_LCS_CELLS:
        raise TraceDiffError(
            "trace comparison exceeds the LCS limit "
            f"(left_steps={left_steps}, right_steps={right_steps}, "
            f"max_steps={MAX_TRACE_DIFF_STEPS}, max_cells={MAX_TRACE_DIFF_LCS_CELLS}"
            f"{f', left={left_path}' if left_path else ''}"
            f"{f', right={right_path}' if right_path else ''})"
        )


def _steps_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return (
        _tool_name(left) == _tool_name(right)
        and _values_equal(_success_value(left), _success_value(right))
        and _values_equal(_error_value(left), _error_value(right))
        and _values_equal(_params(left), _params(right))
    )


def _lcs_pairs(length_left: int, length_right: int, equal: Callable[[int, int], bool]) -> list[tuple[int, int]]:
    rows = length_left
    cols = length_right
    scores = [[0] * (cols + 1) for _ in range(rows + 1)]
    for row in range(rows):
        for col in range(cols):
            if equal(row, col):
                scores[row + 1][col + 1] = scores[row][col] + 1
            else:
                scores[row + 1][col + 1] = max(scores[row + 1][col], scores[row][col + 1])
    pairs: list[tuple[int, int]] = []
    row, col = rows, cols
    while row > 0 and col > 0:
        if equal(row - 1, col - 1) and scores[row][col] == scores[row - 1][col - 1] + 1:
            pairs.append((row - 1, col - 1))
            row -= 1
            col -= 1
        elif scores[row - 1][col] >= scores[row][col - 1]:
            row -= 1
        else:
            col -= 1
    pairs.reverse()
    return pairs


def _lcs_on_indices(
    left_indices: list[int],
    right_indices: list[int],
    equal_entries: Callable[[int, int], bool],
) -> list[tuple[int, int]]:
    local = _lcs_pairs(
        len(left_indices),
        len(right_indices),
        lambda i, j: equal_entries(left_indices[i], right_indices[j]),
    )
    return [(left_indices[i], right_indices[j]) for i, j in local]


def _align_pairs(left_entries: list[dict[str, Any]], right_entries: list[dict[str, Any]]) -> list[tuple[int, int]]:
    exact = _lcs_pairs(
        len(left_entries),
        len(right_entries),
        lambda i, j: _steps_equal(left_entries[i], right_entries[j]),
    )
    pairs: list[tuple[int, int]] = []
    prev_left = prev_right = -1
    for left_at, right_at in exact + [(len(left_entries), len(right_entries))]:
        gap_left = list(range(prev_left + 1, left_at))
        gap_right = list(range(prev_right + 1, right_at))
        if gap_left and gap_right:
            pairs.extend(
                _lcs_on_indices(
                    gap_left,
                    gap_right,
                    lambda i, j: _tool_name(left_entries[i]) == _tool_name(right_entries[j]),
                )
            )
        if left_at < len(left_entries):
            pairs.append((left_at, right_at))
        prev_left, prev_right = left_at, right_at
    return pairs


def _side_view(entry: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "step": _step_number(entry, index),
        "tool_name": _tool_name(entry),
        "success": _success_value(entry),
        "error": _error_value(entry),
        "input_params": _params(entry),
    }


def _changed(left: dict[str, Any], right: dict[str, Any], left_index: int, right_index: int) -> dict[str, Any] | None:
    fields: list[str] = []
    if not _values_equal(_success_value(left), _success_value(right)):
        fields.append("success")
    if not _values_equal(_error_value(left), _error_value(right)):
        fields.append("error")
    if not _values_equal(_params(left), _params(right)):
        fields.append("input_params")
    if not fields:
        return None
    return {
        "kind": "changed",
        "tool_name": _tool_name(left),
        "left_step": _step_number(left, left_index),
        "right_step": _step_number(right, right_index),
        "fields": fields,
        "left": _side_view(left, left_index),
        "right": _side_view(right, right_index),
    }


def _only(kind: str, entry: dict[str, Any], index: int) -> dict[str, Any]:
    view = _side_view(entry, index)
    left_step = view["step"] if kind == "only_left" else None
    right_step = view["step"] if kind == "only_right" else None
    return {
        "kind": kind,
        "tool_name": view["tool_name"],
        "left_step": left_step,
        "right_step": right_step,
        "fields": ["presence"],
        "left": view if kind == "only_left" else None,
        "right": view if kind == "only_right" else None,
    }


def _walk(
    left_entries: list[dict[str, Any]],
    right_entries: list[dict[str, Any]],
    pairs: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    left_index = 0
    right_index = 0
    for left_at, right_at in pairs:
        while left_index < left_at:
            differences.append(_only("only_left", left_entries[left_index], left_index))
            left_index += 1
        while right_index < right_at:
            differences.append(_only("only_right", right_entries[right_index], right_index))
            right_index += 1
        changed = _changed(left_entries[left_at], right_entries[right_at], left_at, right_at)
        if changed is not None:
            differences.append(changed)
        left_index = left_at + 1
        right_index = right_at + 1
    while left_index < len(left_entries):
        differences.append(_only("only_left", left_entries[left_index], left_index))
        left_index += 1
    while right_index < len(right_entries):
        differences.append(_only("only_right", right_entries[right_index], right_index))
        right_index += 1
    return differences
