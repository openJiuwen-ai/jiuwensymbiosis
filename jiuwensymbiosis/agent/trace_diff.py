# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Compare two recorded execution traces by tool-call sequence.

Alignment is a longest common subsequence on ``tool_name``. Steps that appear
on only one side are reported on their own. A paired step is reported when
``success``, ``error``, or ``input_params`` differ. Duration, observation and
rail events are not part of the comparison.

Exit status used by ``jiuwensymbiosis-replay --compare``:

- 0: query, robot name, and the aligned steps agree
- 2: at least one of those differs
- 1: a path is missing, unreadable, or not a trace object

``argparse`` still exits 2 on a malformed flag. That overlaps the "traces
differ" status; the two are told apart by the payload (a diff report versus
argparse's usage text). A single-trace replay is unchanged: success stays 0
and a missing or invalid file stays 1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)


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
        return {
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


def load_trace_file(path: str | Path) -> dict[str, Any]:
    """Read one trace object. Raises ``TraceDiffError`` with the path and cause."""
    source = Path(path)
    if not source.is_file():
        logger.debug("trace diff missing file: %s", source)
        raise TraceDiffError(f"trace file does not exist: {source}")
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise TraceDiffError(f"cannot read trace: {source}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TraceDiffError(f"trace JSON is not valid: {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise TraceDiffError(f"trace top level must be an object: {source}")
    entries = data.get("entries", [])
    if entries is None:
        data = {**data, "entries": []}
    elif not isinstance(entries, list):
        raise TraceDiffError(f"trace entries must be an array: {source}")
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
    left_entries = _entries(left)
    right_entries = _entries(right)
    pairs = _lcs_pairs([_tool_name(item) for item in left_entries], [_tool_name(item) for item in right_entries])
    differences = _walk(left_entries, right_entries, pairs)
    metadata = _metadata_fields(left, right)
    if differences:
        first: dict[str, Any] | None = differences[0]
    elif metadata:
        first = {"kind": "metadata", "fields": list(metadata), "tool_name": "", "left_step": None, "right_step": None}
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
        left_failures=sum(1 for item in left_entries if _is_failure(item)),
        right_failures=sum(1 for item in right_entries if _is_failure(item)),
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


def _entries(data: dict[str, Any]) -> list[dict[str, Any]]:
    raw = data.get("entries") or []
    if not isinstance(raw, list):
        raise TraceDiffError("trace entries must be an array")
    entries: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TraceDiffError(f"trace entries[{index}] must be an object")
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


def _error_text(entry: dict[str, Any]) -> str:
    value = entry.get("error")
    if value is None:
        return ""
    return str(value).strip()


def _success_flag(entry: dict[str, Any]) -> bool:
    return entry.get("success", True) is not False


def _is_failure(entry: dict[str, Any]) -> bool:
    return entry.get("success", True) is False or bool(_error_text(entry))


def _params(entry: dict[str, Any]) -> Any:
    value = entry.get("input_params")
    if value is None:
        return {}
    return value


def _canon(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        number = float(value)
        if number == 0.0:
            return 0.0
        return number
    if isinstance(value, dict):
        return {str(key): _canon(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, list):
        return [_canon(item) for item in value]
    return value


def _metadata_fields(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    fields: list[str] = []
    if _text_field(left, "query") != _text_field(right, "query"):
        fields.append("query")
    if _text_field(left, "robot_name") != _text_field(right, "robot_name"):
        fields.append("robot_name")
    return fields


def _lcs_pairs(left_names: list[str], right_names: list[str]) -> list[tuple[int, int]]:
    rows = len(left_names)
    cols = len(right_names)
    scores = [[0] * (cols + 1) for _ in range(rows + 1)]
    for row in range(rows):
        for col in range(cols):
            if left_names[row] == right_names[col]:
                scores[row + 1][col + 1] = scores[row][col] + 1
            else:
                scores[row + 1][col + 1] = max(scores[row + 1][col], scores[row][col + 1])
    pairs: list[tuple[int, int]] = []
    row, col = rows, cols
    while row > 0 and col > 0:
        if left_names[row - 1] == right_names[col - 1] and scores[row][col] == scores[row - 1][col - 1] + 1:
            pairs.append((row - 1, col - 1))
            row -= 1
            col -= 1
        elif scores[row - 1][col] >= scores[row][col - 1]:
            row -= 1
        else:
            col -= 1
    pairs.reverse()
    return pairs


def _side_view(entry: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "step": _step_number(entry, index),
        "tool_name": _tool_name(entry),
        "success": _success_flag(entry),
        "error": _error_text(entry),
        "input_params": _params(entry),
    }


def _changed(left: dict[str, Any], right: dict[str, Any], left_index: int, right_index: int) -> dict[str, Any] | None:
    fields: list[str] = []
    if _success_flag(left) != _success_flag(right):
        fields.append("success")
    if _error_text(left) != _error_text(right):
        fields.append("error")
    if _canon(_params(left)) != _canon(_params(right)):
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
