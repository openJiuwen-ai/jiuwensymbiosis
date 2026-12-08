# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Optional skill attribution for offline failure proposals.

Trace JSON has no current-skill field. Some ``skill_tool`` steps do copy a
``skill_directory``, or the skill markdown frontmatter ``name:``, into
``output_summary``. This module reads only that evidence. It does not open
SKILL.md, does not write one back, and does not guess from ``tool_name``.

For each failed step the candidate set is every distinct skill loaded at or
before that step, including the step itself. A single name may fill
``SkillPatchProposal.target_skill``. Two different names stay
``<unresolved>`` and the names are listed on the proposal. No load record
stays ``<unresolved>`` as well.

``scripts/analyze_traces.py --match-skills`` is the switch. It defaults off,
so ``propose_skill_patches`` on its own still leaves every target unresolved.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

UNRESOLVED = "<unresolved>"
_SKILL_DIR_RE = re.compile(r'"skill_directory"\s*:\s*"([^"\\]*)"')
_FRONTMATTER_NAME_RE = re.compile(r"(?:^|[\r\n])name:\s*([A-Za-z0-9_\-]+)")


@dataclass(frozen=True)
class StepSkillMatch:
    """Attribution for one failed step. ``candidates`` keeps load order."""

    step: int
    tool_name: str
    target_skill: str
    candidates: tuple[str, ...]
    status: str


def extract_loaded_skill(output_summary: Any) -> str | None:
    """Return one skill name copied into a step summary, or None.

    ``skill_directory`` wins. Its last path segment is the name. If that key
    is absent, a frontmatter ``name:`` line inside the summary is used. A
    truncated summary is fine as long as the chosen token is still intact.
    Anything we cannot parse, including several different names in one
    summary, is treated as no load evidence.
    """
    text = _as_text(output_summary)
    if text is None:
        return None
    from_directory = _unique(_path_tail(item) for item in _SKILL_DIR_RE.findall(text))
    if len(from_directory) == 1:
        return from_directory[0]
    if len(from_directory) > 1:
        return None
    names = _FRONTMATTER_NAME_RE.findall(text)
    if not names and "\\n" in text:
        names = _FRONTMATTER_NAME_RE.findall(text.replace("\\n", "\n").replace("\\r", "\n"))
    unique_names = _unique(names)
    if len(unique_names) == 1:
        return unique_names[0]
    return None


def match_failures(trace: dict[str, Any]) -> list[StepSkillMatch]:
    """Attribute every failed step in one trace. Never raises on a messy summary."""
    entries = trace.get("entries") if isinstance(trace, dict) else None
    if not isinstance(entries, list):
        return []
    loads: list[tuple[int, str]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        try:
            name = extract_loaded_skill(entry.get("output_summary"))
        except re.error as exc:
            logger.debug("skill match skipped a summary: %s", exc)
            name = None
        if name:
            loads.append((index, name))
    matched: list[StepSkillMatch] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not _is_failed(entry):
            continue
        prior = _unique(name for load_index, name in loads if load_index <= index)
        step = _step_number(entry)
        tool_name = str(entry.get("tool_name") or "")
        if len(prior) == 1:
            matched.append(StepSkillMatch(step, tool_name, prior[0], tuple(prior), "unique"))
        elif len(prior) > 1:
            matched.append(StepSkillMatch(step, tool_name, UNRESOLVED, tuple(prior), "ambiguous"))
        else:
            matched.append(StepSkillMatch(step, tool_name, UNRESOLVED, (), "no_evidence"))
    return matched


def apply_skill_matches(proposals: list[Any], clusters: list[Any], corpus: Any) -> list[Any]:
    """Fill ``target_skill`` only when every example of a cluster agrees on one skill.

    The proposal objects are updated in place and also returned. SKILL.md is
    not read or written. Clusters with mixed, missing, or ambiguous evidence
    keep ``<unresolved>`` and gain a risk line that lists the candidates.
    """
    by_path = _index_corpus(corpus)
    for proposal, cluster in zip(proposals, clusters, strict=False):
        found: list[StepSkillMatch] = []
        for example in getattr(cluster, "examples", []):
            matches = by_path.get(str(Path(example.trace_path)))
            if not matches:
                found.append(StepSkillMatch(int(example.step), str(example.tool_name), UNRESOLVED, (), "no_evidence"))
                continue
            hit = _match_example(matches, int(example.step), str(example.tool_name))
            found.append(
                hit
                or StepSkillMatch(
                    int(example.step),
                    str(example.tool_name),
                    UNRESOLVED,
                    (),
                    "no_evidence",
                )
            )
        _annotate(proposal, found)
    return proposals


def _index_corpus(corpus: Any) -> dict[str, list[StepSkillMatch]]:
    indexed: dict[str, list[StepSkillMatch]] = {}
    for record in getattr(corpus, "traces", []):
        data = record.data if isinstance(getattr(record, "data", None), dict) else {}
        indexed[str(Path(record.path))] = match_failures(data)
    return indexed


def _match_example(matches: list[StepSkillMatch], step: int, tool_name: str) -> StepSkillMatch | None:
    same_tool = [item for item in matches if item.step == step and item.tool_name == tool_name]
    if len(same_tool) == 1:
        return same_tool[0]
    if len(same_tool) > 1:
        return StepSkillMatch(step, tool_name, UNRESOLVED, _union(same_tool), "ambiguous")
    same_step = [item for item in matches if item.step == step]
    if len(same_step) == 1:
        return same_step[0]
    return None


def _annotate(proposal: Any, matches: list[StepSkillMatch]) -> None:
    risks = list(getattr(proposal, "risks", []))
    if not matches:
        proposal.risks = risks
        return
    statuses = {item.status for item in matches}
    names = {item.target_skill for item in matches if item.status == "unique"}
    candidates = _union(matches)
    if statuses == {"unique"} and len(names) == 1:
        proposal.target_skill = names.pop()
        risks = [line for line in risks if "未自动确定" not in line]
        risks.append("target_skill 来自该失败之前唯一的技能加载记录，仍需人审，程序不会改 SKILL.md。")
    else:
        proposal.target_skill = UNRESOLVED
        if candidates:
            shown = "、".join(candidates)
            risks.append(f"候选技能：{shown}。同一次失败前不止一个技能，不猜测。")
        else:
            risks.append("失败前没有技能加载记录，不用工具名反推，target_skill 保持 <unresolved>。")
    proposal.risks = risks


def _union(matches: list[StepSkillMatch]) -> tuple[str, ...]:
    ordered: list[str] = []
    for item in matches:
        for name in item.candidates:
            if name not in ordered:
                ordered.append(name)
    return tuple(ordered)


def _as_text(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped == "null":
            return None
        return value
    if isinstance(value, dict):
        try:
            return json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            return None
    return None


def _path_tail(raw: str) -> str:
    cleaned = raw.replace("\\", "/").rstrip("/")
    if not cleaned:
        return ""
    return cleaned.split("/")[-1].strip()


def _unique(names) -> list[str]:
    ordered: list[str] = []
    for name in names:
        if name and name not in ordered:
            ordered.append(name)
    return ordered


def _is_failed(entry: dict[str, Any]) -> bool:
    # Same defensive rule as trace_feedback.analysis: missing success is success,
    # and a non-empty error is still a failure.
    if entry.get("success", True) is False:
        return True
    error = entry.get("error")
    return bool(error) and str(error).strip() != ""


def _step_number(entry: dict[str, Any]) -> int:
    try:
        return int(entry.get("step") or 0)
    except (TypeError, ValueError):
        return 0
