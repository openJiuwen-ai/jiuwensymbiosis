# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Optional skill attribution for offline failure proposals.

Trace JSON has no current-skill field. A successful ``skill_tool`` step may
copy ``data.skill_directory``, or the skill markdown frontmatter ``name:``,
into ``output_summary``. This module reads only that evidence. It does not
open SKILL.md, does not write one back, and does not guess from ``tool_name``.

For each failed step the candidate set is every distinct skill loaded at or
before that step, including the step itself. A single name may fill
``SkillPatchProposal.target_skill``. Two different names stay
``<unresolved>`` and the names are listed on the proposal. No load record
stays ``<unresolved>`` as well.

``FailureSignature.skill_hint`` is not written here: clusters stay
skill-blind. ``failure_clusters.json`` and ``skill_patch_proposals.md``
are different fields. This module is the only owner of optional
``target_skill`` fills.

``scripts/analyze_traces.py --match-skills`` is the switch. It defaults off,
so ``propose_skill_patches`` on its own still leaves every target unresolved.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jiuwensymbiosis.trace_feedback.analysis import (
    FailureCluster,
    FailureEvidence,
    build_failure_signature,
    entry_step,
    entry_tool_name,
    is_failed_entry,
)
from jiuwensymbiosis.trace_feedback.patches import (
    UNRESOLVED_TARGET,
    UNRESOLVED_TARGET_RISK,
    SkillPatchProposal,
)

UNRESOLVED = UNRESOLVED_TARGET
_SKILL_TOOL = "skill_tool"
_SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")
# JSON string value, including escapes such as \\ and \uXXXX. Requires a closing quote.
_SKILL_DIR_JSON_RE = re.compile(r'"skill_directory"[ \t]*:[ \t]*("(?:[^"\\]|\\.)*")')
_FRONTMATTER_BLOCK_RE = re.compile(r"(?:^|(?<=\n))---[ \t]*\r?\n(.*?)(?:\r?\n)---", re.DOTALL)
_FRONTMATTER_NAME_RE = re.compile(
    r"(?:^|(?<=\n))name:[ \t]*[\"']?([A-Za-z0-9_\-]+)[\"']?[ \t]*(?:\r?\n|$)",
)

UNIQUE_LOAD_RISK = "target_skill 来自该失败之前唯一的技能加载记录，仍需人审，程序不会改 SKILL.md。"
NO_LOAD_RISK = "失败前没有技能加载记录，不用工具名反推，target_skill 保持 <unresolved>。"
INCOMPLETE_CLUSTER_RISK = "报告示例未覆盖该 cluster 的全部失败，不根据截断样本填写 target_skill。"
_CANDIDATE_PREFIX = "候选技能："
_MANAGED_RISKS = frozenset({UNIQUE_LOAD_RISK, NO_LOAD_RISK, INCOMPLETE_CLUSTER_RISK, UNRESOLVED_TARGET_RISK})


@dataclass(frozen=True)
class StepSkillMatch:
    """Attribution for one failed step. ``candidates`` keeps load order."""

    step: int
    tool_name: str
    target_skill: str
    candidates: tuple[str, ...]
    status: str


def extract_loaded_skill(output_summary: Any) -> str | None:
    """Return one skill name copied into a successful ``skill_tool`` summary, or None.

    Structured ``data.skill_directory`` (or a top-level ``skill_directory``)
    wins; its last path segment is the name. Directory values are JSON-decoded
    so Windows ``\\\\`` and ``\\uXXXX`` paths still yield a tail. If that key
    is absent, a frontmatter ``name:`` inside a ``---`` block is used. A
    truncated summary is fine when the chosen JSON string (including its
    closing quote) is still intact; a cut inside the directory value is not
    evidence. Anything we cannot parse, including several different names in
    one summary, is treated as no load evidence.
    """
    parsed = _as_parsed(output_summary)
    if parsed is None:
        return None
    if isinstance(parsed, dict) and parsed.get("success") is False:
        return None
    directories = _skill_directories(parsed)
    if directories:
        return _unique_directory_name(directories)
    names = _unique(_frontmatter_names_from(parsed))
    if len(names) == 1:
        return names[0]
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
        if entry_tool_name(entry) != _SKILL_TOOL or is_failed_entry(entry):
            continue
        name = extract_loaded_skill(entry.get("output_summary"))
        if name:
            loads.append((index, name))
    matched: list[StepSkillMatch] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not is_failed_entry(entry):
            continue
        prior = _unique(name for load_index, name in loads if load_index <= index)
        step = entry_step(entry)
        tool_name = entry_tool_name(entry)
        if len(prior) == 1:
            matched.append(StepSkillMatch(step, tool_name, prior[0], tuple(prior), "unique"))
        elif len(prior) > 1:
            matched.append(StepSkillMatch(step, tool_name, UNRESOLVED, tuple(prior), "ambiguous"))
        else:
            matched.append(StepSkillMatch(step, tool_name, UNRESOLVED, (), "no_evidence"))
    return matched


def apply_skill_matches(
    proposals: list[SkillPatchProposal],
    clusters: list[FailureCluster],
    corpus: Any,
    evidence: list[FailureEvidence] | None = None,
) -> list[SkillPatchProposal]:
    """Fill ``target_skill`` only when every failure of a cluster agrees on one skill.

    Uses the full evidence list that clustering already saw, not the
    report-capped ``cluster.examples``. SKILL.md is not read or written.
    Clusters with mixed, missing, or ambiguous evidence keep ``<unresolved>``
    and gain a risk line that lists the candidates. ``proposals`` and
    ``clusters`` must be the same length and the same order; a truncated
    example list without ``evidence`` is not enough to fill a target.
    """
    if len(proposals) != len(clusters):
        raise ValueError(
            "apply_skill_matches needs one proposal per cluster, "
            f"got {len(proposals)} proposals and {len(clusters)} clusters"
        )
    by_path = _index_corpus(corpus)
    for proposal, cluster in zip(proposals, clusters, strict=True):
        sigs = getattr(proposal, "evidence_signatures", [])
        if sigs and cluster.signature not in sigs:
            raise ValueError("apply_skill_matches: proposal and cluster signatures do not match")
        members, incomplete = _cluster_members(cluster, evidence)
        if incomplete:
            _annotate(proposal, [], incomplete=True)
            continue
        found: list[StepSkillMatch] = []
        for example in members:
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


def _cluster_members(
    cluster: FailureCluster,
    evidence: list[FailureEvidence] | None,
) -> tuple[list[FailureEvidence], bool]:
    if evidence is not None:
        members = [ev for ev in evidence if build_failure_signature(ev) == cluster.signature]
        return members, not members
    examples = list(getattr(cluster, "examples", []))
    count = int(getattr(cluster, "count", len(examples)))
    if count != len(examples):
        return [], True
    return examples, False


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


def _annotate(proposal: SkillPatchProposal, matches: list[StepSkillMatch], *, incomplete: bool = False) -> None:
    risks = _strip_managed(list(getattr(proposal, "risks", [])))
    if incomplete:
        proposal.target_skill = UNRESOLVED
        risks.append(UNRESOLVED_TARGET_RISK)
        risks.append(INCOMPLETE_CLUSTER_RISK)
        proposal.risks = risks
        return
    if not matches:
        proposal.risks = risks
        return
    statuses = {item.status for item in matches}
    names = {item.target_skill for item in matches if item.status == "unique"}
    if statuses == {"unique"} and len(names) == 1:
        proposal.target_skill = names.pop()
        risks.append(UNIQUE_LOAD_RISK)
    else:
        proposal.target_skill = UNRESOLVED
        risks.append(UNRESOLVED_TARGET_RISK)
        risks.append(_unresolved_reason(matches))
    proposal.risks = risks


def _unresolved_reason(matches: list[StepSkillMatch]) -> str:
    statuses = {item.status for item in matches}
    unique_names = {item.target_skill for item in matches if item.status == "unique"}
    candidates = _union(matches)
    if not candidates:
        return NO_LOAD_RISK
    shown = "、".join(candidates)
    if len(unique_names) > 1:
        return f"{_CANDIDATE_PREFIX}{shown}。不同失败样本指向不同技能，不猜测。"
    if "no_evidence" in statuses and "ambiguous" not in statuses:
        return f"{_CANDIDATE_PREFIX}{shown}。部分失败样本缺少加载记录，不猜测。"
    return f"{_CANDIDATE_PREFIX}{shown}。同一次失败前不止一个技能，不猜测。"


def _strip_managed(risks: list[str]) -> list[str]:
    return [line for line in risks if line not in _MANAGED_RISKS and not line.startswith(_CANDIDATE_PREFIX)]


def _union(matches: list[StepSkillMatch]) -> tuple[str, ...]:
    ordered: list[str] = []
    for item in matches:
        for name in item.candidates:
            if name not in ordered:
                ordered.append(name)
    return tuple(ordered)


def _as_parsed(value: Any) -> dict | str | None:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped or stripped == "null":
        return None
    try:
        obj = json.loads(value)
    except (TypeError, ValueError):
        return value
    if isinstance(obj, dict):
        return obj
    return value


def _skill_directories(parsed: dict | str) -> list[str]:
    if isinstance(parsed, dict):
        found: list[str] = []
        data = parsed.get("data")
        if isinstance(data, dict):
            found.extend(_string_values(data.get("skill_directory")))
        found.extend(_string_values(parsed.get("skill_directory")))
        return found
    return _directories_from_text(parsed)


def _string_values(value: Any) -> list[str]:
    if isinstance(value, str) and value.strip():
        return [value]
    return []


def _directories_from_text(text: str) -> list[str]:
    found: list[str] = []
    for raw in _SKILL_DIR_JSON_RE.findall(text):
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            continue
        found.extend(_string_values(value))
    return found


def _unique_directory_name(directories: list[str]) -> str | None:
    names: list[str] = []
    for raw in directories:
        name = _valid_skill_name(_path_tail(raw))
        if name is None:
            return None
        if name not in names:
            names.append(name)
    if len(names) == 1:
        return names[0]
    return None


def _frontmatter_names_from(parsed: dict | str) -> list[str]:
    if isinstance(parsed, dict):
        texts: list[str] = []
        data = parsed.get("data")
        if isinstance(data, dict) and isinstance(data.get("skill_content"), str):
            texts.append(data["skill_content"])
        if isinstance(parsed.get("skill_content"), str):
            texts.append(parsed["skill_content"])
        names: list[str] = []
        for text in texts:
            names.extend(_frontmatter_names(text))
        return names
    names = _frontmatter_names(parsed)
    if not names and "\\n" in parsed:
        names = _frontmatter_names(parsed.replace("\\n", "\n").replace("\\r", "\n"))
    return names


def _frontmatter_names(text: str) -> list[str]:
    names: list[str] = []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    for block in _FRONTMATTER_BLOCK_RE.findall(normalized):
        names.extend(_FRONTMATTER_NAME_RE.findall(block))
    return names


def _path_tail(raw: str) -> str:
    cleaned = raw.replace("\\", "/").rstrip("/")
    if not cleaned:
        return ""
    return cleaned.split("/")[-1].strip()


def _valid_skill_name(name: str | None) -> str | None:
    if not name or not _SKILL_NAME_RE.fullmatch(name):
        return None
    return name


def _unique(names) -> list[str]:
    ordered: list[str] = []
    for name in names:
        if name and name not in ordered:
            ordered.append(name)
    return ordered
