# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Optional skill attribution for offline failure proposals.

Trace JSON has no separate current-skill field. On a successful ``skill_tool``
step, a usable ``input_params.skill_name`` is the exact name. It is checked
against the directory tail or frontmatter ``name:`` in ``output_summary``;
when both sides yield a name and they differ, the step is not load evidence.
When ``skill_name`` is missing, not a string, empty, or rejected, the summary
is the fallback: ``data.skill_directory`` (last path segment) first, then a
frontmatter ``name:`` inside a ``---`` block. A rejected parameter does not
discard a summary that still parses. This module does not open SKILL.md, does
not write one back, and does not guess from ``tool_name`` or from any other
tool's ``input_params``. It does not import openjiuwen; matching is independent
of the ``openjiuwen==0.1.13`` pin in requirements.txt.

For each failed step the candidate set is every distinct skill from a
successful ``skill_tool`` at an earlier index. The failed step itself is not
load evidence. A single name may fill ``SkillPatchProposal.target_skill`` and
a managed risk line. Two different names stay ``<unresolved>`` and the names
are listed on the proposal. No load record stays ``<unresolved>`` as well.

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
    FailureSignature,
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
# Names already loaded: the registry uses ``skill_dir.name`` with no character
# class. Canary promotion (``^[a-z][a-z0-9_]{0,62}$``) is a separate gate and
# is not applied here. Reject values that are not directory names.
_REJECTED_NAME_CHARS = frozenset("/\\\"'`<>|?*")
_NAME_CHAR = r"[^\s/\\\"'`<>|?*\x00-\x1f\x7f\u0080-\u009f]"
# JSON string value, including escapes such as \\ and \uXXXX. Requires a closing quote.
_SKILL_DIR_JSON_RE = re.compile(r'"skill_directory"[ \t]*:[ \t]*("(?:[^"\\]|\\.)*")')
# Truncated summaries are not valid JSON, so the dict ``success`` check never
# runs. Only this unescaped JSON boolean counts; a bare ``"error"`` key does not.
_RAW_SUCCESS_FALSE_RE = re.compile(r'(?<!\\)"success"[ \t\r\n]*:[ \t\r\n]*false\b')
_FRONTMATTER_BLOCK_RE = re.compile(r"(?:^|(?<=\n))---[ \t]*\r?\n(.*?)(?:\r?\n)---", re.DOTALL)
_FRONTMATTER_NAME_RE = re.compile(
    rf"(?:^|(?<=\n))name:[ \t]*[\"']?({_NAME_CHAR}+)[\"']?[ \t]*(?:\r?\n|$)",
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


def extract_loaded_skill(output_summary: Any, input_params: Any = None) -> str | None:
    """Return one skill name from a successful ``skill_tool`` step, or None.

    A summary that parses to a dict with ``success`` False is not a load.
    Truncated text is not valid JSON; an unescaped ``"success": false``
    (whitespace allowed) is the same failure. This returns None before
    ``skill_directory`` or ``input_params.skill_name`` is read, so a failed
    lookup is not evidence for the requested name.

    ``input_params.skill_name`` wins when it is a usable string. It is compared
    with the one summary name (directory tail, otherwise frontmatter ``name:``).
    Both sides naming a different skill is not evidence: this returns None
    instead of picking one. A missing, non-string, empty, or rejected
    ``skill_name`` leaves that summary name in place. This function does not
    look at ``tool_name``; ``match_failures`` only calls it for a successful
    ``skill_tool``.

    Structured ``data.skill_directory`` (or a top-level ``skill_directory``)
    wins inside the summary; its last path segment is the name. Directory
    values are JSON-decoded so Windows ``\\\\`` and ``\\uXXXX`` paths still
    yield a tail. If that key is absent, a frontmatter ``name:`` inside a
    ``---`` block is used. A truncated summary that does not mark ``success``
    false is fine when the chosen JSON string (including its closing quote)
    is still intact; a cut inside the directory value is not evidence.
    Anything we cannot parse, including several different names in one
    summary, is no summary name.
    """
    if _summary_reports_failure(_as_parsed(output_summary)):
        return None
    summary_name = _summary_skill_name(output_summary)
    param_name = _param_skill_name(input_params)
    if param_name is not None:
        if summary_name is not None and summary_name != param_name:
            return None
        return param_name
    return summary_name


def _summary_skill_name(output_summary: Any) -> str | None:
    parsed = _as_parsed(output_summary)
    if parsed is None or _summary_reports_failure(parsed):
        return None
    directories = _skill_directories(parsed)
    if directories:
        return _unique_directory_name(directories)
    names = _unique(_frontmatter_names_from(parsed))
    if len(names) == 1:
        return names[0]
    return None


def _param_skill_name(input_params: Any) -> str | None:
    """Usable ``skill_name`` only. Unusable values are None so the summary stands."""
    if not isinstance(input_params, dict):
        return None
    raw = input_params.get("skill_name")
    if not isinstance(raw, str):
        return None
    return _valid_skill_name(raw)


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
        name = extract_loaded_skill(entry.get("output_summary"), entry.get("input_params"))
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

    When ``evidence`` is passed, each signature is built once and the cluster
    loop only looks up ``cluster.signature``. ``len(members) != cluster.count``
    means that list does not cover the cluster (a truncated slice included):
    the target stays ``<unresolved>`` and the incomplete-cluster risk is kept.
    Candidates seen in that truncated slice are still listed on ``risks``.
    When ``evidence`` is omitted, report-capped ``cluster.examples`` are used,
    and a length other than ``cluster.count`` is the same truncation. SKILL.md
    is not read or written. Clusters with mixed, missing, or ambiguous evidence
    keep ``<unresolved>`` and gain a risk line that lists the candidates.
    ``proposals`` and ``clusters`` must be the same length and the same order.
    """
    if len(proposals) != len(clusters):
        raise ValueError(
            "apply_skill_matches needs one proposal per cluster, "
            f"got {len(proposals)} proposals and {len(clusters)} clusters"
        )
    by_path = _index_corpus(corpus)
    members_by_signature = _members_by_signature(evidence) if evidence is not None else None
    for proposal, cluster in zip(proposals, clusters, strict=True):
        sigs = getattr(proposal, "evidence_signatures", [])
        if sigs and cluster.signature not in sigs:
            raise ValueError("apply_skill_matches: proposal and cluster signatures do not match")
        members, incomplete = _cluster_members(cluster, members_by_signature)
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
        _annotate(proposal, found, incomplete=incomplete)
    return proposals


def _members_by_signature(
    evidence: list[FailureEvidence],
) -> dict[FailureSignature, list[FailureEvidence]]:
    grouped: dict[FailureSignature, list[FailureEvidence]] = {}
    for item in evidence:
        grouped.setdefault(build_failure_signature(item), []).append(item)
    return grouped


def _cluster_members(
    cluster: FailureCluster,
    members_by_signature: dict[FailureSignature, list[FailureEvidence]] | None,
) -> tuple[list[FailureEvidence], bool]:
    if members_by_signature is not None:
        members = list(members_by_signature.get(cluster.signature, ()))
        count = int(getattr(cluster, "count", len(members)))
        return members, len(members) != count
    examples = list(getattr(cluster, "examples", []))
    count = int(getattr(cluster, "count", len(examples)))
    return examples, count != len(examples)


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
        extra = _incomplete_reason(matches)
        if extra:
            risks.append(extra)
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


def _incomplete_reason(matches: list[StepSkillMatch]) -> str | None:
    candidates = _union(matches)
    if not candidates:
        return None
    shown = "、".join(candidates)
    return f"{_CANDIDATE_PREFIX}{shown}。报告未覆盖全部失败，不猜测。"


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


def _summary_reports_failure(parsed: dict | str | None) -> bool:
    """True when a parsed dict or raw summary text says the load failed."""
    if isinstance(parsed, dict):
        return parsed.get("success") is False
    if isinstance(parsed, str):
        return _RAW_SUCCESS_FALSE_RE.search(parsed) is not None
    return False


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
        for raw in _FRONTMATTER_NAME_RE.findall(block):
            name = _valid_skill_name(raw)
            if name:
                names.append(name)
    return names


def _path_tail(raw: str) -> str:
    cleaned = raw.replace("\\", "/").rstrip("/")
    if not cleaned:
        return ""
    return cleaned.split("/")[-1].strip()


def _rejected_skill_char(char: str) -> bool:
    if char.isspace() or char in _REJECTED_NAME_CHARS:
        return True
    code = ord(char)
    if code < 32 or code == 127:
        return True
    return 128 <= code <= 159


def _valid_skill_name(name: str | None) -> str | None:
    if not isinstance(name, str) or name in {"", ".", ".."}:
        return None
    for char in name:
        if _rejected_skill_char(char):
            return None
    return name


def _unique(names) -> list[str]:
    ordered: list[str] = []
    for name in names:
        if name and name not in ordered:
            ordered.append(name)
    return ordered
