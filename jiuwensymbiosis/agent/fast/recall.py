# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Lexical skill recall for Tier 1 planning.

The ranker is deterministic token overlap over a skill's name, description,
and the requires/provides (or a short intro when the description is empty).
It does not call a model and it does not need a vector index.

``plan_task`` keeps a small library whole. It calls :func:`select_skills` only
when more skills survive the capability gate than ``recall_k``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_RECALL_K = 8
DEFAULT_MIN_SCORE = 0.05

# Stable reason codes. Empty library, capability gate, and a recall miss are
# different facts; Tier 2 still runs in all three cases.
LIBRARY_EMPTY = "skill_library_empty"
CAPABILITY_GATE_EMPTY = "no_skill_after_capability_gate"
RECALL_EMPTY = "skill_recall_empty"

_EXACT_NAME = 100.0
_NAME_IN_QUERY = 50.0
_QUERY_IN_NAME = 40.0

_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "of",
        "and",
        "or",
        "for",
        "on",
        "in",
        "with",
        "by",
        "from",
        "把",
        "将",
        "的",
        "了",
        "和",
        "与",
        "或",
        "在",
        "上",
        "下",
        "里",
        "中",
    }
)
_ASCII_WORD = re.compile(r"[a-z0-9]+(?:[_-][a-z0-9]+)*")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_SEPARATORS = re.compile(r"[\s\-]+")


def _as_text(value: Any) -> str:
    """Flatten a frontmatter field into text the tokenizer can read."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, set, frozenset)):
        return " ".join(str(item) for item in value)
    return str(value)


def _tokens(text: str) -> set[str]:
    """ASCII words (plus ``_`` / ``-`` pieces) and CJK unigrams plus bigrams."""
    folded = text.casefold()
    found: set[str] = set()
    for match in _ASCII_WORD.finditer(folded):
        word = match.group(0)
        parts = [part for part in re.split(r"[_-]", word) if part and part not in _STOP]
        if word not in _STOP:
            found.add(word)
        found.update(parts)
    for match in _CJK_RUN.finditer(folded):
        compact = "".join(char for char in match.group(0) if char not in _STOP)
        if 2 <= len(compact) <= 8:
            found.add(compact)
        for index, _char in enumerate(compact):
            found.add(compact[index])
            if index + 1 < len(compact):
                found.add(compact[slice(index, index + 2)])
    return found


def _brief(markdown: str) -> str:
    """First body paragraph, used only when the skill has no description."""
    text = markdown
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            newline = text.find("\n", end + 4)
            text = "" if newline == -1 else text[slice(newline + 1, None)]
    lines: list[str] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            if lines:
                break
            continue
        lines.append(stripped)
        if sum(len(line) for line in lines) >= 240:
            break
    return " ".join(lines)[:240]


def _obvious_boost(query: str, name: str) -> float:
    """Rank an exact name, or a clear substring of it, ahead of token overlap."""
    query_text = query.strip().casefold()
    name_text = name.strip().casefold()
    if not query_text or not name_text:
        return 0.0
    query_compact = _SEPARATORS.sub("_", query_text)
    name_compact = _SEPARATORS.sub("_", name_text)
    if query_compact == name_compact:
        return _EXACT_NAME
    if _CJK_RUN.search(name_text):
        if len(name_text) >= 2 and name_text in query_text:
            return _NAME_IN_QUERY
        if len(query_text) >= 2 and query_text in name_text:
            return _QUERY_IN_NAME
        return 0.0
    if len(name_compact) >= 2 and re.search(rf"(?<![a-z0-9]){re.escape(name_compact)}(?![a-z0-9])", query_compact):
        return _NAME_IN_QUERY
    if len(query_compact) >= 4 and re.search(rf"(?<![a-z0-9]){re.escape(query_compact)}(?![a-z0-9])", name_compact):
        return _QUERY_IN_NAME
    return 0.0


def _skill_fields(skill_md: Mapping[str, Any]) -> list[tuple[str, float]]:
    """Weighted text the overlap score reads. Name outweighs the prose."""
    description = _as_text(skill_md.get("description"))
    fields = [
        (_as_text(skill_md.get("name")), 3.0),
        (description, 2.0),
        (_as_text(skill_md.get("requires")), 1.0),
        (_as_text(skill_md.get("provides")), 1.0),
        (_as_text(skill_md.get("capabilities")), 0.5),
    ]
    if not description:
        fields.append((_brief(_as_text(skill_md.get("markdown"))), 1.5))
    return fields


def score_skill(query: str, skill_md: Mapping[str, Any]) -> float:
    """Deterministic similarity of ``query`` to one skill record.

    An exact name match outranks a name substring, which outranks token
    overlap. The overlap term stays in ``[0, 1]``, so it cannot pass a name hit.
    """
    query_tokens = _tokens(query)
    if not query_tokens:
        return 0.0
    weighted = 0.0
    weight_sum = 0.0
    for text, weight in _skill_fields(skill_md):
        tokens = _tokens(text)
        if not tokens:
            continue
        weighted += weight * (len(query_tokens & tokens) / len(query_tokens))
        weight_sum += weight
    lexical = weighted / weight_sum if weight_sum else 0.0
    return _obvious_boost(query, _as_text(skill_md.get("name"))) + lexical


def select_skills(
    query: str,
    skills_md: Sequence[Mapping[str, Any]],
    *,
    k: int = DEFAULT_RECALL_K,
    min_score: float = DEFAULT_MIN_SCORE,
) -> list[Mapping[str, Any]]:
    """Return at most ``k`` skills at or above ``min_score``, best first.

    Ties keep the input order. ``k <= 0`` returns an empty list. The returned
    objects are the same records that were passed in.
    """
    if k <= 0:
        return []
    ranked = sorted(
        ((score_skill(query, skill), index, skill) for index, skill in enumerate(skills_md)),
        key=lambda item: (-item[0], item[1]),
    )
    return [skill for score, _index, skill in ranked if score >= min_score][:k]


def render_recall(rows: Sequence[Mapping[str, Any]]) -> str:
    """Human-readable shortlist: name, score, description."""
    lines = [f"# recalled skills ({len(rows)})", ""]
    for row in rows:
        score = float(row.get("score", 0.0))
        lines.append(f"{row.get('name', '')}\t{score:.4f}\t{row.get('description', '')}")
    return "\n".join(lines)
