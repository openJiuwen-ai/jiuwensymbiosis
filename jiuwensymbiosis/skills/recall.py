# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Lexical skill recall for Tier 1 planning.

The ranker is a deterministic pure function. It does not call a model and it
does not need a vector index. ``plan_task`` keeps a gated library whole when
recall is disabled or the library is no larger than ``k``. It calls
:func:`rank_skills` only when more skills survive the capability gate than ``k``.

Lexical score of one skill is the best field coverage

    |Q ∩ F| / |F|

over the skill's name, description (or the first body paragraph when the
description is empty), requires, provides, and capabilities. ``|F|`` is that
field's token count. The denominator is not ``|Q|``, so a longer query cannot
push every skill under the floor by the same factor; extra query tokens can
only keep or raise a field's coverage. The value stays in ``[0, 1]``.

An exact normalised name adds 100, a name contained in the query adds 50, and
a query contained in the name adds 40. Those bonuses sit above the lexical
term, so a name hit always outranks token overlap.

``DEFAULT_MIN_SCORE`` is a floor on this coverage (name bonuses count too).
It is not a percentage of query tokens. The default 0.005 means the best
field shares at least one token per ~200 field tokens — enough for a short
Chinese paraphrase of a long description, and still empty when nothing overlaps.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any

DEFAULT_RECALL_K = 8
DEFAULT_MIN_SCORE = 0.005


def check_recall_settings(enabled: bool, k: int, min_score: float) -> None:
    """Reject settings that are not a real switch, a positive cap, or a finite floor.

    ``k <= 0`` is invalid. It must not be treated as "never use skills"; turn
    recall off with ``enabled=False`` instead.
    """
    if not isinstance(enabled, bool):
        raise TypeError(f"recall.enabled must be bool, got {enabled!r}")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"recall.k must be an int >= 1, got {k!r}")
    if k < 1:
        raise ValueError(f"recall.k must be an int >= 1, got {k!r}")
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
        raise TypeError(f"recall.min_score must be a finite number >= 0, got {min_score!r}")
    if not math.isfinite(float(min_score)) or float(min_score) < 0:
        raise ValueError(f"recall.min_score must be a finite number >= 0, got {min_score!r}")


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

Ranker = Callable[..., list[tuple[Mapping[str, Any], float]]]


@dataclass(frozen=True)
class RecallPolicy:
    """How Tier 1 recall chooses a shortlist.

    ``enabled`` false leaves the capability-gated library uncut. ``k`` is the
    maximum shortlist size once the gated library is larger than ``k``.
    ``min_score`` is the floor described on this module. ``ranker`` None selects
    :func:`rank_skills`; a replacement must accept ``(query, skills, *, policy)``
    and return ``(skill, score)`` pairs, highest first, already limited by
    ``k`` and ``min_score``.
    """

    enabled: bool = True
    k: int = DEFAULT_RECALL_K
    min_score: float = DEFAULT_MIN_SCORE
    ranker: Ranker | None = None

    def __post_init__(self) -> None:
        check_recall_settings(self.enabled, self.k, self.min_score)
        if self.ranker is not None and not callable(self.ranker):
            raise TypeError("recall.ranker must be callable or None")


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


def _skill_texts(skill_md: Mapping[str, Any]) -> list[str]:
    """Fields the coverage score reads. Description falls back to a short intro."""
    description = _as_text(skill_md.get("description"))
    texts = [
        _as_text(skill_md.get("name")),
        description,
        _as_text(skill_md.get("requires")),
        _as_text(skill_md.get("provides")),
        _as_text(skill_md.get("capabilities")),
    ]
    if not description:
        texts.append(_brief(_as_text(skill_md.get("markdown"))))
    return texts


def _coverage(query_tokens: set[str], field_tokens: set[str]) -> float:
    """Skill-side coverage of one field. Empty fields do not vote."""
    if not field_tokens:
        return 0.0
    return len(query_tokens & field_tokens) / len(field_tokens)


def _score_skill(query: str, skill_md: Mapping[str, Any]) -> float:
    """Best-field skill-side coverage, plus a name bonus when one applies."""
    query_tokens = _tokens(query)
    lexical = 0.0
    if query_tokens:
        for text in _skill_texts(skill_md):
            lexical = max(lexical, _coverage(query_tokens, _tokens(text)))
    return _obvious_boost(query, _as_text(skill_md.get("name"))) + lexical


def rank_skills(
    query: str,
    skills: Sequence[Mapping[str, Any]],
    *,
    policy: RecallPolicy | None = None,
) -> list[tuple[Mapping[str, Any], float]]:
    """Return at most ``policy.k`` ``(skill, score)`` pairs at or above the floor.

    Highest score first. Ties keep input order. The returned skills are the
    same records that were passed in. ``policy.enabled`` is not consulted:
    callers that want the uncut library should not call the ranker.
    """
    active = policy if policy is not None else RecallPolicy()
    ranked = sorted(
        ((_score_skill(query, skill), index, skill) for index, skill in enumerate(skills)),
        key=lambda item: (-item[0], item[1]),
    )
    kept = [(skill, score) for score, _index, skill in ranked if score >= active.min_score]
    return list(islice(kept, active.k))
