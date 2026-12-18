"""Shared requires-any admission and fast-planner section filtering."""

from collections.abc import Iterable, Sequence
from typing import Any


def supports_skill(required: Iterable[str] | None, capabilities: Iterable[str] | None) -> bool:
    if capabilities is None or not required:
        return True
    available = capabilities if isinstance(capabilities, (set, frozenset)) else frozenset(capabilities)
    return not available.isdisjoint(required)


def _header_level(line: str) -> int:
    """Markdown header level (number of leading ``#``); 0 if the line isn't a header."""
    s = line.lstrip()
    return len(s) - len(s.lstrip("#")) if s.startswith("#") else 0


def filter_skills_by_capability(
    skills_md: Sequence[dict[str, Any]], api_capabilities: Sequence[str] | None
) -> list[dict[str, Any]]:
    """Strip SKILL sections / lines gated on capabilities the robot lacks.

    General & maintenance-free: the gate vocabulary is the framework's fixed
    ``KNOWN_CAPABILITIES`` set, **not** action names — a new action added under some
    capability's gated section is kept/dropped with that capability automatically, no
    change here. A line is "gated-absent" when it names ≥1 known capability and **all**
    of them are absent from ``api_capabilities``; a gated-absent header drops its whole
    section (until the next header of same-or-higher level), a gated-absent non-header
    drops that line. Content naming no capability, or ≥1 present capability, is kept
    (so a shared fallback should simply not name a capability). Symmetric across robots.
    """
    if api_capabilities is None:
        return list(skills_md)
    caps = set(api_capabilities)
    from jiuwensymbiosis.env.base import KNOWN_CAPABILITIES

    def gated_absent(line: str) -> bool:
        present = [c for c in KNOWN_CAPABILITIES if c in line]
        return bool(present) and all(c not in caps for c in present)

    out: list[dict[str, Any]] = []
    for skill in skills_md:
        # Skill-level gate: a skill's frontmatter `capabilities` is requires-any — a
        # robot with none of them can't use the whole skill (e.g. `transport` needs a
        # movable base/waist). Drop it entirely so its prose can't leak actions either.
        if not supports_skill(skill.get("capabilities"), caps):
            continue
        kept: list[str] = []
        drop_level = 0  # >0 → inside a dropped section headed at this level
        for line in skill.get("markdown", "").splitlines():
            h = _header_level(line)
            if h:
                if drop_level and h > drop_level:
                    continue  # deeper sub-header stays inside the outer dropped section
                # This header is at/above the dropped level (or none active) → it ends
                # any dropped section; it re-opens one only if itself gated-absent.
                drop_level = h if gated_absent(line) else 0
                if drop_level:
                    continue
                kept.append(line)
                continue
            if drop_level or gated_absent(line):
                continue
            kept.append(line)
        out.append({**skill, "markdown": "\n".join(kept)})
    return out
