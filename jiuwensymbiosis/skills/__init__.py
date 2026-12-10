# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Built-in jiuwensymbiosis skills package.

Each subdirectory is an openjiuwen ``SkillManager``-compatible skill,
containing a ``SKILL.md`` file with YAML frontmatter (at minimum a
``description`` field) followed by a markdown workflow body.

``SKILLS_DIR`` is passed directly as ``SkillUseRail.skills_dir`` so
``SkillUseRail`` loads all built-in skills using openjiuwen's standard
discovery mechanism.
"""

from pathlib import Path

SKILLS_DIR: Path = Path(__file__).parent


def _builtin_skill_names(root: Path) -> frozenset[str]:
    """Directory names under ``root`` that ship a ``SKILL.md``."""
    names: set[str] = set()
    if not root.is_dir():
        return frozenset()
    for child in root.iterdir():
        if child.name.startswith("."):
            continue
        if not child.is_dir():
            continue
        if (child / "SKILL.md").is_file():
            names.add(child.name)
    return frozenset(names)


# Derived from the packaged tree so a new built-in skill is reserved without a second list.
BUILTIN_SKILL_NAMES: frozenset[str] = _builtin_skill_names(SKILLS_DIR)

__all__ = ["BUILTIN_SKILL_NAMES", "SKILLS_DIR"]
