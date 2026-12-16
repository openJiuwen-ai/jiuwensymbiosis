"""Shared skill catalogue, capability filtering and lexical recall."""

from typing import TYPE_CHECKING

from jiuwensymbiosis.skills.gating import filter_skills_by_capability
from jiuwensymbiosis.skills.recall import (
    DEFAULT_MIN_SCORE,
    DEFAULT_RECALL_K,
    RecallPolicy,
    check_recall_settings,
    rank_skills,
)

if TYPE_CHECKING:
    from jiuwensymbiosis.skills.registry import (
        DEFAULT_REGISTRY,
        SKILLS_DIR,
        SkillRegistry,
        SkillSpec,
        list_skills,
        load_skill,
        register_skill,
        register_skill_dir,
    )

__all__ = [
    "DEFAULT_MIN_SCORE",
    "DEFAULT_RECALL_K",
    "DEFAULT_REGISTRY",
    "SKILLS_DIR",
    "RecallPolicy",
    "SkillRegistry",
    "SkillSpec",
    "check_recall_settings",
    "filter_skills_by_capability",
    "list_skills",
    "load_skill",
    "rank_skills",
    "register_skill",
    "register_skill_dir",
]


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def __getattr__(name: str):
    """Defer the default catalogue's filesystem scan until a registry export is used."""
    if name not in __all__:
        raise AttributeError(name)
    from jiuwensymbiosis.skills import registry

    value = getattr(registry, name)
    globals()[name] = value
    return value
