# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Fast path: plan a task into an action sequence, then run it with no per-step LLM.

    plan_task(query, skills_md=..., action_index=..., world_tokens=...)
        → parse_sequence(raw, allowed_ops, special_ops=...) → run_sequence(session, steps)

``plan_task`` composes registered skills when the library covers the task and
derives a sequence from the action contracts when it does not — one LLM call for
the first, a second only when it declines. A gated library larger than the
recall cap is cut to a lexical shortlist before that first call; see
``RecallPolicy`` and ``planner``.

Add a skill = add a ``SKILL.md`` directory (auto-discovered by the registry) or
``register_skill_dir(path)``. No Python executor per skill.
"""

from jiuwensymbiosis.agent.fast.planner import (
    CAPABILITY_GATE_EMPTY,
    LIBRARY_EMPTY,
    PlanResult,
    RECALL_EMPTY,
    compile_sequence,
    compose_actions,
    plan_task,
)
from jiuwensymbiosis.agent.fast.realtime import ServoConfig
from jiuwensymbiosis.agent.fast.realtime.mask_tracking import MaskTrackingConfig
from jiuwensymbiosis.agent.fast.recall import (
    DEFAULT_MIN_SCORE,
    DEFAULT_RECALL_K,
    RecallPolicy,
    rank_skills,
)
from jiuwensymbiosis.agent.fast.registry import (
    DEFAULT_REGISTRY,
    SkillRegistry,
    SkillSpec,
    register_skill,
    register_skill_dir,
)
from jiuwensymbiosis.agent.fast.runner import TrackingConfig, run_sequence
from jiuwensymbiosis.agent.fast.sequence import (
    KNOWN_SPECIAL_OPS,
    TRACK_DETECT,
    TRACK_GRASP,
    ActionStep,
    SequenceError,
    parse_sequence,
)

__all__ = [
    # config
    "TrackingConfig",
    "ServoConfig",
    "MaskTrackingConfig",
    # pipeline
    "plan_task",
    "PlanResult",
    "LIBRARY_EMPTY",
    "CAPABILITY_GATE_EMPTY",
    "RECALL_EMPTY",
    "parse_sequence",
    "run_sequence",
    "ActionStep",
    "SequenceError",
    "TRACK_DETECT",
    "TRACK_GRASP",
    "KNOWN_SPECIAL_OPS",
    # planning tiers (plan_task drives both; exposed for tests and distillation)
    "compile_sequence",
    "compose_actions",
    # skill recall (lexical shortlist before Tier 1)
    "RecallPolicy",
    "rank_skills",
    "DEFAULT_RECALL_K",
    "DEFAULT_MIN_SCORE",
    # registry
    "SkillSpec",
    "SkillRegistry",
    "DEFAULT_REGISTRY",
    "register_skill",
    "register_skill_dir",
]
