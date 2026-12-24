# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Live dialog: follow spoken/typed instructions while the arm is moving.

Three tiers (``design/live-dialog.md``): a cloud VLM inventories the scene before and
after a task, a local decision model (OpenJev ``systemone``) turns each message into a
plan change in tens of milliseconds, and a streamed, preemptible pick-place executor
acts on the plan. ``require_live_support`` checks once what the mode needs from a body.
"""

from jiuwensymbiosis.agent.live.belief import BeliefState, SceneObject, TaskBelief, scene_from_located
from jiuwensymbiosis.agent.live.body import (
    LIVE_CAPABILITIES,
    InventoryLocator,
    LiveBody,
    ReachJudge,
    require_live_support,
)
from jiuwensymbiosis.agent.live.cloud import CloudModel
from jiuwensymbiosis.agent.live.config import LiveConfig
from jiuwensymbiosis.agent.live.decide import Decider, FirstTarget
from jiuwensymbiosis.agent.live.dialog import LiveDialog
from jiuwensymbiosis.agent.live.executor import LiveExecutor, LiveMotionError
from jiuwensymbiosis.agent.live.jev import JevClient
from jiuwensymbiosis.agent.live.review import Reviewer

__all__ = [
    "LIVE_CAPABILITIES",
    "BeliefState",
    "CloudModel",
    "Decider",
    "FirstTarget",
    "InventoryLocator",
    "JevClient",
    "LiveBody",
    "LiveConfig",
    "LiveDialog",
    "LiveExecutor",
    "LiveMotionError",
    "ReachJudge",
    "Reviewer",
    "SceneObject",
    "TaskBelief",
    "require_live_support",
    "scene_from_located",
]
