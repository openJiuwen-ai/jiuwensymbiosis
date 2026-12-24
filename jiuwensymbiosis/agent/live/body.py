# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""What the live mode needs from a body, checked once when the mode starts.

The live mode acts outside the tool dispatch: it streams TIP poses through
``ServoBinding`` (each one checked by ``SafetyRail.validate_pose``) and calls a few
body methods directly. Those that are actions of the shared vocabulary (``get_pose``,
``get_home_pose``, ``open_gripper``, ``close_gripper``) are admitted by the
capabilities in :data:`LIVE_CAPABILITIES`. The rest are hooks only this mode calls,
typed here by the consumer rather than declared as actions: :class:`InventoryLocator`
is required, :class:`ReachJudge` is optional and its absence only means "unknown".
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from jiuwensymbiosis.perception.inventory import RegionHint

__all__ = ["LIVE_CAPABILITIES", "Describe", "InventoryLocator", "LiveBody", "ReachJudge", "require_live_support"]

# Streamed motion, the actions above, and the camera the inventory and the preview frames come from.
LIVE_CAPABILITIES = ("motion.servo", "motion.cartesian", "grasp.parallel", "vision.camera")

# Names every object in one RGB frame, with boxes in that frame's pixels (``Reviewer.inventory``).
Describe = Callable[[np.ndarray], list[RegionHint]]


class InventoryLocator(Protocol):
    """Locates every object of one camera frame (required)."""

    @abstractmethod
    def locate_inventory(self, describe: Describe) -> list[dict[str, Any]]:
        """Grab one frame, have ``describe`` name its objects, and locate each in the base frame.

        One record per hint, keyed by the hint's ``id``, ``name``, ``color`` and ``image_position``
        (its ``position``), ``box`` (None if unresolved) and ``source``; with ``ok`` true, ``grasp_position`` and
        ``place_position`` are TIP positions (mm) to close the gripper at and to release over it,
        and ``cut_edges`` / ``extent_mm`` say what was measured (``scene_from_located``).
        """
        raise NotImplementedError


class ReachJudge(Protocol):
    """Judges TIP poses against this arm's reach before any of them is streamed (optional)."""

    def tip_reachable(self, poses: Sequence[Mapping[str, float]]) -> Sequence[bool | None] | None:
        """One verdict per pose, judged in order (each may start from the one before).

        ``False``: provably out of reach, so the object is skipped without moving. ``True`` or
        ``None`` (unknown): the motion goes ahead, and a pose the arm then does not move to ends
        in the stall timeout and recovery. ``None`` for the whole call: this body cannot judge.
        """
        ...


@dataclass(frozen=True)
class LiveBody:
    """The body's live-mode hooks, resolved once; a missing optional hook is ``None``."""

    locator: InventoryLocator
    reach: ReachJudge | None = None


def require_live_support(session: Any) -> LiveBody:
    """The live-mode hooks of ``session``'s body; raises a clear error when it lacks what the mode needs."""
    caps = set(getattr(session.env, "capabilities", frozenset()))
    missing = [c for c in LIVE_CAPABILITIES if c not in caps]
    if missing:
        raise RuntimeError(f"实时模式需要本体具备 {missing} 能力")
    api = session.api
    if not callable(getattr(api, "locate_inventory", None)):
        raise RuntimeError("实时模式需要本体实现 locate_inventory（一帧内定位全部物体）")
    reach = api if callable(getattr(api, "tip_reachable", None)) else None
    return LiveBody(locator=api, reach=reach)
