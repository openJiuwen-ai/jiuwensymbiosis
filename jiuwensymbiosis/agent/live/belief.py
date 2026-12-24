# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The live mode's shared state: the scene it acts on and the task as currently understood.

``TaskBelief`` is the one place the decision side (arbiter, review merge) and the action
side (executor) meet. Every change goes through :meth:`TaskBelief.update`, under one
condition variable, and bumps ``version`` — the executor reads it every control tick, so
a pause or a dropped target reaches the arm within one tick. Hardware is never touched
here.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

__all__ = ["BeliefState", "SceneObject", "TaskBelief", "scene_from_located"]


@dataclass(frozen=True)
class SceneObject:
    """One object of the scene inventory, with this body's grasp/place geometry (TIP, mm)."""

    id: str
    name: str
    color: str
    position: str
    grasp: tuple[float, float, float] | None = None
    place: tuple[float, float, float] | None = None
    box: tuple[float, ...] | None = None
    source: str = ""
    # Frame edges the object ran out of view at: its measurement may be of the visible part only.
    cut_edges: frozenset[str] = frozenset()
    # (long, short, height) extent in mm.
    extent_mm: tuple[float, float, float] | None = None

    @property
    def description(self) -> str:
        # VLMs sometimes fold the colour into the name ("yellow tape roll"); don't say it twice.
        if not self.color or self.name.lower().startswith(self.color.lower()):
            return self.name
        return f"{self.color} {self.name}"


def scene_from_located(located: Iterable[Mapping[str, Any]]) -> list[SceneObject]:
    """Turn ``locate_inventory`` records (``agent.live.body``) into scene objects; unlocated ones keep no geometry."""
    scene = []
    for item in located:
        ok = bool(item.get("ok"))
        scene.append(
            SceneObject(
                id=str(item["id"]),
                name=str(item.get("name", "")),
                color=str(item.get("color", "")),
                position=str(item.get("image_position", "")),
                grasp=_xyz(item.get("grasp_position")) if ok else None,
                place=_xyz(item.get("place_position")) if ok else None,
                box=tuple(float(v) for v in item.get("box") or ()) or None,
                source=str(item.get("source", "")),
                cut_edges=frozenset(str(e) for e in item.get("cut_edges") or ()),
                extent_mm=_xyz(item.get("extent_mm")),
            )
        )
    return scene


def _xyz(raw: Any) -> tuple[float, float, float] | None:
    """Three numbers (a position, or (long, short, height)), or None when not reported."""
    if not raw or len(raw) != 3:
        return None
    return (float(raw[0]), float(raw[1]), float(raw[2]))


@dataclass
class BeliefState:
    scene: tuple[SceneObject, ...] = ()
    destination: str | None = None
    # Objects judged able to hold others; only these may become the destination.
    containers: frozenset[str] = frozenset()
    # False while the destination is only the perception-time guess, not the user's words.
    destination_confirmed: bool = False
    targets: tuple[str, ...] = ()
    done: frozenset[str] = frozenset()
    failed: frozenset[str] = frozenset()
    # Failed objects a later message let go of (a new task, a cancel, or a remove naming them):
    # the others are looked for again after the next look at the table (``to_retry``).
    given_up: frozenset[str] = frozenset()
    # Objects of this scene that already are that second try: a second failure is final.
    retried: frozenset[str] = frozenset()
    paused: bool = False
    current: str | None = None
    holding: str | None = None
    # The object the fingers are closing on: past the last point the arm turns away for another
    # object, so a message is decided as with it in hand (``in_hand``), not yet confirmed held.
    closing_on: str | None = None
    # What the latest message asked for first ("go X"): fetched before ``current`` once the
    # object in hand, if any, is placed. ``targets`` order is display only.
    next_up: str | None = None
    # The message wants ``next_up`` before the object in hand: put that one back for it.
    before_held: bool = False
    # ``targets`` is in the order the user gave (the review found one); else nearest first.
    ordered: bool = False
    awaiting_review: bool = False
    perception_needed: bool = False
    # True while the inventory is being replaced; plans are never decided on that old scene.
    looking: bool = False
    observation_id: int = 0
    scene_stale: bool = False  # retain prior task state when a cancelled look cannot replace it
    message_seq: int = 0
    version: int = 0

    @property
    def scene_ready(self) -> bool:
        """A nonempty inventory that can be used to decide a task."""
        observing = self.looking or self.perception_needed
        return bool(self.scene) and not self.scene_stale and not observing


class TaskBelief:
    """Versioned, condition-guarded task state. Read via :attr:`view`; write via :meth:`update`."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._state = BeliefState()

    @property
    def view(self) -> BeliefState:
        """An immutable-by-convention snapshot (a fresh copy; safe to read without the lock)."""
        with self._cond:
            return replace(self._state)

    def update(self, **changes: Any) -> int:
        """Apply field changes atomically, bump the version, wake every waiter; return the version."""
        with self._cond:
            for key, value in changes.items():
                if not hasattr(self._state, key) or key in ("version",):
                    raise AttributeError(f"TaskBelief has no field {key!r}")
                setattr(self._state, key, value)
            self._state.version += 1
            self._cond.notify_all()
            return self._state.version

    def apply(self, fn: Callable[[BeliefState], dict[str, Any] | None]) -> int | None:
        """Read-modify-write under the lock: ``fn(state)`` returns changes, or ``None`` for none."""
        with self._cond:
            changes = fn(replace(self._state))
            if not changes:
                return None
            for key, value in changes.items():
                setattr(self._state, key, value)
            self._state.version += 1
            self._cond.notify_all()
            return self._state.version

    def invalidate_scene(self) -> None:
        """Forget coordinates and plans after a failed look, keeping cancelled task state."""

        def invalidate(state: BeliefState) -> dict[str, Any]:
            if state.scene_stale:
                return {"perception_needed": False}
            return {
                "scene": (),
                "destination": None,
                "containers": frozenset(),
                "destination_confirmed": False,
                "done": frozenset(),
                "failed": frozenset(),
                "given_up": frozenset(),
                "retried": frozenset(),
                "targets": (),
                "current": None,
                "next_up": None,
                "ordered": False,
                "before_held": False,
                "perception_needed": False,
                "awaiting_review": False,
            }

        self.apply(invalidate)

    def next_message(self) -> int:
        """Number a new user message; reviews of older messages become stale."""
        with self._cond:
            self._state.message_seq += 1
            self._state.version += 1
            self._cond.notify_all()
            return self._state.message_seq

    def wait_for(self, predicate: Callable[[BeliefState], bool], timeout: float | None) -> bool:
        """Block until ``predicate(state)`` holds or ``timeout`` elapses."""
        with self._cond:
            return self._cond.wait_for(lambda: predicate(self._state), timeout=timeout)

    def wake(self) -> None:
        with self._cond:
            self._cond.notify_all()

    # ------------------------------------------------------------------ derived views
    @staticmethod
    def table_objects(state: BeliefState) -> list[SceneObject]:
        """Objects still candidates for picking: not the destination, not done, not failed."""
        excluded = set(state.done) | set(state.failed) | ({state.destination} if state.destination else set())
        return [item for item in state.scene if item.id not in excluded]

    @staticmethod
    def in_hand(state: BeliefState) -> str | None:
        """The object held, or being closed on (no longer given up for another one before the grasp)."""
        return state.holding or state.closing_on

    @staticmethod
    def remaining(state: BeliefState) -> list[str]:
        """Targets still to be picked, in plan order."""
        return [t for t in state.targets if t not in state.done and t not in state.failed]

    @staticmethod
    def to_retry(state: BeliefState) -> list[SceneObject]:
        """Failed objects the task still wants, to look for on the next look (once per object)."""
        skip = state.given_up | state.retried
        return [item for item in state.scene if item.id in state.failed and item.id not in skip]
