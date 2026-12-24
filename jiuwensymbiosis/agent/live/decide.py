# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Critical-path decisions on a user's message (OpenJev systemone, tens of ms each).

The prompts were evaluated in the earlier live-dialog bench runs: the operation is
classified from the latest message alone (a history hurt accuracy), and the first target
is a *choice* between objects — a relative judgement the 9B makes reliably — rather than
a yes/no per object. Option texts are generic; nothing here knows any example's category.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from jiuwensymbiosis.agent.live.belief import SceneObject
from jiuwensymbiosis.agent.live.jev import JevClient

__all__ = ["OP_CRITERIA", "Decider", "FirstTarget", "Op", "TASK_OPS", "can_hold"]

Op = Literal["replace", "add", "remove", "pause", "resume", "cancel", "other"]
TASK_OPS = frozenset({"replace", "add", "remove"})

OP_CRITERIA: dict[str, str] = {
    "replace": "Says which objects should go into the {dest} (possibly as 'everything except ...'), "
    "as a new request that replaces the current one",
    "add": "Asks to also put some more objects into the {dest}, keeping the current ones",
    "remove": "Takes some objects out of the objects already planned for the {dest}; the other planned objects stay",
    "pause": "Asks the robot to stop moving for now and wait, without giving up the task and without asking "
    "for any objects",
    "resume": "Asks the robot to continue what it was doing",
    "cancel": "Cancels the whole task; nothing more should go into the {dest}",
    "other": "A question or small talk that does not change the task",
}
_VERB = {
    "replace": "want put into the {dest}",
    "add": "additionally want put into the {dest}",
    "remove": "no longer want put into the {dest}",
}
# Keep the object the arm is already handling when the choice still gives it at least this
# share of the winner's probability: several objects can satisfy one request, and choice
# mass concentrates on one of them, so a low-but-real share means "also valid", not "wrong".
_KEEP_SHARE = 0.1
# A confident "nothing on the table matches" means the inventory lacks what the user means.
_NONE_CONFIDENT = 0.5
# "X first" scores 0.67-0.92 on the before-held question, "also X" 0.26-0.55 (26/26 on the
# development phrasings, 20/22 held out). The misses are "X last" (0.61-0.65): read as first.
_BEFORE_HELD = 0.6
# One object across two looks (it may have been moved or be named differently): the same object
# scored 0.81-0.99 in 13 cases, a different one standing in its place at most 0.44 in 5 (dev +
# held-out, 24/24, 2026-11-05). A wrong match puts the wrong object into the destination; a
# missed one only leaves a failed object as it was, so the bar sits nearer the matches.
_SAME_OBJECT = 0.7


@dataclass(frozen=True)
class FirstTarget:
    """What the arm should head for right now."""

    kind: Literal["keep", "go", "none"]
    target: str | None = None
    none_probability: float = 0.0


class Decider:
    """Stateless decision rules over a :class:`JevClient`."""

    def __init__(self, jev: JevClient, *, destination_text: str = "box") -> None:
        self._jev = jev
        self.destination_text = destination_text

    def classify(self, message: str) -> Op:
        """The operation the latest message performs (no history: it measured better)."""
        criteria = {k: v.format(dest=self.destination_text) for k, v in OP_CRITERIA.items()}
        dest = self.destination_text
        state = f"A user is talking to a robot that is putting objects into a {dest}. The user says: {message}"
        op, _ = self._jev.choice(state, "What does the user's message do?", criteria)
        return op  # type: ignore[return-value]  # JevClient guarantees one of the criteria keys

    def first_target(self, scene: Sequence[SceneObject], current: str | None, message: str, op: str) -> FirstTarget:
        """Which object to head for after a replace/add message (keep the current one when still valid)."""
        if not scene:
            return FirstTarget("none", None, 1.0)
        verb = _VERB["add" if op == "add" else "replace"].format(dest=self.destination_text)
        # The kind first, the camera's colour after it: "the purple roll of tape" read as another
        # object than the user's "black tape"; colour stays to tell two of a kind apart.
        criteria = {item.id: f"the {_kind_then_colour(item)}, {item.position}" for item in scene}
        criteria["all"] = "all of the objects on the table"
        criteria["none"] = (
            "nothing on the table is the kind of object the user names (the colours listed are a camera's "
            "description and often differ from what a person calls them; colour only tells apart objects of one kind)"
        )
        best, p = self._jev.choice(
            self._state(scene, current, message), f"Which object does the user say they {verb}?", criteria
        )
        if best == "none":
            return FirstTarget("none", None, p.get("none", 1.0))
        ids = {item.id for item in scene}
        if best == "all":
            # "All" also wins for a kind with several members ("先把笔…" with two pens: all 0.89,
            # pens 0.06/0.03, the banana in hand 0.002), so it does not mean "keep" by itself:
            # the object in hand must hold its share against the likeliest object, as for any choice.
            best = max((k for k in p if k in ids), key=lambda k: p[k])
        if current in ids and p.get(current, 0.0) >= _KEEP_SHARE * p.get(best, 1.0):
            return FirstTarget("keep", current)
        return FirstTarget("go", best)

    @staticmethod
    def none_is_confident(first: FirstTarget) -> bool:
        return first.kind == "none" and first.none_probability >= _NONE_CONFIDENT

    def before_held(self, scene: Sequence[SceneObject], held: str, target: str, message: str) -> bool:
        """With ``held`` in the gripper: does the message want ``target`` in the destination before it?

        Separates "X first" (put the held object back and fetch X) from "also X" (place the
        held one, then X). Speech-recognition errors on "first" (先 heard as 仙/现/鲜) still
        score as first; a three-way when-choice got those wrong.
        """
        names = {item.id: item.description for item in scene}
        if held not in names or target not in names:
            return False
        p = self._jev.noul(
            self._state(scene, held, message),
            f"Does the user want the {names[target]} ({target}) put into the {self.destination_text} "
            f"before the {names[held]} ({held}) the robot is handling?",
        )
        return p >= _BEFORE_HELD

    def drops_current(self, scene: Sequence[SceneObject], current: str, message: str) -> bool:
        """After a remove message: is the object being handled among those no longer wanted?"""
        return self.drops(scene, current, message, handling=current)

    def drops(self, scene: Sequence[SceneObject], obj_id: str, message: str, *, handling: str | None) -> bool:
        """After a remove message: is ``obj_id`` among the objects no longer wanted?"""
        obj = next((item for item in scene if item.id == obj_id), None)
        if obj is None:
            return False
        verb = _VERB["remove"].format(dest=self.destination_text).replace("want", "wants")
        p = self._jev.noul(
            self._state(scene, handling, message),
            f"Does the {obj.description} ({obj.id}) fit the description of what the user {verb}?",
        )
        return p >= 0.5

    def same_object(self, scene: Sequence[SceneObject], earlier: SceneObject) -> str | None:
        """Which of ``scene`` (a new look) is ``earlier``, an object of the look before; None when none is.

        It may have been moved, or taken away, and the new look names objects anew.
        """
        if not scene:
            return None
        lines = "\n".join(f"{item.id}: {item.description}, {item.position}" for item in scene)
        state = (
            f"Objects on the table now:\n{lines}\n"
            f"Earlier there was a {earlier.description} ({earlier.position} in the camera image). "
            "Someone may have moved it, or taken it away, since then."
        )
        criteria = {item.id: f"the {item.description}, {item.position}" for item in scene}
        criteria["none"] = f"it is no longer on the table: none of these objects is that {earlier.description}"
        best, p = self._jev.choice(
            state, f"Which object on the table now is that same {earlier.description}?", criteria
        )
        return None if best == "none" or p.get(best, 0.0) < _SAME_OBJECT else best

    def containers(self, scene: Sequence[SceneObject]) -> set[str]:
        """Objects other objects could be put into — the only eligible destinations.

        Asked per object at perception time (off the critical path). Without this gate a
        "where" question can land on any object a message's words resemble ("only the
        white things" picked a white charger as the destination on the real bench).
        """
        lines = "\n".join(f"{item.id}: {item.description}, {item.position}" for item in scene)
        state = f"Objects on the table:\n{lines}"
        containers = set()
        for item in scene:
            question = f"Could other objects on the table be put into the {item.description} ({item.id})?"
            if self._jev.noul(state, question) >= 0.5:
                containers.add(item.id)
        return containers

    def destination(self, scene: Sequence[SceneObject], containers: set[str]) -> str | None:
        """The perception-time guess of the container, among ``containers`` that can hold something."""
        eligible = [item for item in scene if item.id in containers and can_hold(item, scene, containers)]
        if len(eligible) <= 1:
            return eligible[0].id if eligible else None
        criteria = {item.id: f"the {item.description}, {item.position}" for item in eligible}
        lines = "\n".join(f"{item.id}: {item.description}, {item.position}" for item in scene)
        best, _ = self._jev.choice(
            f"Objects on the table:\n{lines}",
            "Which of these containers would the other objects on the table most likely be put into?",
            criteria,
        )
        return best

    def destination_for(self, scene: Sequence[SceneObject], containers: set[str], message: str) -> str | None:
        """The container the user names, or ``None`` when the message does not say (or there is no choice)."""
        eligible = [item for item in scene if item.id in containers and can_hold(item, scene, containers)]
        if len(eligible) <= 1:
            return None
        criteria = {item.id: f"the {item.description}, {item.position}" for item in eligible}
        criteria["unspecified"] = "the user does not say where to put them"
        best, _ = self._jev.choice(
            self._state(scene, None, message), "Where does the user want the objects put?", criteria
        )
        return None if best == "unspecified" else best

    def robot_parts(self, scene: Sequence[SceneObject]) -> set[str]:
        """Inventory entries that are the robot itself (a wrist camera sees its own fingers)."""
        lines = "\n".join(f"{item.id}: {item.description}, {item.position}" for item in scene)
        state = f"A robot arm's wrist camera looks down at a table. It reported these objects:\n{lines}"
        parts = set()
        for item in scene:
            question = (
                f"Is the {item.description} ({item.id}) a part of the robot itself, such as its "
                "gripper fingers, arm or camera, rather than an object on the table?"
            )
            if self._jev.noul(state, question) >= 0.5:
                parts.add(item.id)
        return parts

    @staticmethod
    def _state(scene: Sequence[SceneObject], current: str | None, message: str) -> str:
        lines = "\n".join(f"{item.id}: {item.description}, {item.position}" for item in scene)
        handling = next((f"{item.id} ({item.description})" for item in scene if item.id == current), "nothing")
        return f"Objects on the table:\n{lines}\nThe robot is handling: {handling}\nThe user says: {message}"


def can_hold(container: SceneObject, scene: Sequence[SceneObject], containers: set[str]) -> bool:
    """Whether ``container`` could take in any other object on the table, by the sizes measured.

    A thing judged a container by its name is one only if something fits in it: a pink charger the
    wrist camera named "pink box", 56 x 27 mm seen whole, cannot take a 155 mm banana (bench
    2026-11-12: the arm carried one to it). An object fits lying flat if its short side fits the
    container's long side and its long side the container's diagonal. A container seen only in part
    (or not measured) is not judged: its size is unknown.
    """
    if container.cut_edges or container.extent_mm is None:
        return True
    long_c, short_c = sorted((float(v) for v in container.extent_mm[:2]), reverse=True)
    diagonal = math.hypot(long_c, short_c)
    sizes = [
        sorted((float(v) for v in item.extent_mm[:2]), reverse=True)
        for item in scene
        if item.id not in containers and item.id != container.id and item.extent_mm is not None
    ]
    return not sizes or any(long_o <= diagonal and short_o <= long_c for long_o, short_o in sizes)


def _kind_then_colour(obj: SceneObject) -> str:
    """``obj`` named by its kind, the colour the camera saw after it ("roll of tape (purple)")."""
    name, colour = obj.name, obj.color
    if colour and name.lower().startswith(colour.lower()):
        prefix_length = len(colour)
        name = name[prefix_length:].strip()
    return f"{name} ({colour})" if colour else name
