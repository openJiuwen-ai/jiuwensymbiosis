# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Background work on the cloud model: the full target set, the scene inventory, short replies.

None of these is on the critical path: the arm is already moving toward the first target
when the full set arrives (~0.8 s), and the inventory is taken before a task starts or
after it ends. Results are restricted to the ids the caller offered.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np

from jiuwensymbiosis.agent.live.belief import SceneObject
from jiuwensymbiosis.agent.live.cloud import CloudModel, jpeg_data_uri
from jiuwensymbiosis.errors import InferenceServiceError
from jiuwensymbiosis.perception.inventory import INVENTORY_PROMPT, RegionHint, parse_inventory
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["FullSet", "Reviewer"]


class FullSet(NamedTuple):
    """The cloud's target set; ``ids`` follow the user's order when ``ordered``."""

    ids: list[str]
    ordered: bool


class Reviewer:
    """Prompts and parsing for the cloud model's background answers."""

    def __init__(self, model: CloudModel, *, destination_text: str = "box") -> None:
        self._model = model
        self.destination_text = destination_text

    def full_set(
        self,
        candidates: Sequence[SceneObject],
        current: str | None,
        planned: Sequence[str],
        message: str,
    ) -> FullSet:
        """Every candidate id that should end up in the destination after ``message``, in the user's order.

        Measured against the previous prompt (the earlier live-dialog bench runs): mid-task changes
        28→34/34 (it read "X first" as "only X"), speech-recognition errors 4→12/12, first
        messages 70/74 (was 69). The reply may reason before its answer — forbidding that
        (JSON mode) cost accuracy — so the last JSON object is the answer. ``ordered`` says the
        user gave an order ("先把笔…" with two pens: both pens, then the rest): 18/18 such
        messages and 0/102 others were flagged, and the object named first led 15/15.
        """
        lines = "\n".join(f"{item.id}: {item.description}, {item.position}" for item in candidates)
        names = {item.id: item.description for item in candidates}
        handling = next((f"{item.id} ({item.description})" for item in candidates if item.id == current), "nothing")
        plan = ", ".join(f"{i} ({names.get(i, i)})" for i in sorted(planned)) or "none"
        dest = self.destination_text
        prompt = (
            f"A robot arm is putting objects from a table into a {dest}.\n"
            f"Objects on the table:\n{lines}\n"
            f"The robot is currently handling: {handling}.\n"
            f"Already planned for the {dest}, not placed yet: {plan}.\n"
            f"The user now says: {message}\n\n"
            "The message comes from speech recognition and may contain misrecognised words (such as "
            "homophones); read it as what the user most likely said, given the objects on the table. "
            f"Which objects should end up in the {dest} after this message? A message may replace the request, "
            "add objects, remove objects, or only say which object to do first. Objects already planned stay "
            "unless the message replaces the request or excludes them; asking for an object first keeps the "
            "others. The names and colours of the objects come from a camera's automatic description and often "
            "differ from what a person calls them (a dark object described as purple or black, a white one as grey, "
            "a box as brown, beige or pink): match by what an object is, and use colour only to tell apart objects "
            "of the kind the user names. If nothing on the table can be what the user names, leave it out. "
            "If the user says which objects to handle first or last, list the ids in that order. "
            "End your answer with a JSON object: "
            '{"ids": [ids in order], "ordered": true if the user said which objects come first or last, else false}.'
        )
        answer = _last_answer(self._model.complete(prompt, max_tokens=500))
        if answer is None:
            raise InferenceServiceError("review reply has no ids", code="inference_protocol_error", service="cloud")
        offered = {item.id for item in candidates}
        return FullSet([i for i in dict.fromkeys(answer.ids) if i in offered], answer.ordered)

    def inventory(self, rgb: np.ndarray) -> list[RegionHint]:
        """Name every object in ``rgb`` with a box in that frame's pixels."""
        height, width = rgb.shape[:2]
        text = self._model.complete(INVENTORY_PROMPT, image_uri=jpeg_data_uri(rgb), max_tokens=1200)
        try:
            return parse_inventory(text, width, height)
        except ValueError as exc:
            raise InferenceServiceError(
                f"inventory reply unusable: {exc}", code="inference_protocol_error", service="cloud"
            ) from exc

    def answer(self, scene: Sequence[SceneObject], status: str, message: str) -> str:
        """A short spoken-style reply to a question that does not change the task."""
        lines = "\n".join(f"{item.id}: {item.description}, {item.position}" for item in scene)
        prompt = (
            "You are a robot arm talking with the person beside you. Objects on the table:\n"
            f"{lines}\nWhat you are doing: {status}\nThe person says: {message}\n"
            "Reply in the person's language in one or two short sentences."
        )
        return self._model.complete(prompt, max_tokens=150).strip()


def _last_answer(text: str) -> FullSet | None:
    """The last ``{"ids": [...], "ordered": ...}`` in ``text``; else its last array of ids, as unordered."""
    for value in _json_spans(r"\{[^{}]*\}", text):
        ids = value.get("ids") if isinstance(value, dict) else None
        if isinstance(ids, list) and all(isinstance(v, str) for v in ids):
            return FullSet(ids, value.get("ordered") is True)
    ids = _last_id_array(text)
    return None if ids is None else FullSet(ids, False)


def _last_id_array(text: str) -> list[str] | None:
    """The last JSON array of strings in ``text`` (a reply may reason, and quote arrays, before it)."""
    for value in _json_spans(r"\[[^\[\]]*\]", text):
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return value
    return None


def _json_spans(pattern: str, text: str) -> Iterator[Any]:
    """The spans of ``text`` matching ``pattern`` that parse as JSON, last first (prose may hold others)."""
    for match in reversed(re.findall(pattern, text)):
        try:
            yield json.loads(match)
        except ValueError:
            logger.debug("[live] review reply span is not JSON: %.80s", match)
