# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Reviewer.full_set: reading the cloud's reply."""

from __future__ import annotations

import pytest

from jiuwensymbiosis.agent.live import SceneObject
from jiuwensymbiosis.agent.live.review import Reviewer
from jiuwensymbiosis.errors import InferenceServiceError

CANDIDATES = [SceneObject("o2", "charger adapter", "white", "center"), SceneObject("o3", "pen", "red", "right")]


class Scripted:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, prompt: str, *, image_uri: str | None = None, max_tokens: int = 600) -> str:
        self.prompts.append(prompt)
        return self.reply


def _review(reply: str):
    return Reviewer(Scripted(reply)).full_set(CANDIDATES, "o3", ["o3"], "仙剑充电器")


def test_the_answer_is_the_last_array_after_any_reasoning():
    reply = 'The plan is ["o3"]; "仙剑" is likely "先捡" (pick up first), so the pen stays.\n\n["o2", "o3"]'
    assert _review(reply) == (["o2", "o3"], False)  # an array alone carries no order


def test_ids_not_offered_are_dropped_and_repeats_collapsed():
    assert _review('["o3", "o9", "o3"]').ids == ["o3"]


@pytest.mark.parametrize("reply", ["The charger, I think.", '["o2", 3]', "[o2]"])
def test_a_reply_without_an_array_of_ids_is_a_protocol_error(reply):
    with pytest.raises(InferenceServiceError):
        _review(reply)


def test_planned_objects_are_named_for_the_model():
    model = Scripted("[]")
    Reviewer(model).full_set(CANDIDATES, "o3", ["o3"], "先放充电器")
    assert "o3 (red pen)" in model.prompts[0].split("planned", 1)[1]


def test_the_users_order_comes_from_the_last_answer_object():
    reply = 'Planned: {"ids": ["o3"]}. "先捡充电器" means the charger first.\n{"ids": ["o2", "o3"], "ordered": true}'
    assert _review(reply) == (["o2", "o3"], True)
    assert _review('{"ids": ["o3", "o2"], "ordered": false}') == (["o3", "o2"], False)


def test_the_model_is_told_the_colours_are_a_cameras_and_only_tell_apart_objects_of_a_kind():
    # 2026-12-02: a black tape the camera described as purple was left out of "把黑色胶带放进盒子".
    model = Scripted("[]")
    Reviewer(model).full_set(CANDIDATES, None, [], "把黑色胶带放进盒子")
    assert "camera's automatic description" in model.prompts[0]
    assert "use colour only to tell apart objects of the kind the user names" in model.prompts[0]
