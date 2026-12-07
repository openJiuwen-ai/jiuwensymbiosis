# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Lexical recall must shorten a large skill library before Tier 1 sees it."""

from __future__ import annotations

import sys
from typing import Any

from jiuwensymbiosis.agent.fast import planner
from jiuwensymbiosis.agent.fast.recall import (
    CAPABILITY_GATE_EMPTY,
    LIBRARY_EMPTY,
    RECALL_EMPTY,
    score_skill,
    select_skills,
)
from jiuwensymbiosis.cli import skills_main


def _skill(name: str, description: str, **extra: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": name,
        "description": description,
        "capabilities": ["grasp.parallel"],
        "requires": ["payload.clear"],
        "provides": ["payload.held"],
        "markdown": f"# {name}\n\n{description}\n",
    }
    record.update(extra)
    return record


def _plan(monkeypatch, skills: list[dict[str, Any]], **overrides: Any) -> tuple[Any, dict[str, Any]]:
    """Drive ``plan_task`` with the model replaced by a recorder."""
    captured: dict[str, Any] = {}

    def fake_compile(query: str, *, skills_md: list[dict[str, Any]], **kwargs: Any) -> list[dict[str, str]]:
        captured["compiled"] = [skill["name"] for skill in skills_md]
        captured["query"] = query
        return [{"op": "grip"}]

    def fake_compose(query: str, *, reason: str, **kwargs: Any) -> list[dict[str, str]]:
        captured["composed_reason"] = reason
        captured["composed_query"] = query
        return [{"op": "grip"}]

    monkeypatch.setattr(planner, "compile_sequence", fake_compile)
    monkeypatch.setattr(planner, "compose_actions", fake_compose)
    kwargs: dict[str, Any] = {
        "query": "grasp the red crate",
        "skills_md": skills,
        "action_index": {"grip": object()},
        "allowed_ops": set(),
        "api_base": "http://offline.invalid",
        "model_name": "mock",
        "api_capabilities": ["grasp.parallel"],
    }
    kwargs.update(overrides)
    return planner.plan_task(**kwargs), captured


def test_similar_skills_rank_ahead_of_unrelated_ones():
    skills = [
        _skill("speech_weather", "speak tomorrow's forecast"),
        _skill("grasp_red_crate", "grasp a red crate with the gripper"),
        _skill("calibrate_board", "collect hand-eye samples from a board"),
    ]
    ranked = [skill["name"] for skill in select_skills("grasp the red crate", skills, k=3, min_score=0)]
    assert ranked[0] == "grasp_red_crate"
    assert ranked.index("grasp_red_crate") < ranked.index("speech_weather")
    assert score_skill("grasp_red_crate", skills[1]) > score_skill("grasp_red_crate", skills[0])


def test_exact_name_outranks_a_description_mention():
    exact = _skill("transport", "carry a payload to a new pose")
    mention = _skill("visual_place", "after transport, set the payload down")
    ranked = select_skills("transport", [mention, exact], k=2)
    assert [skill["name"] for skill in ranked][0] == "transport"
    assert score_skill("please transport the crate", exact) > score_skill("please transport the crate", mention)


def test_small_library_is_not_truncated(monkeypatch):
    skills = [
        _skill("grasp_red_crate", "grasp a red crate"),
        _skill("speech_weather", "speak the forecast"),
        _skill("calibrate_board", "collect calibration samples"),
    ]
    result, captured = _plan(monkeypatch, skills, recall_k=8)
    assert result.tier == "skill"
    assert captured["compiled"] == [skill["name"] for skill in skills]
    assert result.skills == tuple(skill["name"] for skill in skills)


def test_large_library_returns_only_the_top_k_including_the_hit(monkeypatch):
    hit = _skill("grasp_red_crate", "grasp a red crate")
    others = [_skill(f"calibrate_board_{index}", f"collect samples from board {index}") for index in range(11)]
    skills = others + [hit]
    ranked = select_skills("grasp the red crate", skills, k=3)
    assert len(ranked) <= 3
    assert ranked[0]["name"] == "grasp_red_crate"
    result, captured = _plan(monkeypatch, skills, recall_k=3)
    assert result.tier == "skill"
    assert captured["compiled"][0] == "grasp_red_crate"
    assert len(captured["compiled"]) <= 3
    assert "calibrate_board_10" not in captured["compiled"]
    assert len(skills) > len(captured["compiled"])


def test_recall_off_keeps_the_whole_library(monkeypatch):
    skills = [_skill(f"calibrate_board_{index}", f"board {index}") for index in range(10)]
    _result, captured = _plan(monkeypatch, skills, query="grasp the red crate", recall=False, recall_k=2)
    assert captured["compiled"] == [skill["name"] for skill in skills]


def test_empty_library_and_empty_recall_use_different_reasons(monkeypatch):
    empty, captured_empty = _plan(monkeypatch, [])
    assert empty.tier == "action"
    assert empty.reason == LIBRARY_EMPTY
    assert captured_empty["composed_reason"] == LIBRARY_EMPTY
    assert "compiled" not in captured_empty

    gated_skill = [_skill("needs_suction", "activate suction on a flat face", capabilities=["grasp.suction"])]
    gated, captured_gated = _plan(monkeypatch, gated_skill)
    assert gated.reason == CAPABILITY_GATE_EMPTY
    assert captured_gated["composed_reason"] == CAPABILITY_GATE_EMPTY
    assert "compiled" not in captured_gated

    missed = [_skill(f"calibrate_board_{index}", f"collect samples {index}") for index in range(10)]
    missed_plan, captured_miss = _plan(
        monkeypatch,
        missed,
        query="zzzz_quantum_flux",
        recall_k=2,
        recall_min_score=0.5,
    )
    assert missed_plan.reason == RECALL_EMPTY
    assert captured_miss["composed_reason"] == RECALL_EMPTY
    assert missed_plan.reason != LIBRARY_EMPTY
    assert "compiled" not in captured_miss


def test_tier1_receives_the_shortlist_not_the_catalogue(monkeypatch):
    hit = _skill("grasp_red_crate", "grasp a red crate")
    noise = [_skill(f"speech_topic_{index}", f"say phrase {index} aloud") for index in range(9)]
    result, captured = _plan(monkeypatch, [hit, *noise], recall_k=2)
    assert result.tier == "skill"
    assert result.skills == tuple(captured["compiled"])
    assert "grasp_red_crate" in result.skills
    assert len(result.skills) <= 2
    assert "speech_topic_8" not in result.skills


def test_skills_cli_recall_prints_name_and_score(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["jiuwensymbiosis-skills", "--recall", "visual_pick", "--recall-k", "2"])
    assert skills_main() == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line and not line.startswith("#")]
    assert lines
    assert lines[0].startswith("visual_pick\t")
    assert len(lines) <= 2
