# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Lexical recall must shorten a large skill library before Tier 1 sees it."""

from __future__ import annotations

import json
import sys
from typing import Any

import pytest

from jiuwensymbiosis.agent.fast import planner
from jiuwensymbiosis.agent.fast.planner import (
    CAPABILITY_GATE_EMPTY,
    LIBRARY_EMPTY,
    RECALL_EMPTY,
)
from jiuwensymbiosis.agent.fast.recall import (
    DEFAULT_MIN_SCORE,
    DEFAULT_RECALL_K,
    RecallPolicy,
    rank_skills,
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


def _names(ranked: list[tuple[dict[str, Any], float]]) -> list[str]:
    return [skill["name"] for skill, _score in ranked]


def test_similar_skills_rank_ahead_of_unrelated_ones():
    skills = [
        _skill("speech_weather", "speak tomorrow's forecast"),
        _skill("grasp_red_crate", "grasp a red crate with the gripper"),
        _skill("calibrate_board", "collect hand-eye samples from a board"),
    ]
    ranked = rank_skills(
        "grasp the red crate", skills, policy=RecallPolicy(k=3, min_score=0)
    )
    names = _names(ranked)
    assert names[0] == "grasp_red_crate"
    assert names.index("grasp_red_crate") < names.index("speech_weather")
    hit = next(score for skill, score in ranked if skill["name"] == "grasp_red_crate")
    miss = next(score for skill, score in ranked if skill["name"] == "speech_weather")
    assert hit > miss


def test_exact_name_outranks_a_description_mention():
    exact = _skill("transport", "carry a payload to a new pose")
    mention = _skill("visual_place", "after transport, set the payload down")
    ranked = rank_skills("transport", [mention, exact], policy=RecallPolicy(k=2))
    assert _names(ranked)[0] == "transport"
    again = rank_skills(
        "please transport the crate",
        [mention, exact],
        policy=RecallPolicy(k=2, min_score=0),
    )
    assert again[0][0]["name"] == "transport"
    assert again[0][1] > again[1][1]


def test_small_library_is_not_truncated(monkeypatch):
    skills = [
        _skill("grasp_red_crate", "grasp a red crate"),
        _skill("speech_weather", "speak the forecast"),
        _skill("calibrate_board", "collect calibration samples"),
    ]
    result, captured = _plan(monkeypatch, skills, recall=RecallPolicy(k=8))
    assert result.tier == "skill"
    assert captured["compiled"] == [skill["name"] for skill in skills]
    assert result.skills == tuple(skill["name"] for skill in skills)


def test_large_library_returns_only_the_top_k_including_the_hit(monkeypatch):
    hit = _skill("grasp_red_crate", "grasp a red crate")
    others = [_skill(f"calibrate_board_{index}", f"collect samples from board {index}") for index in range(11)]
    skills = others + [hit]
    ranked = rank_skills("grasp the red crate", skills, policy=RecallPolicy(k=3))
    assert len(ranked) <= 3
    assert ranked[0][0]["name"] == "grasp_red_crate"
    result, captured = _plan(monkeypatch, skills, recall=RecallPolicy(k=3))
    assert result.tier == "skill"
    assert captured["compiled"][0] == "grasp_red_crate"
    assert len(captured["compiled"]) <= 3
    assert "calibrate_board_10" not in captured["compiled"]
    assert len(skills) > len(captured["compiled"])


def test_recall_off_keeps_the_whole_library(monkeypatch):
    skills = [_skill(f"calibrate_board_{index}", f"board {index}") for index in range(10)]
    _result, captured = _plan(
        monkeypatch,
        skills,
        query="grasp the red crate",
        recall=RecallPolicy(enabled=False, k=2),
    )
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
        recall=RecallPolicy(k=2, min_score=0.5),
    )
    assert missed_plan.reason == RECALL_EMPTY
    assert captured_miss["composed_reason"] == RECALL_EMPTY
    assert missed_plan.reason != LIBRARY_EMPTY
    assert "compiled" not in captured_miss


def test_tier1_receives_the_shortlist_not_the_catalogue(monkeypatch):
    hit = _skill("grasp_red_crate", "grasp a red crate")
    noise = [_skill(f"speech_topic_{index}", f"say phrase {index} aloud") for index in range(9)]
    result, captured = _plan(monkeypatch, [hit, *noise], recall=RecallPolicy(k=2))
    assert result.tier == "skill"
    assert result.skills == tuple(captured["compiled"])
    assert "grasp_red_crate" in result.skills
    assert len(result.skills) <= 2
    assert "speech_topic_8" not in result.skills


def test_default_floor_drops_zero_overlap_and_keeps_the_hit():
    skills = [
        _skill(
            "speech_weather",
            "speak tomorrow's forecast",
            capabilities=["speech.tts"],
            requires=["speech.ready"],
            provides=["speech.spoken"],
        ),
        _skill("grasp_red_crate", "grasp a red crate with the gripper"),
    ]
    ranked = rank_skills("grasp the red crate", skills, policy=RecallPolicy())
    names = _names(ranked)
    assert "grasp_red_crate" in names
    assert "speech_weather" not in names
    assert ranked[0][1] >= DEFAULT_MIN_SCORE


def test_k_larger_than_the_library_returns_every_skill_above_the_floor():
    skills = [
        _skill("speech_weather", "speak tomorrow's forecast"),
        _skill("grasp_red_crate", "grasp a red crate with the gripper"),
    ]
    ranked = rank_skills(
        "grasp the red crate", skills, policy=RecallPolicy(k=10, min_score=0)
    )
    assert _names(ranked) == ["grasp_red_crate", "speech_weather"]


def test_ties_keep_input_order():
    first = _skill("alpha_board", "grasp a red crate")
    second = _skill("beta_board", "grasp a red crate")
    ranked = rank_skills(
        "grasp a red crate", [first, second], policy=RecallPolicy(k=2, min_score=0)
    )
    assert _names(ranked) == ["alpha_board", "beta_board"]
    assert ranked[0][1] == ranked[1][1]


def test_library_the_same_size_as_k_is_passed_through(monkeypatch):
    skills = [
        _skill("grasp_red_crate", "grasp a red crate"),
        _skill("speech_weather", "speak the forecast"),
        _skill("calibrate_board", "collect calibration samples"),
    ]
    result, captured = _plan(
        monkeypatch,
        skills,
        query="zzzz_quantum_flux",
        recall=RecallPolicy(k=3, min_score=0.5),
    )
    assert result.tier == "skill"
    assert result.reason != RECALL_EMPTY
    assert captured["compiled"] == [skill["name"] for skill in skills]


def test_post_gate_library_no_larger_than_k_is_kept_whole(monkeypatch):
    skills = [
        _skill("speech_weather", "speak the forecast", capabilities=["grasp.parallel"]),
        _skill("needs_suction", "activate suction on a flat face", capabilities=["grasp.suction"]),
        _skill("needs_base", "drive the base to a waypoint", capabilities=["motion.base"]),
    ]
    result, captured = _plan(
        monkeypatch,
        skills,
        query="zzzz_quantum_flux",
        api_capabilities=["grasp.parallel"],
        recall=RecallPolicy(k=2, min_score=0.5),
    )
    assert result.tier == "skill"
    assert captured["compiled"] == ["speech_weather"]
    assert result.reason != RECALL_EMPTY


def test_chinese_builtin_descriptions_still_recall():
    from jiuwensymbiosis.agent.fast.registry import DEFAULT_REGISTRY

    skills = DEFAULT_REGISTRY.skills_markdown()
    ranked_short = rank_skills("把红色苹果抓起来", skills, policy=RecallPolicy())
    assert ranked_short[0][0]["name"] == "visual_pick"
    assert DEFAULT_MIN_SCORE <= ranked_short[0][1] < 40

    rewrite = rank_skills("帮我夹住那个红苹果，从桌面拿起来悬在空中", skills, policy=RecallPolicy())
    assert rewrite[0][0]["name"] == "visual_pick"
    assert DEFAULT_MIN_SCORE <= rewrite[0][1] < 40

    long_task = "请把桌上那个红色的苹果抓起来，提到空中悬着，先不要放下"
    ranked_long = rank_skills(long_task, skills, policy=RecallPolicy())
    by_name = {skill["name"]: score for skill, score in ranked_long}
    assert "visual_pick" in by_name
    assert DEFAULT_MIN_SCORE <= by_name["visual_pick"] < 40


def test_longer_chinese_query_does_not_lower_the_score():
    from jiuwensymbiosis.agent.fast.registry import DEFAULT_REGISTRY

    skills = DEFAULT_REGISTRY.skills_markdown()
    short = "把红色苹果抓起来"
    longer = short + "，然后再把红色苹果抓起来，保持悬空不要放下"
    policy = RecallPolicy(k=len(skills), min_score=0)

    def score_of(query: str) -> float:
        ranked = rank_skills(query, skills, policy=policy)
        return next(score for skill, score in ranked if skill["name"] == "visual_pick")

    short_score = score_of(short)
    long_score = score_of(longer)
    assert long_score + 1e-12 >= short_score
    assert long_score >= DEFAULT_MIN_SCORE
    assert short_score < 40


def test_replan_query_does_not_change_the_shortlist(monkeypatch):
    original = "把红色苹果抓起来"
    decorated = f"{original}\n\n（执行中断：前置条件不再成立。请依据【当前状态】重新规划剩余动作。）"
    hit = _skill("visual_pick", "视觉引导抓取红色苹果，把目标抓起来悬于空中")
    trap = _skill("replan_trap", "执行中断后依据当前状态重新规划剩余动作，前置条件不再成立")
    noise = [_skill(f"noise_{index}", f"alpha beta gamma sample {index}") for index in range(8)]
    skills = [hit, trap, *noise]
    policy = RecallPolicy(k=1, min_score=0)
    direct = _names(rank_skills(decorated, skills, policy=policy))
    assert direct[0] == "replan_trap"

    first, captured_first = _plan(monkeypatch, skills, query=original, recall=policy)
    second, captured_second = _plan(
        monkeypatch,
        skills,
        query=decorated,
        recall=policy,
        recall_query=original,
    )
    assert first.tier == "skill"
    assert captured_first["compiled"] == captured_second["compiled"]
    assert captured_first["compiled"][0] == "visual_pick"
    assert captured_first["query"] == original
    assert captured_second["query"] == decorated
    assert len(captured_first["compiled"]) <= 1


def test_skills_cli_recall_prints_name_and_score(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["jiuwensymbiosis-skills", "--recall", "visual_pick", "--recall-k", "2"])
    assert skills_main() == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line and not line.startswith("#")]
    assert lines
    assert lines[0].startswith("visual_pick\t")
    assert len(lines) <= 2


def test_skills_cli_recall_json_shape(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["jiuwensymbiosis-skills", "--recall", "visual_pick", "--json"])
    assert skills_main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list) and payload
    assert set(payload[0]) == {"name", "score", "description"}
    assert payload[0]["name"] == "visual_pick"
    assert isinstance(payload[0]["score"], (int, float))


def test_skills_cli_recall_json_may_be_empty(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["jiuwensymbiosis-skills", "--recall", "zzzz_quantum_flux", "--json"])
    assert skills_main() == 0
    assert json.loads(capsys.readouterr().out) == []


def test_skills_cli_without_config_ranks_the_whole_registry(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["jiuwensymbiosis-skills", "--recall", "transport", "--json"])
    assert skills_main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["name"] == "transport"


def test_skills_cli_config_applies_the_capability_gate(monkeypatch, tmp_path, capsys):
    cfg = tmp_path / "robot.yaml"
    cfg.write_text(
        "agent:\n  execution:\n    fastagent:\n      recall:\n        min_score: 0\n",
        encoding="utf-8",
    )

    class _Api:
        capabilities = ["grasp.parallel", "vision.detection"]

    class _Session:
        api = _Api()

    monkeypatch.setattr("jiuwensymbiosis.introspect.build_session", lambda _path: _Session())
    monkeypatch.setattr(
        sys,
        "argv",
        ["jiuwensymbiosis-skills", "--recall", "transport", "--config", str(cfg), "--json"],
    )
    assert skills_main() == 0
    names = [row["name"] for row in json.loads(capsys.readouterr().out)]
    assert "transport" not in names
    assert "visual_pick" in names


def test_skills_cli_still_prints_when_config_disables_the_planner_cut(monkeypatch, tmp_path, capsys):
    cfg = tmp_path / "off.yaml"
    cfg.write_text(
        "agent:\n  execution:\n    fastagent:\n      recall:\n"
        "        enabled: false\n        k: 1\n        min_score: 0\n",
        encoding="utf-8",
    )

    class _Api:
        capabilities: list[str] = []

    class _Session:
        api = _Api()

    monkeypatch.setattr("jiuwensymbiosis.introspect.build_session", lambda _path: _Session())
    monkeypatch.setattr(
        sys,
        "argv",
        ["jiuwensymbiosis-skills", "--recall", "transport", "--config", str(cfg), "--json"],
    )
    assert skills_main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    assert payload[0]["name"] == "transport"


def test_invalid_recall_settings_fail_at_load():
    from jiuwensymbiosis.agent.config import RobotAgentConfig

    for data in (
        {"execution": {"fastagent": {"recall": {"k": 0}}}},
        {"execution": {"fastagent": {"recall": {"k": -3}}}},
        {"execution": {"fastagent": {"recall": {"k": True}}}},
        {"execution": {"fastagent": {"recall": {"min_score": -0.1}}}},
        {"execution": {"fastagent": {"recall": {"min_score": float("nan")}}}},
        {"execution": {"fastagent": {"recall": {"enabled": "true"}}}},
    ):
        with pytest.raises((TypeError, ValueError)):
            RobotAgentConfig.from_dict(data)
    with pytest.raises(ValueError, match="recall.k"):
        RobotAgentConfig.from_dict({"execution": {"fastagent": {"recall": {"k": 0}}}})
    with pytest.raises(ValueError, match="recall.k"):
        RecallPolicy(k=0)

    loaded = RobotAgentConfig.from_dict({"execution": {"fastagent": {"recall": {"k": 1}}}})
    assert loaded.execution.fastagent.recall.k == 1
    assert loaded.execution.fastagent.recall.enabled is True
    defaults = RobotAgentConfig().execution.fastagent.recall
    assert defaults.k == DEFAULT_RECALL_K
    assert defaults.min_score == DEFAULT_MIN_SCORE


def test_cli_rejects_non_positive_recall_k(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["jiuwensymbiosis-skills", "--recall-k", "0"])
    with pytest.raises(SystemExit) as exc:
        skills_main()
    assert exc.value.code == 2


def test_cli_rejects_invalid_config_recall_before_building_a_session(monkeypatch, tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(
        "agent:\n  execution:\n    fastagent:\n      recall:\n        k: 0\n",
        encoding="utf-8",
    )

    def _boom(_path: str) -> None:
        raise AssertionError("session built before recall settings were validated")

    monkeypatch.setattr("jiuwensymbiosis.introspect.build_session", _boom)
    monkeypatch.setattr(
        sys,
        "argv",
        ["jiuwensymbiosis-skills", "--recall", "visual_pick", "--config", str(cfg)],
    )
    assert skills_main() == 1


def test_run_fast_task_replan_recalls_the_original_query(monkeypatch, tmp_path):
    from jiuwensymbiosis.agent import ModelSpec, RobotAgentConfig
    from jiuwensymbiosis.agent.fast import PlanResult
    from jiuwensymbiosis.agent.run import run_fast_task
    from tests.helpers import make_mock_session

    session = make_mock_session(name="piper_mock")
    cfg = RobotAgentConfig(
        model_spec=ModelSpec(),
        workspace=str(tmp_path),
        logging={"dir": None},
        execution={"fastagent": {"recall": {"enabled": False, "k": 3, "min_score": 0.2}}},
    )
    calls: list[dict[str, Any]] = []

    def fake_plan(query: str, **kwargs: Any) -> PlanResult:
        calls.append({"query": query, **kwargs})
        return PlanResult(sequence=[{"op": "home"}], tier="skill", skills=("visual_pick",))

    def fake_run(_session: Any, _steps: Any, **kwargs: Any) -> dict[str, Any]:
        from jiuwensymbiosis.api.world_state import WorldState

        kwargs["replan"](WorldState.snapshot(session), "前置条件不再成立")
        return {"ok": True, "steps_done": 1}

    monkeypatch.setattr("jiuwensymbiosis.agent.run._build_fast_agent", lambda *_a, **_k: object())
    monkeypatch.setattr("jiuwensymbiosis.agent.run._prime_fast_agent", lambda *_a, **_k: None)
    monkeypatch.setattr("jiuwensymbiosis.agent.run._fire_invoke_event", lambda *_a, **_k: None)
    monkeypatch.setattr("jiuwensymbiosis.agent.fast.ability_exec.build_ability_executor", lambda *_a, **_k: None)
    monkeypatch.setattr("jiuwensymbiosis.agent.fast.planner.parse_task", lambda *_a, **_k: {"targets": []})
    monkeypatch.setattr("jiuwensymbiosis.agent.fast.plan_task", fake_plan)
    monkeypatch.setattr("jiuwensymbiosis.agent.fast.run_sequence", fake_run)
    task = "把红色苹果抓起来"
    with session:
        result = run_fast_task(session, task, cfg)
    assert result["ok"] is True
    assert len(calls) == 2
    first, second = calls
    assert isinstance(first["recall"], RecallPolicy)
    assert first["recall"].enabled is False
    assert first["recall"].k == 3
    assert first["recall"].min_score == 0.2
    assert first.get("recall_query") is None
    assert first["query"] == task
    assert second["recall"] is first["recall"]
    assert second["recall_query"] == task
    assert "执行中断" in second["query"]
    assert task in second["query"]
