# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Distill a validated sequence into a SKILL.md — no LLM, no hardware."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from jiuwensymbiosis.agent.fast.distill import (
    BUILTIN_SKILL_NAMES,
    DistilledSkill,
    DistillError,
    distill_sequence,
    main,
    slugify_skill_name,
    write_skill,
)
from jiuwensymbiosis.agent.fast.registry import DEFAULT_REGISTRY, SkillRegistry, register_skill_dir
from jiuwensymbiosis.skills import SKILLS_DIR

_PICK = [
    {"op": "home"},
    {"op": "open_gripper"},
    {"op": "get_grasp_info_simple", "params": {"object_name": "red cup"}, "bind": "obj"},
    {"op": "goto_xyzr", "params": {"x": "obj.x", "y": "obj.y", "z": "obj.grasp_z"}},
    {"op": "close_gripper"},
]


def test_fake_sequence_derives_the_planning_contract():
    skill = distill_sequence("pick the red cup", _PICK)
    assert skill.name == "pick_the_red_cup"
    assert skill.description == "pick the red cup"
    assert skill.requires == ()
    assert "payload.held" in skill.provides
    assert "body.home" in skill.invalidates
    assert skill.invalidates_locations is True
    assert skill.capabilities == ("grasp.parallel", "vision.detection", "motion.cartesian")
    text = skill.markdown()
    assert text.startswith("---")
    meta = yaml.safe_load(text.split("---", 2)[1])
    assert meta["name"] == skill.name
    assert meta["provides"] == list(skill.provides)
    assert meta["invalidates_locations"] is True


def test_unmet_precondition_becomes_skill_requires():
    skill = distill_sequence("grip", [{"op": "close_gripper"}])
    assert skill.requires == ("payload.clear",)
    assert skill.provides == ("payload.held",)
    assert "payload.clear" in skill.invalidates
    assert skill.invalidates_locations is False
    assert skill.capabilities == ("grasp.parallel",)


def test_empty_sequence_is_rejected():
    with pytest.raises(DistillError, match="non-empty"):
        distill_sequence("pick", [])


def test_non_list_sequence_is_rejected():
    with pytest.raises(DistillError, match="list"):
        distill_sequence("pick", {"op": "home"})


def test_unknown_op_is_rejected():
    with pytest.raises(DistillError, match="unknown op"):
        distill_sequence("fly", [{"op": "fly_to_moon"}])


def test_stale_coordinates_are_rejected():
    with pytest.raises(DistillError, match="stale"):
        distill_sequence(
            "bad",
            [
                {"op": "get_grasp_info_simple", "params": {"object_name": "x"}, "bind": "obj"},
                {"op": "home"},
                {"op": "goto_xyzr", "params": {"x": "obj.x", "y": "obj.y", "z": "obj.z"}},
            ],
        )


def test_empty_query_is_rejected():
    with pytest.raises(DistillError, match="query"):
        distill_sequence("  \n", _PICK)


def test_written_skill_is_loadable_via_register_skill_dir(tmp_path):
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_pick_cup")
    md_path = write_skill(skill, tmp_path)
    assert md_path == tmp_path / "distilled_pick_cup" / "SKILL.md"

    isolated = SkillRegistry()
    assert isolated.register_dir(tmp_path) == 1
    loaded = isolated.get("distilled_pick_cup")
    assert loaded is not None
    assert loaded.requires == skill.requires
    assert loaded.provides == skill.provides
    assert loaded.invalidates == skill.invalidates
    assert loaded.invalidates_locations is True
    assert loaded.description == skill.description

    before = set(DEFAULT_REGISTRY.names())
    try:
        assert register_skill_dir(tmp_path) == 1
        registered = DEFAULT_REGISTRY.get("distilled_pick_cup")
        assert registered is not None
        assert registered.provides == skill.provides
    finally:
        DEFAULT_REGISTRY._skills.pop("distilled_pick_cup", None)
    assert set(DEFAULT_REGISTRY.names()) == before


def test_refuses_built_in_skill_names(tmp_path):
    for name in sorted(BUILTIN_SKILL_NAMES):
        with pytest.raises(DistillError, match="built-in"):
            distill_sequence("pick", _PICK, name=name)
        forged = DistilledSkill(name=name, description="x", sequence=[{"op": "home"}])
        with pytest.raises(DistillError, match="built-in"):
            write_skill(forged, tmp_path)


def test_refuses_to_write_into_packaged_skills():
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_packaged")
    with pytest.raises(DistillError, match="packaged"):
        write_skill(skill, SKILLS_DIR)
    with pytest.raises(DistillError, match="packaged"):
        write_skill(skill, SKILLS_DIR / "visual_pick")


def test_chinese_query_gets_a_portable_name():
    skill = distill_sequence("把红杯子抓起来", _PICK)
    assert skill.name.startswith("distilled_")
    assert skill.description == "把红杯子抓起来"
    assert slugify_skill_name("pick the red cup") == "pick_the_red_cup"


def test_cli_prints_markdown_and_can_write(tmp_path, capsys):
    seq_path = tmp_path / "seq.json"
    seq_path.write_text(json.dumps(_PICK), encoding="utf-8")
    assert main([str(seq_path), "--query", "pick the red cup"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("---")
    assert "pick_the_red_cup" in printed

    out_dir = tmp_path / "skills"
    assert main([str(seq_path), "--query", "pick the red cup", "--write", str(out_dir)]) == 0
    written = capsys.readouterr().out.strip()
    assert Path(written) == out_dir / "pick_the_red_cup" / "SKILL.md"
    assert Path(written).is_file()


def test_cli_json_and_object_payload(tmp_path, capsys):
    payload = {"query": "grip", "sequence": [{"op": "close_gripper"}]}
    seq_path = tmp_path / "plan.json"
    seq_path.write_text(json.dumps(payload), encoding="utf-8")
    assert main([str(seq_path), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["requires"] == ["payload.clear"]
    assert data["provides"] == ["payload.held"]
    assert data["markdown"].startswith("---")


def test_cli_rejects_empty_and_illegal_sequences(tmp_path, caplog):
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    assert main([str(empty), "--query", "pick"]) == 1
    assert "non-empty" in caplog.text

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"op": "not_an_action"}]), encoding="utf-8")
    assert main([str(bad), "--query", "pick"]) == 1
    assert "unknown op" in caplog.text


def test_existing_user_skill_is_not_overwritten(tmp_path):
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_once")
    write_skill(skill, tmp_path)
    with pytest.raises(DistillError, match="already exists"):
        write_skill(skill, tmp_path)
    write_skill(skill, tmp_path, overwrite=True)


def _frontmatter(skill):
    return yaml.safe_load(skill.markdown().split("---", 2)[1])


def test_effector_require_is_rechecked_and_frontmatter_stays_root():
    skill = distill_sequence("grip left", [{"op": "close_gripper", "params": {"effector": "left"}}])
    assert skill.requires == ("payload.clear",)
    assert skill.provides == ("payload.held",)
    assert "payload.clear" in skill.invalidates
    meta = _frontmatter(skill)
    assert meta["requires"] == ["payload.clear"]
    published = meta["requires"] + meta["provides"] + meta["invalidates"]
    assert all(":" not in token for token in published)


def test_same_effector_open_then_close_needs_nothing_up_front():
    skill = distill_sequence(
        "regrip left",
        [
            {"op": "open_gripper", "params": {"effector": "left"}},
            {"op": "close_gripper", "params": {"effector": "left"}},
        ],
    )
    assert skill.requires == ()
    assert "payload.held" in skill.provides


def test_two_effectors_share_one_root_require():
    skill = distill_sequence(
        "grip both",
        [
            {"op": "close_gripper", "params": {"effector": "left"}},
            {"op": "close_gripper", "params": {"effector": "right"}},
        ],
    )
    assert skill.requires == ("payload.clear",)
    assert "payload.held" in skill.provides
    assert all(":" not in token for token in skill.requires)


def test_effector_close_feeds_a_later_unscoped_step():
    skill = distill_sequence(
        "lift left",
        [
            {"op": "close_gripper", "params": {"effector": "left"}},
            {"op": "lift_to_clearance"},
        ],
    )
    assert skill.requires == ("payload.clear",)
    assert "payload.held" in skill.provides
    assert "payload.stowed" in skill.provides


def _loop(body, detect=None):
    if detect is None:
        detect = {"op": "get_grasp_info_simple", "params": {"object_name": "cup"}}
    return [{"loop": {"detect": detect, "bind": "obj", "body": body}}]


def test_loop_body_does_not_promise_what_zero_iterations_skip():
    skill = distill_sequence("pick every cup", _loop([{"op": "close_gripper"}]))
    assert skill.requires == ()
    assert "payload.held" not in skill.provides
    assert "payload.clear" in skill.invalidates


def test_loop_body_drop_is_union_and_kept_token_is_intersection():
    skill = distill_sequence(
        "home unless the loop moves",
        [{"op": "home"}, *_loop([{"op": "goto_xyzr", "params": {"x": 1, "y": 2, "z": 3}}])],
    )
    assert "body.home" not in skill.provides
    assert "body.home" in skill.invalidates


def test_loop_ending_detect_counts_on_every_path():
    skill = distill_sequence(
        "home each look",
        _loop([{"op": "goto_xyzr", "params": {"x": 1, "y": 2, "z": 3}}], detect={"op": "home"}),
    )
    assert "body.home" in skill.provides
    assert "body.home" not in skill.invalidates
    assert skill.invalidates_locations is True


def test_token_kept_on_every_loop_path_stays_provided():
    skill = distill_sequence(
        "home then maybe grip",
        [{"op": "home"}, *_loop([{"op": "close_gripper"}])],
    )
    assert "body.home" in skill.provides
    assert "payload.held" not in skill.provides


def test_later_step_does_not_trust_loop_detect_for_its_precondition():
    skill = distill_sequence(
        "close after the loop opens",
        _loop([{"op": "get_pose"}], detect={"op": "open_gripper"}) + [{"op": "close_gripper"}],
    )
    assert skill.requires == ("payload.clear",)
    assert "payload.held" in skill.provides


def test_step_after_a_loop_is_not_rejected():
    skill = distill_sequence(
        "lift after sweeping",
        _loop([{"op": "close_gripper"}]) + [{"op": "lift_to_clearance"}],
    )
    assert "payload.held" in skill.requires
    assert "payload.held" not in skill.provides
    assert "payload.stowed" in skill.provides


@pytest.mark.parametrize(
    "name",
    ["../evil", "a/b", "/abs/path", "..", "foo/../../etc", "a\\b", "foo..bar", "./sneaky"],
)
def test_path_like_names_are_rejected(name):
    with pytest.raises(DistillError, match="not a path"):
        distill_sequence("pick the red cup", _PICK, name=name)


def test_write_skill_rejects_path_like_names(tmp_path):
    catalogue = tmp_path / "catalogue"
    escaped = tmp_path / "escaped-skill"
    names = ["../evil", "a/b", "..", "foo/../../etc", "a\\b", "foo..bar", "./sneaky", str(escaped)]
    for name in names:
        forged = DistilledSkill(name=name, description="x", sequence=[{"op": "home"}])
        with pytest.raises(DistillError, match="not a path"):
            write_skill(forged, catalogue)
    assert list(tmp_path.rglob("SKILL.md")) == []
    assert not escaped.exists()
    assert not (tmp_path / "evil").exists()


def test_safe_name_resolves_inside_the_catalogue(tmp_path):
    skill = distill_sequence("pick the red cup", _PICK, name="distilled_safe_name")
    md_path = write_skill(skill, tmp_path)
    resolved = md_path.resolve()
    assert resolved.is_relative_to(tmp_path.resolve())
    assert resolved.parent.name == "distilled_safe_name"
    assert resolved.name == "SKILL.md"
