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
