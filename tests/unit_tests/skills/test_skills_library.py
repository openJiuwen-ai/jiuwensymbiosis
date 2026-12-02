# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Built-in skill files, registration and capability-gated workflows."""

from __future__ import annotations

from jiuwensymbiosis.agent.fast import DEFAULT_REGISTRY
from jiuwensymbiosis.agent.fast.planner import _filter_skills_md_by_capability
from jiuwensymbiosis.skills import SKILLS_DIR


class TestSkillsDir:
    def test_skills_dir_exists(self):
        assert SKILLS_DIR.is_dir()

    def test_skill_md_files_present(self):
        expected = {"visual_pick", "visual_place"}
        actual = {d.name for d in SKILLS_DIR.iterdir() if d.is_dir()}
        assert expected.issubset(actual), f"Missing: {expected - actual}"

    def test_skill_md_has_frontmatter_and_workflow(self):
        import yaml

        for path in SKILLS_DIR.glob("*/SKILL.md"):
            text = path.read_text(encoding="utf-8").strip()
            assert text.startswith("---"), f"{path} missing YAML frontmatter"
            _, frontmatter, body = text.split("---", 2)
            assert "description" in yaml.safe_load(frontmatter), path
            assert body.strip(), f"{path} has empty workflow body"


MD = SKILLS_DIR / "transport" / "SKILL.md"


def test_transport_frontmatter_and_capability_gated():
    assert MD.exists()
    text = MD.read_text(encoding="utf-8")
    assert "name: transport" in text
    assert "description:" in text
    # capability-gated reorientation/move (base yaw / relative / waist)
    assert "motion.base" in text and "motion.waist" in text


def test_transport_is_general_move_not_holding_gated():
    text = MD.read_text(encoding="utf-8")
    # A general move: explicitly usable standalone / before pick / while holding —
    # must NOT declare "holding an object" as a precondition.
    assert "先移动" in text or "单独" in text or "无需持物" in text


def test_transport_registered_in_default_registry():
    assert "transport" in DEFAULT_REGISTRY.names()


_GRIPPER = ["motion.cartesian", "grasp.parallel", "vision.detection"]
_DUAL_MOBILE = ["motion.dual_arm", "grasp.paddle", "motion.base", "motion.waist", "motion.lift", "vision.detection"]
_DUAL_FIXED = ["motion.dual_arm", "grasp.paddle", "vision.detection", "vision.depth"]

_GRIPPER_ACTIONS = ("goto_xyzr", "open_gripper", "close_gripper", "get_grasp_info_simple")
_DUAL_ACTIONS = ("dual_arm_grasp", "dual_arm_place")
# The actionable base steps (table rows / gated bullets). ``face_surface`` is excluded:
# it can survive in a cross-cutting guidance sentence, but it isn't in a base-less
# robot's vocab, so it can never be emitted — only the executable steps matter.
_BASE_ACTIONS = ("approach_for_place", "approach_for_grasp", "rotate_base", "navigate_relative")


def _filtered_text(caps: list[str]) -> str:
    smd = DEFAULT_REGISTRY.skills_markdown()
    return "\n".join(s["markdown"] for s in _filter_skills_md_by_capability(smd, caps))


def _kept_skills(caps: list[str]) -> set[str]:
    smd = DEFAULT_REGISTRY.skills_markdown()
    return {s["name"] for s in _filter_skills_md_by_capability(smd, caps)}


def test_dual_arm_robot_sees_no_gripper_actions():
    text = _filtered_text(_DUAL_MOBILE)
    assert not any(a in text for a in _GRIPPER_ACTIONS)
    assert all(a in text for a in _DUAL_ACTIONS)


def test_gripper_robot_sees_no_dual_arm_actions():
    text = _filtered_text(_GRIPPER)
    assert not any(a in text for a in _DUAL_ACTIONS)
    assert "goto_xyzr" in text and "open_gripper" in text  # its own branch survives


def test_transport_gated_on_a_movable_base_or_waist():
    assert "transport" in _kept_skills(_DUAL_MOBILE)  # has base + waist
    assert "transport" not in _kept_skills(_GRIPPER)  # fixed arm
    assert "transport" not in _kept_skills(_DUAL_FIXED)  # dual-arm bolted down


def test_fixed_dual_arm_has_no_mobile_base_steps():
    text = _filtered_text(_DUAL_FIXED)
    assert not any(a in text for a in _BASE_ACTIONS)  # no base → base steps gone
    assert all(a in text for a in _DUAL_ACTIONS)  # dual-arm grasp/place still there


def test_skills_declare_both_branches():
    for name in ("visual_pick", "visual_place"):
        md = (SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
        assert "motion.dual_arm" in md and "motion.cartesian" in md  # both topology branches
        assert "能力" in md
