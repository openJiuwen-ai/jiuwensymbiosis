# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Optional skill attribution. The analyzer switch stays off unless asked."""

from __future__ import annotations

import json

from jiuwensymbiosis.trace_feedback.skill_match import UNRESOLVED, extract_loaded_skill, match_failures
from scripts.analyze_traces import main, run
from tests.unit_tests.trace_feedback.conftest import make_entry, make_trace


def _load(step: int, directory: str) -> dict:
    entry = make_entry(step, tool_name="skill_tool", success=True)
    entry["output_summary"] = json.dumps(
        {"success": True, "data": {"skill_directory": directory, "skill_content": "x" * 80}},
        ensure_ascii=False,
    )
    return entry


def _fail(step: int, tool_name: str = "goto_xyzr") -> dict:
    return make_entry(step, tool_name=tool_name, success=False, error="gripper timeout")


def _write(path, trace: dict) -> None:
    path.write_text(json.dumps(trace), encoding="utf-8")


class TestExtractLoadedSkill:
    def test_unique_directory_tail(self):
        text = '{"skill_directory": "/opt/skills/visual_pick"}'
        assert extract_loaded_skill(text) == "visual_pick"

    def test_truncated_summary_still_yields_the_directory_name(self):
        text = (
            '{"success": true, "data": {"skill_directory": '
            '"/xxx/jiuwensymbiosis/skills/visual_pick", "skill_content": "---\\nname: visual_pick'
            '\\n# visual_pick [... truncated (1034 chars total)]'
        )
        assert extract_loaded_skill(text) == "visual_pick"

    def test_frontmatter_name_when_directory_is_absent(self):
        assert extract_loaded_skill("---\nname: visual_place\ndescription: put it down\n---\n") == "visual_place"

    def test_json_name_field_is_not_a_load(self):
        assert extract_loaded_skill('{"name": "visual_pick", "ok": true}') is None

    def test_two_directories_in_one_summary_are_not_evidence(self):
        text = (
            '{"skill_directory": "/skills/visual_pick"} '
            '{"skill_directory": "/skills/visual_place"}'
        )
        assert extract_loaded_skill(text) is None


class TestMatchFailures:
    def test_unique_skill_before_the_failure(self):
        trace = make_trace([
            _load(1, "/skills/visual_pick"),
            _fail(2),
        ])
        matched = match_failures(trace)
        assert len(matched) == 1
        assert matched[0].status == "unique"
        assert matched[0].target_skill == "visual_pick"
        assert matched[0].candidates == ("visual_pick",)

    def test_reloading_the_same_skill_stays_unique(self):
        trace = make_trace([
            _load(1, "/skills/visual_pick"),
            _load(2, "/other/visual_pick"),
            _fail(3),
        ])
        matched = match_failures(trace)
        assert matched[0].status == "unique"
        assert matched[0].target_skill == "visual_pick"

    def test_several_skills_stay_unresolved(self):
        trace = make_trace([
            _load(1, "/skills/visual_pick"),
            _load(2, "/skills/visual_place"),
            _fail(3, tool_name="close_gripper"),
        ])
        matched = match_failures(trace)
        assert matched[0].status == "ambiguous"
        assert matched[0].target_skill == UNRESOLVED
        assert matched[0].candidates == ("visual_pick", "visual_place")

    def test_no_load_record_is_not_inferred_from_the_tool_name(self):
        trace = make_trace([_fail(1, tool_name="skill_tool")])
        matched = match_failures(trace)
        assert matched[0].status == "no_evidence"
        assert matched[0].target_skill == UNRESOLVED
        assert matched[0].candidates == ()


class TestAnalyzeSwitch:
    def _trace_path(self, tmp_path, entries):
        path = tmp_path / "t.json"
        _write(path, make_trace(entries, conversation_id="c1"))
        return path

    def test_default_switch_leaves_target_unresolved(self, tmp_path):
        path = self._trace_path(tmp_path, [_load(1, "/skills/visual_pick"), _fail(2)])
        out = tmp_path / "out"
        skill = tmp_path / "SKILL.md"
        skill.write_text("do not touch\n", encoding="utf-8")

        assert run([path], out_dir=out, min_cluster_size=1) == 0

        text = (out / "skill_patch_proposals.md").read_text(encoding="utf-8")
        assert "target: `<unresolved>`" in text
        assert "target: `visual_pick`" not in text
        assert skill.read_text(encoding="utf-8") == "do not touch\n"

    def test_flag_fills_a_unique_skill_and_does_not_edit_skill_md(self, tmp_path):
        path = self._trace_path(tmp_path, [_load(1, "/skills/visual_pick"), _fail(2)])
        out = tmp_path / "out"
        skill = tmp_path / "SKILL.md"
        skill.write_text("do not touch\n", encoding="utf-8")

        code = main(["--trace", str(path), "--out", str(out), "--min-cluster-size", "1", "--match-skills"])

        assert code == 0
        text = (out / "skill_patch_proposals.md").read_text(encoding="utf-8")
        assert "target: `visual_pick`" in text
        assert skill.read_text(encoding="utf-8") == "do not touch\n"

    def test_flag_lists_candidates_when_several_skills_loaded(self, tmp_path):
        path = self._trace_path(
            tmp_path,
            [_load(1, "/skills/visual_pick"), _load(2, "/skills/visual_place"), _fail(3)],
        )
        out = tmp_path / "out"

        assert main(["--trace", str(path), "--out", str(out), "--min-cluster-size", "1", "--match-skills"]) == 0

        text = (out / "skill_patch_proposals.md").read_text(encoding="utf-8")
        assert "target: `<unresolved>`" in text
        assert "visual_pick" in text
        assert "visual_place" in text
        assert "不猜测" in text

    def test_flag_keeps_unresolved_without_evidence(self, tmp_path):
        path = self._trace_path(tmp_path, [_fail(1, tool_name="skill_tool")])
        out = tmp_path / "out"

        assert run([path], out_dir=out, min_cluster_size=1, match_skills=True) == 0

        text = (out / "skill_patch_proposals.md").read_text(encoding="utf-8")
        assert "target: `<unresolved>`" in text
        assert "没有技能加载记录" in text
