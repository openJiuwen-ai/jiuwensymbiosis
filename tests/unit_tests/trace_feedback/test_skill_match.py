# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Optional skill attribution. The analyzer switch stays off unless asked."""

from __future__ import annotations

import json

import pytest

from jiuwensymbiosis.agent.fast.canary import _NAME_RE
from jiuwensymbiosis.trace_feedback.analysis import (
    cluster_failures,
    extract_failure_evidence,
    is_failed_entry,
    load_trace_corpus,
)
from jiuwensymbiosis.trace_feedback.patches import propose_skill_patches
from jiuwensymbiosis.trace_feedback.skill_match import (
    UNRESOLVED,
    apply_skill_matches,
    extract_loaded_skill,
    match_failures,
)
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


def _truncated_failed_summary() -> str:
    """Invalid JSON: success false, and a closed skill_directory value."""
    return (
        '{"success": false, "error": "Skill not found", "data": {"skill_directory": '
        '"/xxx/jiuwensymbiosis/skills/visual_pick", "skill_content": "---\\nname: visual_pick'
        "\\n# visual_pick [... truncated (1034 chars total)]"
    )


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
            "\\n# visual_pick [... truncated (1034 chars total)]"
        )
        assert extract_loaded_skill(text) == "visual_pick"

    def test_truncation_inside_directory_value_is_not_evidence(self):
        text = '{"skill_directory": "/opt/skills/visual_pi'
        assert extract_loaded_skill(text) is None

    def test_frontmatter_name_when_directory_is_absent(self):
        assert extract_loaded_skill("---\nname: visual_place\ndescription: put it down\n---\n") == "visual_place"

    def test_quoted_frontmatter_name(self):
        assert extract_loaded_skill('---\nname: "visual_pick"\ndescription: x\n---\n') == "visual_pick"
        assert extract_loaded_skill("---\nname: 'visual_place'\n---\n") == "visual_place"

    def test_empty_name_does_not_capture_description(self):
        assert extract_loaded_skill("---\nname:\ndescription: visual_pick\n---\n") is None

    def test_name_line_outside_frontmatter_is_not_a_load(self):
        assert extract_loaded_skill("name: visual_pick\nnot a skill file\n") is None

    def test_json_name_field_is_not_a_load(self):
        assert extract_loaded_skill('{"name": "visual_pick", "ok": true}') is None

    def test_two_directories_in_one_summary_are_not_evidence(self):
        text = '{"skill_directory": "/skills/visual_pick"} {"skill_directory": "/skills/visual_place"}'
        assert extract_loaded_skill(text) is None

    def test_windows_escaped_path(self):
        text = '{"skill_directory": "C:\\\\skills\\\\visual_pick"}'
        assert extract_loaded_skill(text) == "visual_pick"

    def test_unicode_escaped_path_still_yields_ascii_tail(self):
        text = '{"skill_directory": "/skills/\\u89c6\\u89c9/visual_pick"}'
        assert extract_loaded_skill(text) == "visual_pick"

    def test_truncated_windows_directory_still_unescapes(self):
        text = '{"data": {"skill_directory": "C:\\\\skills\\\\visual_pick", "skill_content": "---'
        assert extract_loaded_skill(text) == "visual_pick"

    def test_payload_success_false_is_not_a_load(self):
        text = json.dumps({"success": False, "data": {"skill_directory": "/skills/visual_pick"}})
        assert extract_loaded_skill(text) is None

    def test_summary_success_false_ignores_skill_name_param(self):
        text = '{"success": false, "error": "Skill not found"}'
        assert extract_loaded_skill(text, {"skill_name": "visual_pick"}) is None
        with_directory = json.dumps(
            {"success": False, "error": "Skill not found", "data": {"skill_directory": "/skills/visual_pick"}}
        )
        assert extract_loaded_skill(with_directory, {"skill_name": "visual_pick"}) is None

    def test_truncated_success_false_ignores_directory_and_skill_name(self):
        text = _truncated_failed_summary()
        assert extract_loaded_skill(text, {"skill_name": "visual_pick"}) is None
        spaced = '{"success" : false, "data": {"skill_directory": "/skills/visual_pick", "skill_content": "'
        tight = '{"success":false,"data":{"skill_directory":"/skills/visual_pick","skill_content":"'
        multiline = '{\n"success"\n:\nfalse,\n"data": {"skill_directory": "/skills/visual_pick", "skill_content": "'
        for raw in (text, spaced, tight, multiline):
            assert extract_loaded_skill(raw) is None
            assert extract_loaded_skill(raw, {"skill_name": "visual_pick"}) is None

    def test_truncated_error_key_without_success_false_still_yields_directory(self):
        text = (
            '{"success": true, "error": "mentioned but not a failure", "data": {"skill_directory": '
            '"/skills/visual_pick", "note": "example \\"success\\": false", "skill_content": "'
        )
        assert extract_loaded_skill(text) == "visual_pick"
        assert extract_loaded_skill(text, {"skill_name": "visual_pick"}) == "visual_pick"

    def test_rejects_skill_name_with_markdown(self):
        assert extract_loaded_skill('{"skill_directory": "/skills/visual`pick"}') is None
        assert extract_loaded_skill("---\nname: visual`pick\n---\n") is None

    def test_unicode_directory_tail_and_dotted_name(self):
        assert extract_loaded_skill('{"skill_directory": "/skills/抓取"}') == "抓取"
        assert extract_loaded_skill('{"skill_directory": "/opt/skills/visual.pick"}') == "visual.pick"
        assert extract_loaded_skill("---\nname: 抓取\ndescription: x\n---\n") == "抓取"
        assert extract_loaded_skill("---\nname: visual.pick\n---\n") == "visual.pick"
        assert extract_loaded_skill('---\nname: "visual.pick"\n---\n') == "visual.pick"
        assert extract_loaded_skill('{"skill_directory": "."}') is None
        assert extract_loaded_skill('{"skill_directory": "/skills/.."}') is None

    def test_loaded_names_are_wider_than_canary_promotion(self):
        assert _NAME_RE.pattern == r"^[a-z][a-z0-9_]{0,62}$"
        assert _NAME_RE.fullmatch("抓取") is None
        assert _NAME_RE.fullmatch("visual.pick") is None
        long_name = "n" + ("a" * 70)
        assert extract_loaded_skill(json.dumps({"skill_directory": f"/skills/{long_name}"})) == long_name
        assert _NAME_RE.fullmatch(long_name) is None

    def test_skill_name_param_preferred_and_cross_checked(self):
        directory = '{"skill_directory": "/skills/visual_pick"}'
        frontmatter = "---\nname: visual_place\n---\n"
        assert extract_loaded_skill(directory, {"skill_name": "visual_pick"}) == "visual_pick"
        assert extract_loaded_skill("", {"skill_name": "visual.pick"}) == "visual.pick"
        assert extract_loaded_skill("", {"skill_name": "抓取"}) == "抓取"
        assert extract_loaded_skill(directory, {"skill_name": "visual_place"}) is None
        assert extract_loaded_skill(frontmatter, {"skill_name": "visual_pick"}) is None
        assert extract_loaded_skill(directory, {"skill_name": ""}) == "visual_pick"
        assert extract_loaded_skill(directory, {"skill_name": " "}) == "visual_pick"
        assert extract_loaded_skill(directory, {"skill_name": "visual`pick"}) == "visual_pick"
        assert extract_loaded_skill(directory, {"skill_name": None}) == "visual_pick"
        assert extract_loaded_skill(directory, {"skill_name": 12}) == "visual_pick"
        assert extract_loaded_skill(directory, ["visual_pick"]) == "visual_pick"


class TestMatchFailures:
    def test_unique_skill_before_the_failure(self):
        trace = make_trace(
            [
                _load(1, "/skills/visual_pick"),
                _fail(2),
            ]
        )
        matched = match_failures(trace)
        assert len(matched) == 1
        assert matched[0].status == "unique"
        assert matched[0].target_skill == "visual_pick"
        assert matched[0].candidates == ("visual_pick",)

    def test_reloading_the_same_skill_stays_unique(self):
        trace = make_trace(
            [
                _load(1, "/skills/visual_pick"),
                _load(2, "/other/visual_pick"),
                _fail(3),
            ]
        )
        matched = match_failures(trace)
        assert matched[0].status == "unique"
        assert matched[0].target_skill == "visual_pick"

    def test_several_skills_stay_unresolved(self):
        trace = make_trace(
            [
                _load(1, "/skills/visual_pick"),
                _load(2, "/skills/visual_place"),
                _fail(3, tool_name="close_gripper"),
            ]
        )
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

    def test_non_skill_tool_output_is_not_a_load(self):
        dump = make_entry(1, tool_name="run_python", success=True)
        dump["output_summary"] = json.dumps({"skill_directory": "/skills/visual_pick"})
        yaml_dump = make_entry(2, tool_name="run_python", success=True)
        yaml_dump["output_summary"] = "---\nname: visual_place\n---\n"
        trace = make_trace([dump, yaml_dump, _fail(3)])
        matched = match_failures(trace)
        assert matched[0].status == "no_evidence"
        assert matched[0].target_skill == UNRESOLVED

    def test_failed_skill_tool_is_not_a_load(self):
        load = _load(1, "/skills/visual_pick")
        load["success"] = False
        load["error"] = "read failed"
        load["input_params"] = {"skill_name": "visual_pick"}
        trace = make_trace([load, _fail(2)])
        assert match_failures(trace)[0].status == "no_evidence"

    def test_summary_failure_is_not_evidence_or_a_wrong_target(self):
        failed_load = make_entry(
            1,
            tool_name="skill_tool",
            success=True,
            params={"skill_name": "visual_pick"},
        )
        failed_load["output_summary"] = '{"success": false, "error": "Skill not found"}'
        alone = match_failures(make_trace([failed_load, _fail(2)]))
        assert alone[0].status == "no_evidence"
        assert alone[0].target_skill == UNRESOLVED
        assert alone[0].candidates == ()

        placed = _load(2, "/skills/visual_place")
        mixed = match_failures(make_trace([failed_load, placed, _fail(3)]))
        assert mixed[0].status == "unique"
        assert mixed[0].target_skill == "visual_place"
        assert mixed[0].candidates == ("visual_place",)

    def test_truncated_summary_failure_is_not_evidence_or_a_wrong_target(self):
        failed_load = make_entry(
            1,
            tool_name="skill_tool",
            success=True,
            params={"skill_name": "visual_pick"},
        )
        failed_load["output_summary"] = _truncated_failed_summary()
        alone = match_failures(make_trace([failed_load, _fail(2)]))
        assert alone[0].status == "no_evidence"
        assert alone[0].target_skill == UNRESOLVED
        assert alone[0].candidates == ()

        placed = _load(2, "/skills/visual_place")
        mixed = match_failures(make_trace([failed_load, placed, _fail(3)]))
        assert mixed[0].status == "unique"
        assert mixed[0].target_skill == "visual_place"
        assert mixed[0].candidates == ("visual_place",)

    def test_skill_name_on_other_tools_is_not_a_load(self):
        other = make_entry(1, tool_name="run_python", success=True, params={"skill_name": "visual_pick"})
        trace = make_trace([other, _fail(2)])
        assert match_failures(trace)[0].status == "no_evidence"

    def test_skill_name_alone_fills_a_successful_skill_tool(self):
        load = make_entry(1, tool_name="skill_tool", success=True, params={"skill_name": "抓取"})
        matched = match_failures(make_trace([load, _fail(2)]))
        assert matched[0].status == "unique"
        assert matched[0].target_skill == "抓取"

    def test_blank_error_matches_analysis_failure_rule(self):
        fail = make_entry(2, success=True, error="   ")
        assert is_failed_entry(fail)
        trace = make_trace([_load(1, "/skills/visual_pick"), fail])
        matched = match_failures(trace)
        assert len(matched) == 1
        assert matched[0].target_skill == "visual_pick"

    def test_load_after_the_failure_does_not_count(self):
        trace = make_trace([_fail(1), _load(2, "/skills/visual_pick")])
        assert match_failures(trace)[0].status == "no_evidence"


class TestApplySkillMatches:
    def _cluster_from_traces(self, tmp_path, traces: list[tuple[str, dict]], min_size=2):
        paths = []
        for name, trace in traces:
            path = tmp_path / name
            _write(path, trace)
            paths.append(path)
        corpus = load_trace_corpus(paths)
        evidence = extract_failure_evidence(corpus)
        clusters = cluster_failures(evidence, min_size=min_size)
        proposals = propose_skill_patches(clusters)
        return proposals, clusters, corpus, evidence

    def test_all_ten_failures_agree_fills_target(self, tmp_path):
        traces = [
            (f"t{i}.json", make_trace([_load(1, "/skills/visual_pick"), _fail(2)], conversation_id=f"c{i}"))
            for i in range(10)
        ]
        proposals, clusters, corpus, evidence = self._cluster_from_traces(tmp_path, traces)
        assert clusters[0].count == 10
        assert len(clusters[0].examples) == 3
        apply_skill_matches(proposals, clusters, corpus, evidence)
        assert proposals[0].target_skill == "visual_pick"
        assert any("唯一的技能加载记录" in line for line in proposals[0].risks)
        assert not any("未自动确定" in line for line in proposals[0].risks)

    def test_mixed_later_failures_stay_unresolved(self, tmp_path):
        traces = [
            (f"pick{i}.json", make_trace([_load(1, "/skills/visual_pick"), _fail(2)], conversation_id=f"p{i}"))
            for i in range(3)
        ] + [
            (f"place{i}.json", make_trace([_load(1, "/skills/visual_place"), _fail(2)], conversation_id=f"q{i}"))
            for i in range(7)
        ]
        proposals, clusters, corpus, evidence = self._cluster_from_traces(tmp_path, traces)
        assert clusters[0].count == 10
        apply_skill_matches(proposals, clusters, corpus, evidence)
        assert proposals[0].target_skill == UNRESOLVED
        joined = " ".join(proposals[0].risks)
        assert "visual_pick" in joined
        assert "visual_place" in joined
        assert "不同失败样本指向不同技能" in joined
        assert "同一次失败前不止一个技能" not in joined

    def test_truncated_evidence_subset_stays_unresolved(self, tmp_path):
        traces = [
            (f"t{i}.json", make_trace([_load(1, "/skills/visual_pick"), _fail(2)], conversation_id=f"c{i}"))
            for i in range(10)
        ]
        proposals, clusters, corpus, evidence = self._cluster_from_traces(tmp_path, traces)
        assert clusters[0].count == 10
        assert len(evidence) == 10
        apply_skill_matches(proposals, clusters, corpus, evidence[:3])
        assert proposals[0].target_skill == UNRESOLVED
        assert any("截断样本" in line for line in proposals[0].risks)

    def test_truncated_examples_without_evidence_stay_unresolved(self, tmp_path):
        traces = [
            (f"t{i}.json", make_trace([_load(1, "/skills/visual_pick"), _fail(2)], conversation_id=f"c{i}"))
            for i in range(5)
        ]
        proposals, clusters, corpus, evidence = self._cluster_from_traces(tmp_path, traces)
        assert clusters[0].count == 5
        assert len(clusters[0].examples) == 3
        apply_skill_matches(proposals, clusters, corpus)
        assert proposals[0].target_skill == UNRESOLVED
        assert any("截断样本" in line for line in proposals[0].risks)

    def test_length_mismatch_raises(self, tmp_path):
        traces = [
            (f"t{i}.json", make_trace([_load(1, "/skills/visual_pick"), _fail(2)], conversation_id=f"c{i}"))
            for i in range(2)
        ]
        proposals, clusters, corpus, evidence = self._cluster_from_traces(tmp_path, traces, min_size=2)
        with pytest.raises(ValueError, match="one proposal per cluster"):
            apply_skill_matches(proposals, clusters + clusters, corpus, evidence)

    def test_unique_plus_missing_evidence_copy(self, tmp_path):
        traces = [
            ("a.json", make_trace([_load(1, "/skills/visual_pick"), _fail(2)], conversation_id="a")),
            ("b.json", make_trace([_fail(1)], conversation_id="b")),
        ]
        proposals, clusters, corpus, evidence = self._cluster_from_traces(tmp_path, traces, min_size=2)
        apply_skill_matches(proposals, clusters, corpus, evidence)
        assert proposals[0].target_skill == UNRESOLVED
        joined = " ".join(proposals[0].risks)
        assert "visual_pick" in joined
        assert "缺少加载记录" in joined
        assert "不止一个技能" not in joined

    def test_ambiguous_load_copy(self, tmp_path):
        traces = [
            (
                f"t{i}.json",
                make_trace(
                    [_load(1, "/skills/visual_pick"), _load(2, "/skills/visual_place"), _fail(3)],
                    conversation_id=f"c{i}",
                ),
            )
            for i in range(2)
        ]
        proposals, clusters, corpus, evidence = self._cluster_from_traces(tmp_path, traces, min_size=2)
        apply_skill_matches(proposals, clusters, corpus, evidence)
        assert proposals[0].target_skill == UNRESOLVED
        joined = " ".join(proposals[0].risks)
        assert "visual_pick" in joined
        assert "visual_place" in joined
        assert "同一次失败前不止一个技能" in joined

    def test_annotate_is_idempotent(self, tmp_path):
        traces = [
            (f"t{i}.json", make_trace([_load(1, "/skills/visual_pick"), _fail(2)], conversation_id=f"c{i}"))
            for i in range(2)
        ]
        proposals, clusters, corpus, evidence = self._cluster_from_traces(tmp_path, traces, min_size=2)
        apply_skill_matches(proposals, clusters, corpus, evidence)
        first = list(proposals[0].risks)
        apply_skill_matches(proposals, clusters, corpus, evidence)
        assert proposals[0].risks == first
        assert first.count("target_skill 来自该失败之前唯一的技能加载记录，仍需人审，程序不会改 SKILL.md。") == 1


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
        clusters = json.loads((out / "failure_clusters.json").read_text(encoding="utf-8"))
        assert clusters["clusters"][0]["signature"]["skill_hint"] is None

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
