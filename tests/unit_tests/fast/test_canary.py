# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Canary gates: load, contract, reparse, capabilities, and reserved names."""

from __future__ import annotations

import io
import json

import pytest

from jiuwensymbiosis.agent.fast.canary import canary_main, run_canary
from jiuwensymbiosis.agent.fast.sequence import SequenceError, parse_sequence
from jiuwensymbiosis.skills import SKILLS_DIR

_CLOSE = [{"op": "close_gripper"}]


def _checks(result):
    return {item["name"]: item for item in result.checks}


def _markdown(
    *,
    name: str = "grasp_block",
    requires: list[str] | None = None,
    provides: list[str] | None = None,
    invalidates: list[str] | None = None,
    invalidates_locations: bool = False,
    capabilities: list[str] | None = None,
    requires_capabilities: list[str] | None = None,
    excludes_capabilities: list[str] | None = None,
    sequence: list[dict] | None = None,
    body: str | None = None,
) -> str:
    """SKILL.md text. ``sequence`` is embedded as a JSON list fence."""
    requires = ["payload.clear"] if requires is None else requires
    provides = ["payload.held"] if provides is None else provides
    invalidates = ["payload.clear"] if invalidates is None else invalidates
    lines = [
        "---",
        f"name: {name}",
        "description: Close the parallel gripper from a clear tip.",
    ]
    if capabilities is not None:
        lines.append("capabilities: [" + ", ".join(capabilities) + "]")
    if requires_capabilities is not None:
        lines.append("requires_capabilities: [" + ", ".join(requires_capabilities) + "]")
    if excludes_capabilities is not None:
        lines.append("excludes_capabilities: [" + ", ".join(excludes_capabilities) + "]")
    lines.append("requires: [" + ", ".join(requires) + "]")
    lines.append("provides: [" + ", ".join(provides) + "]")
    lines.append("invalidates: [" + ", ".join(invalidates) + "]")
    lines.append(f"invalidates_locations: {str(invalidates_locations).lower()}")
    lines.append("---")
    lines.append("")
    lines.append(f"# {name}")
    lines.append("")
    if body is not None:
        lines.append(body)
    elif sequence is not None:
        lines.append("```json")
        lines.append(json.dumps(sequence))
        lines.append("```")
    return "\n".join(lines) + "\n"


def _write_skill(tmp_path, name: str, markdown: str):
    skill_dir = tmp_path / name
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(markdown, encoding="utf-8")
    return skill_dir


def test_builtin_visual_pick_loads_under_reasonable_capabilities() -> None:
    result = run_canary(
        SKILLS_DIR / "visual_pick",
        capabilities=["vision.detection", "grasp.parallel"],
    )
    checks = _checks(result)
    assert result.ok
    assert [item["name"] for item in result.checks] == [
        "load",
        "contract_consistency",
        "reparse",
        "capability_gate",
        "name_safe",
    ]
    assert checks["load"]["ok"]
    assert checks["name_safe"]["ok"]
    assert checks["capability_gate"]["ok"]
    # Built-in workflow is prose. The JSON fences are example objects, not a sequence.
    assert "no workflow" in checks["contract_consistency"]["detail"]
    assert "no workflow" in checks["reparse"]["detail"]


def test_synthetic_sequence_passes_every_gate() -> None:
    result = run_canary(markdown=_markdown(sequence=_CLOSE))
    assert result.ok
    assert all(item["ok"] for item in result.checks)
    assert "matches" in _checks(result)["contract_consistency"]["detail"]


def test_explicit_sequence_overrides_markdown_fences() -> None:
    markdown = _markdown(body="Prose only, no fence.")
    result = run_canary(markdown=markdown, sequence=_CLOSE)
    assert result.ok


def test_wrong_provides_fails_contract_consistency() -> None:
    result = run_canary(markdown=_markdown(provides=["payload.clear"], sequence=_CLOSE))
    checks = _checks(result)
    assert not result.ok
    assert not checks["contract_consistency"]["ok"]
    assert "provides" in checks["contract_consistency"]["detail"]
    assert checks["reparse"]["ok"]


def test_illegal_sequence_fails_reparse() -> None:
    illegal = [{"op": "close_gripper", "params": {"not_a_param": 1}}]
    result = run_canary(markdown=_markdown(sequence=illegal))
    checks = _checks(result)
    assert not result.ok
    assert checks["contract_consistency"]["ok"]
    assert not checks["reparse"]["ok"]


def test_unknown_op_fails_reparse() -> None:
    result = run_canary(markdown=_markdown(requires=[], provides=[], invalidates=[], sequence=[{"op": "nope"}]))
    assert not _checks(result)["reparse"]["ok"]


def test_reserved_builtin_name_requires_allow(tmp_path) -> None:
    skill_dir = _write_skill(tmp_path, "visual_pick", _markdown(name="visual_pick", sequence=_CLOSE))
    blocked = run_canary(skill_dir)
    assert not blocked.ok
    assert not _checks(blocked)["name_safe"]["ok"]
    allowed = run_canary(skill_dir, allow_builtin=True)
    assert allowed.ok


def test_transport_capability_gate_matches_registry() -> None:
    disjoint = run_canary(SKILLS_DIR / "transport", capabilities=["grasp.parallel"])
    assert not disjoint.ok
    assert not _checks(disjoint)["capability_gate"]["ok"]
    overlap = run_canary(SKILLS_DIR / "transport", capabilities=["motion.base"])
    assert overlap.ok
    unfiltered = run_canary(SKILLS_DIR / "transport")
    assert unfiltered.ok
    assert "does not filter" in _checks(unfiltered)["capability_gate"]["detail"]


def test_missing_skill_file_fails_load_and_does_not_raise(tmp_path) -> None:
    result = run_canary(tmp_path / "empty_skill")
    checks = _checks(result)
    assert not result.ok
    assert not checks["load"]["ok"]
    assert all(not checks[name]["ok"] for name in ("contract_consistency", "reparse", "capability_gate", "name_safe"))
    assert "not run" in checks["reparse"]["detail"]


def test_unknown_frontmatter_token_fails_load() -> None:
    result = run_canary(markdown=_markdown(requires=["not.a.token"], sequence=_CLOSE))
    assert not result.ok
    assert not _checks(result)["load"]["ok"]
    assert "unknown state token" in _checks(result)["load"]["detail"]


def test_run_canary_requires_exactly_one_source(tmp_path) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        run_canary()
    with pytest.raises(ValueError, match="exactly one"):
        run_canary(tmp_path, markdown="---\nname: x\n---\n")


def test_cli_smoke(tmp_path, capsys) -> None:
    code = canary_main([str(SKILLS_DIR / "visual_pick"), "--capabilities", "grasp.parallel", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["ok"] is True
    assert {item["name"] for item in payload["checks"]} == {
        "load",
        "contract_consistency",
        "reparse",
        "capability_gate",
        "name_safe",
    }

    bad = _write_skill(tmp_path, "grasp_block", _markdown(provides=["body.home"], sequence=_CLOSE))
    assert canary_main([str(bad / "SKILL.md")]) == 2
    text = capsys.readouterr()
    assert text.out.startswith("FAIL\n")
    assert "  [FAIL] contract_consistency:" in text.out

    draft = tmp_path / "grasp_block.md"
    draft.write_text(_markdown(sequence=_CLOSE), encoding="utf-8")
    assert canary_main([str(draft), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    assert canary_main([]) == 1
    assert "error:" in capsys.readouterr().err
    assert canary_main([str(tmp_path / "missing")]) == 1
    missing = capsys.readouterr()
    assert missing.out == ""
    assert missing.err.startswith("error: not found:")


def test_dir_and_markdown_reject_the_same_broken_frontmatter(tmp_path) -> None:
    text = "---\nname: bad_skill\nrequires: [payload.clear\n---\n\nProse only.\n"
    skill_dir = tmp_path / "bad_skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
    from_dir = run_canary(skill_dir)
    from_md = run_canary(markdown=text)
    assert not from_dir.ok
    assert not from_md.ok
    assert _checks(from_dir)["load"]["detail"] == _checks(from_md)["load"]["detail"]
    assert _checks(from_dir)["load"]["detail"] == "frontmatter name is missing"
    assert "not run" in _checks(from_dir)["contract_consistency"]["detail"]
    assert "matches" not in _checks(from_dir)["contract_consistency"]["detail"]
    assert canary_main([str(skill_dir)]) == 2


def test_dir_without_name_or_frontmatter_fails_load(tmp_path) -> None:
    unnamed = "---\ndescription: no name\nrequires: [payload.clear]\n---\n\nProse.\n"
    skill_dir = tmp_path / "grasp_block"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(unnamed, encoding="utf-8")
    unnamed_result = run_canary(skill_dir)
    assert not unnamed_result.ok
    assert _checks(unnamed_result)["load"]["detail"] == "frontmatter name is missing"

    prose = tmp_path / "prose_only"
    prose.mkdir()
    (prose / "SKILL.md").write_text("# prose only\n", encoding="utf-8")
    prose_result = run_canary(prose)
    assert not prose_result.ok
    assert _checks(prose_result)["load"]["detail"] == run_canary(markdown="# prose only\n").checks[0]["detail"]


def test_dir_prose_with_named_frontmatter_passes(tmp_path) -> None:
    skill_dir = _write_skill(tmp_path, "grasp_block", _markdown(body="Prose only, no fence."))
    result = run_canary(skill_dir)
    assert result.ok
    assert "no workflow" in _checks(result)["contract_consistency"]["detail"]


@pytest.mark.parametrize("effector", ["", 1])
def test_bad_effector_fails_gates_not_usage(tmp_path, capsys, effector) -> None:
    sequence = [{"op": "close_gripper", "params": {"effector": effector}}]
    result = run_canary(markdown=_markdown(sequence=sequence))
    checks = _checks(result)
    assert not result.ok
    assert checks["load"]["ok"]
    assert not checks["contract_consistency"]["ok"]
    assert not checks["reparse"]["ok"]
    assert checks["contract_consistency"]["detail"].startswith("ValueError:")
    assert checks["reparse"]["detail"] == checks["contract_consistency"]["detail"]
    assert "effector must be a nonempty name" in checks["reparse"]["detail"]

    skill_dir = _write_skill(tmp_path, "grasp_block", _markdown(sequence=sequence))
    assert canary_main([str(skill_dir), "--json"]) == 2
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    by_name = {item["name"]: item for item in payload["checks"]}
    assert by_name["contract_consistency"]["ok"] is False
    assert by_name["reparse"]["ok"] is False
    assert "error:" not in captured.err


def test_invalid_utf8_is_a_content_failure_for_dir_skill_and_draft(tmp_path, capsys) -> None:
    payload = b"\xff\xfe not utf-8"
    skill_dir = tmp_path / "grasp_block"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_bytes(payload)
    from_dir = run_canary(skill_dir)
    assert not from_dir.ok
    assert "UnicodeDecodeError" in _checks(from_dir)["load"]["detail"]
    assert "not run" in _checks(from_dir)["reparse"]["detail"]

    assert canary_main([str(skill_dir)]) == 2
    directory_out = capsys.readouterr()
    assert directory_out.out.startswith("FAIL\n")
    assert "UnicodeDecodeError" in directory_out.out
    assert "error:" not in directory_out.err

    skill_md = tmp_path / "other_skill" / "SKILL.md"
    skill_md.parent.mkdir()
    skill_md.write_bytes(payload)
    assert canary_main([str(skill_md)]) == 2
    skill_out = capsys.readouterr()
    assert skill_out.out.startswith("FAIL\n")
    assert "UnicodeDecodeError" in skill_out.out
    assert "error:" not in skill_out.err

    draft = tmp_path / "draft.md"
    draft.write_bytes(payload)
    assert canary_main([str(draft)]) == 2
    draft_out = capsys.readouterr()
    assert draft_out.out.startswith("FAIL\n")
    assert "[FAIL] load:" in draft_out.out
    assert "UnicodeDecodeError" in draft_out.out
    assert "error:" not in draft_out.err
    assert "not run" in draft_out.out


def test_directory_name_must_match_frontmatter_name(tmp_path) -> None:
    mismatch = _write_skill(tmp_path, "good_skill", _markdown(name="other_skill"))
    result = run_canary(mismatch)
    assert not result.ok
    assert "does not match directory 'good_skill'" in _checks(result)["load"]["detail"]
    assert "not run" in _checks(result)["name_safe"]["detail"]
    assert canary_main([str(mismatch)]) == 2

    bad_dir = tmp_path / "Bad-Name"
    bad_dir.mkdir()
    (bad_dir / "SKILL.md").write_text(_markdown(name="good_skill"), encoding="utf-8")
    bad = run_canary(bad_dir)
    assert not _checks(bad)["load"]["ok"]
    assert "does not match directory 'Bad-Name'" in _checks(bad)["load"]["detail"]

    draft = run_canary(markdown=_markdown(name="Bad-Name!"))
    assert _checks(draft)["load"]["ok"]
    assert not _checks(draft)["name_safe"]["ok"]


@pytest.mark.parametrize("raw_name", ["true", "1", "[visual_pick]"])
def test_non_string_frontmatter_name_fails_load(tmp_path, raw_name: str) -> None:
    text = f"---\nname: {raw_name}\ndescription: x\n---\n\nProse.\n"
    from_md = run_canary(markdown=text)
    assert _checks(from_md)["load"]["detail"] == "frontmatter name must be a string"
    skill_dir = tmp_path / "good_skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
    assert _checks(run_canary(skill_dir))["load"]["detail"] == "frontmatter name must be a string"


def test_empty_declared_capabilities_do_not_admit_workflow_ops() -> None:
    blocked = run_canary(
        markdown=_markdown(capabilities=[], sequence=_CLOSE),
        capabilities=["vision.detection"],
    )
    assert not blocked.ok
    gate = _checks(blocked)["capability_gate"]
    assert not gate["ok"]
    assert "grasp.parallel" in gate["detail"]
    assert "vision.detection" in gate["detail"]

    admitted = run_canary(
        markdown=_markdown(capabilities=[], sequence=_CLOSE),
        capabilities=["grasp.parallel"],
    )
    assert admitted.ok


def test_effector_skill_reparses_from_scoped_requires() -> None:
    sequence = [{"op": "close_gripper", "params": {"effector": "left"}}]
    result = run_canary(markdown=_markdown(sequence=sequence))
    assert result.ok
    denied = run_canary(markdown=_markdown(sequence=sequence), initial_tokens=["payload.clear"])
    assert not _checks(denied)["reparse"]["ok"]
    assert "payload.clear:left" in _checks(denied)["reparse"]["detail"]


def test_special_op_is_not_a_silent_pass() -> None:
    sequence = [{"op": "track_detect", "params": {"object_name": "box"}, "bind": "box"}]
    result = run_canary(
        markdown=_markdown(requires=[], provides=[], invalidates=[], sequence=sequence),
    )
    assert not result.ok
    checks = _checks(result)
    assert not checks["contract_consistency"]["ok"]
    assert not checks["reparse"]["ok"]
    assert "track_detect" in checks["contract_consistency"]["detail"]
    assert "track_detect" in checks["reparse"]["detail"]
    assert "matches" not in checks["contract_consistency"]["detail"]


def test_allowed_ops_does_not_keep_the_rest_of_the_vocabulary() -> None:
    restricted = run_canary(markdown=_markdown(sequence=_CLOSE), allowed_ops=["open_gripper"])
    assert not _checks(restricted)["reparse"]["ok"]
    assert "close_gripper" in _checks(restricted)["reparse"]["detail"]

    def bare(**_kwargs: object) -> None:
        return None

    overlaid = run_canary(markdown=_markdown(sequence=_CLOSE), allowed_ops={"open_gripper": bare})
    assert not _checks(overlaid)["reparse"]["ok"]
    assert "close_gripper" in _checks(overlaid)["reparse"]["detail"]

    held = run_canary(markdown=_markdown(sequence=_CLOSE), allowed_ops=["close_gripper"])
    assert held.ok


@pytest.mark.parametrize("detect", ["x", 1, ["close_gripper"]])
def test_loop_detect_must_be_an_object(detect) -> None:
    sequence = [{"loop": {"detect": detect, "body": [{"op": "close_gripper"}]}}]
    result = run_canary(markdown=_markdown(sequence=sequence))
    assert not result.ok
    assert _checks(result)["load"]["ok"]
    assert not _checks(result)["reparse"]["ok"]
    with pytest.raises(SequenceError, match="loop.detect must be an object"):
        parse_sequence(sequence, allowed_ops={"close_gripper"})


def test_loop_detect_cli_does_not_traceback(tmp_path, capsys) -> None:
    sequence = [{"loop": {"detect": "x", "body": [{"op": "close_gripper"}]}}]
    skill_dir = _write_skill(tmp_path, "grasp_block", _markdown(sequence=sequence))
    assert canary_main([str(skill_dir)]) == 2
    captured = capsys.readouterr()
    assert captured.out.startswith("FAIL\n")
    assert "Traceback" not in captured.out
    assert "Traceback" not in captured.err
    assert "error:" not in captured.err


def test_mixed_workflow_capability_is_all_of() -> None:
    """locate_for_grasp plus close_gripper needs both capabilities, not either."""
    sequence = [
        {
            "loop": {
                "detect": {"op": "locate_for_grasp", "params": {"object_name": "box"}},
                "body": [{"op": "close_gripper"}],
            }
        }
    ]
    markdown = _markdown(
        capabilities=[],
        requires=[],
        provides=[],
        invalidates=["payload.clear"],
        sequence=sequence,
    )
    only_detection = run_canary(markdown=markdown, capabilities=["vision.detection"])
    detection_gate = _checks(only_detection)["capability_gate"]
    assert not only_detection.ok
    assert not detection_gate["ok"]
    assert "grasp.parallel" in detection_gate["detail"]
    assert "missing" in detection_gate["detail"]

    only_grasp = run_canary(markdown=markdown, capabilities=["grasp.parallel"])
    grasp_gate = _checks(only_grasp)["capability_gate"]
    assert not only_grasp.ok
    assert not grasp_gate["ok"]
    assert "vision.detection" in grasp_gate["detail"]
    assert "missing" in grasp_gate["detail"]

    neither = run_canary(markdown=markdown, capabilities=["motion.base"])
    assert not _checks(neither)["capability_gate"]["ok"]

    both = run_canary(markdown=markdown, capabilities=["vision.detection", "grasp.parallel"])
    assert both.ok
    assert "all present" in _checks(both)["capability_gate"]["detail"]


def test_broken_json_fence_fails_both_sequence_gates() -> None:
    result = run_canary(markdown=_markdown(body="```json\n{not json\n```\n"))
    checks = _checks(result)
    assert not checks["contract_consistency"]["ok"]
    assert not checks["reparse"]["ok"]
    assert "did not parse" in checks["contract_consistency"]["detail"]


def test_out_receives_usage_diagnostics(capsys) -> None:
    buf = io.StringIO()
    assert canary_main([], out=buf) == 1
    text = buf.getvalue()
    assert "usage:" in text
    assert "error:" in text
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_relative_skill_md_and_dot_match_directory_name(tmp_path, monkeypatch, capsys) -> None:
    skill_dir = _write_skill(tmp_path, "grasp_block", _markdown(body="Prose only, no fence."))
    monkeypatch.chdir(skill_dir)

    assert canary_main(["SKILL.md"]) == 0
    skill_out = capsys.readouterr().out
    assert skill_out.startswith("PASS\n")
    assert "[pass] load:" in skill_out
    assert "does not match directory" not in skill_out

    assert canary_main(["."]) == 0
    dot_out = capsys.readouterr().out
    assert dot_out.startswith("PASS\n")
    assert "[pass] load:" in dot_out
    assert "does not match directory" not in dot_out


def test_directory_name_match_uses_stripped_frontmatter_name(tmp_path) -> None:
    text = _markdown(body="Prose only, no fence.").replace("name: grasp_block", 'name: " grasp_block "')
    skill_dir = _write_skill(tmp_path, "grasp_block", text)
    result = run_canary(skill_dir)
    assert _checks(result)["load"]["ok"]
    assert result.ok


@pytest.mark.parametrize(
    ("field", "raw"),
    [
        ("requires", "payload.clear"),
        ("provides", "payload.held"),
        ("invalidates", "payload.clear"),
        ("capabilities", "grasp.parallel"),
        ("requires_capabilities", "vision.eye_in_hand"),
        ("requires_capabilities", "null"),
        ("excludes_capabilities", "vision.eye_to_hand"),
        ("excludes_capabilities", "null"),
        ("may_require", "payload.clear"),
        ("may_require", "null"),
    ],
)
def test_scalar_frontmatter_field_fails_load(field: str, raw: str) -> None:
    text = f"---\nname: grasp_block\n{field}: {raw}\n---\n\nProse only.\n"
    result = run_canary(markdown=text)
    assert not result.ok
    detail = _checks(result)["load"]["detail"]
    assert detail == f"ValueError: frontmatter {field} must be a list"
    assert "not run" in _checks(result)["contract_consistency"]["detail"]
    assert "not run" in _checks(result)["capability_gate"]["detail"]


def test_scalar_requires_fails_load_from_a_directory(tmp_path) -> None:
    text = "---\nname: grasp_block\nrequires: payload.clear\n---\n\nProse only.\n"
    skill_dir = _write_skill(tmp_path, "grasp_block", text)
    result = run_canary(skill_dir)
    assert _checks(result)["load"]["detail"] == "ValueError: frontmatter requires must be a list"
    assert not result.ok


@pytest.mark.parametrize("raw", ['"false"', '"true"'])
def test_string_invalidates_locations_fails_load(raw: str) -> None:
    text = f"---\nname: grasp_block\ninvalidates_locations: {raw}\n---\n\nProse only.\n"
    result = run_canary(markdown=text)
    assert not result.ok
    assert _checks(result)["load"]["detail"] == "ValueError: frontmatter invalidates_locations must be a bool"
    assert "not run" in _checks(result)["reparse"]["detail"]
    assert "matches" not in _checks(result)["contract_consistency"]["detail"]


def test_requires_capabilities_must_name_known_capabilities() -> None:
    unknown = "---\nname: grasp_block\nrequires_capabilities: [not_a_capability]\n---\n\nProse only.\n"
    result = run_canary(markdown=unknown)
    assert not _checks(result)["load"]["ok"]
    assert "unknown capability" in _checks(result)["load"]["detail"]

    bad_item = "---\nname: grasp_block\nrequires_capabilities: [1]\n---\n\nProse only.\n"
    item_result = run_canary(markdown=bad_item)
    assert (
        _checks(item_result)["load"]["detail"]
        == "ValueError: frontmatter requires_capabilities must be a list of strings"
    )

    unknown_excludes = "---\nname: grasp_block\nexcludes_capabilities: [not_a_capability]\n---\n\nProse only.\n"
    excludes_result = run_canary(markdown=unknown_excludes)
    assert not _checks(excludes_result)["load"]["ok"]
    assert "unknown capability" in _checks(excludes_result)["load"]["detail"]

    bad_excludes = "---\nname: grasp_block\nexcludes_capabilities: [1]\n---\n\nProse only.\n"
    bad_excludes_result = run_canary(markdown=bad_excludes)
    assert (
        _checks(bad_excludes_result)["load"]["detail"]
        == "ValueError: frontmatter excludes_capabilities must be a list of strings"
    )

    bad_may = "---\nname: grasp_block\nmay_require: [not.a.token]\n---\n\nProse only.\n"
    may_result = run_canary(markdown=bad_may)
    assert "unknown state token" in _checks(may_result)["load"]["detail"]


def test_requires_capabilities_is_an_all_of_gate() -> None:
    text = _markdown(sequence=_CLOSE).replace(
        "requires: [payload.clear]",
        "requires: [payload.clear]\nrequires_capabilities: [grasp.parallel, vision.detection]",
    )
    missing = run_canary(markdown=text, capabilities=["grasp.parallel"])
    detail = _checks(missing)["capability_gate"]["detail"]
    assert not _checks(missing)["capability_gate"]["ok"]
    assert "vision.detection" in detail
    assert "requires_capabilities" in detail

    present = run_canary(markdown=text, capabilities=["grasp.parallel", "vision.detection"])
    assert present.ok
    assert "requires_capabilities" in _checks(present)["capability_gate"]["detail"]


def test_both_camera_mounts_fail_the_capability_gate() -> None:
    result = run_canary(
        markdown=_markdown(sequence=_CLOSE),
        capabilities=["grasp.parallel", "vision.eye_in_hand", "vision.eye_to_hand"],
    )
    detail = _checks(result)["capability_gate"]["detail"]
    assert not _checks(result)["capability_gate"]["ok"]
    assert "mutually exclusive" in detail


def test_declared_capabilities_stay_a_gate_beside_the_workflow() -> None:
    sequence = [{"op": "get_image"}, {"op": "close_gripper"}]
    markdown = _markdown(capabilities=["motion.base"], sequence=sequence)

    camera_only = run_canary(markdown=markdown, capabilities=["vision.camera"])
    camera_gate = _checks(camera_only)["capability_gate"]
    assert not camera_only.ok
    assert not camera_gate["ok"]
    assert "declared requires any of ['motion.base']" in camera_gate["detail"]
    assert "vision.camera" in camera_gate["detail"]

    workflow_caps_only = run_canary(markdown=markdown, capabilities=["vision.camera", "grasp.parallel"])
    workflow_gate = _checks(workflow_caps_only)["capability_gate"]
    assert not workflow_caps_only.ok
    assert "declared requires any of ['motion.base']" in workflow_gate["detail"]
    assert "missing" not in workflow_gate["detail"]

    admitted = run_canary(
        markdown=markdown,
        capabilities=["motion.base", "vision.camera", "grasp.parallel"],
    )
    assert admitted.ok
    assert "declared overlap ['motion.base']" in _checks(admitted)["capability_gate"]["detail"]
    assert "all present" in _checks(admitted)["capability_gate"]["detail"]


def test_authorized_special_op_skips_contract_and_checks_schema(tmp_path, capsys) -> None:
    sequence = [{"op": "track_detect", "params": {"object_name": "box"}, "bind": "box"}]
    markdown = _markdown(requires=[], provides=[], invalidates=[], sequence=sequence)

    blocked = run_canary(markdown=markdown)
    assert not _checks(blocked)["contract_consistency"]["ok"]
    assert not _checks(blocked)["reparse"]["ok"]
    assert "schema only" not in _checks(blocked)["contract_consistency"]["detail"]

    allowed = run_canary(markdown=markdown, special_ops=["track_detect"])
    assert allowed.ok
    assert "contract skipped, schema only" in _checks(allowed)["contract_consistency"]["detail"]
    assert _checks(allowed)["reparse"]["ok"]

    other_op = run_canary(markdown=markdown, special_ops=["track_grasp"])
    assert not _checks(other_op)["contract_consistency"]["ok"]
    assert not _checks(other_op)["reparse"]["ok"]

    bad_schema = [{"op": "track_detect", "params": {"object_name": "box"}}]
    schema = run_canary(
        markdown=_markdown(requires=[], provides=[], invalidates=[], sequence=bad_schema),
        special_ops=["track_detect"],
    )
    assert _checks(schema)["contract_consistency"]["ok"]
    assert "schema only" in _checks(schema)["contract_consistency"]["detail"]
    assert not _checks(schema)["reparse"]["ok"]
    assert "bind" in _checks(schema)["reparse"]["detail"]

    ordinary = run_canary(
        markdown=_markdown(provides=["payload.clear"], sequence=_CLOSE),
        special_ops=["track_detect"],
    )
    assert not _checks(ordinary)["contract_consistency"]["ok"]
    assert "provides" in _checks(ordinary)["contract_consistency"]["detail"]
    assert "schema only" not in _checks(ordinary)["contract_consistency"]["detail"]

    skill_dir = _write_skill(tmp_path, "grasp_block", markdown)
    assert canary_main([str(skill_dir)]) == 2
    assert "FAIL" in capsys.readouterr().out
    assert canary_main([str(skill_dir), "--special-ops", "track_detect"]) == 0
    assert capsys.readouterr().out.startswith("PASS\n")
    assert canary_main([str(skill_dir), "--special-ops", "track_grasp"]) == 2


def test_track_grasp_authorization_checks_its_schema() -> None:
    good = [{"op": "track_grasp", "params": {"object_name": "box", "approach_mm": 40}, "bind": "box"}]
    markdown = _markdown(requires=[], provides=[], invalidates=[], sequence=good)
    assert not run_canary(markdown=markdown).ok
    assert run_canary(markdown=markdown, special_ops=["track_grasp"]).ok

    missing_approach = [{"op": "track_grasp", "params": {"object_name": "box"}, "bind": "box"}]
    rejected = run_canary(
        markdown=_markdown(requires=[], provides=[], invalidates=[], sequence=missing_approach),
        special_ops=["track_grasp"],
    )
    assert _checks(rejected)["contract_consistency"]["ok"]
    assert not _checks(rejected)["reparse"]["ok"]
    assert "approach_mm" in _checks(rejected)["reparse"]["detail"]


def test_track_grasp_base_only_fails_capability_gate(tmp_path, capsys) -> None:
    sequence = [{"op": "track_grasp", "params": {"object_name": "box", "approach_mm": 40}, "bind": "box"}]
    markdown = _markdown(requires=[], provides=[], invalidates=[], sequence=sequence)
    result = run_canary(markdown=markdown, special_ops=["track_grasp"], capabilities=["motion.base"])
    checks = _checks(result)
    assert not result.ok
    assert checks["contract_consistency"]["ok"]
    assert "contract skipped, schema only" in checks["contract_consistency"]["detail"]
    assert checks["reparse"]["ok"]
    gate = checks["capability_gate"]
    assert not gate["ok"]
    assert "motion.servo" in gate["detail"]
    assert "vision.detection" in gate["detail"]
    assert "vision.eye_to_hand" in gate["detail"]
    assert "motion.base" in gate["detail"]

    skill_dir = _write_skill(tmp_path, "grasp_block", markdown)
    assert canary_main([str(skill_dir), "--special-ops", "track_grasp", "--capabilities", "motion.base"]) == 2
    assert "FAIL" in capsys.readouterr().out


def test_special_op_passes_when_required_capabilities_are_present() -> None:
    detect = [{"op": "track_detect", "params": {"object_name": "box"}, "bind": "box"}]
    detected = run_canary(
        markdown=_markdown(requires=[], provides=[], invalidates=[], sequence=detect),
        special_ops=["track_detect"],
        capabilities=["motion.servo", "vision.detection"],
    )
    assert detected.ok
    assert "contract skipped, schema only" in _checks(detected)["contract_consistency"]["detail"]
    assert "all present" in _checks(detected)["capability_gate"]["detail"]

    grasp = [{"op": "track_grasp", "params": {"object_name": "box", "approach_mm": 40}, "bind": "box"}]
    grasp_md = _markdown(requires=[], provides=[], invalidates=[], sequence=grasp)
    servo = ["motion.servo", "vision.detection", "vision.eye_to_hand"]
    parallel = run_canary(
        markdown=grasp_md,
        special_ops=["track_grasp"],
        capabilities=[*servo, "grasp.parallel"],
    )
    assert parallel.ok
    assert "contract skipped, schema only" in _checks(parallel)["contract_consistency"]["detail"]
    assert "grasp.parallel" in _checks(parallel)["capability_gate"]["detail"]

    suction = run_canary(
        markdown=grasp_md,
        special_ops=["track_grasp"],
        capabilities=[*servo, "grasp.suction"],
    )
    assert suction.ok
    assert "grasp.suction" in _checks(suction)["capability_gate"]["detail"]

    no_grasp = run_canary(markdown=grasp_md, special_ops=["track_grasp"], capabilities=servo)
    assert not no_grasp.ok
    assert _checks(no_grasp)["contract_consistency"]["ok"]
    assert "schema only" in _checks(no_grasp)["contract_consistency"]["detail"]
    assert _checks(no_grasp)["reparse"]["ok"]
    gate = _checks(no_grasp)["capability_gate"]
    assert not gate["ok"]
    assert "grasp.parallel" in gate["detail"]
    assert "grasp.suction" in gate["detail"]


def test_frontmatter_excludes_capabilities_gate_stands_alone() -> None:
    """A prose skill with only excludes_capabilities still drops a robot that has one."""
    text = (
        "---\n"
        "name: drop_eye\n"
        "description: Prose skill with no workflow.\n"
        "excludes_capabilities: [vision.eye_to_hand]\n"
        "---\n\n"
        "Prose only.\n"
    )
    blocked = run_canary(
        markdown=text,
        capabilities=["motion.servo", "vision.detection", "vision.eye_to_hand"],
    )
    gate = _checks(blocked)["capability_gate"]
    assert not blocked.ok
    assert not gate["ok"]
    assert "excludes_capabilities" in gate["detail"]
    assert "vision.eye_to_hand" in gate["detail"]

    clear = run_canary(markdown=text, capabilities=["motion.servo", "vision.detection"])
    assert clear.ok
    detail = _checks(clear)["capability_gate"]["detail"]
    assert "excludes_capabilities" in detail
    assert "absent" in detail

    unfiltered = run_canary(markdown=text)
    assert unfiltered.ok
    assert "does not filter" in _checks(unfiltered)["capability_gate"]["detail"]


def test_workflow_exclusion_is_not_repeated_for_the_same_frontmatter_cap() -> None:
    """track_detect's none_of and the same frontmatter name are one failure."""
    sequence = [{"op": "track_detect", "params": {"object_name": "box"}, "bind": "box"}]
    markdown = _markdown(
        requires=[],
        provides=[],
        invalidates=[],
        excludes_capabilities=["vision.eye_to_hand"],
        sequence=sequence,
    )
    eye = ["motion.servo", "vision.detection", "vision.eye_to_hand"]
    result = run_canary(markdown=markdown, special_ops=["track_detect"], capabilities=eye)
    gate = _checks(result)["capability_gate"]
    assert not result.ok
    assert not gate["ok"]
    assert "track_detect excludes" in gate["detail"]
    assert "vision.eye_to_hand" in gate["detail"]
    assert "excludes_capabilities" not in gate["detail"]

    extra = _markdown(
        requires=[],
        provides=[],
        invalidates=[],
        excludes_capabilities=["vision.eye_to_hand", "vision.camera"],
        sequence=sequence,
    )
    both = run_canary(
        markdown=extra,
        special_ops=["track_detect"],
        capabilities=[*eye, "vision.camera"],
    )
    both_gate = _checks(both)["capability_gate"]
    assert not both_gate["ok"]
    assert "track_detect excludes" in both_gate["detail"]
    assert "excludes_capabilities" in both_gate["detail"]
    assert "present ['vision.camera']" in both_gate["detail"]


def test_track_detect_fails_on_eye_to_hand_caps(tmp_path, capsys) -> None:
    """so101-like caps satisfy servo+detection, but eye-to-hand withholds track_detect."""
    sequence = [{"op": "track_detect", "params": {"object_name": "box"}, "bind": "box"}]
    markdown = _markdown(requires=[], provides=[], invalidates=[], sequence=sequence)
    so101 = ["motion.servo", "vision.detection", "vision.eye_to_hand", "grasp.parallel"]

    result = run_canary(markdown=markdown, special_ops=["track_detect"], capabilities=so101)
    checks = _checks(result)
    assert not result.ok
    assert checks["load"]["ok"]
    assert checks["contract_consistency"]["ok"]
    assert checks["reparse"]["ok"]
    assert checks["name_safe"]["ok"]
    gate = checks["capability_gate"]
    assert not gate["ok"]
    assert "track_detect" in gate["detail"]
    assert "vision.eye_to_hand" in gate["detail"]
    assert "track_grasp" in gate["detail"]

    eye_to_hand_only = ["motion.servo", "vision.detection", "vision.eye_to_hand"]
    withheld = run_canary(markdown=markdown, special_ops=["track_detect"], capabilities=eye_to_hand_only)
    assert not withheld.ok
    assert "vision.eye_to_hand" in _checks(withheld)["capability_gate"]["detail"]

    admitted = run_canary(
        markdown=markdown,
        special_ops=["track_detect"],
        capabilities=["motion.servo", "vision.detection"],
    )
    assert admitted.ok

    grasp = [{"op": "track_grasp", "params": {"object_name": "box", "approach_mm": 40}, "bind": "box"}]
    grasped = run_canary(
        markdown=_markdown(requires=[], provides=[], invalidates=[], sequence=grasp),
        special_ops=["track_grasp"],
        capabilities=so101,
    )
    assert grasped.ok

    skill_dir = _write_skill(tmp_path, "grasp_block", markdown)
    code = canary_main(
        [
            str(skill_dir),
            "--special-ops",
            "track_detect",
            "--capabilities",
            "motion.servo,vision.detection,vision.eye_to_hand,grasp.parallel",
        ]
    )
    assert code == 2
    assert "FAIL" in capsys.readouterr().out


def test_mixed_special_workflow_still_checks_ordinary_contract() -> None:
    sequence = [
        {"op": "track_detect", "params": {"object_name": "box"}, "bind": "box"},
        {"op": "home"},
    ]
    hidden = run_canary(
        markdown=_markdown(
            requires=[],
            provides=[],
            invalidates=[],
            invalidates_locations=False,
            sequence=sequence,
        ),
        special_ops=["track_detect"],
    )
    assert not hidden.ok
    contract = _checks(hidden)["contract_consistency"]
    assert not contract["ok"]
    assert "provides" in contract["detail"]
    assert "body.home" in contract["detail"]
    assert "invalidates_locations" in contract["detail"]
    assert "schema only" not in contract["detail"]
    assert _checks(hidden)["reparse"]["ok"]

    matched = run_canary(
        markdown=_markdown(
            requires=[],
            provides=["body.home"],
            invalidates=[],
            invalidates_locations=True,
            sequence=sequence,
        ),
        special_ops=["track_detect"],
        capabilities=["motion.servo", "vision.detection"],
    )
    assert matched.ok
    assert "matches" in _checks(matched)["contract_consistency"]["detail"]
    assert "schema only" not in _checks(matched)["contract_consistency"]["detail"]
    assert "all present" in _checks(matched)["capability_gate"]["detail"]


def test_unknown_special_op_is_usage_before_reparse(tmp_path, capsys) -> None:
    markdown = _markdown(sequence=_CLOSE)
    with pytest.raises(ValueError, match=r"unknown special ops: \['track_detectt'\]"):
        run_canary(markdown=markdown, special_ops=["track_detectt"])

    skill_dir = _write_skill(tmp_path, "grasp_block", markdown)
    assert canary_main([str(skill_dir), "--special-ops", "track_detectt"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error:")
    assert "track_detectt" in captured.err
    assert "FAIL" not in captured.out


def test_invalidates_mismatch_fails_contract() -> None:
    result = run_canary(markdown=_markdown(invalidates=[], sequence=_CLOSE))
    checks = _checks(result)
    assert not checks["contract_consistency"]["ok"]
    assert "invalidates" in checks["contract_consistency"]["detail"]
    assert checks["reparse"]["ok"]


def test_invalidates_locations_mismatch_fails_contract() -> None:
    hidden = run_canary(
        markdown=_markdown(
            requires=[],
            provides=["body.home"],
            invalidates=[],
            invalidates_locations=False,
            sequence=[{"op": "home"}],
        )
    )
    assert not _checks(hidden)["contract_consistency"]["ok"]
    assert "invalidates_locations" in _checks(hidden)["contract_consistency"]["detail"]

    declared = run_canary(
        markdown=_markdown(
            requires=[],
            provides=["body.home"],
            invalidates=[],
            invalidates_locations=True,
            sequence=[{"op": "home"}],
        )
    )
    assert declared.ok


def test_loop_contract_matches_every_ending() -> None:
    """One pass would require payload.clear and provide payload.held.

    The first detect can end the loop before close_gripper runs, so that pair
    is not the skill contract. provides stays empty; payload.clear is only
    invalidated when the body does run.
    """
    sequence = [
        {
            "loop": {
                "detect": {"op": "locate_for_grasp", "params": {"object_name": "box"}},
                "body": [{"op": "close_gripper"}],
            }
        }
    ]
    wrong = run_canary(markdown=_markdown(provides=["body.home"], sequence=sequence))
    assert not _checks(wrong)["contract_consistency"]["ok"]
    assert "provides" in _checks(wrong)["contract_consistency"]["detail"]

    single_pass = run_canary(
        markdown=_markdown(sequence=sequence),
        capabilities=["vision.detection", "grasp.parallel"],
    )
    assert not _checks(single_pass)["contract_consistency"]["ok"]
    assert "requires" in _checks(single_pass)["contract_consistency"]["detail"]
    assert "provides" in _checks(single_pass)["contract_consistency"]["detail"]

    matched = run_canary(
        markdown=_markdown(
            requires=[],
            provides=[],
            invalidates=["payload.clear"],
            sequence=sequence,
        ),
        capabilities=["vision.detection", "grasp.parallel"],
    )
    assert matched.ok


def test_object_sequence_fence_is_a_workflow() -> None:
    body = "```json\n" + json.dumps({"sequence": _CLOSE}) + "\n```\n"
    result = run_canary(markdown=_markdown(body=body))
    assert result.ok
    assert "matches" in _checks(result)["contract_consistency"]["detail"]


def test_broken_fence_is_skipped_when_a_later_fence_has_the_workflow() -> None:
    body = "```json\n{not json\n```\n\n```json\n" + json.dumps(_CLOSE) + "\n```\n"
    result = run_canary(markdown=_markdown(body=body))
    assert result.ok
    assert "matches" in _checks(result)["contract_consistency"]["detail"]


def test_broken_fence_fails_when_no_workflow_list_follows() -> None:
    body = '```json\n{not json\n```\n\n```json\n{"example": true}\n```\n'
    result = run_canary(markdown=_markdown(body=body))
    checks = _checks(result)
    assert not checks["contract_consistency"]["ok"]
    assert not checks["reparse"]["ok"]
    assert "did not parse" in checks["contract_consistency"]["detail"]


def test_canary_does_not_import_distill_or_the_cli() -> None:
    import jiuwensymbiosis.agent.fast.canary as canary_mod
    from pathlib import Path

    source = Path(canary_mod.__file__).read_text(encoding="utf-8")
    assert "agent.fast.distill" not in source
    assert "jiuwensymbiosis.cli" not in source
