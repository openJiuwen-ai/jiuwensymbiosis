# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Canary gates: load, contract, reparse, capabilities, and reserved names."""

from __future__ import annotations

import json

import pytest

from jiuwensymbiosis.agent.fast.canary import canary_main, run_canary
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
    skill_dir = _write_skill(tmp_path, "visual_pick", _markdown(sequence=_CLOSE))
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


def test_cli_invalid_utf8_is_usage(tmp_path, capsys) -> None:
    path = tmp_path / "draft.md"
    path.write_bytes(b"\xff\xfe not utf-8")
    assert canary_main([str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error:")
