# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Mock eval suite: gripper setup, a deterministic sequence, and outcome checks."""

from __future__ import annotations

import json

import pytest

from jiuwensymbiosis.agent.eval_suite import eval_main, load_suite, run_suite


def test_setup_and_sequence_are_judged_on_the_mock() -> None:
    report = run_suite(
        [
            {
                "name": "held",
                "setup": {"gripper": "held"},
                "checks": {"require_tokens": ["payload.held"], "forbid_tokens": ["payload.clear"]},
            },
            {
                "name": "close-then-hold",
                "sequence": [{"op": "close_gripper", "params": {}}],
                "checks": {"require_tokens": ["payload.held"], "sequence_ok": True},
            },
            {
                "name": "block",
                "checks": {
                    "entity": {"name": "block", "exists": True, "z_min_mm": 10, "z_max_mm": 30},
                    "sequence_ok": False,
                },
            },
        ]
    )
    assert report.ok, report.cases
    assert report.passed == 3 and report.failed == 0


def test_failed_case_is_reported_and_does_not_raise() -> None:
    report = run_suite(
        [
            {
                "name": "still-empty",
                "setup": {"gripper": "clear"},
                "checks": {"require_tokens": ["payload.held"]},
            }
        ]
    )
    assert not report.ok
    assert report.failed == 1
    assert any("payload.held" in line for line in report.cases[0]["failed"])


def test_illegal_suite_raises() -> None:
    with pytest.raises(ValueError):
        load_suite([{"checks": {"require_tokens": ["payload.clear"]}}])
    with pytest.raises(ValueError, match="gripper"):
        load_suite([{"name": "bad", "setup": {"gripper": "maybe"}, "checks": {}}])
    with pytest.raises(ValueError):
        load_suite([])


def test_cli_suite_exit_codes(tmp_path, capsys) -> None:
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "- name: clear\n"
        "  setup:\n"
        "    gripper: clear\n"
        "  checks:\n"
        "    require_tokens: [payload.clear]\n"
        "    sequence_ok: false\n",
        encoding="utf-8",
    )
    code = eval_main(["--suite", str(suite), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["passed"] == 1

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "- name: nope\n  checks:\n    require_tokens: [payload.held]\n    sequence_ok: false\n",
        encoding="utf-8",
    )
    assert eval_main(["--suite", str(bad)]) == 2
    assert eval_main([]) == 1
    assert eval_main(["--suite", str(tmp_path / "missing.yaml")]) == 1
