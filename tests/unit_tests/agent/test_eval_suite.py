# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Mock eval suite: gripper setup, a deterministic sequence, and outcome checks."""

from __future__ import annotations

import io
import json

import pytest

from jiuwensymbiosis.agent import eval_suite as eval_suite_mod
from jiuwensymbiosis.agent.eval_suite import eval_main, load_suite, run_suite
from jiuwensymbiosis.agent.outcome import EXIT_INTERNAL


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


def test_fresh_mock_forbid_is_unknown() -> None:
    report = run_suite(
        [
            {
                "name": "forbid-held-on-fresh",
                "checks": {"forbid_tokens": ["payload.held"], "sequence_ok": False},
            }
        ]
    )
    assert not report.ok
    assert report.failed == 1
    assert any("unknown" in line for line in report.cases[0]["failed"])


def test_session_build_error_fails_that_case_only(monkeypatch) -> None:
    real = eval_suite_mod.build_mock_session

    def flaky(*, with_truth: bool = False):
        if with_truth:
            raise RuntimeError("scene exploded")
        return real(with_truth=with_truth)

    monkeypatch.setattr(eval_suite_mod, "build_mock_session", flaky)
    report = run_suite(
        [
            {
                "name": "block",
                "checks": {"entity": {"name": "block", "exists": True}, "sequence_ok": False},
            },
            {
                "name": "clear",
                "setup": {"gripper": "clear"},
                "checks": {"require_tokens": ["payload.clear"], "sequence_ok": False},
            },
        ]
    )
    assert not report.ok
    assert report.passed == 1 and report.failed == 1
    assert "scene exploded" in report.cases[0]["failed"][0]
    assert report.cases[1]["ok"]


def test_forbid_token_present_fails_the_case() -> None:
    report = run_suite(
        [
            {
                "name": "held-is-forbidden",
                "setup": {"gripper": "held"},
                "checks": {"forbid_tokens": ["payload.held"]},
            }
        ]
    )
    assert not report.ok
    assert report.failed == 1
    assert any("forbid token payload.held is present" in line for line in report.cases[0]["failed"])


def test_judgement_exception_fails_that_case_only(monkeypatch, tmp_path, capsys) -> None:
    real = eval_suite_mod.evaluate_outcome

    def flaky(session, checks, run_result=None):
        specs = checks if isinstance(checks, list) else [checks]
        if any(isinstance(spec, dict) and spec.get("require_tokens") == ["payload.held"] for spec in specs):
            raise RuntimeError("truth reader broke")
        return real(session, checks, run_result=run_result)

    monkeypatch.setattr(eval_suite_mod, "evaluate_outcome", flaky)
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "- name: boom\n"
        "  checks:\n"
        "    require_tokens: [payload.held]\n"
        "    sequence_ok: false\n"
        "- name: clear\n"
        "  setup:\n"
        "    gripper: clear\n"
        "  checks:\n"
        "    require_tokens: [payload.clear]\n"
        "    sequence_ok: false\n",
        encoding="utf-8",
    )
    code = eval_main(["--suite", str(suite)])
    captured = capsys.readouterr()
    assert code == 2
    assert "Traceback" not in captured.out
    assert "Traceback" not in captured.err
    assert "FAIL boom" in captured.out
    assert "PASS clear" in captured.out
    assert "1 passed, 1 failed" in captured.out


def test_eval_mock_import_failure_is_a_usage_error(monkeypatch, tmp_path, capsys) -> None:
    def broken() -> None:
        raise ImportError("no outcome_session")

    monkeypatch.setattr("jiuwensymbiosis.agent.outcome._import_mock_builder", broken)
    suite = tmp_path / "suite.yaml"
    suite.write_text("- name: one\n  checks:\n    sequence_ok: false\n", encoding="utf-8")
    code = eval_main(["--suite", str(suite)])
    captured = capsys.readouterr()
    assert code == 1
    assert "unavailable" in captured.err
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out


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
        load_suite([{"name": "bad", "setup": {"gripper": "maybe"}, "checks": {"sequence_ok": False}}])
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
    missing = io.StringIO()
    assert eval_main(["--suite", str(tmp_path / "missing.yaml")], out=missing) == 1
    assert "error:" in missing.getvalue()


def test_eval_internal_error_uses_exit_3(monkeypatch, tmp_path) -> None:
    def boom(_source):
        raise RuntimeError("suite exploded")

    monkeypatch.setattr(eval_suite_mod, "run_suite", boom)
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "- name: clear\n  checks:\n    sequence_ok: false\n",
        encoding="utf-8",
    )
    buf = io.StringIO()
    assert eval_main(["--suite", str(suite)], out=buf) == EXIT_INTERNAL
    assert "internal" in buf.getvalue()
