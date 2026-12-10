# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Thin mock eval: setup, optional deterministic sequence, then outcome checks.

No model is called. Each case builds a MockArm session, optionally opens or
closes the gripper, optionally runs a ``parse_sequence`` / ``run_sequence``
plan, then :func:`jiuwensymbiosis.agent.outcome.evaluate_outcome`.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import yaml

from jiuwensymbiosis.agent.outcome import (
    EXIT_FAILED,
    EXIT_INTERNAL,
    EXIT_OK,
    EXIT_USAGE,
    MockSessionUnavailable,
    UsageError,
    UsageParser,
    build_mock_session,
    evaluate_outcome,
    load_checks,
    machine_output,
)
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

_CASE_KEYS = frozenset({"name", "checks", "setup", "sequence"})
_SETUP_KEYS = frozenset({"gripper"})


@dataclass(frozen=True)
class EvalReport:
    """Pass/fail counts for one suite run."""

    ok: bool
    passed: int
    failed: int
    cases: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        """JSON-able view of the suite."""
        return {
            "ok": self.ok,
            "passed": self.passed,
            "failed": self.failed,
            "cases": list(self.cases),
        }


def load_suite(source: Any) -> list[dict[str, Any]]:
    """Load a suite from a path, a list of cases, or ``{"cases": [...]}``.

    Each case needs ``name`` and ``checks``. ``setup.gripper`` may be ``held``
    or ``clear``. ``sequence`` is an optional action list for the mock runner.

    Raises:
        ValueError: the suite or a nested check spec is illegal.
        OSError: ``source`` is a path that cannot be read.
    """
    if isinstance(source, (str, Path)):
        data = _read_suite(Path(source))
    else:
        data = source
    if isinstance(data, Mapping) and set(data) <= {"cases"} and "cases" in data:
        data = data["cases"]
    if not isinstance(data, list) or not data:
        raise ValueError("suite must be a non-empty list of cases")
    cases: list[dict[str, Any]] = []
    for index, item in enumerate(data):
        cases.append(_canonical_case(item, index))
    return cases


def run_suite(source: Any) -> EvalReport:
    """Run every case on its own mock session. One bad case does not stop the rest."""
    cases = load_suite(source)
    results = [_run_case(case) for case in cases]
    failed = sum(1 for item in results if not item["ok"])
    return EvalReport(
        ok=failed == 0,
        passed=len(results) - failed,
        failed=failed,
        cases=tuple(results),
    )


def eval_main(argv: list[str] | None = None, *, out: TextIO | None = None) -> int:
    """Console-script entry: ``jiuwensymbiosis-eval``.

    Exit ``0`` when every case passes, ``2`` when any case fails, ``1`` on usage
    errors, ``3`` on an unexpected internal error.
    """
    if out is None:
        out = sys.stderr
    parser = UsageParser(
        prog="jiuwensymbiosis-eval",
        description="Run declarative outcome checks against deterministic mock sequences (no model).",
        err_file=out,
    )
    parser.add_argument("--suite", required=True, help="YAML or JSON list of cases.")
    parser.add_argument("--json", action="store_true", help="Emit the summary as JSON.")
    try:
        args = parser.parse_args(argv)
    except UsageError as exc:
        out.write(f"error: {exc}\n")
        return EXIT_USAGE

    with machine_output(args.json) as report_out:
        try:
            report = run_suite(args.suite)
        except (MockSessionUnavailable, OSError, ValueError, yaml.YAMLError) as exc:
            out.write(f"error: {exc}\n")
            return EXIT_USAGE
        except Exception as exc:
            out.write(f"error: internal: {type(exc).__name__}: {exc}\n")
            return EXIT_INTERNAL
        _emit(report, as_json=args.json, out=report_out)
        return EXIT_OK if report.ok else EXIT_FAILED


def _emit(report: EvalReport, *, as_json: bool, out: Any) -> None:
    if as_json:
        json.dump(report.as_dict(), out, ensure_ascii=False, indent=2)
        out.write("\n")
        return
    for case in report.cases:
        mark = "PASS" if case["ok"] else "FAIL"
        out.write(f"{mark} {case['name']}\n")
        for line in case["failed"]:
            out.write(f"  - {line}\n")
    out.write(f"{report.passed} passed, {report.failed} failed\n")


def _read_suite(path: Path) -> Any:
    if not path.is_file():
        raise ValueError(f"suite file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid suite JSON: {exc}") from exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid suite YAML: {exc}") from exc


def _canonical_case(item: Any, index: int) -> dict[str, Any]:
    where = f"case[{index}]"
    if not isinstance(item, Mapping):
        raise ValueError(f"{where} must be a mapping")
    unknown = sorted(set(item) - _CASE_KEYS)
    if unknown:
        raise ValueError(f"{where} has unknown field(s) {unknown}")
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{where} needs a non-empty name")
    if "checks" not in item:
        raise ValueError(f"case {name!r} needs checks")
    checks = load_checks(item["checks"])
    setup = item.get("setup") or {}
    if not isinstance(setup, Mapping):
        raise ValueError(f"case {name!r} setup must be a mapping")
    setup_unknown = sorted(set(setup) - _SETUP_KEYS)
    if setup_unknown:
        raise ValueError(f"case {name!r} setup has unknown field(s) {setup_unknown}")
    gripper = setup.get("gripper")
    if gripper is not None and gripper not in {"held", "clear"}:
        raise ValueError(f"case {name!r} setup.gripper must be 'held' or 'clear'")
    sequence = item.get("sequence")
    if sequence is not None and not isinstance(sequence, list):
        raise ValueError(f"case {name!r} sequence must be a list")
    return {"name": name, "checks": checks, "setup": {"gripper": gripper} if gripper else {}, "sequence": sequence}


def _run_case(case: Mapping[str, Any]) -> dict[str, Any]:
    name = str(case["name"])
    checks = case["checks"]
    try:
        # Import failure is a usage error for the whole command, not one case.
        session = build_mock_session(with_truth=any(spec.get("entity") for spec in checks))
        _apply_setup(session, case.get("setup") or {})
        run_result = _run_sequence(session, case.get("sequence"))
        report = evaluate_outcome(session, checks, run_result=run_result)
    except Exception as exc:  # noqa: BLE001 - one case must not abort the suite
        if isinstance(exc, MockSessionUnavailable):
            raise
        logger.warning("[eval] case %s failed: %s", name, exc)
        return {"name": name, "ok": False, "failed": [f"{type(exc).__name__}: {exc}"], "passed": []}
    return {
        "name": name,
        "ok": report.ok,
        "failed": list(report.failed),
        "passed": list(report.passed),
    }


def _apply_setup(session: Any, setup: Mapping[str, Any]) -> None:
    gripper = setup.get("gripper")
    if gripper is None:
        return
    from jiuwensymbiosis.agent.fast.runner import direct_executor

    op = "close_gripper" if gripper == "held" else "open_gripper"
    result = direct_executor(session.api)(op, {})
    if not result.get("ok"):
        raise RuntimeError(f"setup gripper {gripper} failed: {result.get('reason') or result}")


def _run_sequence(session: Any, sequence: Any) -> dict[str, Any] | None:
    if not sequence:
        return None
    from jiuwensymbiosis.agent.fast.runner import run_sequence
    from jiuwensymbiosis.agent.fast.sequence import parse_sequence
    from jiuwensymbiosis.api.world_state import current_tokens
    from jiuwensymbiosis.tools.robot_control_tool import build_action_index

    index = build_action_index(session.api, env=session.env)
    tokens = current_tokens(session)
    # An empty token set means the mock has not reported payload state yet.
    # Passing it as the initial state would reject a close that the run itself records.
    initial = tokens if tokens else None
    steps = parse_sequence(list(sequence), allowed_ops=index, initial_state=initial)
    return run_sequence(session, steps, recovery_enabled=False)


__all__ = [
    "EvalReport",
    "eval_main",
    "load_suite",
    "run_suite",
]
