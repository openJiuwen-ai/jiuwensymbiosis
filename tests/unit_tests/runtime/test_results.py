# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for wrapped run-result normalization."""

from __future__ import annotations

import pytest

from jiuwensymbiosis.api.outcome_result import valid_task_outcome
from jiuwensymbiosis.api.outcome_spec import EntitySpec, OutcomeSpec
from jiuwensymbiosis.runtime.results import normalize_result, prepare_publication


@pytest.mark.parametrize(
    ("result", "phase"),
    [
        ({"ok": False, "error": "connection failed"}, "failed"),
        ({"error": "missing success marker"}, "failed"),
        ({"ok": True, "result": {"result_type": "answer", "output": "done"}}, "succeeded"),
        ({"ok": True, "result": {"result_type": "answer", "output": None}}, "succeeded"),
        ({"ok": True, "result": {"result_type": "stopped", "output": "stopped"}}, "cancelled"),
        (
            {"ok": True, "result": {"ok": False, "result_type": "stopped", "output": "stopped"}},
            "cancelled",
        ),
        ({"ok": True, "result": {"result_type": "error", "output": "max iterations"}}, "incomplete"),
        ({"ok": True, "result": {"ok": True, "steps_done": 2, "steps": [{"ok": True}]}}, "succeeded"),
        (
            {
                "ok": True,
                "result": {
                    "ok": False,
                    "steps_done": 1,
                    "steps": [{"op": "locate_for_grasp", "ok": False, "reason": "no depth"}],
                },
            },
            "incomplete",
        ),
        ({"ok": True, "result": {"ok": False, "steps_done": 0, "steps": []}}, "incomplete"),
        (
            {"ok": True, "result": {"ok": False, "reason": "compile_failed: boom", "query": "pick"}},
            "incomplete",
        ),
        ({"ok": True, "result": {"ok": False, "reason": "no_model_spec", "query": "pick"}}, "incomplete"),
        # Inner ok=False with no reason still maps to incomplete (not success).
        ({"ok": True, "result": {"ok": False}}, "incomplete"),
        ({"ok": True, "result": {"ok": 0}}, "incomplete"),
        ({"ok": True, "result": "plain output"}, "succeeded"),
        (None, "failed"),
    ],
)
def test_normalize_result_matches_workbench_status_cases(result, phase):
    assert normalize_result(result) == phase


def test_requested_outcome_required_for_success():
    terminal = {
        "check": "requires.body.home",
        "source": "device_observation",
        "status": "passed",
        "expected": True,
        "actual": True,
    }
    sequence = {**terminal, "check": "sequence_ok", "source": "run_result"}
    good = {
        "run_id": "run",
        "environment": "hardware",
        "status": "passed",
        "task_success": True,
        "execution_ok": True,
        "checks": [sequence, terminal],
    }
    payload = {"ok": True, "steps_done": 1, "steps": [{"ok": True}]}
    wrapper = {"ok": True, "outcome_requested": True, "result": payload}
    assert normalize_result(wrapper) == "incomplete"
    for bad in [
        None,
        {"status": "passed"},
        {**good, "run_id": ""},
        {**good, "environment": "not-an-environment"},
        {**good, "status": "failed"},
        {**good, "task_success": 1},
        {**good, "execution_ok": None},
        {**good, "checks": []},
        {**good, "checks": [sequence]},
        {**good, "checks": [terminal, terminal]},
        {**good, "checks": [None]},
        {**good, "checks": [{**terminal, "status": "failed"}]},
        {**good, "checks": [{**terminal, "actual": None}]},
        {**good, "checks": [{**terminal, "expected": 1}]},
        {**good, "checks": [{**terminal, "check": "requires.unknown"}]},
        {**good, "checks": [{**terminal, "source": "run_result"}]},
        {**good, "checks": [{k: v for k, v in terminal.items() if k != "actual"}]},
    ]:
        payload["outcome"] = bad
        assert normalize_result(wrapper) == "incomplete"
        assert normalize_result({"ok": True, "result": payload}) == "succeeded"
    payload["outcome"] = good
    assert normalize_result(wrapper) == "succeeded"
    spec = OutcomeSpec(sequence_ok=True, requires=("body.home",))
    assert normalize_result(wrapper, spec=spec) == "succeeded"
    for unmarked in ({"ok": True, "result": payload}, {"ok": True, "result": "done"}, {"ok": True}):
        assert normalize_result(unmarked, spec=spec) == "incomplete"
    clean, phase = prepare_publication(wrapper, lambda _: {"ok": True, "result": dict(payload)}, spec=spec)
    assert phase == normalize_result(clean) == "incomplete" and "outcome" not in clean["result"]
    assert normalize_result(wrapper, spec=OutcomeSpec(requires=("payload.held",))) == "incomplete"
    assert normalize_result({**wrapper, "result": {"outcome": good}}) == "incomplete"
    for value in (1, False, None, "true"):
        assert normalize_result({**wrapper, "outcome_requested": value}) == "incomplete"
    assert normalize_result({**wrapper, "result": {**payload, "ok": False}}) == "incomplete"
    assert normalize_result({**wrapper, "result": {**payload, "result_type": "error"}}) == "incomplete"
    assert normalize_result({**wrapper, "result": {**payload, "result_type": "unknown"}}) == "incomplete"
    stopped = {**wrapper, "result": {"ok": False, "steps_done": 1, "result_type": "stopped"}}
    assert normalize_result(stopped) == "cancelled"
    assert normalize_result({**stopped, "ok": False}) == "failed"


@pytest.mark.parametrize(
    ("token", "required", "forbidden", "valid"),
    [
        ("body.home", None, None, False),
        ("payload.held", "left", "left", False),
        ("payload.held", "left", "right", True),
        ("payload.held", "left", ["right"], False),
    ],
)
def test_opposing_passed_checks_are_consistent_only_in_distinct_scopes(token, required, forbidden, valid):
    checks = []
    for field, expected, effector in (("requires", True, required), ("forbids", False, forbidden)):
        item = {
            "check": f"{field}.{token}",
            "status": "passed",
            "source": "device_observation",
            "expected": expected,
            "actual": expected,
        }
        if effector is not None:
            item["effector"] = effector
        checks.append(item)
    task = {
        "run_id": "run",
        "environment": "hardware",
        "status": "passed",
        "task_success": True,
        "execution_ok": True,
        "checks": checks,
    }
    wrapper = {"ok": True, "outcome_requested": True, "result": {"result_type": "answer", "outcome": task}}
    assert valid_task_outcome(task) is valid
    assert normalize_result(wrapper) == ("succeeded" if valid else "incomplete")


@pytest.mark.parametrize(
    ("name", "expected", "actual", "contradiction"),
    [
        ("exists", False, False, True),
        ("min_height_mm", 180.0, 180.0, 179.0),
        ("center_mm", {"center_mm": [1, 2, 3], "tolerance_mm": 2}, [1, 2, 5], [2, 2, 5]),
    ],
)
def test_entity_checks_survive_the_host_boundary(name, expected, actual, contradiction):
    item = {
        "check": f"entities[0].{name}",
        "status": "passed",
        "source": "simulation.truth",
        "expected": expected,
        "actual": actual,
    }
    task = {
        "run_id": "r",
        "environment": "simulation",
        "status": "passed",
        "task_success": True,
        "execution_ok": True,
        "checks": [item],
    }
    wrapper = {"ok": True, "outcome_requested": True, "result": {"result_type": "answer", "outcome": task}}
    assert normalize_result(wrapper) == "succeeded"
    task["environment"] = "hardware"
    assert not valid_task_outcome(task)
    assert normalize_result(wrapper) == "incomplete"
    task["environment"] = "mock"
    assert normalize_result(wrapper) == "succeeded"
    item["actual"] = contradiction
    assert normalize_result(wrapper) == "incomplete"
    item["actual"] = float("inf")
    assert normalize_result(wrapper) == "incomplete"


def test_requested_target_and_identity_cannot_be_replaced():
    spec = OutcomeSpec(entities=(EntitySpec(entity_id="cube", min_height_mm=180),))
    exists = {
        "check": "entities[0].exists",
        "source": "simulation.truth",
        "status": "passed",
        "entity_id": "cube",
        "expected": True,
        "actual": True,
    }
    height = {**exists, "check": "entities[0].min_height_mm", "actual": 180, "expected": 180, "frame": "world"}
    task = {
        "run_id": "run",
        "environment": "mock",
        "status": "passed",
        "task_success": True,
        "execution_ok": True,
        "checks": [exists, height],
    }
    assert valid_task_outcome(task, spec=spec)
    for checks in ([exists], [exists, {**height, "expected": 100}], [exists, {**height, "entity_id": "other"}]):
        assert not valid_task_outcome({**task, "checks": checks}, spec=spec)
