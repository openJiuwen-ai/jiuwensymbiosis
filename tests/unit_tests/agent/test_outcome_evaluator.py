# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Frozen evidence can be evaluated repeatedly without a session or a clock."""

from dataclasses import replace

import pytest

from jiuwensymbiosis.agent.outcome import (
    EntityFact,
    ExecutionFacts,
    FinalEvidence,
    RunEvidence,
    SceneBinding,
    TaskOutcomeEvaluator,
)
from jiuwensymbiosis.api.outcome_spec import EntitySpec, OutcomeSpec
from jiuwensymbiosis.api.receipt_log import Receipt
from jiuwensymbiosis.api.receipts import interpret_action
from jiuwensymbiosis.env.final_state import FinalState, StateSample

RUN = RunEvidence("r", "simulation", SceneBinding("scene", 1), (), 1)
OK = ExecutionFacts(True, True)
CUBE = EntitySpec(entity_id="cube", min_height_mm=180)
FACT = EntityFact(0, "cube", True, (10, 20, 180), "snapshot", 42, 8.5)


def evaluate(spec, state=None, facts=(), execution=OK, run=RUN):
    return TaskOutcomeEvaluator().evaluate(spec, execution, FinalEvidence(run, state or FinalState(), facts))


@pytest.mark.parametrize(("z", "expected"), [(179, "failed"), (180, "passed")])
def test_entity_height_ignores_tip_z(z, expected):
    motion = interpret_action("goto_xyzr", {}, {"ok": True, "actual_pose": {"z": 200}, "evidence": "measured"})
    run = replace(RUN, receipts=(Receipt(motion, (), 7, True, None),))
    spec = OutcomeSpec(entities=(CUBE,))
    fact = replace(FACT, center_mm=(10, 20, z))
    result = evaluate(spec, facts=(fact,), run=run)
    assert result["status"] == expected and result["task_success"] is (expected == "passed")
    exists, height = result["checks"]
    assert exists["actual"] is True and height["actual"] == z and height["expected"] == 180
    assert height["frame"] == "world" and height["entity_id"] == "cube"
    assert height["snapshot_id"] == "snapshot" and height["step"] == 42 and height["sampled_at"] == 8.5
    assert height["scene_instance_id"] == "scene" and height["reset_generation"] == 1
    if z < 180:
        assert height["code"] == "below_min_height" and "179 mm" in height["reason"]


@pytest.mark.parametrize(
    ("center", "height_ok", "center_ok"),
    [
        ((13, 24, 180), True, True),
        ((13, 24.001, 180), True, False),
        ((10, 20, 179), False, True),
        ((20, 10, 179), False, False),
    ],
)
def test_center_and_height_are_conjunctive(center, height_ok, center_ok):
    entity = replace(CUBE, center_mm=(10, 20, 180), tolerance_mm=5)
    result = evaluate(OutcomeSpec(entities=(entity,)), facts=(replace(FACT, center_mm=center),))
    exists, height, position = result["checks"]
    assert exists["status"] == "passed"
    assert (height["status"] == "passed") is height_ok
    assert (position["status"] == "passed") is center_ok
    assert position["expected"] == {"center_mm": [10, 20, 180], "tolerance_mm": 5}
    assert position["actual"] == list(center)
    assert result["task_success"] is (height_ok and center_ok)


def test_missing_sequence_or_all_unknown():
    spec = OutcomeSpec(sequence_ok=True, requires=("payload.held",), forbids=("body.home",), entities=(CUBE,))
    missing = evaluate(spec, execution=ExecutionFacts(True, None))
    assert [c["check"] for c in missing["checks"]] == [
        "sequence_ok",
        "requires.payload.held",
        "forbids.body.home",
        "entities[0].exists",
        "entities[0].min_height_mm",
    ]
    assert missing["checks"][0]["code"] == "missing_run_result"
    assert all(c["actual"] is None and c["reason"] and c["code"] for c in missing["checks"])
    assert missing["status"] == "insufficient_evidence" and not missing["task_success"]
    assert evaluate(spec, execution=ExecutionFacts(False, None))["status"] == "failed"
    assert evaluate(OutcomeSpec(sequence_ok=True))["status"] == "insufficient_evidence"
    assert evaluate(spec, execution=ExecutionFacts(True, False))["status"] == "failed"
    no_center = replace(FACT, center_mm=None, code="missing_center")
    checks = evaluate(spec, facts=(no_center,))["checks"]
    assert checks[-2]["status"] == "passed" and checks[-1]["code"] == "missing_center"
    absent = replace(FACT, exists=False, center_mm=None)
    assert evaluate(spec, facts=(absent,))["status"] == "failed"
    assert evaluate(OutcomeSpec(entities=(EntitySpec(entity_id="cube", exists=False),)), facts=(absent,))[
        "task_success"
    ]
    assert (
        evaluate(OutcomeSpec(entities=(CUBE,)), facts=(FACT,), execution=ExecutionFacts(None, None))["status"]
        == "insufficient_evidence"
    )


def _sample(name, token, value=True):
    return StateSample(token, name, value, "test measurement", 9, 10)


def test_scoped_negative_evidence():
    held = _sample("right", "payload.held")
    empty = _sample("left", "payload.clear")
    left = OutcomeSpec(effector="left", forbids=("payload.held",))
    arms = ("left", "right")
    assert evaluate(left, FinalState((held,), arms))["status"] == "insufficient_evidence"
    assert evaluate(left, FinalState((held, empty), arms))["task_success"]
    present = evaluate(replace(left, effector="right"), FinalState((held, empty), arms))
    assert present["checks"][0]["code"] == "forbidden_state"
    assert evaluate(OutcomeSpec(requires=("payload.held",)), FinalState((held,)))["task_success"]
    clear = OutcomeSpec(requires=("payload.clear",))
    assert evaluate(clear, FinalState((empty,), arms))["status"] == "insufficient_evidence"
    assert evaluate(clear, FinalState((empty,)))["status"] == "insufficient_evidence"
    assert evaluate(clear, FinalState((empty, held), arms))["status"] == "failed"
    global_clear = replace(empty, effector=None, sampled_at=9.5)
    assert evaluate(clear, FinalState((empty, held, global_clear), arms))["status"] == "insufficient_evidence"
    both = FinalState((empty, replace(empty, effector="right")), arms)
    assert evaluate(clear, both)["task_success"]
    assert evaluate(replace(left, effector=None), both)["task_success"]
    stowed = OutcomeSpec(requires=("payload.stowed",), effector="right")
    assert evaluate(stowed, FinalState((held,), arms))["status"] == "insufficient_evidence"
    assert evaluate(stowed, both)["status"] == "failed"
    carrying = _sample("right", "payload.stowed")
    assert evaluate(stowed, FinalState((carrying,), arms))["task_success"]
    assert evaluate(replace(stowed, effector=None), FinalState((carrying,), arms))["status"] == "insufficient_evidence"
    home = OutcomeSpec(forbids=("body.home",), effector="left")
    assert evaluate(home, both)["status"] == "insufficient_evidence"
    assert evaluate(home, FinalState((_sample(None, "body.home", False),)))["task_success"]


def test_latest_measurement_and_conflict_preserve_provenance():
    spec = OutcomeSpec(requires=("payload.held",), effector="left")
    a = _sample("left", "payload.held")
    b = replace(a, token="payload.clear", source="action_feedback")
    for samples in ((a, b), (b, a)):
        result = evaluate(spec, FinalState(samples))
        assert result["status"] == "insufficient_evidence"
        assert result["checks"][0]["code"] == "conflicting_evidence"
    check = evaluate(spec, FinalState((b, replace(a, sampled_at=7))))["checks"][0]
    assert check["actual"] is False and check["source"] == "action_feedback"
    assert check["effector"] == "left" and check["sampled_at"] == 9
