# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The immutable request is shared by files, Python callers and unconnected hosts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from jiuwensymbiosis.api.outcome_result import expected_checks, outcome_failure_reason, preflight_failure
from jiuwensymbiosis.api.outcome_spec import load_outcome, outcome_data, parse_outcome

_BOX = {"name": " Box ", "evidence": "simulation.truth"}
_POINT = {"center_mm": [3, -5, 0], "tolerance_mm": 0}


@pytest.mark.parametrize(
    ("data", "field"),
    [
        (None, "outcome"),
        ([], "outcome"),
        ({}, "outcome"),
        ({"sequence_ok": True}, "outcome"),
        ({"requires": [], "entities": []}, "outcome"),
        ({"unexpected": True}, "unexpected"),
        ({"requires": ["body.home"], "sequence_ok": False}, "sequence_ok"),
        ({"requires": ["body.home"], "sequence_ok": 1}, "sequence_ok"),
        ({"requires": "payload.held"}, "requires"),
        ({"requires": ["payload.held:left"]}, "requires"),
        ({"requires": ["payload.held", "payload.clear"]}, "requires"),
        ({"requires": ["payload.stowed", "payload.clear"]}, "requires"),
        ({"requires": ["body.home"], "forbids": ["body.home"]}, "forbids"),
        ({"forbids": ["body.home", "body.home"]}, "forbids"),
        ({"forbids": [1]}, "forbids"),
        ({"requires": ["payload.held"], "effector": ["left", "right"]}, "effector"),
        ({"requires": ["payload.held"], "effector": " "}, "effector"),
        ({"requires": ["payload.held"], "effector": None}, "effector"),
        ({"entities": _BOX}, "entities"),
        ({"entities": [None]}, "entities[0]"),
        ({"entities": [_BOX, _BOX]}, "entities"),
        ({"entities": [{"name": "box"}]}, "evidence"),
        ({"entities": [{"evidence": "simulation.truth"}]}, "entity_id"),
        ({"entities": [{**_BOX, "evidence": "device_observation"}]}, "evidence"),
        ({"entities": [{**_BOX, "entity_id": "box"}]}, "entity_id"),
        ({"entities": [{**_BOX, "name": " "}]}, "name"),
        ({"entities": [{**_BOX, "image": "unexpected"}]}, "image"),
        ({"entities": [{**_BOX, "exists": 0}]}, "exists"),
        ({"entities": [{**_BOX, "exists": False, "min_height_mm": 0}]}, "exists"),
        ({"entities": [{**_BOX, "min_height_mm": True}]}, "min_height_mm"),
        ({"entities": [{**_BOX, "min_height_mm": "1"}]}, "min_height_mm"),
        ({"entities": [{**_BOX, "min_height_mm": float("nan")}]}, "min_height_mm"),
        ({"entities": [{**_BOX, "min_height_mm": 10**400}]}, "min_height_mm"),
        ({"entities": [{**_BOX, "center_mm": [1, 2, 3]}]}, "tolerance_mm"),
        ({"entities": [{**_BOX, "tolerance_mm": 1}]}, "center_mm"),
        ({"entities": [{**_BOX, **_POINT, "tolerance_mm": -1}]}, "tolerance_mm"),
        ({"entities": [{**_BOX, **_POINT, "tolerance_mm": float("inf")}]}, "tolerance_mm"),
        ({"entities": [{**_BOX, **_POINT, "center_mm": [1, 2]}]}, "center_mm"),
        ({"entities": [{**_BOX, **_POINT, "center_mm": [0, True, 2]}]}, "center_mm[1]"),
    ],
)
def test_reject_invalid_declarations(data, field):
    with pytest.raises(ValueError) as error:
        parse_outcome(data)
    assert field in str(error.value)


@pytest.mark.parametrize("format", ["json", "yaml"])
@pytest.mark.parametrize(
    "text",
    [
        '{"outcome": null}',
        '{"outcome":{"requires":["body.home"]},"extra":42}',
        '{"outcome":{"requires":["body.home"]},"outcome":{"requires":["payload.clear"]}}',
        '{"outcome":{"requires":[],"requires":["body.home"]}}',
        '{"outcome":{"entities":[{"name":"A","name":"B","evidence":"simulation.truth"}]}}',
        '{"outcome":{"entities":[{"name":"B","evidence":"simulation.truth","min_height_mm":NaN}]}}',
    ],
)
def test_file_loader_rejects_invalid_root_and_nested_duplicates(text, format):
    with pytest.raises(ValueError):
        load_outcome(text, file_format=format)


def test_local_yaml_loader_rejects_merge_before_flattening():
    text = "outcome: {entities: [{<<: {name: box}, evidence: simulation.truth}]}"
    with pytest.raises(ValueError, match="merge"):
        load_outcome(text, file_format="yaml")
    assert yaml.safe_load(text)["outcome"]["entities"][0]["name"] == "box"


def test_round_trip_preserves_order_and_does_not_share_containers():
    raw = {
        "effector": "right",
        "requires": ["payload.held", "body.home"],
        "forbids": ["payload.clear"],
        "entities": [
            {**_BOX, **_POINT, "min_height_mm": -3.5},
            {"entity_id": "a", "exists": False, "evidence": "simulation.truth"},
        ],
    }
    spec = parse_outcome(raw)
    assert spec == load_outcome(json.dumps({"outcome": raw}), file_format="json")
    assert spec == load_outcome(yaml.safe_dump({"outcome": raw}), file_format="yaml")
    data = outcome_data(spec)
    assert "sequence_ok" not in data
    assert parse_outcome(json.loads(json.dumps(data, allow_nan=False))) == spec
    assert spec.entities[0].name == " Box "
    assert [c["check"] for c in expected_checks(spec)] == [
        "requires.payload.held",
        "requires.body.home",
        "forbids.payload.clear",
        "entities[0].exists",
        "entities[0].min_height_mm",
        "entities[0].center_mm",
        "entities[1].exists",
    ]
    data["entities"][0]["center_mm"][0] = 99
    raw["requires"].clear()
    assert spec.entities[0].center_mm == (3, -5, 0) and spec.requires == ("payload.held", "body.home")
    assert outcome_data(spec)["entities"][0]["center_mm"][0] == 3


@pytest.mark.parametrize(
    ("code", "status"), [("simulation_truth_unavailable", "failed"), ("read_timeout", "insufficient_evidence")]
)
def test_preflight_records_failed_dependency_without_steps(code, status):
    spec = parse_outcome({"sequence_ok": True, "requires": ["body.home"], "entities": [_BOX]})
    raw = preflight_failure(spec, run_id="run", environment="mock", code=code)
    assert raw["ok"] is False and raw["reason"] == code and "steps" not in raw
    task = raw["outcome"]
    assert task["status"] == status and task["task_success"] is False and task["execution_ok"] is None
    sequence, state, entity = task["checks"]
    assert sequence["code"] == state["code"] == "not_executed"
    assert entity["code"] == code and outcome_failure_reason(task) == entity["reason"]


@pytest.mark.parametrize("first", ["jiuwensymbiosis.runtime", "jiuwensymbiosis.api.outcome_spec"])
def test_clean_import_needs_no_core_rails_or_gui(first):
    script = f"""
import sys, {first}
import jiuwensymbiosis.api.outcome_result, jiuwensymbiosis.runtime
assert not any(m.startswith(("openjiuwen", "jiuwensymbiosis.rails", "jiuwensymbiosis_gui", "nicegui")) for m in sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[3], check=True, timeout=30)
