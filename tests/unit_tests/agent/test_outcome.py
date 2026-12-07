# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Outcome checks: tokens, simulation truth, run result, and the CLI."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import pytest

from jiuwensymbiosis.agent.fast.runner import direct_executor
from jiuwensymbiosis.agent.outcome import build_mock_session, evaluate_outcome, load_checks, outcome_main
from jiuwensymbiosis.agent.session import RobotSession
from jiuwensymbiosis.api.actions import SIM_GET_ENTITY_STATE, SIM_LIST_ENTITIES, implements
from jiuwensymbiosis.env.mock import MockArmEnv
from tests.helpers import make_mock_session
from tests.mocks.mock_api import MockApi


class _TruthEnv(MockArmEnv):
    """Mock arm that declares simulation.truth. The api below serves the entities."""

    capabilities = frozenset(set(MockArmEnv.capabilities) | {"simulation.truth"})


class _TruthApi(MockApi):
    """Minimal sim_list_entities / sim_get_entity_state stand-in for outcome tests."""

    def __init__(self, env: MockArmEnv, entities: list[dict[str, Any]]) -> None:
        super().__init__(env)
        self._entities = entities

    @implements(SIM_LIST_ENTITIES)
    def sim_list_entities(
        self, query: str = "", kind: str = "", limit: int = 20, offset: int = 0, snapshot_id: str = ""
    ) -> dict[str, Any]:
        del limit, offset, snapshot_id
        folded = query.casefold()
        rows = []
        for entity in self._entities:
            if folded and folded not in str(entity["name"]).casefold():
                continue
            if kind and kind != entity["kind"]:
                continue
            rows.append({"entity_id": entity["entity_id"], "name": entity["name"], "kind": entity["kind"]})
        return {"source": "simulation_ground_truth", "entities": rows}

    @implements(SIM_GET_ENTITY_STATE)
    def sim_get_entity_state(self, entity_id: str, frame: str = "world", snapshot_id: str = "") -> dict[str, Any]:
        del frame, snapshot_id
        for entity in self._entities:
            if entity["entity_id"] == entity_id:
                return {"source": "simulation_ground_truth", "entity": dict(entity)}
        raise ValueError("unknown_entity_id")


def _cup_session() -> RobotSession:
    entities = [
        {
            "entity_id": "cup-1",
            "name": "cup",
            "kind": "object",
            "center_m": [0.10, 0.02, 0.05],
        },
        {"entity_id": "base-1", "name": "table", "kind": "environment", "center_m": [0.0, 0.0, 0.0]},
    ]
    env = _TruthEnv()
    return RobotSession(env=env, api=_TruthApi(env, entities), name="truth")


def test_forbid_token_fails_when_the_token_is_present() -> None:
    session = make_mock_session()
    assert direct_executor(session.api)("close_gripper", {})["ok"]
    report = evaluate_outcome(session, {"forbid_tokens": ["payload.held"]})
    assert not report.ok
    assert any("forbid token payload.held is present" in line for line in report.failed)


def test_tokens_follow_mock_gripper_open_and_close() -> None:
    session = make_mock_session()
    run = direct_executor(session.api)

    assert run("close_gripper", {})["ok"]
    held = evaluate_outcome(session, {"require_tokens": ["payload.held"], "forbid_tokens": ["payload.clear"]})
    assert held.ok, held.failed

    assert run("open_gripper", {})["ok"]
    clear = evaluate_outcome(session, {"require_tokens": ["payload.clear"], "forbid_tokens": ["payload.held"]})
    assert clear.ok, clear.failed
    wrong = evaluate_outcome(session, {"require_tokens": ["payload.held"]})
    assert not wrong.ok
    assert any("payload.held" in line for line in wrong.failed)


def test_entity_pose_and_existence() -> None:
    session = _cup_session()
    report = evaluate_outcome(
        session,
        {
            "entity": {
                "name": "cup",
                "kind": "object",
                "exists": True,
                "z_min_mm": 40,
                "z_max_mm": 60,
                "center_mm": [100, 20, 50],
                "tolerance_mm": 1,
            }
        },
    )
    assert report.ok, report.failed

    missing = evaluate_outcome(session, {"entity": {"name": "bowl", "exists": True}})
    assert not missing.ok
    assert any("not found" in line for line in missing.failed)
    assert all("simulation.truth" not in line for line in missing.failed)

    absent = evaluate_outcome(session, {"entity": {"name": "bowl", "exists": False}})
    assert absent.ok, absent.failed

    kind = evaluate_outcome(session, {"entity": {"kind": "environment", "exists": True}})
    assert kind.ok, kind.failed


def test_entity_mismatches_fail_with_a_readable_reason() -> None:
    session = _cup_session()

    present = evaluate_outcome(session, {"entity": {"name": "cup", "exists": False}})
    assert not present.ok
    assert any("expected absent" in line and "found" in line for line in present.failed)

    too_low = evaluate_outcome(session, {"entity": {"name": "cup", "z_min_mm": 80, "z_max_mm": 120}})
    assert not too_low.ok
    assert any("below" in line and "z_min_mm" in line for line in too_low.failed)

    too_high = evaluate_outcome(session, {"entity": {"name": "cup", "z_min_mm": 0, "z_max_mm": 10}})
    assert not too_high.ok
    assert any("above" in line and "z_max_mm" in line for line in too_high.failed)

    off_center = evaluate_outcome(
        session,
        {"entity": {"name": "cup", "center_mm": [0, 0, 0], "tolerance_mm": 1}},
    )
    assert not off_center.ok
    assert any("tolerance" in line and "center" in line for line in off_center.failed)


def test_entity_check_fails_without_simulation_truth() -> None:
    session = make_mock_session()
    report = evaluate_outcome(session, {"entity": {"name": "cup", "exists": True}})
    assert not report.ok
    assert any("simulation.truth" in line for line in report.failed)


def test_sequence_ok_combines_with_run_result() -> None:
    session = make_mock_session()
    direct_executor(session.api)("open_gripper", {})
    checks = {"require_tokens": ["payload.clear"]}

    assert evaluate_outcome(session, checks, run_result={"ok": True}).ok
    denied = evaluate_outcome(session, checks, run_result={"ok": False})
    assert not denied.ok
    assert any("sequence_ok" in line for line in denied.failed)

    waived = evaluate_outcome(session, {**checks, "sequence_ok": False}, run_result={"ok": False})
    assert waived.ok, waived.failed

    world_only = evaluate_outcome(session, checks)
    assert world_only.ok, world_only.failed
    assert any("no run result" in line for line in world_only.passed)


def test_missing_session_parts_fail_without_raising() -> None:
    class _NoApi:
        def __init__(self) -> None:
            self.env = MockArmEnv()
            self.api = None

    class _NoEnv:
        def __init__(self) -> None:
            self.env = None
            self.api = object()

    no_api = evaluate_outcome(_NoApi(), {"forbid_tokens": ["payload.held"]})
    assert not no_api.ok
    assert any("api" in line for line in no_api.failed)

    no_env = evaluate_outcome(_NoEnv(), {"forbid_tokens": ["payload.held"]})
    assert not no_env.ok
    assert any("env" in line for line in no_env.failed)


def test_checks_key_cannot_be_combined_with_other_spec_keys() -> None:
    wrapped = load_checks({"name": "pick", "checks": {"require_tokens": ["payload.clear"]}})
    assert wrapped[0]["name"] == "pick"
    assert wrapped[0]["require_tokens"] == ["payload.clear"]

    several = load_checks(
        {
            "checks": [
                {"require_tokens": ["payload.clear"]},
                {"forbid_tokens": ["payload.stowed"]},
            ]
        }
    )
    assert several[0]["require_tokens"] == ["payload.clear"]
    assert several[1]["forbid_tokens"] == ["payload.stowed"]

    with pytest.raises(ValueError, match="checks cannot be combined with"):
        load_checks(
            {
                "checks": {"require_tokens": ["payload.clear"]},
                "forbid_tokens": ["payload.held"],
            }
        )
    with pytest.raises(ValueError, match="checks cannot be combined with"):
        load_checks(
            [
                {
                    "require_tokens": ["payload.clear"],
                    "checks": {"forbid_tokens": ["payload.held"]},
                }
            ]
        )


def test_illegal_checks_raise() -> None:
    with pytest.raises(ValueError):
        load_checks({"require_tokens": "payload.held"})
    with pytest.raises(ValueError, match="unknown"):
        load_checks({"not_a_field": True})
    with pytest.raises(ValueError, match="unknown state token"):
        load_checks({"require_tokens": ["not.a.token"]})
    with pytest.raises(ValueError, match="empty"):
        load_checks([])
    with pytest.raises(ValueError, match="both"):
        load_checks({"require_tokens": ["payload.held"], "forbid_tokens": ["payload.held"]})


def test_load_checks_yaml_and_json(tmp_path) -> None:
    yaml_path = tmp_path / "checks.yaml"
    yaml_path.write_text("require_tokens: [payload.clear]\nsequence_ok: false\n", encoding="utf-8")
    loaded = load_checks(yaml_path)
    assert loaded[0]["require_tokens"] == ["payload.clear"]
    assert loaded[0]["sequence_ok"] is False

    json_path = tmp_path / "checks.json"
    json_path.write_text(json.dumps({"forbid_tokens": ["payload.stowed"]}), encoding="utf-8")
    assert load_checks(json_path)[0]["forbid_tokens"] == ["payload.stowed"]


def test_cli_mock_pass_fail_and_usage(tmp_path, capsys) -> None:
    checks = tmp_path / "checks.yaml"
    checks.write_text(
        "sequence_ok: false\nforbid_tokens: [payload.held]\n",
        encoding="utf-8",
    )
    code = outcome_main(["--checks", str(checks), "--mock", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["ok"] is True

    hold = tmp_path / "hold.json"
    hold.write_text(json.dumps({"require_tokens": ["payload.held"]}), encoding="utf-8")
    assert outcome_main(["--checks", str(hold), "--mock"]) == 2

    block = tmp_path / "block.yaml"
    block.write_text(
        "entity:\n"
        "  name: block\n"
        "  exists: true\n"
        "  z_min_mm: 10\n"
        "  z_max_mm: 30\n"
        "  center_mm: [0, 0, 20]\n"
        "  tolerance_mm: 1\n",
        encoding="utf-8",
    )
    assert outcome_main(["--checks", str(block), "--mock"]) == 0

    run = tmp_path / "run.json"
    run.write_text(json.dumps({"ok": False}), encoding="utf-8")
    empty = tmp_path / "empty.yaml"
    empty.write_text("{}\n", encoding="utf-8")
    assert outcome_main(["--checks", str(empty), "--mock", "--run-result", str(run)]) == 2
    run.write_text(json.dumps({"ok": True}), encoding="utf-8")
    assert outcome_main(["--checks", str(empty), "--mock", "--run-result", str(run)]) == 0

    assert outcome_main([]) == 1
    assert outcome_main(["--checks", str(checks)]) == 1
    assert outcome_main(["--checks", str(tmp_path / "missing.yaml"), "--mock"]) == 1


def test_packaged_mock_session_serves_the_block() -> None:
    session = build_mock_session(with_truth=True)
    listed = session.api.sim_list_entities(query="block")
    assert listed["entities"][0]["name"] == "block"
    observation = session.env.get_observation()
    assert observation.rgb.shape == (480, 640, 3)
    assert observation.depth.shape == (480, 640)


def test_mock_import_failure_is_a_usage_error(monkeypatch, tmp_path, capsys) -> None:
    def broken() -> None:
        raise ImportError("no outcome_session")

    monkeypatch.setattr("jiuwensymbiosis.agent.outcome._import_mock_builder", broken)
    checks = tmp_path / "checks.yaml"
    checks.write_text("sequence_ok: false\n", encoding="utf-8")
    code = outcome_main(["--checks", str(checks), "--mock"])
    captured = capsys.readouterr()
    assert code == 1
    assert "unavailable" in captured.err
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out


def test_production_outcome_modules_do_not_import_tests() -> None:
    root = Path(__file__).resolve().parents[3]
    paths = [
        root / "jiuwensymbiosis/agent/outcome.py",
        root / "jiuwensymbiosis/agent/eval_suite.py",
        root / "jiuwensymbiosis/testing/outcome_session.py",
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "import tests" not in text
        assert "from tests" not in text


def test_documented_outcome_commands_are_console_scripts() -> None:
    root = Path(__file__).resolve().parents[3]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = project["project"]["scripts"]
    assert scripts["jiuwensymbiosis-outcome"] == "jiuwensymbiosis.agent.outcome:outcome_main"
    assert scripts["jiuwensymbiosis-eval"] == "jiuwensymbiosis.agent.eval_suite:eval_main"
