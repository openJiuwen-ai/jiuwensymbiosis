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

    def __init__(
        self,
        env: MockArmEnv,
        entities: list[dict[str, Any]],
        *,
        filter_query: bool = True,
    ) -> None:
        super().__init__(env)
        self._entities = entities
        self._filter_query = filter_query
        self.snapshot_id = "truth-snap"
        self.list_offsets: list[int] = []
        self.got_snapshots: list[str] = []

    @implements(SIM_LIST_ENTITIES)
    def sim_list_entities(
        self, query: str = "", kind: str = "", limit: int = 20, offset: int = 0, snapshot_id: str = ""
    ) -> dict[str, Any]:
        if type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("invalid_pagination")
        if type(offset) is not int or offset < 0:
            raise ValueError("invalid_pagination")
        folded = query.casefold()
        rows = []
        for entity in self._entities:
            if self._filter_query and folded and folded not in str(entity["name"]).casefold():
                continue
            if self._filter_query and kind and kind != entity["kind"]:
                continue
            rows.append({"entity_id": entity["entity_id"], "name": entity["name"], "kind": entity["kind"]})
        self.list_offsets.append(offset)
        snap = snapshot_id or self.snapshot_id
        end = offset + limit
        page = rows[offset:end]
        return {
            "source": "simulation_ground_truth",
            "snapshot_id": snap,
            "entities": page,
            "total": len(rows),
            "next_offset": end if end < len(rows) else None,
        }

    @implements(SIM_GET_ENTITY_STATE)
    def sim_get_entity_state(self, entity_id: str, frame: str = "world", snapshot_id: str = "") -> dict[str, Any]:
        del frame
        self.got_snapshots.append(snapshot_id)
        for entity in self._entities:
            if entity["entity_id"] == entity_id:
                return {"source": "simulation_ground_truth", "snapshot_id": snapshot_id, "entity": dict(entity)}
        raise ValueError("unknown_entity_id")


def _truth_session(entities: list[dict[str, Any]], *, filter_query: bool = True) -> tuple[RobotSession, _TruthApi]:
    env = _TruthEnv()
    api = _TruthApi(env, entities, filter_query=filter_query)
    return RobotSession(env=env, api=api, name="truth"), api


def _cup_session() -> RobotSession:
    session, _api = _truth_session(
        [
            {
                "entity_id": "cup-1",
                "name": "cup",
                "kind": "object",
                "center_m": [0.10, 0.02, 0.05],
            },
            {"entity_id": "base-1", "name": "table", "kind": "environment", "center_m": [0.0, 0.0, 0.0]},
        ]
    )
    return session


def _implemented_names(cls: type) -> set[str]:
    names: set[str] = set()
    for value in vars(cls).values():
        meta = getattr(value, "__tool_meta__", None)
        if meta is not None:
            names.add(meta.spec.name)
    return names


def test_forbid_token_fails_when_the_token_is_present() -> None:
    session = make_mock_session()
    assert direct_executor(session.api)("close_gripper", {})["ok"]
    report = evaluate_outcome(session, {"forbid_tokens": ["payload.held"]})
    assert not report.ok
    assert any("forbid token payload.held is present" in line for line in report.failed)


def test_forbid_token_unknown_on_fresh_mock_fails() -> None:
    session = make_mock_session()
    report = evaluate_outcome(session, {"forbid_tokens": ["payload.held"]})
    assert not report.ok
    assert any("forbid token payload.held unknown" in line for line in report.failed)

    packaged = build_mock_session()
    packaged_report = evaluate_outcome(packaged, {"forbid_tokens": ["payload.held"]})
    assert not packaged_report.ok
    assert any("unknown" in line for line in packaged_report.failed)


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


def test_entity_nan_and_non_numeric_center_fail_the_check() -> None:
    nan_session, _nan_api = _truth_session(
        [{"entity_id": "cup-1", "name": "cup", "kind": "object", "center_m": [float("nan"), 0.0, 0.05]}]
    )
    nan_report = evaluate_outcome(nan_session, {"entity": {"name": "cup", "center_mm": [100, 0, 50]}})
    assert not nan_report.ok
    assert nan_report.failed
    assert all("usage" not in line.lower() for line in nan_report.failed)

    inf_session, _inf_api = _truth_session(
        [{"entity_id": "cup-1", "name": "cup", "kind": "object", "center_m": [float("inf"), 0.0, 0.05]}]
    )
    inf_report = evaluate_outcome(inf_session, {"entity": {"name": "cup", "z_min_mm": 0, "z_max_mm": 100}})
    assert not inf_report.ok

    bad_session, _bad_api = _truth_session(
        [{"entity_id": "cup-1", "name": "cup", "kind": "object", "center_m": ["x", 0.0, 0.05]}]
    )
    bad_report = evaluate_outcome(bad_session, {"entity": {"name": "cup", "center_mm": [100, 0, 50]}})
    assert not bad_report.ok
    assert any("center" in line for line in bad_report.failed)


def test_entity_without_center_m_does_not_fall_back_to_position() -> None:
    session, _api = _truth_session(
        [
            {
                "entity_id": "origin-1",
                "name": "origin",
                "kind": "object",
                "position_m": [0.10, 0.02, 0.0],
            }
        ]
    )
    exists = evaluate_outcome(session, {"entity": {"name": "origin", "exists": True}})
    assert exists.ok, exists.failed

    pose = evaluate_outcome(session, {"entity": {"name": "origin", "z_min_mm": 0, "z_max_mm": 50}})
    assert not pose.ok
    assert any("center_m" in line for line in pose.failed)


def test_entity_listing_pages_and_reuses_snapshot() -> None:
    entities = [
        {"entity_id": f"id-{index}", "name": f"obj{index}", "kind": "object", "center_m": [0.0, 0.0, 0.05]}
        for index in range(25)
    ]
    session, api = _truth_session(entities)
    kind_only = evaluate_outcome(session, {"entity": {"kind": "object", "exists": True}})
    assert kind_only.ok, kind_only.failed
    assert api.list_offsets == [0, 20]

    paged, paged_api = _truth_session(entities, filter_query=False)
    found = evaluate_outcome(
        paged,
        {"entity": {"name": "obj21", "exists": True, "z_min_mm": 40, "z_max_mm": 60}},
    )
    assert found.ok, found.failed
    assert 20 in paged_api.list_offsets
    assert paged_api.got_snapshots == ["truth-snap"]

    hidden = evaluate_outcome(paged, {"entity": {"name": "obj21", "exists": False}})
    assert not hidden.ok
    assert any("expected absent" in line for line in hidden.failed)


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
    with pytest.raises(ValueError, match="unknown field"):
        load_checks({"checks": {"require_tokens": ["payload.clear"]}, "require_token": ["payload.clear"]})
    with pytest.raises(ValueError, match="unknown field"):
        load_checks([{"checks": {"require_tokens": ["payload.clear"]}, "bogus": 1}])
    with pytest.raises(ValueError, match="cannot wrap a list"):
        load_checks({"name": "pick", "checks": [{"require_tokens": ["payload.clear"]}]})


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
    with pytest.raises(ValueError, match="finite"):
        load_checks({"entity": {"name": "cup", "center_mm": [float("nan"), 0, 0]}})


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
    checks.write_text("sequence_ok: false\n", encoding="utf-8")
    code = outcome_main(["--checks", str(checks), "--mock", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["ok"] is True

    unknown_forbid = tmp_path / "forbid.yaml"
    unknown_forbid.write_text("forbid_tokens: [payload.held]\nsequence_ok: false\n", encoding="utf-8")
    assert outcome_main(["--checks", str(unknown_forbid), "--mock"]) == 2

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


def test_packaged_list_truth_pages_and_rejects_bad_pagination() -> None:
    from jiuwensymbiosis.testing.outcome_session import _block_entity, _list_truth

    entities = [_block_entity(f"e{i}", (0.0, 0.0, 20.0), (40.0, 40.0, 40.0)) for i in range(25)]
    first = _list_truth(entities, query="", kind="", limit=20, offset=0, snapshot_id="")
    assert len(first["entities"]) == 20
    assert first["next_offset"] == 20
    assert first["total"] == 25
    second = _list_truth(
        entities,
        query="",
        kind="",
        limit=20,
        offset=first["next_offset"],
        snapshot_id=first["snapshot_id"],
    )
    assert len(second["entities"]) == 5
    assert second["next_offset"] is None
    assert second["snapshot_id"] == first["snapshot_id"]
    with pytest.raises(ValueError, match="invalid_pagination"):
        _list_truth(entities, query="", kind="", limit=0, offset=0, snapshot_id="")
    with pytest.raises(ValueError, match="invalid_pagination"):
        _list_truth(entities, query="", kind="", limit=20, offset=-1, snapshot_id="")


def test_packaged_mock_api_keeps_the_test_double_actions() -> None:
    from jiuwensymbiosis.testing.outcome_session import _OutcomeMockApi

    assert _implemented_names(_OutcomeMockApi) == _implemented_names(MockApi)


def test_documented_outcome_commands_are_console_scripts() -> None:
    root = Path(__file__).resolve().parents[3]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = project["project"]["scripts"]
    assert scripts["jiuwensymbiosis-outcome"] == "jiuwensymbiosis.agent.outcome:outcome_main"
    assert scripts["jiuwensymbiosis-eval"] == "jiuwensymbiosis.agent.eval_suite:eval_main"
