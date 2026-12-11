# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Outcome checks: tokens, simulation truth, run result, and the CLI."""

from __future__ import annotations

import inspect
import io
import json
import tomllib
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from jiuwensymbiosis.agent.fast.runner import direct_executor
from jiuwensymbiosis.agent.outcome import (
    EXIT_INTERNAL,
    OutcomeReport,
    build_mock_session,
    evaluate_outcome,
    load_checks,
    outcome_main,
)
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
        self.list_snapshots: list[str] = []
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
        self.list_snapshots.append(snapshot_id)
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
    env.connect()
    api = _TruthApi(env, entities, filter_query=filter_query)
    return RobotSession(env=env, api=api, name="truth"), api


def _session() -> RobotSession:
    session = make_mock_session()
    session.env.connect()
    return session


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
    for klass in cls.__mro__:
        for value in vars(klass).values():
            meta = getattr(value, "__tool_meta__", None)
            if meta is not None:
                names.add(meta.spec.name)
    return names


def test_forbid_token_fails_when_the_token_is_present() -> None:
    session = _session()
    assert direct_executor(session.api)("close_gripper", {})["ok"]
    report = evaluate_outcome(session, {"forbid_tokens": ["payload.held"]})
    assert not report.ok
    assert any("forbid token payload.held is present" in line for line in report.failed)


def test_forbid_token_unknown_on_fresh_mock_fails() -> None:
    session = _session()
    report = evaluate_outcome(session, {"forbid_tokens": ["payload.held"]})
    assert not report.ok
    assert any("forbid token payload.held unknown" in line for line in report.failed)

    packaged = build_mock_session()
    packaged_report = evaluate_outcome(packaged, {"forbid_tokens": ["payload.held"]})
    assert not packaged_report.ok
    assert any("unknown" in line for line in packaged_report.failed)


def test_tokens_follow_mock_gripper_open_and_close() -> None:
    session = _session()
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
    assert api.list_snapshots == ["", "truth-snap"]

    paged, paged_api = _truth_session(entities, filter_query=False)
    found = evaluate_outcome(
        paged,
        {"entity": {"name": "obj21", "exists": True, "z_min_mm": 40, "z_max_mm": 60}},
    )
    assert found.ok, found.failed
    assert 20 in paged_api.list_offsets
    assert paged_api.list_snapshots == ["", "truth-snap"]
    assert paged_api.got_snapshots == ["truth-snap"]

    hidden = evaluate_outcome(paged, {"entity": {"name": "obj21", "exists": False}})
    assert not hidden.ok
    assert any("expected absent" in line for line in hidden.failed)


def test_center_default_tolerance_is_named_constant() -> None:
    from jiuwensymbiosis.agent import outcome as outcome_mod

    checks = load_checks({"entity": {"name": "cup", "center_mm": [100.0, 0.0, 50.0]}})
    assert checks[0]["entity"][0]["tolerance_mm"] == outcome_mod._DEFAULT_CENTER_TOLERANCE_MM
    assert outcome_mod._DEFAULT_CENTER_TOLERANCE_MM == 5.0


def test_packaged_truth_api_robot_state_shares_list_snapshot() -> None:
    from jiuwensymbiosis.testing.outcome_session import build_outcome_mock_session

    session = build_outcome_mock_session(with_truth=True)
    robot = session.api.sim_get_robot_state()
    listed = session.api.sim_list_entities(query="block")
    assert robot["robot"] == {
        "position_m": [0.0, 0.0, 0.0],
        "body_yaw_rad": 0.0,
        "linear_velocity_m_s": [0.0, 0.0, 0.0],
        "angular_velocity_rad_s": [0.0, 0.0, 0.0],
        "position_reference": "authored_root",
    }
    assert robot["snapshot_id"] == "outcome-mock"
    assert listed["snapshot_id"] == robot["snapshot_id"]
    assert robot["source"] == listed["source"] == "simulation_ground_truth"


def test_packaged_robot_state_matches_env_mock_scene_truth() -> None:
    from jiuwensymbiosis.testing.outcome_session import build_outcome_mock_session

    session = build_outcome_mock_session(with_truth=True)
    api_robot = session.api.sim_get_robot_state()["robot"]
    env_robot = session.env.query_truth("robot_state", {})["robot"]
    assert api_robot == env_robot


def test_packaged_truth_session_attaches_mock_scene_truth() -> None:
    """with_truth uses scene.objects so MockArmEnv advertises truth and query_truth works."""
    from jiuwensymbiosis.testing.outcome_session import build_outcome_mock_session

    session = build_outcome_mock_session(with_truth=True)
    assert "simulation.truth" in session.env.capabilities
    assert "simulation.truth" not in type(session.env).capabilities
    listed = session.env.query_truth("list_entities", {"query": "block", "limit": 20, "offset": 0})
    assert listed["total"] >= 1
    entity_id = listed["entities"][0]["entity_id"]
    state = session.env.query_truth("entity_state", {"entity_id": entity_id, "frame": "world"})
    assert state["entity"]["name"] == "block"
    # API entity checks still use the fixed table (entity_id == name).
    api_listed = session.api.sim_list_entities(query="block")
    assert any(row["entity_id"] == "block" for row in api_listed["entities"])


def test_entity_check_fails_without_simulation_truth() -> None:
    session = _session()
    report = evaluate_outcome(session, {"entity": {"name": "cup", "exists": True}})
    assert not report.ok
    assert any("simulation.truth" in line for line in report.failed)


def test_sequence_ok_combines_with_run_result() -> None:
    session = _session()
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
    assert any("no run result" in line for line in world_only.skipped)
    assert all("no run result" not in line for line in world_only.passed)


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
    with pytest.raises(ValueError, match="cannot be combined with") as mixed:
        load_checks(
            {
                "checks": {"require_tokens": ["payload.clear"]},
                "forbid_tokens": ["payload.held"],
                "bogus": 1,
            }
        )
    assert "unknown field" in str(mixed.value)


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
    with pytest.raises(ValueError, match="empty"):
        load_checks({})
    with pytest.raises(ValueError, match="more than once"):
        load_checks({"require_tokens": ["payload.clear", "payload.clear"]})
    with pytest.raises(ValueError, match="both center_mm and center"):
        load_checks({"entity": {"name": "cup", "center_mm": [0, 0, 20], "center": [0, 0, 20]}})
    with pytest.raises(ValueError, match="cannot prove"):
        load_checks({"forbid_tokens": ["body.home"]})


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
    seq = tmp_path / "seq.yaml"
    seq.write_text("sequence_ok: true\n", encoding="utf-8")
    assert outcome_main(["--checks", str(seq), "--mock", "--run-result", str(run)]) == 2
    run.write_text(json.dumps({"ok": True}), encoding="utf-8")
    assert outcome_main(["--checks", str(seq), "--mock", "--run-result", str(run)]) == 0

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


def test_report_is_frozen_and_page_cap_is_documented() -> None:
    from jiuwensymbiosis.agent import outcome as outcome_mod

    report = OutcomeReport(ok=True, failed=(), passed=(), skipped=())
    with pytest.raises(FrozenInstanceError):
        report.ok = False  # type: ignore[misc]
    assert outcome_mod._ENTITY_PAGE == 20
    assert outcome_mod._ENTITY_PAGE_CAP == 64
    assert outcome_mod._ENTITY_PAGE * outcome_mod._ENTITY_PAGE_CAP == 1280


def test_disconnected_session_fails_closed() -> None:
    session = make_mock_session()
    report = evaluate_outcome(session, {"sequence_ok": False})
    assert not report.ok
    assert any("not connected" in line for line in report.failed)


def test_truth_capability_uses_env_and_api_intersection() -> None:
    env = MockArmEnv()
    env.connect()
    api = _TruthApi(
        env,
        [{"entity_id": "cup-1", "name": "cup", "kind": "object", "center_m": [0.0, 0.0, 0.05]}],
    )
    session = RobotSession(env=env, api=api, name="api-only-truth")
    report = evaluate_outcome(session, {"entity": {"name": "cup", "exists": True}})
    assert not report.ok
    assert any("simulation.truth" in line for line in report.failed)


def test_exists_only_does_not_require_get() -> None:
    class _ListOnlyApi(MockApi):
        @implements(SIM_LIST_ENTITIES)
        def sim_list_entities(
            self, query: str = "", kind: str = "", limit: int = 20, offset: int = 0, snapshot_id: str = ""
        ) -> dict[str, Any]:
            del query, kind, limit, snapshot_id, offset
            return {
                "snapshot_id": "snap",
                "entities": [{"entity_id": "cup-1", "name": "cup", "kind": "object"}],
                "next_offset": None,
            }

    env = _TruthEnv()
    env.connect()
    session = RobotSession(env=env, api=_ListOnlyApi(env), name="list-only")
    exists = evaluate_outcome(session, {"entity": {"name": "cup", "exists": True}})
    assert exists.ok, exists.failed
    pose = evaluate_outcome(session, {"entity": {"name": "cup", "z_min_mm": 0, "z_max_mm": 100}})
    assert not pose.ok
    assert any("sim_get_entity_state" in line for line in pose.failed)


def test_pagination_rejects_snapshot_skip_and_duplicate_ids() -> None:
    entities = [
        {"entity_id": f"id-{index}", "name": f"obj{index}", "kind": "object", "center_m": [0.0, 0.0, 0.05]}
        for index in range(25)
    ]

    class _ChangingSnap(_TruthApi):
        def sim_list_entities(
            self, query: str = "", kind: str = "", limit: int = 20, offset: int = 0, snapshot_id: str = ""
        ) -> dict[str, Any]:
            payload = super().sim_list_entities(
                query=query, kind=kind, limit=limit, offset=offset, snapshot_id=snapshot_id
            )
            if offset:
                payload["snapshot_id"] = "other-snap"
            return payload

    changing, _api = _truth_session(entities, filter_query=False)
    changing.api = _ChangingSnap(changing.env, entities, filter_query=False)
    changed = evaluate_outcome(changing, {"entity": {"kind": "object", "exists": True}})
    assert not changed.ok
    assert any("snapshot_id" in line for line in changed.failed)

    class _Skip(_TruthApi):
        def sim_list_entities(
            self, query: str = "", kind: str = "", limit: int = 20, offset: int = 0, snapshot_id: str = ""
        ) -> dict[str, Any]:
            payload = super().sim_list_entities(
                query=query, kind=kind, limit=limit, offset=offset, snapshot_id=snapshot_id
            )
            if payload.get("next_offset") is not None:
                payload["next_offset"] = offset + 40
            return payload

    skipped, _skip_api = _truth_session(entities, filter_query=False)
    skipped.api = _Skip(skipped.env, entities, filter_query=False)
    skip_report = evaluate_outcome(skipped, {"entity": {"kind": "object", "exists": True}})
    assert not skip_report.ok
    assert any("skipped rows" in line for line in skip_report.failed)

    class _Dup(_TruthApi):
        def sim_list_entities(
            self, query: str = "", kind: str = "", limit: int = 20, offset: int = 0, snapshot_id: str = ""
        ) -> dict[str, Any]:
            payload = super().sim_list_entities(
                query=query, kind=kind, limit=limit, offset=offset, snapshot_id=snapshot_id
            )
            if payload["entities"]:
                payload["entities"] = [payload["entities"][0], dict(payload["entities"][0])]
                payload["next_offset"] = None
            return payload

    dup_session, _dup_api = _truth_session(entities, filter_query=False)
    dup_session.api = _Dup(dup_session.env, entities, filter_query=False)
    dup_report = evaluate_outcome(dup_session, {"entity": {"kind": "object", "exists": True}})
    assert not dup_report.ok
    assert any("repeated entity_id" in line for line in dup_report.failed)


def test_cli_writes_usage_to_injected_out_and_rejects_live(tmp_path) -> None:
    buf = io.StringIO()
    code = outcome_main(["--checks", str(tmp_path / "missing.yaml"), "--mock"], out=buf)
    assert code == 1
    assert "error:" in buf.getvalue()
    live = io.StringIO()
    assert outcome_main(["--checks", str(tmp_path / "missing.yaml"), "--live"], out=live) == 1
    assert "live" in live.getvalue()


def test_cli_internal_error_uses_exit_3(monkeypatch, tmp_path) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("judge exploded")

    monkeypatch.setattr("jiuwensymbiosis.agent.outcome.evaluate_outcome", boom)
    checks = tmp_path / "ok.yaml"
    checks.write_text("sequence_ok: false\n", encoding="utf-8")
    buf = io.StringIO()
    assert outcome_main(["--checks", str(checks), "--mock"], out=buf) == EXIT_INTERNAL
    assert "internal" in buf.getvalue()


@pytest.mark.parametrize("factory", ["packaged", "tests_double"])
def test_access_latch_on_packaged_and_test_double(factory: str) -> None:
    from jiuwensymbiosis.testing.outcome_session import _OutcomeMockApi

    env = MockArmEnv()
    env.connect()
    api = _OutcomeMockApi(env) if factory == "packaged" else MockApi(env)
    assert api.close_access("drawer")["reason"] == "not open"
    assert api.open_access("  ")["reason"] == "missing object_name"
    assert api.open_access(None)["reason"] == "bad object_name"
    opened = api.open_access(" drawer ")
    assert opened == {"ok": True, "object_name": "drawer", "state": "open"}
    assert api.access_open["drawer"] is True
    closed = api.close_access("drawer")
    assert closed == {"ok": True, "object_name": "drawer", "state": "closed"}
    assert api.close_access("drawer")["reason"] == "not open"


def test_packaged_access_matches_test_double_signature() -> None:
    from jiuwensymbiosis.testing.outcome_session import _OutcomeMockApi

    for name in ("open_access", "close_access"):
        packaged = inspect.signature(getattr(_OutcomeMockApi, name))
        double = inspect.signature(getattr(MockApi, name))
        assert list(packaged.parameters) == list(double.parameters)
