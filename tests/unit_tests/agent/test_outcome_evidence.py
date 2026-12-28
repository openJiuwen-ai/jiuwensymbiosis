# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Final observations and world snapshots have separate clocks and ownership."""

from __future__ import annotations

from dataclasses import replace
from threading import Event, Thread
from unittest.mock import Mock

import pytest

from jiuwensymbiosis.agent import outcome
from jiuwensymbiosis.agent.outcome import EvidenceUnavailable, RunEvidence, bind_scene, collect_evidence
from jiuwensymbiosis.agent.session import CancelToken, RobotSession, RunCancelled
from jiuwensymbiosis.api.outcome_spec import EntitySpec, OutcomeSpec, env_preflight_error, preflight_error
from jiuwensymbiosis.env.final_state import FinalState, StateSample
from jiuwensymbiosis.env.mock import MockArmEnv
from tests.mocks.mock_api import MockSceneTruthApi
from tests.mocks.mock_scene import MockObject, MockScene


def _session(*names: str) -> RobotSession:
    objects = [MockObject(n, (120, -35), (20, 30, 80), (0, 0, 0)) for n in names]
    env = MockArmEnv(scene=MockScene(objects))
    return RobotSession(env, MockSceneTruthApi(env), environment="mock")


def _spec(*items: EntitySpec) -> OutcomeSpec:
    return OutcomeSpec(entities=items)


def _run(session: RobotSession, spec: OutcomeSpec) -> RunEvidence:
    return RunEvidence("run", session.environment, bind_scene(session, spec, None))


def test_world_center_from_detail_in_mm(monkeypatch):
    session = _session("Box", "box")
    spec = _spec(
        EntitySpec(name="Box", min_height_mm=40), EntitySpec(name="Box", center_mm=(120, -35, 40), tolerance_mm=0)
    )
    query = Mock(wraps=session.env.query_truth)
    monkeypatch.setattr(session.env, "query_truth", query)
    run = _run(session, spec)
    final = collect_evidence(session, spec, run, None, sampled_after=6)
    assert not final.codes
    a, b = final.entities
    assert a.exists and a.center_mm == pytest.approx((120, -35, 40))
    assert replace(b, index=0) == a
    assert [call.args[0] for call in query.call_args_list] == ["list_entities", "list_entities", "entity_state"]
    start, end, detail = [call.args[1] for call in query.call_args_list]
    assert start == {"limit": 1} and "snapshot_id" not in end
    assert detail == {"entity_id": a.entity_id, "snapshot_id": a.snapshot_id, "frame": "world"}


def test_entity_snapshot_consistency(monkeypatch):
    session = _session("Box", *(f"filler{i}" for i in range(49)), "Box", "box")
    query = Mock(wraps=session.env.query_truth)
    monkeypatch.setattr(session.env, "query_truth", query)
    key = query("list_entities", {})["entities"][0]["entity_id"]
    spec = _spec(
        EntitySpec(entity_id=key),
        EntitySpec(entity_id="missing", exists=False),
        EntitySpec(entity_id=key, min_height_mm=1),
    )
    run = _run(session, spec)
    query.reset_mock()
    found, absent, measured = collect_evidence(session, spec, run, None, sampled_after=6).entities
    assert found.exists and measured.center_mm == pytest.approx((120, -35, 40))
    assert absent.exists is False and found.snapshot_id == measured.snapshot_id == absent.snapshot_id
    assert [c.args[0] for c in query.call_args_list] == ["entity_state"] * 2 + ["list_entities"] * 2
    assert "snapshot_id" not in query.call_args_list[0].args[1]
    assert all(c.args[1]["snapshot_id"] == found.snapshot_id for c in query.call_args_list[1:])
    assert query.call_args_list[-1].args[1]["offset"] == 50

    by_name = _spec(EntitySpec(name="Box"), EntitySpec(name="box"), EntitySpec(name="BOX"))
    many, one, none = collect_evidence(session, by_name, run, None, sampled_after=6).entities
    assert many.code == "ambiguous_entity" and many.exists is None
    assert one.exists is True and none.exists is False
    session.env.reset()
    final = collect_evidence(session, by_name, run, None, sampled_after=6)
    assert final.codes == ("scene_changed",) and all(f.exists is None for f in final.entities)


def test_unbound_unknown_id_requires_inventory(monkeypatch):
    session = _session("A")
    spec = _spec(EntitySpec(entity_id="missing", exists=False))
    run = _run(session, spec)
    query = Mock(wraps=session.env.query_truth)
    monkeypatch.setattr(session.env, "query_truth", query)
    (fact,) = collect_evidence(session, spec, run, None, sampled_after=6).entities
    assert fact.exists is False and fact.snapshot_id
    assert [c.args[0] for c in query.call_args_list] == ["entity_state", "list_entities"]
    assert "snapshot_id" not in query.call_args.args[1]


@pytest.mark.parametrize("field", ["step", "captured_at"])
def test_new_snapshot_cannot_go_backwards(monkeypatch, field):
    session = _session("cube")
    session.env.move(200, 0, 100)
    spec = _spec(EntitySpec(name="cube"))
    run = _run(session, spec)
    query = session.env.query_truth
    monkeypatch.setattr(session.env, "query_truth", lambda op, params: {**query(op, params), field: 0})
    (fact,) = collect_evidence(session, spec, run, None, sampled_after=6).entities
    assert fact.exists is None and fact.code == "stale_snapshot"


@pytest.mark.parametrize(
    "change",
    [
        {"total": 3},
        {"total": True},
        {"next_offset": 0},
        {"next_offset": 3},
        {"entities": []},
        {"entities": [{"entity_id": "a", "name": "A"}] * 2},
    ],
)
def test_incomplete_inventory_never_proves_absence(monkeypatch, change):
    session = _session("A", "B")
    spec = _spec(EntitySpec(name="missing", exists=False))
    run = _run(session, spec)
    query = session.env.query_truth
    monkeypatch.setattr(session.env, "query_truth", lambda op, p: {**query(op, p), **change})
    (fact,) = collect_evidence(session, spec, run, None, sampled_after=6).entities
    assert fact.exists is None and fact.code == "incomplete_pagination"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"snapshot_id": "other"}, "snapshot_mismatch"),
        ({"step": 1}, "snapshot_mismatch"),
        ({"captured_at": 0}, "snapshot_mismatch"),
        ({"scene_instance_id": "other"}, "scene_changed"),
        ({"reset_generation": 1}, "scene_changed"),
        ({"frame": "base"}, "invalid_snapshot"),
        ({"units": {"length": "mm"}}, "invalid_snapshot"),
        ({"source": "model"}, "invalid_snapshot"),
        ({"entity": {"entity_id": "other", "center_m": [0, 0, 0]}}, "invalid_entity"),
        (ValueError("snapshot_expired_or_scene_reset"), "snapshot_expired_or_scene_reset"),
    ],
)
def test_snapshot_failure_never_restarts(monkeypatch, change, code):
    session = _session("A")
    spec = _spec(EntitySpec(name="A", min_height_mm=1))
    run = _run(session, spec)
    query = session.env.query_truth

    def changed(op, params):
        data = query(op, params)
        if op == "entity_state":
            if isinstance(change, Exception):
                raise change
            data.update(change)
        return data

    observed = Mock(side_effect=changed)
    monkeypatch.setattr(session.env, "query_truth", observed)
    final = collect_evidence(session, spec, run, None, sampled_after=6)
    assert final.codes == (code,) and final.entities[0].center_mm is None
    assert observed.call_count == 2


@pytest.mark.parametrize("coords", [None, (1, 2), (1, 2, True), (1, 2, float("nan")), (1, 2, 1e308)])
def test_missing_center_preserves_existence(monkeypatch, coords):
    session = _session("A")
    spec = _spec(EntitySpec(name="A", min_height_mm=1))
    run = _run(session, spec)
    query = session.env.query_truth

    def malformed(op, params):
        data = query(op, params)
        if op == "entity_state":
            data["entity"]["center_m"] = coords
        return data

    monkeypatch.setattr(session.env, "query_truth", malformed)
    (fact,) = collect_evidence(session, spec, run, None, sampled_after=6).entities
    assert fact.exists and fact.center_mm is None and fact.code == "missing_center"


def test_static_truth_gate_and_no_queries_for_self_state(monkeypatch):
    session = _session("A")
    spec = _spec(EntitySpec(name="A"))
    query = Mock()
    monkeypatch.setattr(session.env, "query_truth", query)
    assert bind_scene(session, OutcomeSpec(requires=("body.home",)), None) is None
    with pytest.raises(EvidenceUnavailable, match="final_state_unavailable"):
        bind_scene(session, OutcomeSpec(requires=("payload.held",)), None)
    for env in ("hardware", "unknown"):
        session.environment = env
        with pytest.raises(EvidenceUnavailable, match="simulation_truth_unavailable"):
            bind_scene(session, spec, None)
    query.assert_not_called()
    for caps, policy, bound in [
        (set(), True, True),
        ({"simulation.truth"}, False, True),
        ({"simulation.truth"}, True, False),
    ]:
        assert (
            preflight_error(spec, environment="simulation", capabilities=caps, authorized=policy, has_reader=bound)
            == "simulation_truth_unavailable"
        )
    assert not preflight_error(
        OutcomeSpec(), environment="unknown", capabilities=set(), authorized=False, has_reader=False
    )


STATE_RUN = RunEvidence("run", "mock", None)


@pytest.mark.parametrize("available", [("payload.held",), ("payload.held", "payload.clear")])
def test_read_expands_only_to_declared_exclusions_with_unknown_effector_roster(monkeypatch, available):
    session = _session()
    env = session.env
    spec = OutcomeSpec(requires=("payload.held",), effector="left")
    sample = StateSample("payload.held", "left", True, "contact", 7, 11)
    read = Mock(return_value=FinalState((sample,)))
    monkeypatch.setattr(outcome, "monotonic", lambda: 10.0)
    monkeypatch.setattr(env, "final_state_tokens", frozenset(available))
    monkeypatch.setattr(env, "read_final_state", read)
    assert getattr(env, "final_state_effectors", None) is None
    assert env_preflight_error(spec, environment="mock", env=env) is None
    read.assert_not_called()
    evidence = collect_evidence(session, spec, STATE_RUN, None, sampled_after=6)
    read.assert_called_once_with(frozenset(available), effector="left", deadline=12, sampled_after=6)
    assert evidence.state.samples == (sample,)


def test_withdrawn_measurement_does_not_turn_exclusions_into_a_substitute(monkeypatch):
    session = _session()
    spec = OutcomeSpec(forbids=("payload.held",))
    monkeypatch.setattr(session.env, "final_state_tokens", frozenset({"payload.held"}))
    run = _run(session, spec)
    monkeypatch.setattr(session.env, "final_state_tokens", frozenset({"payload.clear"}))
    read = Mock()
    monkeypatch.setattr(session.env, "read_final_state", read)
    final = collect_evidence(session, spec, run, None, sampled_after=6)
    assert final.codes == ("missing_state",)
    read.assert_not_called()


def test_undeclared_clear_cannot_prove_forbidden_hold(monkeypatch):
    session = _session()
    spec = OutcomeSpec(forbids=("payload.held",))
    clear = StateSample("payload.clear", "left", True, "contact", 7, 11)
    read = Mock(return_value=FinalState((clear,), ("left",)))
    monkeypatch.setattr(outcome, "monotonic", lambda: 10.0)
    monkeypatch.setattr(session.env, "final_state_tokens", frozenset({"payload.held"}))
    monkeypatch.setattr(session.env, "read_final_state", read)
    evidence = collect_evidence(session, spec, STATE_RUN, None, sampled_after=6)
    assert read.call_args.args[0] == {"payload.held"}
    verdict = outcome.evaluate(spec, outcome.ExecutionFacts(True, None), evidence)
    assert verdict["status"] == "insufficient_evidence" and not evidence.state.samples


def test_only_requested_tokens_and_effectors_can_supply_measurements(monkeypatch):
    session = _session()
    spec = OutcomeSpec(requires=("body.home", "payload.held"), effector="left")
    home = StateSample("body.home", None, True, "pose", 7, 11, source="action_feedback")
    held = StateSample("payload.held", "left", True, "contact", 8, 11)
    extra = replace(held, effector="right")
    read = Mock(return_value=FinalState((home, held, extra), ("left", "right")))
    monkeypatch.setattr(outcome, "monotonic", lambda: 10.0)
    monkeypatch.setattr(session.env, "final_state_tokens", frozenset(spec.requires))
    monkeypatch.setattr(session.env, "read_final_state", read)
    final = collect_evidence(session, spec, STATE_RUN, None, sampled_after=6)
    assert read.call_args.args[0] == set(spec.requires)
    assert final.state.samples == (home, held)


def test_preflight_rejects_missing_reader_but_accepts_instance_override(monkeypatch):
    env = MockArmEnv()
    spec = OutcomeSpec(requires=("body.home",))
    monkeypatch.delattr(MockArmEnv, "read_final_state")
    assert env_preflight_error(spec, environment="mock", env=env) == "final_state_unavailable"
    reader = Mock()
    monkeypatch.setattr(env, "read_final_state", reader, raising=False)
    assert env_preflight_error(spec, environment="mock", env=env) is None
    reader.assert_not_called()


@pytest.mark.parametrize("effector", ["left", "right"])
@pytest.mark.parametrize("source", ["action_feedback", "device_observation"])
def test_every_effector_requires_a_new_measurement_after_execution(monkeypatch, effector, source):
    session = _session()
    sample = StateSample("payload.held", effector, True, "contact", 6, 10, source=source)
    read = Mock(return_value=FinalState((sample,), ("left", "right")))
    monkeypatch.setattr(outcome, "monotonic", lambda: 10.0)
    monkeypatch.setattr(session.env, "final_state_tokens", frozenset({"payload.held"}))
    monkeypatch.setattr(session.env, "read_final_state", read)
    spec = OutcomeSpec(requires=("payload.held",), effector=effector)
    for boundary, accepted in ((5, True), (6, False), (7, False)):
        evidence = collect_evidence(session, spec, STATE_RUN, None, sampled_after=boundary)
        assert read.call_args.kwargs["sampled_after"] == boundary
        assert bool(evidence.state.samples) is accepted
    assert read.call_count == 3


def test_stale_or_incomparable_measurements_are_unknown(monkeypatch):
    session = _session()
    monkeypatch.setattr(outcome, "monotonic", lambda: 10.0)
    held = StateSample("payload.held", "left", True, "contact", 7, 11)
    bad = (
        replace(held, sampled_at=6),
        replace(held, valid_until=9),
        replace(held, basis=""),
        replace(held, token=[]),
        replace(held, sampled_at=11),
        replace(held, sampled_at=float("nan")),
        replace(held, valid_until=float("inf")),
    )
    read = Mock(return_value=FinalState(bad))
    monkeypatch.setattr(session.env, "final_state_tokens", frozenset({"payload.held"}))
    monkeypatch.setattr(session.env, "read_final_state", read)
    spec = OutcomeSpec(requires=("payload.held",), effector="left")
    assert not collect_evidence(session, spec, STATE_RUN, None, sampled_after=6).state.samples
    read.assert_called_once()


@pytest.mark.parametrize(("sampled_at", "valid_until"), [(10, 10.5), (10.5, 12)])
def test_entity_pagination_cannot_validate_an_expired_or_future_sample(monkeypatch, sampled_at, valid_until):
    session = _session(*[f"object{i}" for i in range(51)])
    spec = replace(_spec(EntitySpec(name="object50")), requires=("body.home",))
    run = _run(session, spec)
    now = [10.0]
    monkeypatch.setattr(outcome, "monotonic", lambda: now[0])
    home = StateSample("body.home", None, True, "pose", sampled_at, valid_until)
    monkeypatch.setattr(session.env, "read_final_state", Mock(return_value=FinalState((home,))))
    query = session.env.query_truth

    def page(op, params):
        if params.get("offset") == 50:
            now[0] += 1
        return query(op, params)

    monkeypatch.setattr(session.env, "query_truth", page)
    evidence = collect_evidence(session, spec, run, None, sampled_after=9)
    assert evidence.entities[0].exists and not evidence.state.samples
    assert outcome.evaluate(spec, outcome.ExecutionFacts(True, None), evidence)["status"] == "insufficient_evidence"


@pytest.mark.parametrize("with_token", [True, False])
@pytest.mark.parametrize("preflight", [True, False])
def test_deadline_retains_read_owner(monkeypatch, with_token, preflight):
    session = _session("A")
    session.connect()
    spec = _spec(EntitySpec(name="A", min_height_mm=5))
    run = _run(session, spec)
    token = CancelToken() if with_token else None
    started, release = Event(), Event()
    query = session.env.query_truth
    threads = []

    def blocked(op, params):
        from threading import current_thread

        threads.append(current_thread())
        started.set()
        assert release.wait(5)
        return query(op, params)

    monkeypatch.setattr(session.env, "query_truth", blocked)
    monkeypatch.setattr(outcome, "DEFAULT_READ_TIMEOUT_S", 0.1)
    try:
        with session.task_scope(token):
            if preflight:
                with pytest.raises(EvidenceUnavailable, match="read_timeout"):
                    bind_scene(session, spec, token)
            else:
                final = collect_evidence(session, spec, run, token, sampled_after=6)
                assert final.codes == ("read_timeout",)
                assert final.entities[0].exists is None
            assert started.is_set() and session.cancel_token is token
            assert token is None or (not token.is_set() and token.pending_work)
            assert collect_evidence(session, spec, run, token, sampled_after=6).codes == ("pending_work",)
        assert session.cancel_token is None
        session.disconnect()
        assert session.cleanup_report().connected and session.cleanup_report().pending_work
        with pytest.raises(RuntimeError, match="busy"), session.task_scope(None):
            pytest.fail("unexpected reuse")
    finally:
        release.set()
        for thread in threads:
            thread.join(2)
        session.disconnect()
    assert len(threads) == 1 and session.cleanup_report().released


def test_shared_budget_across_state_and_pages(monkeypatch):
    session = _session(*[f"object{i}" for i in range(51)])
    spec = replace(_spec(EntitySpec(name="object50")), requires=("body.home",))
    run = _run(session, spec)
    now = [10.0]
    monkeypatch.setattr(outcome, "monotonic", lambda: now[0])
    query = session.env.query_truth

    def state(*args, **kw):
        now[0] += 1.1
        return FinalState()

    def page(op, params):
        now[0] += 1.1
        return query(op, params)

    monkeypatch.setattr(session.env, "read_final_state", state)
    observed = Mock(side_effect=page)
    monkeypatch.setattr(session.env, "query_truth", observed)
    final = collect_evidence(session, spec, run, None, sampled_after=6)
    assert final.codes == ("read_timeout",)
    observed.assert_called_once()


def test_cancelled_or_pending_no_new_calls(monkeypatch):
    session = _session("A")
    spec = _spec(EntitySpec(name="A"))
    run = _run(session, spec)
    token = CancelToken()
    query = Mock(side_effect=RunCancelled)
    monkeypatch.setattr(session.env, "query_truth", query)
    with session.task_scope(token):
        finish = token.register_work("motion")
        try:
            assert collect_evidence(session, spec, run, token, sampled_after=6).codes == ("pending_work",)
        finally:
            finish()
        query.assert_not_called()
        with pytest.raises(RunCancelled):
            collect_evidence(session, spec, run, token, sampled_after=6)
        token.set()
        with pytest.raises(RunCancelled):
            bind_scene(session, spec, None)
        with pytest.raises(RunCancelled):
            collect_evidence(session, spec, run, None, sampled_after=6)
    query.assert_called_once()
    assert session.cleanup_report().released


def test_thread_start_failure_releases_registration(monkeypatch):
    session = _session("A")
    spec = _spec(EntitySpec(name="A"))
    monkeypatch.setattr(Thread, "start", Mock(side_effect=RuntimeError("start failed")))
    with pytest.raises(EvidenceUnavailable, match="read_failed"):
        bind_scene(session, spec, None)
    assert session.cleanup_report().released
