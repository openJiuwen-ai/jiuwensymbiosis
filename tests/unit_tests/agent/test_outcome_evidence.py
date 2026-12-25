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
from jiuwensymbiosis.api.receipt_log import Receipt
from jiuwensymbiosis.api.receipts import interpret_action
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
    return RunEvidence("run", session.environment, bind_scene(session, spec, None), (), 1.0)


def test_world_center_from_detail_in_mm(monkeypatch):
    session = _session("Box", "box")
    spec = _spec(
        EntitySpec(name="Box", min_height_mm=40), EntitySpec(name="Box", center_mm=(120, -35, 40), tolerance_mm=0)
    )
    query = Mock(wraps=session.env.query_truth)
    monkeypatch.setattr(session.env, "query_truth", query)
    run = _run(session, spec)
    final = collect_evidence(session, spec, run, None)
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
    found, absent, measured = collect_evidence(session, spec, run, None).entities
    assert found.exists and measured.center_mm == pytest.approx((120, -35, 40))
    assert absent.exists is False and found.snapshot_id == measured.snapshot_id == absent.snapshot_id
    assert [c.args[0] for c in query.call_args_list] == ["entity_state"] * 2 + ["list_entities"] * 2
    assert "snapshot_id" not in query.call_args_list[0].args[1]
    assert all(c.args[1]["snapshot_id"] == found.snapshot_id for c in query.call_args_list[1:])
    assert query.call_args_list[-1].args[1]["offset"] == 50

    by_name = _spec(EntitySpec(name="Box"), EntitySpec(name="box"), EntitySpec(name="BOX"))
    many, one, none = collect_evidence(session, by_name, run, None).entities
    assert many.code == "ambiguous_entity" and many.exists is None
    assert one.exists is True and none.exists is False
    session.env.reset()
    final = collect_evidence(session, by_name, run, None)
    assert final.codes == ("scene_changed",) and all(f.exists is None for f in final.entities)


def test_unbound_unknown_id_requires_inventory(monkeypatch):
    session = _session("A")
    spec = _spec(EntitySpec(entity_id="missing", exists=False))
    run = _run(session, spec)
    query = Mock(wraps=session.env.query_truth)
    monkeypatch.setattr(session.env, "query_truth", query)
    (fact,) = collect_evidence(session, spec, run, None).entities
    assert fact.exists is False and fact.snapshot_id
    assert [c.args[0] for c in query.call_args_list] == ["entity_state", "list_entities"]
    assert "snapshot_id" not in query.call_args.args[1]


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
    (fact,) = collect_evidence(session, spec, run, None).entities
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
    final = collect_evidence(session, spec, run, None)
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
    (fact,) = collect_evidence(session, spec, run, None).entities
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


def _state_run(*samples: StateSample) -> RunEvidence:
    change = Receipt(interpret_action("close_gripper", {"effector": "left"}, None), (), 6.0, True, "left")
    return RunEvidence("run", "mock", None, (change,), 1.0, samples)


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
    assert env.final_state_effectors is None
    assert env_preflight_error(spec, environment="mock", env=env) is None
    read.assert_not_called()
    evidence = collect_evidence(session, spec, _state_run(), None)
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
    final = collect_evidence(session, spec, run, None)
    assert final.codes == ("missing_state",)
    read.assert_not_called()


def test_reuse_only_measured_samples_after_related_changes(monkeypatch):
    session = _session()
    monkeypatch.setattr(outcome, "monotonic", lambda: 10.0)
    right = StateSample("payload.held", "right", True, "contact", 5.0, 11.0, source="action_feedback")
    left = replace(right, effector="left")
    home = StateSample("body.home", None, False, "joint_tolerance", 8.0, 11.0)
    clear = StateSample("payload.clear", "left", True, "contact", 7.0, 11.0)
    read = Mock(return_value=FinalState((right, home, clear), ("left", "right")))
    monkeypatch.setattr(
        session.env, "final_state_tokens", frozenset({"payload.held", "payload.clear", "payload.stowed", "body.home"})
    )
    monkeypatch.setattr(session.env, "read_final_state", read)
    spec = OutcomeSpec(requires=("payload.held",), effector="right")
    run = _state_run(right, left)
    assert collect_evidence(session, spec, run, None).state.samples == (right,)
    read.assert_not_called()
    spec = replace(spec, effector="left", forbids=("body.home", "payload.stowed"))
    final = collect_evidence(session, spec, run, None)
    read.assert_called_once_with(
        frozenset({"payload.held", "payload.clear", "payload.stowed", "body.home"}),
        effector="left",
        deadline=12,
        sampled_after=6,
    )
    assert final.state == FinalState((home, clear), ("left", "right"))
    assert collect_evidence(session, spec, replace(run, reusable_samples=(home, clear)), None).state.samples == (
        home,
        clear,
    )
    assert read.call_count == 1


def test_other_effector_does_not_delay_evidence_read(monkeypatch):
    session = _session()
    sample = StateSample("payload.held", "right", True, "contact", 5, 11)
    read = Mock(return_value=FinalState((sample,), ("left", "right")))
    monkeypatch.setattr(outcome, "monotonic", lambda: 10.0)
    monkeypatch.setattr(session.env, "final_state_tokens", frozenset({"payload.held"}))
    monkeypatch.setattr(session.env, "read_final_state", read)
    spec = OutcomeSpec(requires=("payload.held",), effector="right")
    evidence = collect_evidence(session, spec, _state_run(), None)
    assert read.call_args.kwargs["sampled_after"] == 1
    assert evidence.state.samples == (sample,)


def test_stale_or_incomparable_measurements_are_unknown(monkeypatch):
    session = _session()
    monkeypatch.setattr(outcome, "monotonic", lambda: 10.0)
    held = StateSample("payload.held", "left", True, "contact", 7, 11)
    bad = (
        replace(held, sampled_at=6),
        replace(held, valid_until=9),
        replace(held, basis=""),
        replace(held, sampled_at=11),
        replace(held, sampled_at=float("nan")),
        replace(held, valid_until=float("inf")),
    )
    read = Mock(return_value=FinalState(bad))
    monkeypatch.setattr(session.env, "final_state_tokens", frozenset({"payload.held"}))
    monkeypatch.setattr(session.env, "read_final_state", read)
    spec = OutcomeSpec(requires=("payload.held",), effector="left")
    assert not collect_evidence(session, spec, _state_run(*bad), None).state.samples
    read.assert_called_once()
    run = _state_run(held)
    for completed in (None, float("nan")):
        pending = replace(run, receipts=(replace(run.receipts[0], completed_at=completed),))
        assert collect_evidence(session, spec, pending, None).codes == ("unfinished_change",)
    read.assert_called_once()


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
                final = collect_evidence(session, spec, run, token)
                assert final.codes == ("read_timeout",)
                assert final.entities[0].exists is None
            assert started.is_set() and session.cancel_token is token
            assert token is None or (not token.is_set() and token.pending_work)
            assert collect_evidence(session, spec, run, token).codes == ("pending_work",)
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
    final = collect_evidence(session, spec, run, None)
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
            assert collect_evidence(session, spec, run, token).codes == ("pending_work",)
        finally:
            finish()
        query.assert_not_called()
        with pytest.raises(RunCancelled):
            collect_evidence(session, spec, run, token)
        token.set()
        with pytest.raises(RunCancelled):
            bind_scene(session, spec, None)
        with pytest.raises(RunCancelled):
            collect_evidence(session, spec, run, None)
    query.assert_called_once()
    assert session.cleanup_report().released


def test_thread_start_failure_releases_registration(monkeypatch):
    session = _session("A")
    spec = _spec(EntitySpec(name="A"))
    monkeypatch.setattr(Thread, "start", Mock(side_effect=RuntimeError("start failed")))
    with pytest.raises(EvidenceUnavailable, match="read_failed"):
        bind_scene(session, spec, None)
    assert session.cleanup_report().released
