# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Final measurements keep their own scope, clock and simulation binding."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from jiuwensymbiosis.agent.session import RunCancelled
from jiuwensymbiosis.env.final_state import FinalState, StateSample
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.simulators.common import agent
from tests.mocks.mock_scene import MockScene

TOKENS = frozenset({"payload.held", "payload.clear", "payload.stowed", "body.home"})


def test_mock_requires_object_provider_and_never_synthesizes_measurements():
    for scene in (None, SimpleNamespace(render_rgb=Mock()), MockScene(objects=[])):
        env = MockArmEnv(scene=scene)
        assert env.truth_authorized is isinstance(scene, MockScene)
        env.home()
        assert env.read_final_state(TOKENS, deadline=float("inf")) == FinalState()


@pytest.fixture
def simulation(monkeypatch):
    state = {
        "state": "ready",
        "scene": {"instance_id": "world", "arm_planning_ready": True, "effectors_ready": True},
        "cycle": 3,
        "measured_at": 9.9,
        "effectors": {"left": {"holding_payload": True}, "right": {"holding_payload": False}},
        "final_effector_samples": {
            "left": {"sampled_at": 9.0, "sequence": 7, "holding_payload": True},
            "right": {"sampled_at": 9.0, "sequence": 7, "holding_payload": False},
        },
    }
    monkeypatch.setattr(agent, "time", SimpleNamespace(monotonic=lambda: 10.0))
    preview = Mock()
    preview.status.return_value = state
    session = agent.make_session(preview, observation_mode="ground_truth")
    assert session.environment == "simulation"
    assert preview.status.call_count == 2  # Session precheck, then arm capability check.
    preview.status.reset_mock()
    return session.env, preview, state


def test_effector_sample_provenance(simulation):
    env, preview, state = simulation
    assert env.read_final_state(TOKENS, effector="left", deadline=11) == FinalState(
        (
            StateSample("payload.clear", "left", False, "simulation.grasp_contact", 9, 11, 7),
            StateSample("payload.held", "left", True, "simulation.grasp_contact", 9, 11, 7),
        ),
        ("left", "right"),
    )
    preview.status.assert_called_once_with()
    assert not env.read_final_state(TOKENS, effector="missing", deadline=11).samples
    del state["final_effector_samples"]["left"]
    result = env.read_final_state(TOKENS, deadline=11)
    assert result.effectors == ("left", "right")
    assert result.samples == (
        StateSample("payload.clear", "right", True, "simulation.supported_release", 9, 11, 7),
        StateSample("payload.held", "right", False, "simulation.supported_release", 9, 11, 7),
    )
    preview.query_scene.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [
        {"sampled_at": 7.99},
        {"sampled_at": 9.99},
        {"sampled_at": float("nan")},
        {"sampled_at": float("inf")},
        {"sequence": True},
        {"sequence": 0},
        {"holding_payload": False},
        {"holding_payload": None},
    ],
)
def test_fresh_publication_cannot_refresh_bad_measurements(simulation, changes):
    env, _, state = simulation
    state["final_effector_samples"]["left"].update(changes)
    assert not env.read_final_state(TOKENS, effector="left", deadline=11).samples


def test_stale_or_other_scene_and_no_measurement_channel(simulation):
    env, preview, state = simulation
    for change in (
        {"state": "resetting"},
        {"scene": dict(state["scene"], instance_id="other")},
        {"scene": dict(state["scene"], effectors_ready=False)},
        {"cycle": 4},
        {"measured_at": 10.1},
        {"final_effector_samples": None},
        {"effectors": {"left": state["effectors"]["left"]}},
        {
            "effectors": {"right": state["effectors"]["right"]},
            "final_effector_samples": {"right": state["final_effector_samples"]["right"]},
        },
    ):
        preview.status.return_value = {**state, **change}
        assert env.read_final_state(TOKENS, deadline=11) == FinalState()
    preview.status.return_value = state
    preview.query_scene.return_value = {"scene_instance_id": "world", "reset_generation": 4}
    env.query_truth("list_entities", {})
    assert env.read_final_state(TOKENS, deadline=11) == FinalState()


def test_readonly_constructor_does_not_add_status_queries(simulation):
    _, preview, _ = simulation
    driver = agent.SimulationDriver(preview, observation_mode="ground_truth", actions_enabled=False)
    unbound = agent.SimulationEnv(driver)
    assert unbound.read_final_state(TOKENS, deadline=11) == FinalState()
    preview.status.assert_not_called()
    session = agent.make_session(preview, observation_mode="ground_truth", actions_enabled=False)
    preview.status.assert_called_once_with()
    assert session.env.read_final_state(TOKENS, deadline=11).effectors == ("left", "right")


def test_read_deadline_and_unsupported_tokens(simulation, monkeypatch):
    env, preview, _ = simulation
    assert env.read_final_state(TOKENS, deadline=10) == FinalState()
    assert env.read_final_state(frozenset({"body.home", "payload.stowed"}), deadline=11) == FinalState()
    preview.status.assert_not_called()
    monkeypatch.setattr(agent, "time", SimpleNamespace(monotonic=Mock(side_effect=[10.0, 10.2])))
    assert env.read_final_state(TOKENS, deadline=10.1) == FinalState()
    preview.status.assert_called_once_with()


@pytest.mark.parametrize("mode", ["visual", "perception"])
def test_visual_policy_does_not_read_simulator_evidence(simulation, mode):
    _, preview, _ = simulation
    env = agent.SimulationEnv(agent.SimulationDriver(preview, observation_mode=mode))
    assert not env.truth_authorized
    assert env.read_final_state(TOKENS, deadline=11) == FinalState()
    with pytest.raises(RuntimeError, match="disabled"):
        env.query_truth("list_entities", {})
    preview.status.assert_not_called()
    preview.query_scene.assert_not_called()


def test_truth_queries_preserve_recovery_and_propagate_driver_cancellation(simulation):
    env, preview, _ = simulation
    assert env.truth_authorized
    env.driver._recovery_observation_after = 3.0
    with pytest.raises(ValueError):
        env.query_truth("robot_state", {})
    preview.query_scene.assert_not_called()
    initial = {"scene_instance_id": "world", "reset_generation": 3, "captured_at": 9}
    preview.query_scene.side_effect = [initial, TimeoutError(), {**initial, "reset_generation": 4}]
    assert env.query_truth("list_entities", {"limit": 1}) is initial
    preview.query_scene.assert_called_once_with("list_entities", {"limit": 1}, cancelled=env.driver.cancelled)
    assert env.driver._recovery_observation_after == 3.0
    with pytest.raises(TimeoutError):
        env.query_truth("entity_state", {})
    assert not env.driver.cancelled.is_set()
    with pytest.raises(RunCancelled):
        env.query_truth("entity_state", {})
    assert env.driver.cancelled.is_set()
    with pytest.raises(RunCancelled):
        env.read_final_state(TOKENS, deadline=11)
    preview.status.assert_not_called()
