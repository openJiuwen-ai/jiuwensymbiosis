# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The rails that act on "this action moves the robot or what it holds" agree on which actions those are.

RecoveryRail recovers after such an action fails; StepReachRail's latch refuses them after a refused motion.
Both read it from the one shared tag set next to ``ActionSpec`` (``MOVING_TAGS``), applied to the tags the
session's api implements an action with (``rails.tool_args.action_tags``), in the shared vocabulary or not,
and resolved by the name the tools carry: the spec's, whatever the method implementing it is called.
"""

import asyncio
from types import SimpleNamespace

import pytest
from openjiuwen.core.runner.callback.errors import AbortError

from jiuwensymbiosis.api.actions import ACTIONS, HOME, MOVE_JOINT, MOVING_TAGS, ActionSpec, implements
from jiuwensymbiosis.rails.recovery import RecoveryRail
from jiuwensymbiosis.rails.step_reach import StepReachRail
from jiuwensymbiosis.tools.builder import build_robot_tools
from jiuwensymbiosis.tools.robot_control_tool import _build_action_index
from tests.helpers import FakeCtx


def _moving_actions() -> set[str]:
    return {name for name, spec in ACTIONS.items() if not MOVING_TAGS.isdisjoint(spec.tags)}


def _implemented(spec):
    """A body method implementing ``spec`` (``@implements`` pins its tags on ``__tool_meta__``)."""

    def method(self, **_params):
        return {"ok": True}

    return implements(spec)(method)


class _Arm:
    capabilities = frozenset({"motion.joint"})

    def get_pose(self):
        return {"x": 0.0, "y": 0.0, "z": 0.0}


def _vocabulary_body():
    """A body implementing every action of the shared vocabulary (its pose read by a plain ``get_pose``)."""
    actions = {name: _implemented(spec) for name, spec in ACTIONS.items() if name != "get_pose"}
    return type("VocabularyBody", (_Arm,), actions)()


def test_the_shared_set_names_vocabulary_actions_of_every_kind_it_holds():
    """Otherwise the two rails below could agree on an empty or partial set by accident."""
    tags = {tag for name in _moving_actions() for tag in ACTIONS[name].tags}
    assert MOVING_TAGS <= tags


def test_recovery_watches_exactly_the_actions_that_move_by_default():
    rail = RecoveryRail(SimpleNamespace(api=_vocabulary_body()))

    watched = {name for name in ACTIONS if rail._is_watched(name, tool_args=None)}

    assert watched == _moving_actions()


def _refused_after_a_refusal(api, names, *, dispatched=False) -> set[str]:
    """The calls among ``names`` StepReachRail refuses once it has refused a long move in this invocation.

    ``dispatched`` sends each through ``robot_control`` instead of calling its own tool.
    """
    rail = StepReachRail(SimpleNamespace(api=api), max_step_mm=10.0)

    def call(tool_name, tool_args):
        asyncio.run(rail.before_tool_call(FakeCtx(tool_name=tool_name, tool_args=tool_args)))

    with pytest.raises(AbortError):
        call("goto_xyzr", {"x": 800.0, "y": 0.0, "z": 0.0})
    refused = set()
    for name in names:
        try:
            call(*(("robot_control", {"action": name, "params": {}}) if dispatched else (name, {})))
        except AbortError:
            refused.add(name)
    return refused


def test_after_a_refusal_the_reach_latch_refuses_exactly_the_actions_that_move():
    api = _vocabulary_body()

    assert _refused_after_a_refusal(api, ACTIONS) == _moving_actions()
    assert _refused_after_a_refusal(api, ACTIONS, dispatched=True) == _moving_actions()


class _BodyApi:
    """A body with actions of its own, outside the shared vocabulary, implemented as every action is."""

    def get_pose(self):
        return {"x": 0.0, "y": 0.0, "z": 0.0}

    @implements(ActionSpec(name="wave_arm", description="wave the arm at the operator", tags=("motion",)))
    def wave_arm(self):
        return {"ok": True}

    @implements(ActionSpec(name="read_badge", description="read the badge held up to the camera", tags=("vision",)))
    def read_badge(self):
        return {"ok": True, "badge": ""}


def test_a_body_s_own_actions_count_as_their_tags_say_for_both_rails():
    api = _BodyApi()
    recovery = RecoveryRail(SimpleNamespace(api=api))

    assert {name for name in ("wave_arm", "read_badge") if recovery._is_watched(name)} == {"wave_arm"}
    assert _refused_after_a_refusal(api, ["wave_arm", "read_badge"]) == {"wave_arm"}


class _JointMoveUnderItsOwnName(_Arm):
    """Implements ``move_joint`` in a method named otherwise: its tool is still ``move_joint``."""

    @implements(MOVE_JOINT)
    def joint_move(self, targets):
        return {"ok": True, "moved": targets}


class _ArmWithHome(_Arm):
    @implements(HOME)
    def home(self):
        return {"ok": True}


class _HomeOverriddenUndecorated(_ArmWithHome):
    """Overrides ``home`` without repeating ``@implements``: the ``home`` tool runs this override."""

    def home(self):
        return {"ok": True, "variant": True}


@pytest.mark.parametrize(
    ("body", "action", "params", "result"),
    [
        (_JointMoveUnderItsOwnName, "move_joint", {"targets": [0.0]}, {"ok": True, "moved": [0.0]}),
        (_HomeOverriddenUndecorated, "home", {}, {"ok": True, "variant": True}),
    ],
    ids=["method named apart from its spec", "override without the decorator"],
)
def test_an_action_is_judged_under_the_name_its_tool_carries(body, action, params, result):
    """The tools reach these methods under the spec's name, so both rails must judge the spec's tags there."""
    api = body()
    assert action in {tool.card.name for tool in build_robot_tools(api)}
    assert _build_action_index(api)[action](**params) == result  # robot_control reaches this body's method
    recovery = RecoveryRail(SimpleNamespace(api=api))

    assert recovery._is_watched(action)
    assert recovery._is_watched("robot_control", tool_args={"action": action, "params": {}})
    assert _refused_after_a_refusal(api, [action]) == {action}
    assert _refused_after_a_refusal(api, [action], dispatched=True) == {action}
