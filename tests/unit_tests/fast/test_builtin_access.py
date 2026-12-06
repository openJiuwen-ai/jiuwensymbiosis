# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Built-in open_access / close_access.

Sequence rules (open before a blocked grasp, no-opener fallback, close then
reach) live in ``test_access.py`` on fixture actions. This file pins the real
specs, the fail-closed default, and the mock latch.
"""

from __future__ import annotations

import pytest

import jiuwensymbiosis.contracts as contracts
from jiuwensymbiosis.adapters._common.capability_spec import ACTIONS_WITH_GENERIC_DEFAULT
from jiuwensymbiosis.agent.fast.sequence import SequenceError, parse_sequence
from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.actions import CLOSE_ACCESS, OPEN_ACCESS, implements, planner_vocabulary
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.api.decorators import schema_from_typeddict
from jiuwensymbiosis.api.state import apply_effects
from jiuwensymbiosis.contracts import AccessResult
from jiuwensymbiosis.env.base import BaseRobotEnv, RobotObservation
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.tools.robot_control_tool import _build_action_index
from scripts.new_adapter.render import _GENERIC_FORWARDERS
from tests.mocks.mock_api import MockApi


class _Env(BaseRobotEnv):
    capabilities = frozenset({"manipulation.access"})
    name = "access-fake"

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def home(self) -> None: ...

    def get_observation(self) -> RobotObservation:
        return RobotObservation(pose={}, joints=[])


class _Api(BaseRobotApi):
    @implements(OPEN_ACCESS)
    def open_access(self, object_name: str) -> dict:
        return {"ok": True, "object_name": object_name, "state": "open"}

    @implements(CLOSE_ACCESS)
    def close_access(self, object_name: str) -> dict:
        return {"ok": True, "object_name": object_name, "state": "closed"}


def _index():
    return _build_action_index(_Api(_Env()), planner_only=True)


def test_planner_sees_access_actions_only_with_the_capability():
    visible = planner_vocabulary(["manipulation.access"])
    assert visible["open_access"].opens_access is True
    assert visible["close_access"].closes_access is True
    assert visible["open_access"].invalidates_locations is False
    assert visible["open_access"].tags == ("manipulation",)
    assert visible["close_access"].tags == ("manipulation",)
    hidden = planner_vocabulary(["grasp.parallel"])
    assert "open_access" not in hidden
    assert "close_access" not in hidden


def test_descriptions_name_payload_clear_and_body_home():
    for spec in (OPEN_ACCESS, CLOSE_ACCESS):
        assert "payload.clear" in spec.description
        assert "body.home" in spec.description
        assert spec.requires == ("payload.clear",)
        assert spec.invalidates == ("body.home",)


def test_access_invalidates_body_home():
    for spec in (OPEN_ACCESS, CLOSE_ACCESS):
        state = apply_effects(("body.home", "payload.clear"), invalidates=spec.invalidates)
        assert "body.home" not in state
        assert "payload.clear" in state


def test_held_payload_rejects_open_and_close():
    index = _index()
    for op in ("open_access", "close_access"):
        with pytest.raises(SequenceError, match="payload.clear"):
            parse_sequence(
                [{"op": op, "params": {"object_name": "drawer"}}],
                allowed_ops=index,
                initial_state=["payload.held"],
            )


def test_access_result_schema_names_open_and_closed():
    assert "AccessResult" in contracts.__all__
    schema = schema_from_typeddict(AccessResult)
    assert schema["properties"]["state"] == {"type": "string", "enum": ["open", "closed"]}
    assert schema["properties"]["ok"] == {"type": "boolean"}
    assert "required" not in schema


def test_generic_default_fails_closed_and_rejects_a_bad_name():
    api = object()
    opened = defaults.open_access(api, "drawer")
    assert opened == {"ok": False, "object_name": "drawer", "state": "closed", "reason": "no mechanism"}
    assert not hasattr(api, "access_open")
    closed = defaults.close_access(api, "drawer")
    assert closed["ok"] is False and closed["reason"] == "no mechanism"
    blank = defaults.open_access(api, "  ")
    assert blank["ok"] is False and blank["reason"] == "missing object_name" and blank["object_name"] == ""
    empty = defaults.close_access(api, "")
    assert empty["reason"] == "missing object_name"
    for bad in (None, 3):
        assert defaults.open_access(api, bad)["reason"] == "bad object_name"
        assert defaults.close_access(api, bad)["reason"] == "bad object_name"


def test_access_actions_are_not_generic_success_forwarders():
    assert "open_access" not in ACTIONS_WITH_GENERIC_DEFAULT
    assert "close_access" not in ACTIONS_WITH_GENERIC_DEFAULT
    assert "open_access" not in _GENERIC_FORWARDERS
    assert "close_access" not in _GENERIC_FORWARDERS


def test_mock_latch_opens_only_what_was_opened_and_clears_on_home_and_reset():
    env = MockArmEnv()
    api = MockApi(env)
    assert "manipulation.access" in api.capabilities
    assert "manipulation.access" in MockArmEnv.capabilities

    assert api.close_access("drawer")["reason"] == "not open"
    assert api.open_access("  ")["reason"] == "missing object_name"
    assert api.open_access(None)["reason"] == "bad object_name"

    opened = api.open_access(" drawer ")
    assert opened == {"ok": True, "object_name": "drawer", "state": "open"}
    assert api.access_open["drawer"] is True
    closed = api.close_access("drawer")
    assert closed == {"ok": True, "object_name": "drawer", "state": "closed"}
    assert api.access_open["drawer"] is False
    assert api.close_access("drawer")["reason"] == "not open"

    api.open_access("lid")
    api.home()
    assert api.access_open == {}
    assert api.close_access("lid")["reason"] == "not open"

    api.open_access("lid")
    env.reset()
    assert api.access_open == {}
