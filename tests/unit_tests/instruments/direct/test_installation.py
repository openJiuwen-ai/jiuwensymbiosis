# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under Apache-2.0.

"""Instrument exports stay isolated from the robot action contract."""

from __future__ import annotations

import jiuwensymbiosis
from jiuwensymbiosis.api.actions import implements as robot_implements
from jiuwensymbiosis.api.decorators import ActionSpec as RobotActionSpec
from jiuwensymbiosis.instruments import InstrumentConfig, build_instrument_session, direct
from jiuwensymbiosis.instruments.direct import action_registry, onboarding
from jiuwensymbiosis.instruments.direct.action_registry import InstrumentOperation
from jiuwensymbiosis.instruments.direct.onboarding import prepare_candidate
from jiuwensymbiosis.instruments.direct.session import InstrumentSession
from jiuwensymbiosis.instruments.session import resource_keys


def test_instrument_exports_do_not_shadow_robot_contract():
    assert jiuwensymbiosis.ActionSpec is RobotActionSpec
    assert jiuwensymbiosis.implements is robot_implements
    assert not hasattr(action_registry, "ActionSpec")
    assert not hasattr(direct, "ActionSpec")
    assert InstrumentOperation.__module__ == "jiuwensymbiosis.instruments.direct.action_registry"
    assert callable(InstrumentConfig.from_dict)
    assert callable(build_instrument_session)
    assert callable(resource_keys)
    assert callable(InstrumentSession)
    assert callable(prepare_candidate)
    assert onboarding.prepare_candidate is prepare_candidate
