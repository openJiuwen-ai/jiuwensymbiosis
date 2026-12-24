# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""require_live_support: what the live mode needs from a body, checked once."""

from __future__ import annotations

import pytest

from jiuwensymbiosis.agent.live import LIVE_CAPABILITIES, require_live_support

from .fakes import make_session


@pytest.mark.parametrize("missing", LIVE_CAPABILITIES)
def test_a_body_without_the_needed_capabilities_is_refused(missing):
    session = make_session()
    session.env.capabilities = session.env.capabilities - {missing}
    with pytest.raises(RuntimeError, match=missing):
        require_live_support(session)


def test_a_body_that_cannot_locate_its_inventory_is_refused():
    session = make_session()
    session.api.locate_inventory = None
    with pytest.raises(RuntimeError, match="locate_inventory"):
        require_live_support(session)


def test_an_optional_hook_is_used_when_present_and_absent_otherwise():
    session = make_session()
    assert require_live_support(session).reach is None
    session.api.tip_reachable = lambda poses: [True] * len(poses)
    body = require_live_support(session)
    assert body.reach is session.api and body.locator is session.api
