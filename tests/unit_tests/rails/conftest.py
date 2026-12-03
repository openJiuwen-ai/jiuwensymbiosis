# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Session fixture for rails tests."""

import pytest

from jiuwensymbiosis.agent.trace import TraceRail
from tests.helpers import FakeCtx, FakeInputs, make_mock_session


@pytest.fixture
def mock_session():
    return make_mock_session()


@pytest.fixture
def trace_rail(mock_session, tmp_path):
    rail = TraceRail(mock_session, workspace=str(tmp_path), save_frames=False)
    yield rail
    rail.close()


@pytest.fixture
async def started_trace_rail(trace_rail):
    await trace_rail.before_invoke(FakeCtx(FakeInputs(conversation_id="trace-test", query="pick")))
    return trace_rail
