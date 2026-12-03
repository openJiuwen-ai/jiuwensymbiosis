# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Session fixture for agent tests."""

import pytest

from tests.helpers import make_mock_session


@pytest.fixture
def mock_session():
    return make_mock_session(name="test_mock")
