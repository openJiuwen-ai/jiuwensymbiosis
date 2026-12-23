# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from __future__ import annotations

import pytest

from jiuwensymbiosis.agent.live import LiveConfig


@pytest.fixture
def live_config() -> LiveConfig:
    return LiveConfig(control_hz=100.0, heartbeat_s=10.0)
