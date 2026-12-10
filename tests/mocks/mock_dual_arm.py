# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Re-export the offline dual-arm body so existing tests keep this import path.

The canonical implementation is ``jiuwensymbiosis/env/mock_dual_arm.py``.
This module does not define the env, api, or session.
"""

from jiuwensymbiosis.env.mock_dual_arm import (
    MockDualArmApi,
    MockDualArmEnv,
    MockDualArmSession,
    WorldBox,
    build_mock_dual_arm_session,
)

__all__ = [
    "MockDualArmApi",
    "MockDualArmEnv",
    "MockDualArmSession",
    "WorldBox",
    "build_mock_dual_arm_session",
]
