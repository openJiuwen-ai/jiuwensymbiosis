# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""P2: fast planner is capability-aware (api_capabilities injected into prompts)."""

from jiuwensymbiosis.agent.fast import planner


def test_format_capabilities_renders_when_given():
    out = planner._format_capabilities(["motion.base", "motion.dual_arm"])
    assert "motion.base" in out and "motion.dual_arm" in out
    assert planner._format_capabilities(None) == ""
    assert planner._format_capabilities([]) == ""
