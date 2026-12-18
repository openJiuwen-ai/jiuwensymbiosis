# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for jiuwensymbiosis.agent.abstractions — re-export smoke check."""

from __future__ import annotations


class TestAbstractionsImportable:
    def test_symbol_types(self):
        import inspect

        from jiuwensymbiosis.agent.abstractions import (
            AgentRail,
            LocalFunction,
            Model,
            ReActAgent,
            Tool,
            ToolCard,
            ToolOutput,
        )

        assert inspect.isclass(AgentRail)
        assert inspect.isclass(Tool)
        assert inspect.isclass(ToolCard)
        assert inspect.isclass(LocalFunction)
        assert inspect.isclass(ToolOutput)
        assert inspect.isclass(Model)
        assert callable(ReActAgent)
