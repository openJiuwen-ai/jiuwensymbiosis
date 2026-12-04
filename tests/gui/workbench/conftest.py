# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Workbench fixtures and proxy cleanup for the core dependency."""

import pytest

from jiuwensymbiosis.utils.proxy import clear_proxy_env
from tests.gui.workbench.events import dispatch_event

clear_proxy_env()


@pytest.fixture
def drop_yaml():
    from nicegui import ui

    def drop(layout, name: str, text: str) -> None:
        panels = [el for el in layout._home._config_file.ancestors() if isinstance(el, ui.tab_panels)]
        assert len(panels) == 1, f"expected one enclosing workbench tab panel group, found {len(panels)}"
        dispatch_event(panels[0], "drop", {"name": name, "text": text})

    return drop
