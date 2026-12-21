# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Workbench fixtures and proxy cleanup for the core dependency."""

from types import SimpleNamespace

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


@pytest.fixture
def other_program(tmp_path, monkeypatch):
    """Another program (the command line, another workbench) taking whatever devices this process asks for next.

    The real admission then refuses: those devices' locks are held and their records name that program. It
    only ever touches this test's own directory: a Runtime made from now on keeps its records there, and one
    keeping them anywhere else is refused.
    """
    from jiuwensymbiosis.runtime.resources import ResourceManager
    from tests.gui.workbench.other_program import OtherProgram

    root = tmp_path.resolve()
    monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(root / "other_program_runtime"))
    other = OtherProgram()
    acquire = ResourceManager.acquire

    def acquire_after_it(manager, resources, **kwargs):
        if not manager.directory.is_relative_to(root):
            raise AssertionError(f"other_program would hold devices outside the test's directory: {manager.directory}")
        try:
            other.hold(manager, resources)
        except BlockingIOError as exc:  # the admission would meet this process's own lease, not that program
            raise AssertionError(f"a lease of this process already holds one of {list(resources)}") from exc
        return acquire(manager, resources, **kwargs)

    monkeypatch.setattr(ResourceManager, "acquire", acquire_after_it)
    yield other
    other.leave()


@pytest.fixture
def another_operation_here(tmp_path, monkeypatch):
    """Another operation of this workbench taking the hardware slot after the gate let the next one through.

    The next admission meets this process's own slot, not another program. ``end()`` lets that operation go
    (a later admission meets a new one); whatever is still held is let go after the test. It only ever takes
    a lease in this test's own directory; a Runtime keeping its records anywhere else is refused.
    """
    from jiuwensymbiosis.agent.lifecycle import CleanupReport
    from jiuwensymbiosis.runtime.resources import ResourceManager

    root = tmp_path.resolve()
    held: list = []
    acquire = ResourceManager.acquire

    def acquire_after_it(manager, resources, **kwargs):
        if not manager.directory.is_relative_to(root):
            raise AssertionError(f"a lease would be held outside the test's directory: {manager.directory}")
        if not held:
            held.append((manager, acquire(manager, ("device:another-page",), operation="perception_preview")))
        return acquire(manager, resources, **kwargs)

    def end():
        while held:
            manager, lease = held.pop()
            manager.finish(lease, CleanupReport())

    monkeypatch.setattr(ResourceManager, "acquire", acquire_after_it)
    yield SimpleNamespace(end=end)
    end()
