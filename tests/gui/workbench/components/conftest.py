"""Component fixtures for isolated NiceGUI pages and hardware leases."""

import pytest
from nicegui import ui


@pytest.fixture
def isolate_runtime_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("JIUWENSYMBIOSIS_RUNTIME_DIR", str(tmp_path / "runtime"))


@pytest.fixture
def page_slot():
    return ui.column()
