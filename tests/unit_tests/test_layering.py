# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Import boundaries between the algorithms, API, runtime, calibration and GUI."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2] / "jiuwensymbiosis"
_BELOW_THE_API_LAYER = ("perception", "motion")
_MODULES = sorted(p for d in _BELOW_THE_API_LAYER for p in (_ROOT / d).rglob("*.py"))


def _imports(path: Path, *, absolute_only=False):
    """Yield (line, module name) for imports anywhere in the source file."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and (not absolute_only or not node.level):
            yield node.lineno, node.module


@pytest.mark.parametrize("path", _MODULES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_import_of_the_api_layer(path):
    offenders = sorted(
        {name for _, name in _imports(path, absolute_only=True) if name.startswith("jiuwensymbiosis.api")}
    )
    assert not offenders, (
        f"{path.relative_to(_ROOT.parent)} imports {offenders}, but perception/ and motion/ sit BELOW "
        "the api layer, which composes them through api/defaults.py and the action implementations. "
        "A shape both sides need belongs in jiuwensymbiosis/contracts.py."
    )


def test_core_does_not_import_gui_except_legacy_launcher():
    violations = [
        f"{path.relative_to(_ROOT)}:{line}"
        for path in _ROOT.rglob("*.py")
        if path != _ROOT / "gui" / "__main__.py"
        for line, module in _imports(path)
        if module.split(".")[0] in {"jiuwensymbiosis_gui", "nicegui"}
    ]
    assert not violations, violations


def test_runtime_does_not_import_calibration():
    for path in (_ROOT / "runtime").glob("*.py"):
        assert all(not module.startswith("jiuwensymbiosis.calibration") for _, module in _imports(path)), path
