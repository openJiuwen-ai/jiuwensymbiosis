# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Every third-party package the GUI imports is declared for ``.[gui]`` or by the core."""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

# Installed distributions are the evidence for which project provides an import; without the gui extra
# there is nothing to check, rather than every GUI dependency reading as undeclared.
pytest.importorskip("nicegui", reason="the gui extra is not installed")

_REPO = Path(__file__).resolve().parents[3]
# This project's own top-level packages; ``scripts`` ships ``scripts.calibrate`` in the same distribution.
_FIRST_PARTY = {"jiuwensymbiosis", "jiuwensymbiosis_gui", "scripts", "__future__"}

# Imported modules no requirement of this project declares, each with the one file it is imported in and the
# reason that is safe.
_EXEMPT = {
    # Imported only after keyring has selected its SecretService backend, which keyring offers only when it
    # can import SecretStorage itself (keyring, declared in [gui], requires it on Linux). Without it the
    # branch never runs, so a missing package cannot surface as an ImportError.
    "secretstorage": "jiuwensymbiosis_gui/workbench/model_preferences.py",
}


# A PEP 508 requirement starts with its project name; extras, versions and markers follow it.
_PROJECT_NAME = re.compile(r"\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _project(requirement: str) -> str:
    match = _PROJECT_NAME.match(requirement)
    assert match is not None, f"not a requirement: {requirement!r}"
    return _normalized(match.group(1))


def _imports(path: Path) -> set[str]:
    """Top-level package names of every import statement: module level, in functions, branches and ``try``."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_every_import_of_the_gui_is_declared():
    """A package installed only as another dependency's dependency can disappear when that one changes.

    A function-level import counts too: it fails when the page or request that runs it does, not at start-up.
    """
    project = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = {_project(item) for item in project["dependencies"] + project["optional-dependencies"]["gui"]}
    providers = metadata.packages_distributions()
    undeclared: dict[str, list[str]] = {}
    exempted: dict[str, set[str]] = {}
    for path in sorted((_REPO / "jiuwensymbiosis_gui").rglob("*.py")):
        where = str(path.relative_to(_REPO))
        for name in _imports(path) - _FIRST_PARTY - set(sys.stdlib_module_names):
            if name in _EXEMPT:
                exempted.setdefault(name, set()).add(where)
            elif not {_normalized(dist) for dist in providers.get(name, ())} & declared:
                undeclared.setdefault(name, []).append(where)
    assert not undeclared, undeclared
    # An exemption is reviewed again when it no longer applies, or spreads to another file.
    assert exempted == {name: {where} for name, where in _EXEMPT.items()}
