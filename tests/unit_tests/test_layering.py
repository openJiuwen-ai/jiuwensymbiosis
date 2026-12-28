# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The algorithm libraries stay below the api layer.

``perception/`` and ``motion/`` are body-agnostic algorithms the api layer composes —
``api/defaults.py`` and the action implementations call into both. An import back the
other way closes that loop, and the result shapes the two sides share live in
``jiuwensymbiosis/contracts.py`` (owned by neither) precisely so it never has to happen.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

import jiuwensymbiosis

_ROOT = Path(jiuwensymbiosis.__file__).parent
_BELOW_THE_API_LAYER = ("perception", "motion")
_MODULES = sorted(p for d in _BELOW_THE_API_LAYER for p in (_ROOT / d).rglob("*.py"))


def _imported_modules(path: Path) -> set[str]:
    """Absolute module names imported anywhere in ``path`` — including inside functions."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            package = ".".join(path.parent.relative_to(_ROOT.parent).parts)
            source = resolve_name("." * node.level + (node.module or ""), package)
            names.update(f"{source}.{alias.name}" for alias in node.names)
    return names


@pytest.mark.parametrize("path", _MODULES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_import_of_the_api_layer(path):
    offenders = sorted(m for m in _imported_modules(path) if m.startswith("jiuwensymbiosis.api"))
    assert not offenders, (
        f"{path.relative_to(_ROOT.parent)} imports {offenders}, but perception/ and motion/ sit BELOW "
        "the api layer, which composes them through api/defaults.py and the action implementations. "
        "A shape both sides need belongs in jiuwensymbiosis/contracts.py."
    )


def test_contracts_only_imports_the_standard_library():
    path = _ROOT / "contracts.py"
    modules = {name.partition(".")[0] for name in _imported_modules(path)}
    assert modules <= sys.stdlib_module_names
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.ImportFrom) and node.level for node in ast.walk(tree))


@pytest.mark.parametrize("first,second", [("env.base", "api.defaults"), ("api.defaults", "env.base")])
def test_defaults_and_env_import_independently_of_agent(first, second):
    probe = f"""
import sys
import jiuwensymbiosis.{first}
import jiuwensymbiosis.{second}
loaded = [m for m in sys.modules if m.startswith(("jiuwensymbiosis.agent", "openjiuwen"))]
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", probe], cwd=_ROOT.parent, check=True, timeout=30)


def test_agent_and_env_are_independent_of_simulators():
    for layer in ("agent", "env"):
        for path in (_ROOT / layer).rglob("*.py"):
            assert not any(m.startswith("jiuwensymbiosis.simulators") for m in _imported_modules(path)), path


def test_standalone_worker_and_host_agree_on_truth_protocol():
    from jiuwensymbiosis import contracts
    from jiuwensymbiosis.simulators import truth_protocol

    for name in (
        "TRUTH_SOURCE",
        "TRUTH_WORLD_FRAME",
        "TRUTH_LENGTH_UNIT",
        "TRUTH_UNKNOWN_ENTITY",
        "TRUTH_EXPIRED_SNAPSHOT",
    ):
        assert getattr(contracts, name) == getattr(truth_protocol, name), name
