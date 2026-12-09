# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The algorithm libraries stay below the api layer.

``perception/`` and ``motion/`` are body-agnostic algorithms the api layer composes —
``api/defaults.py`` and the action implementations call into both. An import back the
other way closes that loop, and the result shapes the two sides share live in
``jiuwensymbiosis/contracts.py`` (owned by neither) precisely so it never has to happen.

The env package has the same one-way rule. Only ``env/mock_dual_arm.py`` may import
``api``. No env module may import ``adapters`` or ``agent``. ``env/__init__.py`` may
name ``env.mock_dual_arm`` for the lazy export; importing the env package must not
load that module or ``api``.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import jiuwensymbiosis

_ROOT = Path(jiuwensymbiosis.__file__).parent
_REPO_ROOT = _ROOT.parent
_BELOW_THE_API_LAYER = ("perception", "motion")
_MODULES = sorted(p for d in _BELOW_THE_API_LAYER for p in (_ROOT / d).rglob("*.py"))

_PACKAGE = "jiuwensymbiosis"
_ENV_PACKAGE = f"{_PACKAGE}.env"
_MOCK_DUAL_ARM_MODULE = f"{_ENV_PACKAGE}.mock_dual_arm"
_FORBIDDEN_ENV_ROOTS = frozenset({"api", "adapters", "agent"})


def _root_lazy_modules() -> dict[str, str]:
    raw = getattr(jiuwensymbiosis, "_LAZY_ATTRIBUTES", {})
    mapped: dict[str, str] = {}
    if not isinstance(raw, dict):
        return mapped
    for name, row in raw.items():
        if isinstance(row, tuple) and len(row) >= 1 and isinstance(row[0], str):
            mapped[str(name)] = row[0]
    return mapped


def _env_lazy_names() -> frozenset[str]:
    import jiuwensymbiosis.env as env_pkg

    raw = getattr(env_pkg, "_DUAL_ARM_EXPORTS", frozenset())
    if isinstance(raw, (set, frozenset, tuple, list)):
        return frozenset(str(name) for name in raw)
    return frozenset()


def _module_name(path: Path, package_root: Path) -> tuple[str, bool]:
    parts = list(path.resolve().relative_to(package_root).with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    return ".".join(parts), is_package


def _package_parts(module: str, *, is_package: bool) -> list[str]:
    parts = [part for part in module.split(".") if part]
    if not is_package and parts:
        return parts[:-1]
    return parts


def _resolve_import_from(node: ast.ImportFrom, *, module: str, is_package: bool) -> list[str]:
    if node.level == 0:
        base_parts = node.module.split(".") if node.module else []
    else:
        base_parts = _package_parts(module, is_package=is_package)
        climb = node.level - 1
        if climb > len(base_parts):
            return []
        base_parts = base_parts[: len(base_parts) - climb]
        if node.module:
            base_parts.extend(node.module.split("."))
    if not base_parts:
        return []
    base = ".".join(base_parts)
    found: list[str] = []
    if node.module is not None or node.level:
        found.append(base)
    for alias in node.names:
        if alias.name == "*":
            if base == _PACKAGE:
                found.extend(f"{_PACKAGE}.{root}" for root in sorted(_FORBIDDEN_ENV_ROOTS))
            elif base == _ENV_PACKAGE:
                found.append(_MOCK_DUAL_ARM_MODULE)
            continue
        found.append(f"{base}.{alias.name}")
        if base == _PACKAGE:
            real = _root_lazy_modules().get(alias.name)
            if real:
                found.append(real)
        if base == _ENV_PACKAGE and alias.name in _env_lazy_names():
            found.append(_MOCK_DUAL_ARM_MODULE)
    return found


def _string_constant(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _dynamic_import_aliases(tree: ast.AST) -> tuple[set[str], set[str]]:
    """Names bound to the importlib module, and names bound to import_module or __import__."""
    modules = {"importlib"}
    functions = {"__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib" or alias.name.startswith("importlib."):
                    modules.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module == "importlib" and node.level == 0:
            for alias in node.names:
                if alias.name == "import_module":
                    functions.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "builtins" and node.level == 0:
            for alias in node.names:
                if alias.name == "__import__":
                    functions.add(alias.asname or alias.name)
    return modules, functions


def _literal_dynamic_imports(tree: ast.AST) -> set[str]:
    modules, functions = _dynamic_import_aliases(tree)
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        matched = False
        if isinstance(func, ast.Name) and func.id in functions:
            matched = True
        elif isinstance(func, ast.Attribute) and func.attr == "import_module":
            if isinstance(func.value, ast.Name) and func.value.id in modules:
                matched = True
        elif isinstance(func, ast.Attribute) and func.attr == "__import__":
            matched = True
        if not matched:
            continue
        literal = None
        if node.args:
            literal = _string_constant(node.args[0])
        if literal is None:
            for keyword in node.keywords:
                if keyword.arg in {"name", None}:
                    literal = _string_constant(keyword.value)
                    if literal:
                        break
        if literal:
            found.add(literal)
    return found


def _imported_modules(path: Path, *, module: str | None = None, is_package: bool = False) -> set[str]:
    """Module names imported in ``path``, including relative and literal dynamic imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if module is None:
        module, is_package = _module_name(path, _REPO_ROOT)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.update(_resolve_import_from(node, module=module, is_package=is_package))
    names.update(_literal_dynamic_imports(tree))
    return names


def _under(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(f"{prefix}.")


def _env_boundary_offenders(path: Path, imported: set[str]) -> list[str]:
    module, _ = _module_name(path, _REPO_ROOT)
    allow_api = module == _MOCK_DUAL_ARM_MODULE
    allow_dual_arm = module in {_MOCK_DUAL_ARM_MODULE, _ENV_PACKAGE}
    offenders: list[str] = []
    for name in sorted(imported):
        if _under(name, f"{_PACKAGE}.api") and not allow_api:
            offenders.append(name)
        elif any(_under(name, f"{_PACKAGE}.{root}") for root in ("adapters", "agent")):
            offenders.append(name)
        elif _under(name, _MOCK_DUAL_ARM_MODULE) and not allow_dual_arm:
            offenders.append(name)
    return offenders


def _env_python_files(env_root: Path) -> list[Path]:
    files = sorted(p for p in env_root.rglob("*.py") if p.is_file())
    assert files, f"no python files under {env_root}"
    return files


def _run_probe(source: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(value for value in (str(_REPO_ROOT), existing) if value)
    return subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


@pytest.mark.parametrize("path", _MODULES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_import_of_the_api_layer(path):
    offenders = sorted(m for m in _imported_modules(path) if m.startswith("jiuwensymbiosis.api"))
    assert not offenders, (
        f"{path.relative_to(_ROOT.parent)} imports {offenders}, but perception/ and motion/ sit BELOW "
        "the api layer, which composes them through api/defaults.py and the action implementations. "
        "A shape both sides need belongs in jiuwensymbiosis/contracts.py."
    )


def test_env_import_boundary_except_mock_dual_arm():
    """Only mock_dual_arm.py may import api. No env module may import adapters or agent."""
    offenders: list[str] = []
    for path in _env_python_files(_ROOT / "env"):
        for name in _env_boundary_offenders(path, _imported_modules(path)):
            offenders.append(f"{path.relative_to(_REPO_ROOT)}: {name}")
    assert not offenders, "env import boundary violated:\n" + "\n".join(offenders)


def test_env_import_boundary_fails_when_no_python_file_is_scanned(tmp_path: Path) -> None:
    empty = tmp_path / "env"
    empty.mkdir()
    with pytest.raises(AssertionError, match="no python files"):
        _env_python_files(empty)


@pytest.mark.parametrize(
    "source",
    [
        "import importlib\nimportlib.import_module('jiuwensymbiosis.api')\n",
        "from importlib import import_module\nimport_module('jiuwensymbiosis.adapters')\n",
        "__import__('jiuwensymbiosis.agent')\n",
        "import builtins\nbuiltins.__import__('jiuwensymbiosis.api.base')\n",
        "from ..api import defaults\n",
    ],
)
def test_imported_modules_sees_relative_and_literal_dynamic_imports(tmp_path: Path, source: str) -> None:
    path = tmp_path / "sample.py"
    path.write_text(source, encoding="utf-8")
    imported = _imported_modules(path, module="jiuwensymbiosis.env.mock", is_package=False)
    assert any(
        _under(name, prefix)
        for name in imported
        for prefix in ("jiuwensymbiosis.api", "jiuwensymbiosis.adapters", "jiuwensymbiosis.agent")
    ), imported


def test_importing_env_package_does_not_load_api_or_dual_arm() -> None:
    """The lazy dual-arm export must not run when the env package is imported."""
    probe = """
import sys
import jiuwensymbiosis.env
offenders = sorted(
    name
    for name in sys.modules
    if name == "jiuwensymbiosis.env.mock_dual_arm"
    or name == "jiuwensymbiosis.api"
    or name.startswith("jiuwensymbiosis.api.")
    or name.startswith("jiuwensymbiosis.adapters")
    or name.startswith("jiuwensymbiosis.agent")
)
assert not offenders, offenders
"""
    result = _run_probe(probe)
    assert result.returncode == 0, result.stdout + result.stderr
