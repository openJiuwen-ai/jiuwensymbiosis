# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The offline dual-arm body is a package entry, not only a test double.

The canonical implementation is ``jiuwensymbiosis/env/mock_dual_arm.py``.
``tests/mocks/mock_dual_arm.py`` only re-exports it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import jiuwensymbiosis
import jiuwensymbiosis.env as env_pkg
from jiuwensymbiosis.env import (
    MockDualArmApi,
    MockDualArmEnv,
    MockDualArmSession,
    WorldBox,
    build_mock_dual_arm_session,
)
from jiuwensymbiosis.env import mock_dual_arm as impl

# Exact capability set from the feature matrix's offline dual-arm column.
_COVERED = frozenset(
    {
        "motion.base",
        "motion.lift",
        "motion.waist",
        "motion.goal",
        "motion.dual_arm",
        "grasp.paddle",
        "vision.depth",
        "vision.detection",
        "vision.search",
    }
)

_CRATE = WorldBox("crate", (1400.0, 0.0, 300.0), (400.0, 500.0, 600.0))


def test_package_exports_the_offline_body():
    assert MockDualArmEnv is impl.MockDualArmEnv
    assert MockDualArmApi is impl.MockDualArmApi
    assert MockDualArmSession is impl.MockDualArmSession
    assert WorldBox is impl.WorldBox
    assert build_mock_dual_arm_session is impl.build_mock_dual_arm_session
    assert "MockDualArmEnv" in dir(env_pkg)
    assert "build_mock_dual_arm_session" in dir(env_pkg)


def test_unknown_package_attribute_raises():
    with pytest.raises(AttributeError, match="no attribute 'NotADualArmExport'"):
        _ = env_pkg.NotADualArmExport


def test_capabilities_match_the_feature_matrix():
    env = MockDualArmEnv([])
    assert env.capabilities == _COVERED
    api = MockDualArmApi(env)
    assert "vision.depth" in api.capabilities
    assert "grasp.paddle" in api.capabilities


def test_session_starts_disconnected_and_can_drive_after_connect():
    session = build_mock_dual_arm_session([_CRATE])
    assert session.env._connected is False
    assert session.name == "mock_dual_arm"
    described = session.describe()
    assert described["name"] == "mock_dual_arm"
    assert described["effective_capabilities"] == sorted(_COVERED)
    assert described["base_motion"] == {"supports_lateral": session.env.supports_lateral}
    session.connect()
    session.connect()
    assert session.env._connected is True
    moved = session.api.navigate_relative(0.3, 0.0, 0.0)
    assert moved["ok"] is True
    assert session.env.base_xy_mm[0] == pytest.approx(300.0)
    grasped = session.api.dual_arm_grasp({"ok": True, "front_x_mm": 400.0})
    assert grasped["ok"] is True
    assert grasped["front_x_mm"] == pytest.approx(400.0)
    assert session.env.holding_payload is True
    session.disconnect()
    session.disconnect()
    assert session.env._connected is False


def test_context_manager_connects_and_disconnects():
    with build_mock_dual_arm_session() as session:
        assert session.env._connected is True
    assert session.env._connected is False


def test_empty_scene_locate_for_grasp_fails():
    session = build_mock_dual_arm_session()
    located = session.api.locate_for_grasp("crate")
    assert located["ok"] is False


def test_place_and_lift_fail_without_payload_or_surface():
    session = build_mock_dual_arm_session([_CRATE])
    assert session.api.dual_arm_place(surface={"ok": True, "surface_z_mm": 100.0}) == {
        "ok": False,
        "reason": "no_payload",
    }
    assert session.api.lift_to_clearance() == {"ok": False, "reason": "no_payload"}
    session.env.holding_payload = True
    placed = session.api.dual_arm_place()
    assert placed["ok"] is False
    assert placed["reason"] == "no_surface"


def test_two_builds_do_not_share_state():
    first = build_mock_dual_arm_session([_CRATE])
    second = build_mock_dual_arm_session()
    assert first.env is not second.env
    assert first.api is not second.api
    first.env.holding_payload = True
    first.api.navigate_relative(0.2, 0.0, 0.0)
    assert second.env.holding_payload is False
    assert second.env.base_xy_mm[0] == pytest.approx(0.0)
    assert second.env.boxes == []
    assert len(first.env.boxes) == 1


def test_implementation_does_not_import_an_adapter_package():
    text = Path(impl.__file__).read_text(encoding="utf-8")
    assert "jiuwensymbiosis.adapters" not in text
    assert "adapters" not in text


def test_session_is_not_a_build_robot_agent_input():
    """build_robot_agent reads describe(), then needs hooks this session does not have.

    name, effective_capabilities, and base_motion feed the system prompt.
    MockDualArmSession has no globals_provider or attach_trace_rail, so it is
    not a supported builder input.
    """
    session = build_mock_dual_arm_session()
    assert not hasattr(session, "globals_provider")
    assert not hasattr(session, "attach_trace_rail")
    doc = session.describe.__doc__ or ""
    assert "keys match the names" not in doc
    assert "system prompt" in doc
    assert "not a supported" in doc
    assert "globals_provider" in doc
    assert "attach_trace_rail" in doc
    assert "RobotSession" in doc


_PACKAGE = "jiuwensymbiosis"
_ENV_PACKAGE = f"{_PACKAGE}.env"
_MOCK_DUAL_ARM_MODULE = f"{_ENV_PACKAGE}.mock_dual_arm"
_FORBIDDEN_ROOTS = frozenset({"api", "adapters", "agent"})
# Package-root lazy exports such as BaseRobotApi and RobotSession resolve
# through jiuwensymbiosis.__getattr__ to api/agent/... modules. Env-package
# lazy exports such as MockDualArmSession resolve through env.__getattr__ to
# env.mock_dual_arm, and that module imports api.


def _read_lazy_modules(package: object) -> dict[str, str]:
    """Map package-root lazy names to modules. Skip rows that are not ``(module, attr)``."""
    raw = getattr(package, "_LAZY_ATTRIBUTES", None)
    if not isinstance(raw, dict):
        return {}
    modules: dict[str, str] = {}
    for name, spec in raw.items():
        if not isinstance(name, str) or not isinstance(spec, tuple) or len(spec) < 2:
            continue
        module_name = spec[0]
        if not isinstance(module_name, str) or not module_name:
            continue
        modules[name] = module_name
    return modules


def _read_dual_arm_modules(env_module: object) -> dict[str, str]:
    """Map ``env`` lazy dual-arm names to the module that actually loads them."""
    raw = getattr(env_module, "_DUAL_ARM_EXPORTS", None)
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (set, frozenset, list, tuple)):
        return {}
    return {name: _MOCK_DUAL_ARM_MODULE for name in raw if isinstance(name, str) and name}


_LAZY_MODULES = _read_lazy_modules(jiuwensymbiosis)
_DUAL_ARM_MODULES = _read_dual_arm_modules(env_pkg)


def _lazy_module(name: str) -> str | None:
    return _LAZY_MODULES.get(name)


def _resolved_lazy_module(base: str, name: str) -> str | None:
    if base == _PACKAGE:
        return _lazy_module(name)
    if base == _ENV_PACKAGE:
        return _DUAL_ARM_MODULES.get(name)
    return None


def _is_blocked(module: str, *, allow_api: bool, allow_mock_dual_arm: bool = False) -> bool:
    """Whether this import crosses the env boundary.

    ``api``, ``adapters``, and ``agent`` are forbidden. ``api`` is allowed only
    when ``allow_api`` is set (``mock_dual_arm.py``). Importing
    ``env.mock_dual_arm`` pulls ``api`` in, so it counts as that import.
    ``allow_mock_dual_arm`` is set only inside the env package's ``__getattr__``
    body or a ``TYPE_CHECKING`` block, which do not load it at import time.
    """
    if module == _MOCK_DUAL_ARM_MODULE or module.startswith(f"{_MOCK_DUAL_ARM_MODULE}."):
        return not (allow_api or allow_mock_dual_arm)
    parts = module.split(".")
    if len(parts) < 2 or parts[0] != _PACKAGE or parts[1] not in _FORBIDDEN_ROOTS:
        return False
    return not (allow_api and parts[1] == "api")


def _package_parts(module: str, *, is_package: bool) -> list[str]:
    parts = [part for part in module.split(".") if part]
    if not is_package and parts:
        return parts[:-1]
    return parts


def _resolve_import_from(node: ast.ImportFrom, *, module: str, is_package: bool) -> list[str]:
    """Absolute and relative modules this ``from`` statement pulls in.

    ``node.level`` climbs from the current package. Imported names are joined
    onto that base, so ``from jiuwensymbiosis import api`` is ``jiuwensymbiosis.api``.
    A star import from the package root counts as every forbidden root. A star
    import from the env package counts as ``env.mock_dual_arm``. Named lazy
    exports are recorded as the modules they actually load.
    """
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
    if node.module is not None:
        found.append(base)
    for alias in node.names:
        if alias.name == "*":
            if base == _PACKAGE:
                found.extend(f"{_PACKAGE}.{root}" for root in sorted(_FORBIDDEN_ROOTS))
            elif base == _ENV_PACKAGE:
                found.append(_MOCK_DUAL_ARM_MODULE)
            continue
        found.append(f"{base}.{alias.name}")
        real = _resolved_lazy_module(base, alias.name)
        if real:
            found.append(real)
    return found


def _attribute_chain(node: ast.Attribute) -> list[str] | None:
    parts: list[str] = []
    current: ast.AST = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    parts.append(current.id)
    parts.reverse()
    return parts


def _import_from_base(node: ast.ImportFrom, *, module: str, is_package: bool) -> str | None:
    """Absolute module path of the ``from`` clause, or None when it cannot be resolved."""
    if node.level == 0:
        base_parts = node.module.split(".") if node.module else []
    else:
        base_parts = _package_parts(module, is_package=is_package)
        climb = node.level - 1
        if climb > len(base_parts):
            return None
        base_parts = base_parts[: len(base_parts) - climb]
        if node.module:
            base_parts.extend(node.module.split("."))
    return ".".join(base_parts) or None


def _is_type_checking_test(test: ast.AST) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


class _EnvImportBoundary(ast.NodeVisitor):
    """Imports of api, adapters, or agent, including the bypasses a name-only scan misses."""

    def __init__(self, module: str, *, is_package: bool, allow_api: bool) -> None:
        self._module = module
        self._is_package = is_package
        self._allow_api = allow_api
        # Local name -> module path it is bound to (the package root or the env package).
        self._scopes: list[dict[str, str]] = [{}]
        self._getattr_depth = 0
        self._type_checking_depth = 0
        self._seen: set[tuple[int, str]] = set()
        self.hits: list[tuple[int, str]] = []

    def _allow_mock_dual_arm(self) -> bool:
        return self._module == _ENV_PACKAGE and (self._getattr_depth > 0 or self._type_checking_depth > 0)

    def _add(self, lineno: int, module: str) -> None:
        if not _is_blocked(
            module,
            allow_api=self._allow_api,
            allow_mock_dual_arm=self._allow_mock_dual_arm(),
        ):
            return
        key = (lineno, module)
        if key in self._seen:
            return
        self._seen.add(key)
        self.hits.append(key)

    def _lookup(self, name: str) -> str | None:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        return None

    def _bind(self, name: str, module: str) -> None:
        if module in (_PACKAGE, _ENV_PACKAGE):
            self._scopes[-1][name] = module

    def _enter(self) -> None:
        self._scopes.append({})

    def _leave(self) -> None:
        self._scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        is_getattr = node.name == "__getattr__" and self._module == _ENV_PACKAGE
        if is_getattr:
            self._getattr_depth += 1
        self._enter()
        self.generic_visit(node)
        self._leave()
        if is_getattr:
            self._getattr_depth -= 1

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_If(self, node: ast.If) -> None:
        if not _is_type_checking_test(node.test):
            self.generic_visit(node)
            return
        self._type_checking_depth += 1
        for statement in node.body:
            self.visit(statement)
        self._type_checking_depth -= 1
        for statement in node.orelse:
            self.visit(statement)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.asname:
                # ``import jiuwensymbiosis.env as e`` binds ``e`` to the env package.
                self._bind(alias.asname, alias.name)
            else:
                root = alias.name.split(".", 1)[0]
                if root == _PACKAGE:
                    # ``import jiuwensymbiosis.env`` still binds the name ``jiuwensymbiosis``.
                    self._bind(root, _PACKAGE)
            self._add(node.lineno, alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for imported in _resolve_import_from(node, module=self._module, is_package=self._is_package):
            self._add(node.lineno, imported)
        base = _import_from_base(node, module=self._module, is_package=self._is_package)
        if base is None:
            return
        for alias in node.names:
            if alias.name != "*":
                # ``from jiuwensymbiosis import env`` binds ``env`` to the env package.
                self._bind(alias.asname or alias.name, f"{base}.{alias.name}")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = _attribute_chain(node)
        current = self._lookup(chain[0]) if chain is not None else None
        if chain is not None and current is not None:
            for part in chain[1:]:
                self._add(node.lineno, f"{current}.{part}")
                real = _resolved_lazy_module(current, part)
                if real:
                    self._add(node.lineno, real)
                current = f"{current}.{part}"
        self.generic_visit(node)


def _boundary_hits(tree: ast.AST, *, module: str, is_package: bool, allow_api: bool) -> list[tuple[int, str]]:
    visitor = _EnvImportBoundary(module, is_package=is_package, allow_api=allow_api)
    visitor.visit(tree)
    return visitor.hits


def _env_module_name(path: Path, package_root: Path) -> tuple[str, bool]:
    parts = list(path.resolve().relative_to(package_root).with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    return ".".join(parts), is_package


def test_env_package_import_boundary_except_mock_dual_arm():
    """mock_dual_arm.py may import api. No env module may import adapters or agent.

    Relative imports, ``from jiuwensymbiosis import <root>``, attribute
    access on ``import jiuwensymbiosis``, package-root lazy names
    (``BaseRobotApi``, ``RobotSession``, ...), and env-package lazy dual-arm
    names (``MockDualArmApi``, ``MockDualArmSession``, ...) are all checked.
    The env package may import ``env.mock_dual_arm`` only inside ``__getattr__``
    or ``TYPE_CHECKING``. Skipping the whole mock_dual_arm file is not an exemption for
    adapters or agent.
    """
    env_root = Path(env_pkg.__file__).resolve().parent
    package_root = env_root.parents[1]
    offenders: list[str] = []
    for path in sorted(env_root.rglob("*.py")):
        module, is_package = _env_module_name(path, package_root)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        allow_api = path.name == "mock_dual_arm.py"
        for lineno, imported in _boundary_hits(tree, module=module, is_package=is_package, allow_api=allow_api):
            offenders.append(f"{path.name}:{lineno}:{imported}")
    assert not offenders, (
        "env import boundary violated "
        "(only mock_dual_arm.py may import api; no env module may import adapters or agent):\n" + "\n".join(offenders)
    )


def test_lazy_name_tables_match_the_packages():
    """The guard follows the package tables. A bad row must not break collection."""
    raw = getattr(jiuwensymbiosis, "_LAZY_ATTRIBUTES", None)
    assert isinstance(raw, dict) and raw
    for name, spec in raw.items():
        assert isinstance(name, str)
        assert isinstance(spec, tuple) and len(spec) == 2
        module_name, attr = spec
        assert isinstance(module_name, str) and module_name.startswith(f"{_PACKAGE}.")
        assert isinstance(attr, str) and attr
        assert _LAZY_MODULES[name] == module_name
    assert _LAZY_MODULES["RobotSession"] == "jiuwensymbiosis.agent.session"
    assert _LAZY_MODULES["BaseRobotApi"] == "jiuwensymbiosis.api.base"
    assert _LAZY_MODULES["BaseRobotEnv"] == "jiuwensymbiosis.env.base"

    exports = getattr(env_pkg, "_DUAL_ARM_EXPORTS", None)
    assert isinstance(exports, frozenset)
    assert exports == {
        "MockDualArmApi",
        "MockDualArmEnv",
        "MockDualArmSession",
        "WorldBox",
        "build_mock_dual_arm_session",
    }
    assert _DUAL_ARM_MODULES == dict.fromkeys(exports, _MOCK_DUAL_ARM_MODULE)


def test_lazy_module_reader_skips_a_bad_row():
    class _Package:
        _LAZY_ATTRIBUTES = {
            "Ok": ("jiuwensymbiosis.api.base", "Ok"),
            "Bad": "not-a-pair",
            1: ("jiuwensymbiosis.api", "x"),
        }

    assert _read_lazy_modules(_Package) == {"Ok": "jiuwensymbiosis.api.base"}

    class _Env:
        _DUAL_ARM_EXPORTS = frozenset({"MockDualArmApi", ""})

    assert _read_dual_arm_modules(_Env) == {"MockDualArmApi": _MOCK_DUAL_ARM_MODULE}

    class _Empty:
        pass

    assert _read_lazy_modules(_Empty) == {}
    assert _read_dual_arm_modules(_Empty) == {}


@pytest.mark.parametrize(
    ("source", "module", "is_package", "allow_api", "expected"),
    [
        ("from ..api import defaults\n", "jiuwensymbiosis.env.other", False, False, "jiuwensymbiosis.api"),
        ("from ..api import defaults\n", "jiuwensymbiosis.env", True, False, "jiuwensymbiosis.api"),
        (
            "def load():\n    import jiuwensymbiosis\n    return jiuwensymbiosis.api\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
            "jiuwensymbiosis.api",
        ),
        ("from jiuwensymbiosis import api\n", "jiuwensymbiosis.env.other", False, False, "jiuwensymbiosis.api"),
        (
            "import jiuwensymbiosis\nvalue = jiuwensymbiosis.adapters.piper\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
            "jiuwensymbiosis.adapters",
        ),
        (
            "import jiuwensymbiosis as js\nvalue = js.agent.builder\n",
            "jiuwensymbiosis.env.mock_dual_arm",
            False,
            True,
            "jiuwensymbiosis.agent",
        ),
        (
            "from ..adapters.piper import session\n",
            "jiuwensymbiosis.env.mock_dual_arm",
            False,
            True,
            "jiuwensymbiosis.adapters.piper",
        ),
        (
            "from jiuwensymbiosis import *\n",
            "jiuwensymbiosis.env.mock_dual_arm",
            False,
            True,
            "jiuwensymbiosis.agent",
        ),
        (
            "import jiuwensymbiosis.api\nvalue = jiuwensymbiosis.agent\n",
            "jiuwensymbiosis.env.mock_dual_arm",
            False,
            True,
            "jiuwensymbiosis.agent",
        ),
        (
            "from jiuwensymbiosis import BaseRobotApi\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
            "jiuwensymbiosis.api.base",
        ),
        (
            "from jiuwensymbiosis import RobotSession\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
            "jiuwensymbiosis.agent.session",
        ),
        (
            "import jiuwensymbiosis\nvalue = jiuwensymbiosis.RobotSession\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
            "jiuwensymbiosis.agent.session",
        ),
        (
            "import jiuwensymbiosis\nvalue = jiuwensymbiosis.BaseRobotApi\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
            "jiuwensymbiosis.api.base",
        ),
        (
            "from jiuwensymbiosis import RobotSession\n",
            "jiuwensymbiosis.env.mock_dual_arm",
            False,
            True,
            "jiuwensymbiosis.agent.session",
        ),
        (
            "from . import MockDualArmSession\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "from jiuwensymbiosis.env import MockDualArmApi\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "from jiuwensymbiosis.env import MockDualArmEnv\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "from jiuwensymbiosis.env import WorldBox\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "from . import build_mock_dual_arm_session\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "from .. import BaseRobotApi\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
            "jiuwensymbiosis.api.base",
        ),
        (
            "import jiuwensymbiosis as js\nvalue = js.RobotSession\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
            "jiuwensymbiosis.agent.session",
        ),
        (
            "from jiuwensymbiosis import RobotSession as Session\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
            "jiuwensymbiosis.agent.session",
        ),
        (
            "from jiuwensymbiosis.env import *\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "from . import *\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "from jiuwensymbiosis.env.mock_dual_arm import MockDualArmApi\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "import jiuwensymbiosis.env as e\nvalue = e.MockDualArmApi\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "from jiuwensymbiosis import env\nvalue = env.MockDualArmApi\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "import jiuwensymbiosis\nvalue = jiuwensymbiosis.env.MockDualArmApi\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "from jiuwensymbiosis.env.mock_dual_arm import MockDualArmApi\n",
            "jiuwensymbiosis.env",
            True,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
        (
            "from . import *\n",
            "jiuwensymbiosis.env",
            True,
            False,
            "jiuwensymbiosis.env.mock_dual_arm",
        ),
    ],
)
def test_env_import_boundary_rejects_bypasses(
    source: str,
    module: str,
    is_package: bool,
    allow_api: bool,
    expected: str,
) -> None:
    hits = _boundary_hits(ast.parse(source), module=module, is_package=is_package, allow_api=allow_api)
    imported = {name for _, name in hits}
    assert expected in imported, (source, hits)


@pytest.mark.parametrize(
    ("source", "module", "is_package", "allow_api"),
    [
        ("from ..api import defaults\n", "jiuwensymbiosis.env.mock_dual_arm", False, True),
        ("from jiuwensymbiosis.api.actions import implements\n", "jiuwensymbiosis.env.mock_dual_arm", False, True),
        ("from jiuwensymbiosis.api import *\n", "jiuwensymbiosis.env.mock_dual_arm", False, True),
        ("from .base import BaseRobotEnv\n", "jiuwensymbiosis.env", True, False),
        ("from .. import base\n", "jiuwensymbiosis.env.mock", False, False),
        ("from jiuwensymbiosis.env.base import BaseRobotEnv\n", "jiuwensymbiosis.env.mock", False, False),
        ("import jiuwensymbiosis.env.base\n", "jiuwensymbiosis.env.mock", False, False),
        ("import jiuwensymbiosis\nvalue = jiuwensymbiosis.env.base\n", "jiuwensymbiosis.env.mock", False, False),
        ("from jiuwensymbiosis import BaseRobotApi\n", "jiuwensymbiosis.env.mock_dual_arm", False, True),
        ("from jiuwensymbiosis import BaseRobotEnv\n", "jiuwensymbiosis.env.mock", False, False),
        (
            "import jiuwensymbiosis\nvalue = jiuwensymbiosis.BaseRobotEnv\n",
            "jiuwensymbiosis.env.mock",
            False,
            False,
        ),
        ("from . import MockDualArmSession\n", "jiuwensymbiosis.env.mock_dual_arm", False, True),
        ("from jiuwensymbiosis.env import MockDualArmApi\n", "jiuwensymbiosis.env.mock_dual_arm", False, True),
        ("from .. import BaseRobotEnv\n", "jiuwensymbiosis.env.other", False, False),
        ("from jiuwensymbiosis.env import BaseRobotEnv\n", "jiuwensymbiosis.env.mock", False, False),
        ("from . import MockArmEnv\n", "jiuwensymbiosis.env.mock", False, False),
        ("from jiuwensymbiosis import BaseRobotEnv as Env\n", "jiuwensymbiosis.env.mock", False, False),
        (
            "def __getattr__(name):\n"
            "    from jiuwensymbiosis.env.mock_dual_arm import MockDualArmApi\n"
            "    return MockDualArmApi\n",
            "jiuwensymbiosis.env",
            True,
            False,
        ),
        (
            "if TYPE_CHECKING:\n    from jiuwensymbiosis.env.mock_dual_arm import MockDualArmApi\n",
            "jiuwensymbiosis.env",
            True,
            False,
        ),
        ("from jiuwensymbiosis.env import *\n", "jiuwensymbiosis.env.mock_dual_arm", False, True),
    ],
)
def test_env_import_boundary_allows_env_and_the_api_exception(
    source: str,
    module: str,
    is_package: bool,
    allow_api: bool,
) -> None:
    hits = _boundary_hits(ast.parse(source), module=module, is_package=is_package, allow_api=allow_api)
    assert not hits, hits
