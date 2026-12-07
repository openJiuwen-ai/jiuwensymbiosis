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
_FORBIDDEN_ROOTS = frozenset({"api", "adapters", "agent"})
# Package-root lazy exports such as BaseRobotApi and RobotSession resolve
# through jiuwensymbiosis.__getattr__ to api/agent/... modules.
_LAZY_MODULES = {
    name: module_name
    for name, (module_name, _attr) in jiuwensymbiosis._LAZY_ATTRIBUTES.items()
}


def _lazy_module(name: str) -> str | None:
    return _LAZY_MODULES.get(name)


def _is_blocked(module: str, *, allow_api: bool) -> bool:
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
    A star import from the package root counts as every forbidden root.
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
            continue
        found.append(f"{base}.{alias.name}")
        if base == _PACKAGE:
            real = _lazy_module(alias.name)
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


class _EnvImportBoundary(ast.NodeVisitor):
    """Imports of api, adapters, or agent, including the bypasses a name-only scan misses."""

    def __init__(self, module: str, *, is_package: bool, allow_api: bool) -> None:
        self._module = module
        self._is_package = is_package
        self._allow_api = allow_api
        self._scopes: list[set[str]] = [set()]
        self._seen: set[tuple[int, str]] = set()
        self.hits: list[tuple[int, str]] = []

    def _add(self, lineno: int, module: str) -> None:
        if not _is_blocked(module, allow_api=self._allow_api):
            return
        key = (lineno, module)
        if key in self._seen:
            return
        self._seen.add(key)
        self.hits.append(key)

    def _binds_package(self, name: str) -> bool:
        return any(name in scope for scope in self._scopes)

    def _enter(self) -> None:
        self._scopes.append(set())

    def _leave(self) -> None:
        self._scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._enter()
        self.generic_visit(node)
        self._leave()

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            if alias.asname:
                if alias.name == _PACKAGE:
                    self._scopes[-1].add(alias.asname)
            elif root == _PACKAGE:
                # ``import jiuwensymbiosis.api`` still binds the name ``jiuwensymbiosis``.
                self._scopes[-1].add(root)
            self._add(node.lineno, alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for imported in _resolve_import_from(node, module=self._module, is_package=self._is_package):
            self._add(node.lineno, imported)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = _attribute_chain(node)
        if chain is not None and self._binds_package(chain[0]) and len(chain) >= 2:
            self._add(node.lineno, f"{_PACKAGE}.{chain[1]}")
            real = _lazy_module(chain[1])
            if real:
                self._add(node.lineno, real)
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
    access on ``import jiuwensymbiosis``, and package-root lazy names
    (``BaseRobotApi``, ``RobotSession``, ...) are all checked. Skipping the
    whole mock_dual_arm file is not an exemption for adapters or agent.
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


@pytest.mark.parametrize(
    ("source", "module", "is_package", "allow_api"),
    [
        ("from ..api import defaults\n", "jiuwensymbiosis.env.other", False, False),
        ("from ..api import defaults\n", "jiuwensymbiosis.env", True, False),
        (
            "def load():\n    import jiuwensymbiosis\n    return jiuwensymbiosis.api\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
        ),
        ("from jiuwensymbiosis import api\n", "jiuwensymbiosis.env.other", False, False),
        ("import jiuwensymbiosis\nvalue = jiuwensymbiosis.adapters.piper\n", "jiuwensymbiosis.env.other", False, False),
        ("import jiuwensymbiosis as js\nvalue = js.agent.builder\n", "jiuwensymbiosis.env.mock_dual_arm", False, True),
        ("from ..adapters.piper import session\n", "jiuwensymbiosis.env.mock_dual_arm", False, True),
        ("from jiuwensymbiosis import *\n", "jiuwensymbiosis.env.mock_dual_arm", False, True),
        (
            "import jiuwensymbiosis.api\nvalue = jiuwensymbiosis.agent\n",
            "jiuwensymbiosis.env.mock_dual_arm",
            False,
            True,
        ),
        ("from jiuwensymbiosis import BaseRobotApi\n", "jiuwensymbiosis.env.other", False, False),
        ("from jiuwensymbiosis import RobotSession\n", "jiuwensymbiosis.env.other", False, False),
        (
            "import jiuwensymbiosis\nvalue = jiuwensymbiosis.RobotSession\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
        ),
        (
            "import jiuwensymbiosis\nvalue = jiuwensymbiosis.BaseRobotApi\n",
            "jiuwensymbiosis.env.other",
            False,
            False,
        ),
        (
            "from jiuwensymbiosis import RobotSession\n",
            "jiuwensymbiosis.env.mock_dual_arm",
            False,
            True,
        ),
    ],
)
def test_env_import_boundary_rejects_bypasses(
    source: str,
    module: str,
    is_package: bool,
    allow_api: bool,
) -> None:
    hits = _boundary_hits(ast.parse(source), module=module, is_package=is_package, allow_api=allow_api)
    assert hits, source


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
