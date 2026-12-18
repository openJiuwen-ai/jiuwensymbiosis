# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Every operation the workbench takes a lease under comes from one owner and is named for the operator.

The names are read from the code that acquires (``MaintenanceOwner.acquire`` / ``admit`` /
``Runtime.acquire_maintenance`` calls), followed through the parameter or local variable that carries one to its
source, so a new acquisition site is covered without being listed here.
"""

from __future__ import annotations

import ast
from pathlib import Path

from jiuwensymbiosis.runtime import TASK_OPERATION
from jiuwensymbiosis_gui.workbench import operations

_PACKAGE = Path(operations.__file__).resolve().parents[1]
_ACQUIRE = {"acquire", "admit", "acquire_maintenance"}


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}


def _function(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            return node
    return None


def _calls_of(tree: ast.AST, name: str):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _called_name(node.func) == name:
            yield node


def _called_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else None


def _resolve(expr: ast.expr, tree: ast.AST, parents: dict, where: str) -> list[str]:
    """The operation names ``expr`` can carry; a string literal or an unknown source fails."""
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "operations":
        assert hasattr(operations, expr.attr), f"{where}: operations has no {expr.attr}"
        return [getattr(operations, expr.attr)]
    if isinstance(expr, ast.IfExp):
        return _resolve(expr.body, tree, parents, where) + _resolve(expr.orelse, tree, parents, where)
    assert not isinstance(expr, ast.Constant), f"{where}: operation written as a literal {expr.value!r}"
    assert isinstance(expr, ast.Name), f"{where}: cannot tell which operation {ast.dump(expr)} is"
    function = _function(expr, parents)
    assert function is not None, f"{where}: {expr.id} is not inside a function"
    for node in ast.walk(function):  # a local variable: follow what is assigned to it
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == expr.id for target in node.targets
        ):
            return _resolve(node.value, tree, parents, where)
    params = [arg.arg for arg in function.args.args]
    assert expr.id in params, f"{where}: cannot tell where {expr.id} comes from"
    if function.name in _ACQUIRE:
        return []  # the acquire interface forwarding its caller's name; its callers are acquire calls themselves
    names: list[str] = []
    for call in _calls_of(tree, function.name):
        offset = 1 if params[:1] == ["self"] and isinstance(call.func, ast.Attribute) else 0
        position = params.index(expr.id) - offset
        end = position + 1
        args = [kw.value for kw in call.keywords if kw.arg == expr.id] or call.args[position:end]
        names += _resolve(args[0], tree, parents, f"{where} via {function.name}")
    assert names, f"{where}: nothing in the module calls {function.name}"
    return names


def _operation_argument(call: ast.Call) -> ast.expr | None:
    """The operation an acquire call passes, by position (after the config or binding) or as ``operation=``."""
    if len(call.args) >= 2:
        return call.args[1]
    return next((keyword.value for keyword in call.keywords if keyword.arg == "operation"), None)


def _acquired() -> dict[str, list[str]]:
    """Each operation name a lease is taken under, with the call sites that take it."""
    sites: dict[str, list[str]] = {}
    for path in sorted(_PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parents = _parents(tree)
        for call in (node for name in _ACQUIRE for node in _calls_of(tree, name)):
            operation = _operation_argument(call)
            if operation is None:  # a lock's acquire(), not a lease
                continue
            where = f"{path.relative_to(_PACKAGE.parent)}:{call.lineno}"
            for name in _resolve(operation, tree, parents, where):
                sites.setdefault(name, []).append(where)
    return sites


def test_every_operation_the_workbench_acquires_is_a_shared_name_with_a_label():
    acquired = _acquired()
    shared = {getattr(operations, name) for name in operations.__all__ if name != "LABELS"}

    assert set(acquired) == shared, "every shared name is acquired somewhere, and nothing else is"
    unnamed = sorted(name for name in [*acquired, TASK_OPERATION] if not operations.LABELS.get(name))
    assert not unnamed, unnamed
