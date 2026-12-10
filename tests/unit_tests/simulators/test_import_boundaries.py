"""Engine packages must remain usable in independently installed worker environments."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest


@pytest.mark.parametrize(("engine", "other"), [("genesis", "mujoco"), ("mujoco", "genesis")])
def test_backends_do_not_import_each_other(engine, other):
    root = Path(__file__).resolve().parents[3] / "jiuwensymbiosis" / "simulators"
    forbidden = f"jiuwensymbiosis.simulators.{other}"
    paths = sorted((root / engine).rglob("*.py"))
    assert paths, f"Missing Python sources in {engine}"
    for path in paths:
        package = ".".join(("jiuwensymbiosis", "simulators", *path.parent.relative_to(root).parts))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                module = resolve_name("." * node.level + (node.module or ""), package)
                names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            assert not any(name == forbidden or name.startswith(forbidden + ".") for name in names), (
                path.relative_to(root),
                node.lineno,
            )
