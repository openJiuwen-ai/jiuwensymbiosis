"""Import boundaries that keep the common layer and the engine packages independently loadable.

Engine packages must remain usable in independently installed worker environments,
and the common layer must load without any engine SDK or Torch: it reaches an engine
only through ``common.runtime``. The host and the worker therefore stay importable on
machines that have just one engine installed, or none.
"""

import ast
import json
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

SIMULATORS = Path(__file__).resolve().parents[3] / "jiuwensymbiosis" / "simulators"
COMMON = SIMULATORS / "common"
ENGINE_PACKAGES = ("genesis", "mujoco")
ENGINE_SDKS = ("torch", "genesis", "mujoco", "gs_nyx", "quadrants", "onnxruntime", "bam")
# Engine SDK imports a common module may still hold, as ``(module, sdk)`` pairs. The NVENC
# encoder stages Nyx CUDA frames through Torch; only a Genesis worker constructs it, and
# the import happens at construction, never when the module itself is imported.
HOST_SDK_IMPORTS = {("encoding.py", "torch")}


def _sources(directory: Path):
    """Yield ``(path, package)`` for every Python source under a simulator package."""
    paths = sorted(directory.rglob("*.py"))
    assert paths, f"Missing Python sources in {directory}"
    for path in paths:
        package = ".".join(("jiuwensymbiosis", "simulators", *path.parent.relative_to(SIMULATORS).parts))
        yield path, package


def _imports(path: Path, package: str):
    """Yield ``(line, absolute module name)`` for every import in one file, at any nesting level."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            yield from ((node.lineno, name) for name in (module, *(f"{module}.{alias.name}" for alias in node.names)))
        elif isinstance(node, ast.Import):
            yield from ((node.lineno, alias.name) for alias in node.names)


def _engine_module(name: str) -> str | None:
    """Return ``<engine>.<module>`` when the name is inside a simulator engine package."""
    for engine in ENGINE_PACKAGES:
        prefix = f"jiuwensymbiosis.simulators.backends.{engine}"
        if name == prefix or name.startswith(prefix + "."):
            # ``from engine.module import symbol`` also yields ``engine.module.symbol``;
            # the boundary is about the module that is reached, not the symbol.
            parts = name.removeprefix(prefix).split(".")
            return f"{engine}.{parts[1]}" if len(parts) > 1 else engine
    return None


@pytest.mark.parametrize(("engine", "other"), [("genesis", "mujoco"), ("mujoco", "genesis")])
def test_backends_do_not_import_each_other(engine, other):
    forbidden = f"jiuwensymbiosis.simulators.backends.{other}"
    for path, package in _sources(SIMULATORS / "backends" / engine):
        for line, name in _imports(path, package):
            assert not (name == forbidden or name.startswith(forbidden + ".")), (
                path.relative_to(SIMULATORS),
                line,
            )


def test_common_modules_import_while_engine_sdks_are_unavailable(tmp_path):
    """Every common module imports with Genesis, MuJoCo and Torch absent from the interpreter.

    A module whose own non-engine dependency is not installed in the interpreter is
    reported as ``unavailable`` instead of ``imported``; its sources are still covered by
    the source-level checks below. Reaching a blocked SDK is always a failure.
    """
    root = Path(__file__).resolve().parents[3]
    report_path = tmp_path / "import_report.json"
    probe = """
import importlib, json, pkgutil, pathlib, sys

blocked = ("torch", "genesis", "mujoco", "gs_nyx", "quadrants", "onnxruntime", "bam")


class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


def chain(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def reached_sdk(exc):
    for error in chain(exc):
        if isinstance(error, ModuleNotFoundError) and (error.name or "").split(".")[0] in blocked:
            return error.name.split(".")[0]
    return None


sys.meta_path.insert(0, Blocker())
sys.path.insert(0, sys.argv[1])
import jiuwensymbiosis.simulators.common as common

report = {
    "package": str(pathlib.Path(common.__file__).resolve()),
    "names": [],
    "imported": [],
    "unavailable": {},
    "failures": {},
    "loaded": [],
}
for info in pkgutil.walk_packages(common.__path__, common.__name__ + "."):
    report["names"].append(info.name)
    try:
        importlib.import_module(info.name)
    except ModuleNotFoundError as exc:
        sdk = reached_sdk(exc)
        if sdk or exc.name is None:
            report["failures"][info.name] = f"reached the blocked SDK {sdk or exc.name}: {exc}"
        else:
            report["unavailable"][info.name] = exc.name
    except Exception as exc:
        sdk = reached_sdk(exc)
        detail = f" (reached the blocked SDK {sdk})" if sdk else ""
        report["failures"][info.name] = f"{type(exc).__name__}{detail}: {exc}"
    else:
        report["imported"].append(info.name)
report["loaded"] = sorted(module for module in sys.modules if module.split(".")[0] in blocked)
pathlib.Path(sys.argv[2]).write_text(json.dumps(report), encoding="utf-8")
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, str(root), str(report_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # The report travels in a file: importing a module may write anything to stdout.
    assert report_path.is_file(), result.stdout + result.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    # The probe exercises this checkout, never an installed copy of the package.
    assert Path(report["package"]).parent == root / "jiuwensymbiosis" / "simulators" / "common"
    assert report["failures"] == {}
    assert report["loaded"] == []
    # An unavailable module may miss any package but an engine SDK.
    unavailable = report["unavailable"]
    assert all(
        isinstance(package, str) and package.split(".")[0] not in ENGINE_SDKS for package in unavailable.values()
    )
    assert sorted(report["imported"]) == sorted(set(report["names"]) - set(unavailable))
    for name in ("worker", "web.routes"):
        assert f"jiuwensymbiosis.simulators.common.{name}" in report["imported"]


def test_common_source_never_imports_an_engine_sdk():
    used = set()
    for path, package in _sources(COMMON):
        for _, name in _imports(path, package):
            sdk = name.split(".")[0]
            if sdk in ENGINE_SDKS:
                used.add((path.name, sdk))
    # The allowlist is exact: a removed coupling must also drop its entry.
    assert used == HOST_SDK_IMPORTS


def test_common_reaches_engines_only_through_runtime():
    used, entries = set(), set()
    for path, package in _sources(COMMON):
        for _, name in _imports(path, package):
            engine_module = _engine_module(name)
            if engine_module is None:
                continue
            if path == COMMON / "runtime.py":
                entries.add(engine_module)
            else:
                used.add((path.name, engine_module))
    assert not used
    assert {"genesis.backend", "mujoco.backend"} <= entries


def test_shared_base_validation_flows_from_common_to_engines():
    """``validate_twist`` has one definition, in the common layer; engines import it from there."""
    definitions = [
        path.relative_to(SIMULATORS)
        for directory in ("backends", "adapters")
        for path, _ in _sources(SIMULATORS / directory)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef) and node.name == "validate_twist"
    ]
    assert definitions == []
    owners = set()
    for directory in ("backends", "adapters"):
        for path, package in _sources(SIMULATORS / directory):
            for _, name in _imports(path, package):
                if name.endswith(".validate_twist"):
                    owners.add(name)
    assert owners == {"jiuwensymbiosis.simulators.common.base_motion.validate_twist"}


def test_only_agent_facade_imports_body_adapters_in_host_and_engines():
    prefix = "jiuwensymbiosis.simulators.adapters"
    facade_targets = set()
    for directory in (COMMON, SIMULATORS / "backends"):
        for path, package in _sources(directory):
            for line, name in _imports(path, package):
                if name == prefix or name.startswith(prefix + "."):
                    assert path == COMMON / "agent.py", (path.relative_to(SIMULATORS), line, name)
                    facade_targets.add(".".join(name.removeprefix(prefix + ".").split(".")[:2]))
    assert facade_targets == {
        "_common.api",
        "_common.driver",
        "_common.env",
        "_common.manipulation",
        "_common.session",
        "_common.tools",
        "jumper.api",
        "jumper.env",
    }


def test_shared_adapters_and_policy_contract_cannot_load_engine_implementations():
    sources = list(_sources(SIMULATORS / "adapters" / "_common"))
    sources.append((COMMON / "policy_actions.py", "jiuwensymbiosis.simulators.common"))
    for path, package in sources:
        for line, name in _imports(path, package):
            assert _engine_module(name) is None and name.split(".")[0] not in ENGINE_SDKS, (path, line, name)
