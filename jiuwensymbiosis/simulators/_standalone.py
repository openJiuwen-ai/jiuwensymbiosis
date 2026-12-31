"""Bootstrap file and directory entry points without importing the application or editing sys.path."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

_ROOT = Path(__file__).resolve().parent
_PACKAGE = "_jiuwensymbiosis_simulators"


def package_name() -> str:
    entry = _ROOT / "__init__.py"
    if _PACKAGE in sys.modules:
        if getattr(sys.modules[_PACKAGE], "__file__", None) != str(entry):
            raise ImportError(f"Conflicting simulator namespace {_PACKAGE}")
        return _PACKAGE
    spec = importlib.util.spec_from_file_location(_PACKAGE, entry)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {entry}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_PACKAGE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[_PACKAGE]
        raise
    return _PACKAGE


def entry_context(filename: str) -> dict:
    path = Path(filename).resolve()
    parts = path.relative_to(_ROOT).with_suffix("").parts
    name = ".".join((package_name(), *parts))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None:
        raise ImportError(f"Cannot load standalone simulator entry {path}")
    return {"__package__": name.rpartition(".")[0], "__spec__": spec}


def load_module(name: str) -> ModuleType:
    return importlib.import_module("." + name, package_name())
