# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Stdlib-only helper for loading standalone modules by file path under ``/usr/bin/python3``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


def load_module_by_path(module_name: str, path: Path | str) -> Any:
    """Load a module directly by path, registering ``sys.modules[module_name]`` before exec."""
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    resolved = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load standalone module {module_name!r} from {resolved}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return mod
