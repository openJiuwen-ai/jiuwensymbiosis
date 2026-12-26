# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""PIPER adapter — 6-DoF AgileX arm over CAN.

Public entry point::

    from jiuwensymbiosis.adapters.piper import build_piper_session

    session = build_piper_session.from_yaml("configs/robots/piper/piper.yaml")
    with session:
        ...

The public names, and the submodules the package used to import eagerly, are imported on first
access, so importing a submodule that needs none of them (``can_probe`` behind
``jiuwensymbiosis-can scan``) does not load the agent stack.
"""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from jiuwensymbiosis.adapters.piper._calibration import load_calibration as load_calibration_artifact
    from jiuwensymbiosis.adapters.piper.api import PiperApi
    from jiuwensymbiosis.adapters.piper.config import PiperConfig
    from jiuwensymbiosis.adapters.piper.env import PiperEnv
    from jiuwensymbiosis.adapters.piper.session import build_piper_session

_LAZY_ATTRIBUTES = {
    "PiperConfig": ("jiuwensymbiosis.adapters.piper.config", "PiperConfig"),
    "PiperEnv": ("jiuwensymbiosis.adapters.piper.env", "PiperEnv"),
    "PiperApi": ("jiuwensymbiosis.adapters.piper.api", "PiperApi"),
    "build_piper_session": ("jiuwensymbiosis.adapters.piper.session", "build_piper_session"),
    "load_calibration_artifact": ("jiuwensymbiosis.adapters.piper._calibration", "load_calibration"),
}

__all__ = [
    "PiperConfig",
    "PiperEnv",
    "PiperApi",
    "build_piper_session",
    "load_calibration_artifact",
]

# Submodules that the former eager imports exposed as package attributes.
_SUBMODULES = frozenset({"_calibration", "api", "config", "env", "geometry", "session"})


def __getattr__(name: str) -> Any:
    """Import a public name or submodule on first access, then cache it.

    An ``AttributeError`` raised while that import runs (say, a dependency that breaks at import
    time) is re-raised as ``ImportError``: as an ``AttributeError`` it would read as "no such name"
    to ``getattr(module, name, default)`` and ``hasattr``, and its cause would be lost.
    """
    attribute: str | None = None
    if name in _SUBMODULES:
        module_name = f"{__name__}.{name}"
    elif name in _LAZY_ATTRIBUTES:
        module_name, attribute = _LAZY_ATTRIBUTES[name]
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = _import_module(module_name)
        value = module if attribute is None else getattr(module, attribute)
    except AttributeError as exc:
        raise ImportError(f"cannot import {name!r} from {__name__!r}: {exc}", name=module_name) from exc
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
