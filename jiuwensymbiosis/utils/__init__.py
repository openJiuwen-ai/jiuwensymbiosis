# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from typing import TYPE_CHECKING

from jiuwensymbiosis.utils.logging import (
    DEFAULT_FMT,
    TraceLogHandler,
    configure_logging,
    get_logger,
)
from jiuwensymbiosis.utils.proxy import clear_proxy_env

if TYPE_CHECKING:
    from jiuwensymbiosis.agent.config import ModelSpec, build_model

__all__ = [
    "clear_proxy_env",
    "build_model",
    "ModelSpec",
    "configure_logging",
    "get_logger",
    "TraceLogHandler",
    "DEFAULT_FMT",
]


def __getattr__(name: str):
    """Resolve the legacy model exports only when they are requested."""
    if name in {"ModelSpec", "build_model"}:
        from jiuwensymbiosis.agent import config

        value = getattr(config, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
