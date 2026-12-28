"""Lazy body factories for simulator mode registration. Imports stay worker-local."""

from __future__ import annotations


def moz1_base(*args, **kwargs):
    from .adapters.moz1.omni_base import Moz1Base

    return Moz1Base(*args, **kwargs)


def jumper_world(*args, **kwargs):
    from .adapters.jumper.runtime import JumperRuntime

    return JumperRuntime(*args, **kwargs)


def microduck_world(*args, **kwargs):
    from .adapters.microduck.runtime import MicroduckRuntime

    return MicroduckRuntime(*args, **kwargs)
