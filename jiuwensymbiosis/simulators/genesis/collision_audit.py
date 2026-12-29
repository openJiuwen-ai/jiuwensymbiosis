"""Deprecated compatibility imports. Use simulators.backends.genesis.collision_audit."""

import warnings

from ..backends.genesis.collision_audit import audit_loaded_model, collision_geometry_audit

__all__ = ["audit_loaded_model", "collision_geometry_audit"]

warnings.warn(
    "Use jiuwensymbiosis.simulators.backends.genesis.collision_audit instead.",
    DeprecationWarning,
    stacklevel=2,
)
