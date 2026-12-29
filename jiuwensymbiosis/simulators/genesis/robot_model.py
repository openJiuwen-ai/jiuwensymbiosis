"""Deprecated compatibility imports. Use simulators.backends.genesis.robot_model."""

import warnings

from ..backends.genesis.robot_model import (
    admission_morph_options,
    file_hash,
    inspect_structure,
    main,
    prepare_robot_model,
    tool_versions,
    verify_model_files,
)

__all__ = [
    "file_hash",
    "tool_versions",
    "inspect_structure",
    "prepare_robot_model",
    "verify_model_files",
    "admission_morph_options",
    "main",
]

warnings.warn(
    "Use jiuwensymbiosis.simulators.backends.genesis.robot_model instead.",
    DeprecationWarning,
    stacklevel=2,
)

if __name__ == "__main__":
    main()
