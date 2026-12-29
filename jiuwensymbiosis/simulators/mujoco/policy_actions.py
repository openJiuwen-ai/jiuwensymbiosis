"""Deprecated compatibility imports. Use simulators.common.policy_actions."""

import warnings

from ..common.policy_actions import (
    ACTIONS,
    ARENA_GAITS,
    DUCK_ACTIONS,
    JUMPER_ACTIONS,
    RECORDINGS,
    ArmPose,
    Claw,
    ClawAperture,
    DuckBody,
    DuckHead,
    FiveFootStep,
    Gripper,
    JumperPosture,
    Mouth,
    NoParameters,
    PolicyAction,
    Rolls,
    Skate,
    action_controls,
    action_wait_s,
    validate_action,
)

__all__ = [
    "NoParameters",
    "Claw",
    "Gripper",
    "ClawAperture",
    "ArmPose",
    "FiveFootStep",
    "JumperPosture",
    "DuckHead",
    "DuckBody",
    "Skate",
    "Mouth",
    "Rolls",
    "PolicyAction",
    "RECORDINGS",
    "JUMPER_ACTIONS",
    "ARENA_GAITS",
    "DUCK_ACTIONS",
    "ACTIONS",
    "validate_action",
    "action_controls",
    "action_wait_s",
]

warnings.warn(
    "Use jiuwensymbiosis.simulators.common.policy_actions instead.",
    DeprecationWarning,
    stacklevel=2,
)
