"""Compatibility exports for native policy runtimes and external callers."""

from ..common.policy_actions import (
    ACTIONS,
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

_RECORDING_NAMES = (
    "dance_crab",
    "dance_brazilian",
    "dance_maze",
    "dance_dream_wings",
    "dance_waist",
    "gesture_hello",
    "gesture_bow",
    "gesture_paw",
    "gesture_salute",
)
RECORDINGS = {name: ACTIONS[name].label for name in _RECORDING_NAMES}

_JUMPER_ACTION_NAMES = (
    *RECORDINGS,
    "jump",
    "ref_free_jump",
    "set_gripper",
    "claw_aperture",
    "claw_pose",
    "claw_step",
    "stow_claw",
    "jumper_posture",
)
JUMPER_ACTIONS = {name: ACTIONS[name] for name in _JUMPER_ACTION_NAMES}

_ARENA_GAIT_NAMES = (
    "sprint_2m",
    "hill_climb_1m5",
    "sock_heist_6m",
    "roller_sprint_2m",
)
ARENA_GAITS = {name: ACTIONS[name].label for name in _ARENA_GAIT_NAMES}

_DUCK_ACTION_NAMES = (
    "mouth",
    *ARENA_GAITS,
    "roller_gait",
    "got_a_talent",
    "head_pose",
    "body_pose",
    "sit",
    "stand",
    "recover_stance",
    "ground_pick",
    "kick_left",
    "kick_right",
    "roulade",
    "velstand_gait",
    "classic_gait",
    "roller_crouch",
    "roller_skate",
)
DUCK_ACTIONS = {name: ACTIONS[name] for name in _DUCK_ACTION_NAMES}

__all__ = [
    "ACTIONS",
    "ARENA_GAITS",
    "ArmPose",
    "Claw",
    "ClawAperture",
    "DUCK_ACTIONS",
    "DuckBody",
    "DuckHead",
    "FiveFootStep",
    "Gripper",
    "JUMPER_ACTIONS",
    "JumperPosture",
    "Mouth",
    "NoParameters",
    "PolicyAction",
    "RECORDINGS",
    "Rolls",
    "Skate",
    "action_controls",
    "action_wait_s",
    "validate_action",
]
