# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Defaults the rails apply when their host sets no other limit.

A host that offers a limit in its own settings shows the default there, so the defaults live outside the
``rails`` package, whose import loads every rail and openjiuwen. Like ``contracts``, this module imports
nothing from the package.
"""

from __future__ import annotations

__all__ = ["DEFAULT_MAX_STEP_MM"]

# Largest end-effector displacement (mm) one motion call may request when the host sets no other cap
# (``StepReachRail``). Chosen as "enough to be useful, not enough to wreck something": normal
# conversational steps between two observation poses are a few hundred mm; sweeping from one side of a
# bench to the other is 700mm+. A host passes its own ``max_step_mm`` (the workbench reads
# ``gui.chat_max_step_mm``) when a body or bench needs a different cap.
DEFAULT_MAX_STEP_MM = 350.0
