# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""A small six-revolute arm URDF, named like AgileX piper_description (``base_link`` .. ``link6``).

A stand-in for the external Piper URDF, which the repository does not ship. The wrist axes meet
(J4/J5/J6), J5 is limited to +-70 deg like Piper's, and the flange frame is turned so that at
J4 = J6 = 0 its rotation is ``Rz(J1 + 180 deg) @ Ry(-(J2 + J3 + J5)) @ Rx(180 deg)``: as on Piper,
the flange yaw is J1 + 180 deg and a pitch sum of -30 deg gives ``goto_xyzr``'s tool-down
orientation, the tool tilted away from the base.
"""

from __future__ import annotations

from pathlib import Path

ARM_LIMITS = [(-2.6, 2.6), (0.0, 3.1), (-2.9, 0.0), (-1.7, 1.7), (-1.22, 1.22), (-2.1, 2.1)]
_AXES = ["0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "1 0 0"]
_OFFSETS = ["0 0 0.12", "0 0 0", "0.28 0 0", "0.25 0 0", "0 0 0", "0.09 0 0"]
_RPY = ["0 0 0"] * 5 + ["0 3.141592653589793 0"]


def write_arm_urdf(directory: Path, *, first_joint: str = "revolute") -> str:
    """Write the arm to ``directory/arm.urdf`` and return its path; ``first_joint`` may be another type."""
    names = ["base_link"] + [f"link{i}" for i in range(1, 7)]
    joints = []
    for i in range(6):
        kind = first_joint if i == 0 else "revolute"
        lo, hi = ARM_LIMITS[i]
        limit = "" if kind == "continuous" else f'<limit lower="{lo}" upper="{hi}" effort="1" velocity="1"/>'
        joints.append(
            f'<joint name="joint{i + 1}" type="{kind}"><parent link="{names[i]}"/><child link="{names[i + 1]}"/>'
            f'<origin xyz="{_OFFSETS[i]}" rpy="{_RPY[i]}"/><axis xyz="{_AXES[i]}"/>{limit}</joint>'
        )
    links = "".join(f'<link name="{name}"/>' for name in names)
    path = Path(directory) / "arm.urdf"
    path.write_text(f'<robot name="arm">{links}{"".join(joints)}</robot>', encoding="utf-8")
    return str(path)
