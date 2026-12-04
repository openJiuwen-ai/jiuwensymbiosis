# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""前向运动学：URDF 链关节值 → root→leaf 4x4 变换（米）。

每关节 = T_origin(xyz, rpy) · 运动。转动关节（revolute / continuous）绕 axis 转 θ（弧度）；
移动关节（prismatic）沿归一化 axis 平移 q（米）。固定关节不加运动。
``fk_chain`` 不按 lower/upper 裁剪。不支持的关节类型与零长度 axis 由 ``parse_chain`` 拒绝。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .urdf_chain import Chain


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis XYZ (R = Rz·Ry·Rx) → 3x3 rotation."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _unit_axis(axis: tuple[float, float, float]) -> np.ndarray | None:
    """Normalize ``axis``; return None when the length is below 1e-12."""
    direction = np.asarray(axis, dtype=np.float64)
    length = np.linalg.norm(direction)
    if length < 1e-12:
        return None
    return direction / length


def axis_angle_matrix(axis: tuple[float, float, float], theta: float) -> np.ndarray:
    """Rodrigues rotation about ``axis`` by ``theta`` (rad)."""
    a = _unit_axis(axis)
    if a is None:
        return np.eye(3)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=np.float64)
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def _origin(xyz: tuple, rpy: tuple) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rpy_to_matrix(*rpy)
    t[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return t


def _joint_motion(jtype: str, axis: tuple[float, float, float], value: float) -> np.ndarray:
    """URDF joint motion at the origin frame."""
    motion = np.eye(4)
    if jtype in ("revolute", "continuous"):
        motion[:3, :3] = axis_angle_matrix(axis, value)
        return motion
    if jtype == "prismatic":
        direction = _unit_axis(axis)
        if direction is not None:
            motion[:3, 3] = direction * value
    return motion


def fk_chain(chain: Chain, q: dict[str, float]) -> np.ndarray:
    """Compose root→leaf transform for joint values ``q`` (missing → 0).

    Revolute and continuous values are radians. Prismatic values are metres
    along the joint axis. Limits are not applied; out-of-range q is composed
    as given.
    """
    t = np.eye(4)
    for j in chain.joints:
        t = t @ _origin(j.xyz, j.rpy)
        if j.jtype == "fixed":
            continue
        raw = q.get(j.name, 0.0)
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid joint value for {j.name!r}: {raw!r}") from exc
        t = t @ _joint_motion(j.jtype, j.axis, value)
    return t
