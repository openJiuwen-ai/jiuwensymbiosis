# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""极简 URDF 解析：抽出 root→leaf 的关节链（origin/axis/limit）。

只读取 FK/IK 需要的字段，不依赖 ros/urdf_parser。支持 fixed、revolute、
continuous 和 prismatic。省略 ``<axis>`` 时默认 (1, 0, 0)，与 URDF 规范一致。
不支持的关节类型，以及非 fixed 关节上的零长度 axis，会在解析时报错。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional

_SUPPORTED_JOINT_TYPES = frozenset({"fixed", "revolute", "continuous", "prismatic"})
_DEFAULT_AXIS = (1.0, 0.0, 0.0)
_ZERO_AXIS = 1e-12


@dataclass(frozen=True)
class Joint:
    name: str
    jtype: str  # "revolute" | "continuous" | "fixed" | "prismatic"
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float
    upper: float


@dataclass(frozen=True)
class Chain:
    joints: list[Joint]  # 顺序：root→leaf
    urdf_path: str = ""  # source URDF (lets pinocchio IK reuse the same model)
    leaf_link: str = ""  # the leaf link this chain ends at (pinocchio frame name)

    def movable_names(self) -> list[str]:
        return [j.name for j in self.joints if j.jtype in ("revolute", "continuous", "prismatic")]

    def limits(self) -> dict[str, tuple[float, float]]:
        """Lower/upper bounds for every non-fixed joint.

        Units follow ``jtype``: radians for revolute and continuous, metres for
        prismatic. Solver step clips are not unit-normalized across types.
        """
        return {j.name: (j.lower, j.upper) for j in self.joints if j.jtype != "fixed"}


def _triple(text: Optional[str], default: tuple[float, float, float]) -> tuple[float, float, float]:
    if not text:
        return default
    parts = [float(x) for x in text.split()]
    if len(parts) != 3:
        raise ValueError(f"expected 3 values, got {len(parts)}: {text!r}")
    return (parts[0], parts[1], parts[2])


def parse_chain(urdf_path: str, root_link: str, leaf_link: str) -> Chain:
    """Parse the kinematic chain from ``root_link`` down to ``leaf_link``."""
    root = ET.parse(urdf_path).getroot()
    # child_link -> joint element
    by_child: dict[str, ET.Element] = {}
    for j in root.findall("joint"):
        child = j.find("child")
        if child is not None:
            by_child[child.get("link")] = j

    # Walk from leaf up to root, collecting joints.
    rev: list[Joint] = []
    link = leaf_link
    visited: set[str] = set()
    while link != root_link:
        if link in visited:
            raise ValueError(f"cycle detected in URDF chain at link {link!r}")
        visited.add(link)
        j = by_child.get(link)
        if j is None:
            raise ValueError(f"no joint produces link {link!r}; chain to {root_link!r} is broken")
        origin = j.find("origin")
        axis_el = j.find("axis")
        limit_el = j.find("limit")
        lo = float(limit_el.get("lower", "0.0")) if limit_el is not None else 0.0
        hi = float(limit_el.get("upper", "0.0")) if limit_el is not None else 0.0
        name = j.get("name")
        jtype = j.get("type")
        axis = _triple(axis_el.get("xyz") if axis_el is not None else None, _DEFAULT_AXIS)
        if jtype not in _SUPPORTED_JOINT_TYPES:
            raise ValueError(f"unsupported URDF joint type: {jtype} ({name})")
        if jtype != "fixed" and sum(v * v for v in axis) < _ZERO_AXIS:
            raise ValueError(f"zero URDF joint axis: {name}")
        rev.append(
            Joint(
                name=name,
                jtype=jtype,
                xyz=_triple(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0)),
                rpy=_triple(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0)),
                axis=axis,
                lower=lo,
                upper=hi,
            )
        )
        link = j.find("parent").get("link")

    rev.reverse()  # root→leaf
    return Chain(joints=rev, urdf_path=urdf_path, leaf_link=leaf_link)
