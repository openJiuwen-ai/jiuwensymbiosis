# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""极简 URDF 解析：抽出 root→leaf 的关节链（origin/axis/limit）。

读取 FK/IK 需要的字段，以及关节是否声明了位置限位。声明过的范围进入
``Chain.limits()``，供 Cruzr 的 ``joint_limits`` 安全包线和 ``turn_waist``
裁剪使用；未声明则缺键，不编造硬件没有写过的边界。不依赖 ros/urdf_parser。
所有 revolute 关节几何旋转均折进 origin rpy，但解析保留真实 axis 以通用支持任意 URDF。
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass


@dataclass(frozen=True)
class Joint:
    name: str
    jtype: str  # "revolute" | "continuous" | "fixed" | "prismatic"
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    # None means the URDF did not declare that bound (no <limit>, or no lower/upper).
    lower: float | None
    upper: float | None

    @property
    def has_range(self) -> bool:
        """True when the URDF stated at least one of lower/upper."""
        return self.lower is not None or self.upper is not None

    def declared_range(self) -> tuple[float, float] | None:
        """Return the declared ``(lower, upper)``, or ``None`` if neither side was set.

        A one-sided ``<limit>`` or ``lower > upper`` is rejected: this method
        does not invent the missing bound.
        """
        if self.lower is None and self.upper is None:
            return None
        if self.lower is None or self.upper is None:
            raise ValueError(
                f"joint {self.name!r} has a one-sided <limit> "
                f"(lower={self.lower!r}, upper={self.upper!r})"
            )
        if self.lower > self.upper:
            raise ValueError(
                f"joint {self.name!r} has inverted limits "
                f"(lower={self.lower}, upper={self.upper})"
            )
        return (self.lower, self.upper)


@dataclass(frozen=True)
class Chain:
    joints: list[Joint]  # 顺序：root→leaf
    urdf_path: str = ""  # source URDF (lets pinocchio IK reuse the same model)
    leaf_link: str = ""  # the leaf link this chain ends at (pinocchio frame name)

    def movable_names(self) -> list[str]:
        return [j.name for j in self.joints if j.jtype in ("revolute", "continuous", "prismatic")]

    def limits(self) -> dict[str, tuple[float, float]]:
        """Declared movable-joint ranges, for SafetyRail and command clipping.

        Only joints that stated a position limit are included. A missing key
        means SafetyRail does not range-check that joint — the envelope never
        invents a bound the URDF did not write. Cruzr ``joint_limits`` and
        ``turn_waist`` read this mapping, not an IK search window.

        A continuous joint with no position limit is therefore omitted here.
        :meth:`ik_search_bounds` gives that joint a ±π search window for the
        DLS fallback and for the pinocchio path dispatched from
        ``solve_arm_ik``. That window is not a hardware limit.
        """
        out: dict[str, tuple[float, float]] = {}
        for joint in self.joints:
            if joint.jtype == "fixed":
                continue
            declared = joint.declared_range()
            if declared is not None:
                out[joint.name] = declared
        return out

    def ik_search_bounds(self) -> dict[str, tuple[float, float]]:
        """Finite search window for the DLS IK fallback.

        Declared ranges are kept as stated, including an explicit ``(0, 0)``.
        A continuous joint with no position limit gets one full turn (±π) so
        DLS can leave zero; this is a solver window, not a SafetyRail envelope.
        Revolute and prismatic joints that omitted ``<limit>`` stay frozen at
        ``(0, 0)`` (fail-closed) in this search window only.

        ``solve_arm_ik`` also passes this mapping to the pinocchio path as
        its search window, so undeclared continuous joints stay in the key
        set and do not trip a ``KeyError``.
        """
        out: dict[str, tuple[float, float]] = {}
        for joint in self.joints:
            if joint.jtype == "fixed":
                continue
            declared = joint.declared_range()
            if declared is not None:
                out[joint.name] = declared
            elif joint.jtype == "continuous":
                out[joint.name] = (-math.pi, math.pi)
            else:
                out[joint.name] = (0.0, 0.0)
        return out


def _triple(text: str | None, default: tuple[float, float, float]) -> tuple[float, float, float]:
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
        lo = hi = None
        if limit_el is not None:
            if "lower" in limit_el.attrib:
                lo = float(limit_el.attrib["lower"])
            if "upper" in limit_el.attrib:
                hi = float(limit_el.attrib["upper"])
        rev.append(
            Joint(
                name=j.get("name"),
                jtype=j.get("type"),
                xyz=_triple(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0)),
                rpy=_triple(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0)),
                axis=_triple(axis_el.get("xyz") if axis_el is not None else None, (0.0, 0.0, 1.0)),
                lower=lo,
                upper=hi,
            )
        )
        link = j.find("parent").get("link")

    rev.reverse()  # root→leaf
    return Chain(joints=rev, urdf_path=urdf_path, leaf_link=leaf_link)
