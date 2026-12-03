# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""极简 URDF 解析：抽出 root→leaf 的关节链（origin/axis/limit）。

读取 FK/IK 需要的字段，以及关节是否声明了位置限位。声明过的范围进入
``Chain.limits()``，供 Cruzr 的 ``joint_limits`` 安全包线和 ``turn_waist``
裁剪使用；未声明则缺键，不编造硬件没有写过的边界。不依赖 ros/urdf_parser。
支持 fixed、revolute、continuous 和 prismatic。省略 ``<axis>`` 时默认 (1, 0, 0)，
与 URDF 规范一致。不支持的关节类型，以及非 fixed 关节上的零长度 axis，会在解析时报错。
所有 revolute 关节几何旋转均折进 origin rpy，但解析保留真实 axis 以通用支持任意 URDF。
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

_SUPPORTED_JOINT_TYPES = frozenset({"fixed", "revolute", "continuous", "prismatic"})
_DEFAULT_AXIS = (1.0, 0.0, 0.0)
_ZERO_AXIS = 1e-12


class MalformedJointLimit(ValueError):
    """A URDF ``<limit>`` states only one of lower/upper, is non-finite, or lower > upper."""


def _reject_malformed_bounds(
    name: str,
    lower: float | None,
    upper: float | None,
    *,
    urdf_path: str = "",
) -> None:
    """Reject a one-sided, non-finite, or inverted limit. Both sides absent is undeclared, not an error."""
    if lower is None and upper is None:
        return
    where = f"{urdf_path}: " if urdf_path else ""
    if lower is None or upper is None:
        raise MalformedJointLimit(f"{where}joint {name!r} has a one-sided <limit> (lower={lower!r}, upper={upper!r})")
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise MalformedJointLimit(f"{where}joint {name!r} has a non-finite <limit> (lower={lower!r}, upper={upper!r})")
    if lower > upper:
        raise MalformedJointLimit(f"{where}joint {name!r} has inverted limits (lower={lower}, upper={upper})")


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

    def declared_range(self) -> tuple[float, float] | None:
        """Return the declared ``(lower, upper)``, or ``None`` if neither side was set.

        A one-sided ``<limit>`` or ``lower > upper`` is rejected: this method
        does not invent the missing bound. ``parse_chain`` applies the same
        check, with the URDF path, before a chain is returned.

        Raises:
            MalformedJointLimit: This hand-built joint states one side only, or lower > upper.
        """
        _reject_malformed_bounds(self.name, self.lower, self.upper)
        if self.lower is None or self.upper is None:
            return None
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


        Units follow ``jtype``: radians for revolute and continuous, metres for
        prismatic. Solver step clips are not unit-normalized across types.

        A continuous joint with no position limit is therefore omitted here.
        :meth:`ik_search_bounds` gives DLS a ±π window for that joint. The
        window is an angle range for that solver, not a hardware limit and not
        a pinocchio configuration (continuous joints there may be ``nq == 2``).

        Raises:
            MalformedJointLimit: A hand-built joint states a one-sided or inverted
                limit. URDF input fails in :func:`parse_chain` instead.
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
        """Finite angle window for the DLS solver.

        Declared ranges are kept as stated, including an explicit ``(0, 0)``.
        A continuous joint with no position limit gets one full turn (±π) so
        DLS can leave zero. This is a solver window, not a SafetyRail envelope.
        Revolute and prismatic joints that omitted ``<limit>`` stay frozen at
        ``(0, 0)`` (fail-closed) in this window only.

        ``solve_arm_ik`` may hand the same window to pinocchio, and only after
        that solver has accepted every commanded joint as ``nq == 1`` (a scalar
        angle). A joint pinocchio stores as ``nq == 2`` is not solved by writing
        this window into ``idx_q``. The window does not mean the pinocchio path
        already treats limitless continuous joints as angles.

        Raises:
            MalformedJointLimit: A hand-built joint states a one-sided or inverted
                limit. URDF input fails in :func:`parse_chain` instead.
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


def _required_attribute(element: ET.Element | None, attribute: str, location: str) -> str:
    value = element.get(attribute) if element is not None else None
    if value is None or not value.strip():
        raise ValueError(f"URDF {location} requires a non-blank '{attribute}' attribute")
    return value


def parse_chain_xml(urdf_xml: str, root_link: str, leaf_link: str, *, urdf_path: str = "") -> Chain:
    """Parse the kinematic chain from ``root_link`` down to ``leaf_link`` from URDF XML text."""
    root = ET.fromstring(urdf_xml)
    return _parse_chain_root(root, root_link, leaf_link, urdf_path=urdf_path)


def parse_chain(urdf_path: str, root_link: str, leaf_link: str) -> Chain:
    """Parse the kinematic chain from ``root_link`` down to ``leaf_link``.

    A one-sided or inverted ``<limit>`` fails here, once, with the URDF path
    and the joint name. Both bounds absent (no ``<limit>``, or effort and
    velocity only) is an undeclared range, not an error. Explicit ``0``/``0``
    is kept. Omitted ``<axis>`` defaults to (1, 0, 0).

    Raises:
        MalformedJointLimit: One side of ``<limit>`` is missing, a bound is
            non-finite, or lower > upper.
        ValueError: The chain has a cycle or does not connect root to leaf,
            the joint type is unsupported, or a non-fixed joint has a
            zero-length axis.
    """
    return _parse_chain_root(ET.parse(urdf_path).getroot(), root_link, leaf_link, urdf_path=urdf_path)


def _parse_chain_root(root: ET.Element, root_link: str, leaf_link: str, *, urdf_path: str) -> Chain:
    # Index each child by its joint element and validated identity and parent.
    by_child: dict[str, tuple[ET.Element, str, str, str]] = {}
    for index, joint in enumerate(root.findall("joint"), start=1):
        name = _required_attribute(joint, "name", f"joint #{index}")
        location = f"joint {name!r}"
        joint_type = _required_attribute(joint, "type", location)
        parent_link = _required_attribute(joint.find("parent"), "link", f"{location} <parent>")
        child_link = _required_attribute(joint.find("child"), "link", f"{location} <child>")
        if child_link in by_child:
            raise ValueError(f"multiple joints for child link: {child_link}")
        by_child[child_link] = (joint, name, joint_type, parent_link)

    # Walk from leaf up to root, collecting joints.
    rev: list[Joint] = []
    link = leaf_link
    visited: set[str] = set()
    while link != root_link:
        if link in visited:
            raise ValueError(f"cycle detected in URDF chain at link {link!r}")
        visited.add(link)
        entry = by_child.get(link)
        if entry is None:
            raise ValueError(f"no joint produces link {link!r}; chain to {root_link!r} is broken")
        joint, name, joint_type, parent_link = entry
        origin = joint.find("origin")
        axis_el = joint.find("axis")
        limit_el = joint.find("limit")
        lo = hi = None
        if limit_el is not None:
            if "lower" in limit_el.attrib:
                lo = float(limit_el.attrib["lower"])
            if "upper" in limit_el.attrib:
                hi = float(limit_el.attrib["upper"])
        axis = _triple(axis_el.get("xyz") if axis_el is not None else None, _DEFAULT_AXIS)
        if joint_type not in _SUPPORTED_JOINT_TYPES:
            raise ValueError(f"unsupported URDF joint type: {joint_type} ({name})")
        if joint_type != "fixed" and sum(v * v for v in axis) < _ZERO_AXIS:
            raise ValueError(f"zero URDF joint axis: {name}")
        _reject_malformed_bounds(name, lo, hi, urdf_path=urdf_path)
        rev.append(
            Joint(
                name=name,
                jtype=joint_type,
                xyz=_triple(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0)),
                rpy=_triple(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0)),
                axis=axis,
                lower=lo,
                upper=hi,
            )
        )
        link = parent_link

    rev.reverse()  # root→leaf
    return Chain(joints=rev, urdf_path=urdf_path, leaf_link=leaf_link)
