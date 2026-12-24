# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Base class for robot control APIs.

A concrete robot API subclasses `BaseRobotApi` and binds each action it offers to
one entry of the shared vocabulary (`jiuwensymbiosis.api.actions`) with
`@implements`. The bindings declare what the API offers; the env declares what
hardware can do; the agent profile intersects the two and only exposes tools both
sides agree on.

Example:

    class RobotApi(BaseRobotApi):
        @implements(GOTO_XYZR)
        def goto_xyzr(self, x, y, z, r=None): ...     # body-specific geometry

        @implements(ACTIVATE_SUCTION)
        def activate_suction(self): return defaults.activate_suction(self)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.actions import HOME, implements
from jiuwensymbiosis.api.memory import ExecutionMemory
from jiuwensymbiosis.env.base import BaseRobotEnv
from jiuwensymbiosis.utils.geometry import tip_offset_in_base


class BaseRobotApi:
    """Holds a reference to the underlying env and exposes the body's actions."""

    # Grasp-evidence posture, read by tools.robot_control_tool.read_grasp_confirmation.
    # False (default): an end effector with no measured channel FAILS CLOSED under
    # fastagent — a close whose confirmation is unknown cannot establish payload.held.
    # True: this body explicitly accepts a successful close command as grasp evidence,
    # because no feedback channel exists; remove the declaration when one is added.
    # See the grasp-evidence section of docs/{zh,en}/reference/adapter-reference.md.
    trust_command_grasp: bool = False

    def __init__(self, env: BaseRobotEnv) -> None:
        """Store a reference to the underlying env."""
        self.env = env
        # What running actions has established (locations sensed, self-state).
        # Maintained by the dispatch layer from each action's declared contract —
        # adapters must not hand-roll their own caches for this.
        self.memory = ExecutionMemory()
        # The last sensing's PAYLOAD, kept HERE rather than inside the Scene3D component
        # because both the component and the approach loops (motion/approach.py) read it,
        # and a body's own grasp/place steps consume it. One copy, no forwarding.
        #
        # Whether that payload survives an action is NOT this cache's to decide: ``memory``
        # owns freshness across actions, and ``invalidate_sensing_cache`` below is how it
        # drives this cache. An action may still manage the cache WITHIN its own run (the
        # approach loops drop the surface the moment they start creeping, then re-sense) —
        # what must not exist is a second place deciding that a *completed* action stales
        # it, because that is how the planner and the acting step come to disagree about
        # whether a location exists at all.
        self._last_detection: dict | None = None
        self._last_surface: dict | None = None
        self.target_observation: Any | None = None

    # Scene3D and the motion/approach loops both read and write this state, so it is a
    # cross-object contract: these accessors say so instead of exposing the underscore.
    @property
    def last_detection(self) -> dict | None:
        """The most recent object sensing, or None when nothing valid has been sensed."""
        return self._last_detection

    @last_detection.setter
    def last_detection(self, value: dict | None) -> None:
        self._last_detection = value
        if value is None:
            self.target_observation = None

    @property
    def last_surface(self) -> dict | None:
        """The most recent support-surface sensing, or None."""
        return self._last_surface

    @last_surface.setter
    def last_surface(self, value: dict | None) -> None:
        self._last_surface = value

    def flange_to_tip(self, flange: Any) -> dict[str, float]:
        """Map a flange-frame pose to tip XYZ.

        ``flange`` is the flange target SafetyRail (or ``direction_target``)
        resolved. The return value must be a mapping with numeric ``x``,
        ``y`` and ``z``. The default rotates ``env.tool_offset_mm`` along
        the flange's local +Z into the base frame, sharing
        ``tip_offset_in_base`` with Piper. For a hanging tool (rx=180,
        ry=0) this is still numerically ``z - tool_offset_mm``. A body
        whose tool axis or Euler convention differs must override this.
        SafetyRail still refuses the move when the offset is set and no
        callable ``flange_to_tip`` is available at all.
        """

        def _axis(name: str, default: float | None = None) -> float:
            if isinstance(flange, Mapping) and name in flange:
                return float(flange[name])
            val = getattr(flange, name, None) if not isinstance(flange, Mapping) else None
            if val is not None:
                return float(val)
            if default is not None:
                return float(default)
            raise TypeError(f"flange pose is missing numeric {name}")

        raw = getattr(self.env, "tool_offset_mm", 0)
        length = float(raw or 0)
        x, y, z = _axis("x"), _axis("y"), _axis("z")
        # Missing tilt defaults to the historical hanging-tool pose so
        # bodies that only ship XYZ keep the old z-minus-offset numbers.
        rx = _axis("rx", 180.0)
        ry = _axis("ry", 0.0)
        try:
            rz = _axis("rz")
        except TypeError:
            try:
                rz = _axis("r")
            except TypeError:
                rz = 0.0
        offset = tip_offset_in_base(rx, ry, rz, length)
        return {"x": x + float(offset[0]), "y": y + float(offset[1]), "z": z + float(offset[2])}

    def invalidate_sensing_cache(self) -> None:
        """Forget the cached sensing — the standpoint it was measured from is gone.

        Called by the dispatch layer when an action's contract invalidates locations,
        so this cache and ``memory.locations`` empty together. A body that caches more
        base-frame geometry overrides this and clears that too; anything measured in a
        frame that travels WITH the robot (a held payload) must NOT be cleared here.
        """
        self._last_detection = None
        self._last_surface = None
        self.target_observation = None

    # ``home`` lives here rather than on a capability mixin because returning to a
    # safe posture is not an optional capability — every body owes one, and
    # ``BaseRobotEnv.home()`` is part of the base hardware contract. A mobile body
    # with no Cartesian arm needs it just as much as a 6-DoF one.
    @implements(HOME)
    def home(self) -> Mapping[str, Any] | None:
        """Home the body. Adapters with feedback can return a motion receipt."""
        defaults.home(self)
        return None

    @property
    def capabilities(self) -> frozenset[str]:
        """What this api offers: the capabilities of every action it implements, plus
        any ``capability`` attr declared across the MRO.

        Deriving from the implemented actions means a body cannot implement an action
        and forget to advertise its capability — the gate would then silently drop the
        tool. The ``capability`` attrs still contribute, because a *marker* capability
        (``vision.camera`` on a body that only streams frames, ``planning.reachability``)
        has no action of its own to be inferred from.
        """
        caps: set[str] = set()
        for cls in type(self).__mro__:
            cap = getattr(cls, "capability", None)
            if isinstance(cap, str):
                caps.add(cap)
            elif isinstance(cap, (set, frozenset, list, tuple)):
                caps.update(cap)
            for attr_value in cls.__dict__.values():
                meta = getattr(attr_value, "__tool_meta__", None)
                if meta is not None and meta.capability:
                    caps.add(meta.capability)
        # ``planning.reachability`` is derived on both sides and declared on neither: the Api
        # side is "does this body hold a judge", the Env side is "does it ship the model the
        # judge reads" (BaseRobotEnv.effective_capabilities). Only the intersection is true,
        # which is what stops a body claiming reach while shipping no URDF.
        if callable(getattr(self, "check_reachable", None)):
            caps.add("planning.reachability")
        return frozenset(caps)

    def describe(self) -> dict[str, Any]:
        """Short JSON-able summary; goes into the system prompt of the agent."""
        return {
            "name": getattr(self.env, "name", "robot"),
            "env_capabilities": sorted(self.env.capabilities),
            "api_capabilities": sorted(self.capabilities),
        }
