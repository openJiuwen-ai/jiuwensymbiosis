# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Fakes for the live-mode tests: a speed-limited arm and a scripted decision server.

The existing ``MockArmEnv`` moves instantly; pausing and diverting need an arm that is
still on its way when the plan changes, so this one advances toward its latest command at
a fixed speed in wall-clock time.
"""

from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

HOME = (250.0, 0.0, 250.0)
# Grasp / place TIP positions per object name (what an adapter's locate_inventory reports).
GEOMETRY = {
    "banana": ((330.0, 60.0, 40.0), (330.0, 60.0, 115.0)),
    "strawberry": ((330.0, -40.0, 40.0), (330.0, -40.0, 115.0)),
    "tape": ((420.0, 0.0, 40.0), (420.0, 0.0, 115.0)),
    "box": ((360.0, -150.0, 28.0), (360.0, -150.0, 190.0)),
}


class SimArm:
    """Moves toward the latest commanded TIP position at ``speed`` mm/s, and its tilt/yaw at ``turn_speed`` deg/s."""

    def __init__(self, speed: float = 2500.0, reach_z: float | None = None, turn_speed: float = 36000.0) -> None:
        self.speed = speed
        self.turn_speed = turn_speed
        self.reach_z = reach_z  # like Piper's firmware: a higher target is silently ignored
        self.pos = list(HOME)
        self.goal = list(HOME)
        self.orient = [30.0, 180.0]  # ry, rz: the observation pose's
        self.orient_goal = list(self.orient)
        self._t = time.monotonic()
        self._lock = threading.Lock()
        self.commands: list[tuple[float, tuple[float, float, float]]] = []
        self.trace: list[tuple[float, tuple[float, float, float]]] = []

    def _advance(self) -> None:
        now = time.monotonic()
        dt, self._t = now - self._t, now
        step = self.speed * dt
        d = [g - p for g, p in zip(self.goal, self.pos, strict=True)]
        n = math.sqrt(sum(v * v for v in d))
        self.pos = list(self.goal) if n <= step else [p + v / n * step for p, v in zip(self.pos, d, strict=True)]
        turn = self.turn_speed * dt
        for i, (g, o) in enumerate(zip(self.orient_goal, self.orient, strict=True)):
            delta = (g - o + 180.0) % 360.0 - 180.0
            self.orient[i] = g if abs(delta) <= turn else o + math.copysign(turn, delta)
        self.trace.append((now, (self.pos[0], self.pos[1], self.pos[2])))

    def pose(self) -> dict[str, float]:
        with self._lock:
            self._advance()
            x, y, z = self.pos
            ry, rz = self.orient
        return {"x": x, "y": y, "z": z, "rx": 180.0, "ry": ry, "rz": rz}

    def command(self, pose: dict[str, Any]) -> None:
        with self._lock:
            self._advance()
            self.commands.append((time.monotonic(), (float(pose["x"]), float(pose["y"]), float(pose["z"]))))
            if self.reach_z is not None and float(pose["z"]) > self.reach_z:
                return
            self.goal = [float(pose["x"]), float(pose["y"]), float(pose["z"])]
            self.orient_goal = [float(pose.get("ry", self.orient_goal[0])), float(pose.get("rz", self.orient_goal[1]))]

    def teleport_home(self) -> None:
        with self._lock:
            self.pos, self.goal = list(HOME), list(HOME)
            self.orient, self.orient_goal = [30.0, 180.0], [30.0, 180.0]


class SimApi:
    """The body side of the live mode: public actions plus the required ``locate_inventory`` hook."""

    def __init__(self, arm: SimArm, env: Any) -> None:
        self.arm = arm
        self.env = env
        self.events: list[tuple[str, tuple[float, ...]]] = []
        self.grasp_ok: bool | None = True  # what ``is_grasp_confirmed`` reports
        self.open_delay_s = 0.0

    def get_pose(self) -> dict[str, float]:
        return self.arm.pose()

    def servo_to_tip(self, pose: dict[str, Any]) -> None:
        self.arm.command(pose)

    def get_home_pose(self) -> dict[str, float]:
        x, y, z = HOME
        return {"x": x, "y": y, "z": z, "rx": 180.0, "ry": 30.0, "rz": 180.0}

    def _here(self) -> tuple[float, ...]:
        return tuple(round(v) for v in self.arm.pos)

    def open_gripper(self) -> dict:
        time.sleep(self.open_delay_s)  # a real gripper blocks for its settle time
        self.events.append(("open", self._here()))
        return {"ok": True}

    def close_gripper(self) -> dict:
        self.events.append(("close", self._here()))
        return {"ok": True}

    def is_grasp_confirmed(self, result: Any) -> bool | None:
        return self.grasp_ok

    def home(self) -> dict:
        self.events.append(("home", self._here()))
        self.arm.teleport_home()
        return {"ok": True}

    def locate_inventory(self, describe: Any) -> list[dict]:
        return [
            {
                "ok": True,
                "id": h["id"],
                "name": h["name"],
                "color": h["color"],
                "image_position": h["position"],
                "box": list(h["box"]),
                "grasp_position": list(GEOMETRY[h["name"]][0]),
                "place_position": list(GEOMETRY[h["name"]][1]),
                "source": "detector",
            }
            for h in describe(np.zeros((480, 640, 3), dtype=np.uint8))
        ]


def make_session(*, z_min_safe: float = 0.0, speed: float = 2500.0, reach_z: float | None = None) -> SimpleNamespace:
    arm = SimArm(speed, reach_z)
    env = SimpleNamespace(
        name="sim",
        capabilities=frozenset({"motion.servo", "motion.cartesian", "grasp.parallel", "vision.camera"}),
        z_min_safe=z_min_safe,
        workspace_bounds=None,
        joint_limits=None,
        holding_payload=False,
    )
    api = SimApi(arm, env)
    return SimpleNamespace(env=env, api=api, arm=arm, cancel_token=None)


class FakeJev:
    """Scripted decision server: answers keyed by the user's message."""

    def __init__(
        self,
        ops: dict[str, str],
        firsts: dict[str, tuple[str, dict[str, float]]] | None = None,
        destination: str = "o4",
        same: dict[str, tuple[str, dict[str, float]]] | None = None,
    ) -> None:
        self.ops, self.firsts, self.destination = ops, firsts or {}, destination
        self.same = same or {}  # "which object of the new look is that earlier one?" per earlier description
        self.asked: list[tuple[str, str, dict[str, str]]] = []  # every choice: state, instructions, criteria

    def choice(self, state: str, instructions: str, criteria: dict[str, str]) -> tuple[str, dict[str, float]]:
        self.asked.append((state, instructions, dict(criteria)))
        if instructions == "What does the user's message do?":
            return self.ops[state.split("The user says: ", 1)[1]], {}
        if "containers would" in instructions:
            return self.destination, {}
        if instructions.startswith("Which object on the table now is that same "):
            earlier = instructions.removeprefix("Which object on the table now is that same ").rstrip("?")
            return self.same.get(earlier, ("none", {"none": 0.95}))
        return self.firsts[state.rsplit("The user says: ", 1)[1]]

    def noul(self, state: str, instructions: str) -> float:
        return 0.0


def wait_until(predicate: Any, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()
