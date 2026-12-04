"""Shared lease and result ownership for native policy actions and upstream relative navigation."""

from __future__ import annotations

from typing import Any, cast

from ..common.base_motion import validate_move
from ..common.policy_actions import validate_action
from ..common.protocol import base_motion_binding, motion_lease_live


class InvalidPolicyRequest(ValueError):
    """A malformed action payload rejected before the controller starts."""


def validate_policy_payload(request: dict) -> dict:
    """Validate navigation deltas or return the normalized native action parameters."""
    kind = request.get("kind", "navigate")
    try:
        if kind == "navigate":
            validate_move(request["dx"], request["dy"], request["dyaw"])
            return {}
        values = request.get("params", {})
        if kind == "set_gripper" and "params" not in request:
            values = {k: request[k] for k in ("side", "closed") if k in request}
        return validate_action(kind, values)
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidPolicyRequest(str(exc)) from exc


class PolicyMotion:
    def __init__(self, robot: Any, base: Any) -> None:
        self.robot, self.base = robot, base
        self.task: dict | None = None
        self._result: dict = {}
        self._navigation = False

    @property
    def result(self) -> dict:
        return cast(dict, self.base.result) if self._navigation else self._result

    @property
    def active(self) -> bool:
        return self.task is not None or bool(self.base.active)

    def accept_request(self, request: dict | None, *, scene_id: str, revision: int, now: float, step: int) -> None:
        if request is None:
            if self.active:
                self.cancel("cancelled_or_lease_expired")
            return
        request_scene: str | None = None
        request_revision: int | None = None
        try:
            request_scene, request_revision = base_motion_binding(request)
        except ValueError:
            pass
        request_id = request.get("id")
        valid_id = isinstance(request_id, str) and bool(request_id)
        bound = request_scene == scene_id and request_revision == revision and valid_id
        live = bound and motion_lease_live(request, now=now)
        same = valid_id and request_id == self.result.get("id")
        if self.active:
            if not live or not same:
                self.cancel("cancelled_or_lease_expired")
        elif bound and not same:
            if live:
                try:
                    self.start(request, step)
                except InvalidPolicyRequest:
                    reason = "invalid_request"
                else:
                    return
            else:
                reason = "cancelled_or_lease_expired"
            self._navigation = False
            self._result = {
                "id": request_id,
                "status": "completed",
                "ok": False,
                "reason": reason,
                "settled": False,
                "end_step": step,
            }

    def start(self, request: dict, step: int) -> None:
        raise NotImplementedError

    def cancel(self, reason: str = "cancelled") -> None:
        raise NotImplementedError
