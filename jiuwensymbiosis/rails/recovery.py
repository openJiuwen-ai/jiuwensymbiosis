# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""RecoveryRail — payload-aware auto-home/release on tool failures.

If a motion tool raises (e.g. driver lost connection, IK failed), leaving
the arm mid-motion at an unknown pose is unsafe for the next call. The
rail attempts a `home()` and `deactivate_suction()` (best-effort, both
optional) to bring the robot to a known state before the LLM retries.

``RobotControlTool`` converts adapter exceptions into
``ToolOutput(success=False)`` instead of raising, so the rail also listens on
``after_tool_call``: a failure whose ``data["dispatched"]`` says the adapter
really ran gets the same recovery in skills mode and in the fast path. Loading
the tool's arguments/result through ``dict``, attribute and string shapes keeps
this working for loops that deliver plain dicts.

Notes:
- Only triggers for tools whose tags include "motion", "grasp", or
  "manipulation" (``MOVING_TAGS``), to avoid reacting to vision/diagnostic exceptions.
- Recovery actions themselves are NOT railed (they wrap the env directly,
  not the api), so a recovery failure is logged but does not crash the
  rail.
- Adapter-specific exceptions may set ``skip_recovery = True`` only when the
  raiser judged recovery unnecessary (typically a pre-dispatch rejection where
  nothing moved); those are surfaced to the caller without an automatic home
  move. A violation detected only after dispatch must declare ``False`` (which
  clears an inherited ``True``) so recovery still releases/homes.
- A motion failure while the adapter reports ``holding_payload=True`` keeps the
  end effector closed and attempts a payload-aware recovery home. It never
  drops the payload merely because endpoint settle was outside tolerance.
- If ``home`` itself fails, recovery does not retry the same failed home motion.

Two optional api hooks let a body join this without a bespoke rail, both looked
up by name so no adapter import is needed:

- ``release_effector()`` — release for bodies whose end effector is neither a
  suction cup nor a parallel gripper (dual-arm paddles, magnets, …). Tried after
  ``deactivate_suction`` / ``open_gripper``, before the env-level fallback.
- ``recovery_home()`` — the payload-aware retreat, preferred over ``home()``.
  A body whose plain ``home()`` would drop a held payload implements it.
"""

from __future__ import annotations

import logging
from typing import Any

from jiuwensymbiosis._cancel_context import bind_cancel_token, current_cancel_token
from jiuwensymbiosis.agent.abstractions import AgentRail
from jiuwensymbiosis.agent.observation import unwrap_tool_output
from jiuwensymbiosis.agent.trace import TraceEventSink
from jiuwensymbiosis.api.actions import MOVING_TAGS
from jiuwensymbiosis.errors import find_skip_recovery_exception
from jiuwensymbiosis.rails.tool_args import action_tags, coerce_tool_args
from jiuwensymbiosis.tools.dispatch import dispatch_for, recovery_allowed

logger = logging.getLogger(__name__)

# Set on the callback context once this rail has released/homed the robot, so a
# caller with its own fallback retreat (the fast runner) can tell the difference
# between "rail recovered" and "rail declined".
RECOVERY_PERFORMED_KEY = "jiuwensymbiosis.recovery_performed"
HOME_ACTIONS = frozenset({"home", "recovery_home"})


def _read_tool_result(result: Any) -> tuple[bool, Any]:
    """Read ``(success, data)`` from a tool result of any shape the loop delivers.

    ``AbilityManager`` hands ``after_tool_call`` a ``ToolOutput``, but other
    callers and tests also use plain dicts (``{"ok": False, ...}``) or strings.
    An unrecognised shape counts as success: recovery must fire only on a
    failure we can positively attribute, never on a guess.
    """
    output = unwrap_tool_output(result)
    if output is None:
        return True, None
    if isinstance(result, dict) and "ok" in result and "data" not in result:
        return result["ok"] is not False, result
    return output.success, output.data


def _stops_recovery(exc: Exception) -> bool:
    """Propagate a stop, including cancellation, through best-effort cleanup.

    A pre-dispatch refusal only applies to that command. It does not cancel
    recovery for an earlier motion.
    """
    marker = find_skip_recovery_exception(exc)
    return marker is not None and not getattr(marker, "pre_dispatch_only", False)


def read_holding_payload(session: Any) -> bool | None:
    """Read payload state as true / false / unavailable."""
    api = getattr(session, "api", None)
    env = getattr(session, "env", None)
    if env is None and api is not None:
        env = getattr(api, "env", None)
    if env is None:
        return None
    missing = object()
    try:
        value = getattr(env, "holding_payload", missing)
    except Exception as exc:  # noqa: BLE001 - recovery remains best-effort
        if _stops_recovery(exc):
            raise
        logger.warning("Recovery: could not read holding_payload: %s", exc)
        return None
    if value is missing or value is None:
        return None
    if isinstance(value, bool):
        return value
    logger.warning(
        "Recovery: ignoring non-boolean holding_payload=%r from %s",
        value,
        type(env).__name__,
    )
    return None


def _stop_unconfirmed(session: Any) -> bool:
    """Honor a latched stop fault even when fallback recovery bypasses the tool rail."""

    def read(owner: Any, field: str) -> Any:
        try:
            return getattr(owner, field, None)
        except Exception as exc:  # A disconnected adapter may guard access to its driver.
            logger.debug("Unavailable recovery attribute %s: %s", field, exc)
            return None

    env = read(session, "env")
    owners = (env, read(session, "driver"), read(env, "driver"), read(env, "low_level"))
    return any(read(owner, "_stop_unconfirmed") is True for owner in owners)


def recover_session(
    session: Any,
    *,
    release: bool,
    home: bool,
    log_prefix: str,
) -> tuple[bool, bool]:
    """Run best-effort release/home actions with cooperative cancellation."""
    api = session.api
    token = getattr(session, "cancel_token", None)
    if token is None:
        token = current_cancel_token()

    def blocked() -> bool:
        if _stop_unconfirmed(session):
            logger.warning("%s: stop unconfirmed, skipping remaining recovery", log_prefix)
            return True
        if token is None or not token.is_set():
            return False
        logger.warning("%s: run cancelled; skipping remaining recovery", log_prefix)
        return True

    released_ok = False
    if release:
        for stop_method in ("deactivate_suction", "open_gripper", "release_effector"):
            fn = getattr(api, stop_method, None)
            if not callable(fn):
                continue
            if blocked():
                return False, False
            try:
                with bind_cancel_token(token):
                    result = fn()
                if isinstance(result, dict) and result.get("stop_confirmation") == "unknown":
                    return False, False
                if isinstance(result, dict) and result.get("ok") is False:
                    raise RuntimeError(str(result.get("reason") or "returned ok=False"))
                released_ok = True
                logger.info("%s: %s succeeded", log_prefix, stop_method)
                break
            except Exception as exc:  # noqa: BLE001 - every recovery action is independent
                if _stops_recovery(exc):
                    raise
                logger.warning("%s: %s failed: %s", log_prefix, stop_method, exc)

        if not released_ok:
            env = getattr(session, "env", None)
            set_end_effector = getattr(env, "set_end_effector", None)
            if callable(set_end_effector):
                if blocked():
                    return False, False
                try:
                    with bind_cancel_token(token):
                        result = set_end_effector(False)
                    if isinstance(result, dict) and result.get("stop_confirmation") == "unknown":
                        return False, False
                    if isinstance(result, dict) and result.get("ok") is False:
                        raise RuntimeError(str(result.get("reason") or "returned ok=False"))
                    released_ok = True
                    logger.info("%s: env.set_end_effector(False) succeeded", log_prefix)
                except Exception as exc:  # noqa: BLE001 - home must still be attempted
                    if _stops_recovery(exc):
                        raise
                    logger.warning("%s: env release fallback failed: %s", log_prefix, exc)

    home_ok = False
    if home:
        home_fn = getattr(api, "recovery_home", None)
        if not callable(home_fn):
            home_fn = getattr(api, "home", None)
        if callable(home_fn):
            if blocked():
                return released_ok, False
            try:
                with bind_cancel_token(token):
                    result = home_fn()
                if isinstance(result, dict) and result.get("stop_confirmation") == "unknown":
                    return released_ok, False
                if isinstance(result, dict) and result.get("ok") is False:
                    raise RuntimeError(str(result.get("reason") or "returned ok=False"))
                home_ok = True
                logger.info("%s: home() succeeded", log_prefix)
            except Exception as exc:  # noqa: BLE001 - recovery must remain best-effort
                if _stops_recovery(exc):
                    raise
                logger.warning("%s: home() failed: %s", log_prefix, exc)
    return released_ok, home_ok


class RecoveryRail(AgentRail):
    """Attempt to return the robot to a safe state when a motion/grasp/manipulation tool errors."""

    def __init__(
        self,
        session: Any,
        *,
        also_release_grip: bool = True,
        watch_tags: set[str] | None = None,
        trace_sink: TraceEventSink | None = None,
    ) -> None:
        """Initialize the recovery rail."""
        super().__init__()
        self.session = session
        self.also_release_grip = also_release_grip
        self.watch_tags = frozenset(watch_tags) if watch_tags else MOVING_TAGS
        self.trace_sink = trace_sink

    async def on_tool_exception(self, ctx: Any) -> None:
        """Recover to a safe state after a motion/grasp tool exception."""
        # Some adapters raise a typed "not reached" error after rejecting a
        # compensation command.  The arm is already in its last validated safe
        # pose; blindly homing can be less safe (and destroys the useful current
        # pose).  Adapters opt out without making this generic rail import them.
        state = dispatch_for(ctx)
        if state is None or not state.needs_recovery:
            return
        exception = getattr(ctx, "exception", None)
        skip_exception = find_skip_recovery_exception(exception)
        if skip_exception is not None:
            logger.warning(
                "RecoveryRail: skipping recovery for wrapped %s: %s",
                type(skip_exception).__name__,
                skip_exception,
            )
            return
        await self._recover_after_failure(ctx)

    async def after_tool_call(self, ctx: Any) -> None:
        """Recover when the tool itself reports a failed dispatch.

        ``RobotControlTool`` converts adapter exceptions into
        ``ToolOutput(success=False)`` instead of raising, so no
        ``on_tool_exception`` event fires for a driver failure mid-move. Both the
        agent loop (skills mode) and the fast path's ability executor need this
        path or the arm is left at the failed pose.

        A completed adapter can still report a business failure. Require that
        result itself to confirm dispatch: a successful wrapper alone cannot
        distinguish an IK refusal from a failed move.
        """
        inputs = getattr(ctx, "inputs", None)
        result = getattr(inputs, "tool_result", None)
        success, data = _read_tool_result(result)
        if not isinstance(data, dict):
            return
        if success:
            failure = data.get("result", data)
            if not isinstance(failure, dict) or failure.get("ok") is not False:
                return
        else:
            failure = data
        if not recovery_allowed(failure, data):
            return
        await self._recover_after_failure(ctx)

    async def _recover_after_failure(self, ctx: Any) -> None:
        """Release/home for the watched action a failure was attached to.

        A cancelled run never recovers: the caller thread already returned
        ``RunCancelled`` and the user asked the robot to stop. The abandoned
        helper thread of ``cancellable_call`` may still surface a driver error,
        and the tool turns adapter errors into ``ToolOutput(success=False)``;
        neither failure is ``RunCancelled``, so both need this gate.
        """
        token = getattr(self.session, "cancel_token", None)
        if token is not None and token.is_set():
            logger.warning("RecoveryRail: run cancelled; skipping recovery")
            return
        inputs = getattr(ctx, "inputs", None)
        if _stop_unconfirmed(self.session):
            logger.warning("RecoveryRail: stop_confirmation is unknown; keeping session locked without auto-recovery")
            sink = self.trace_sink
            if sink is not None:
                try:
                    sink.record_rail_event(
                        rail_name="RecoveryRail",
                        kind="locked_unknown_stop",
                        detail={"tool_name": getattr(inputs, "tool_name", "") or ""},
                        success=False,
                    )
                except (AttributeError, TypeError, ValueError) as exc:
                    logger.warning("RecoveryRail: could not record stop fault: %s", exc)
            return
        tool_name = getattr(inputs, "tool_name", "") or ""
        tool_args = getattr(inputs, "tool_args", None)
        if not self._is_watched(tool_name, tool_args=tool_args):
            return
        effective_name = self._effective_tool_name(tool_name, tool_args=tool_args)
        effective_tags = action_tags(self.session, effective_name)
        holding_payload = read_holding_payload(self.session)
        if token is not None and token.is_set():
            logger.warning("RecoveryRail: run cancelled; skipping recovery")
            return
        preserve_payload = holding_payload is True and "motion" in effective_tags
        if preserve_payload:
            logger.warning(
                "RecoveryRail: preserving held payload after motion failure; "
                "attempting recovery home without opening the end effector"
            )
        skip_home = effective_name in HOME_ACTIONS
        if skip_home:
            logger.warning("RecoveryRail: not retrying home after %s failed", effective_name)
        state = dispatch_for(ctx)
        if state is not None:
            if state.recovered:
                return
            state.recovered = True
        elif ctx.extra.get(RECOVERY_PERFORMED_KEY):
            return
        # Claim recovery before invoking the driver or notifying observers.
        ctx.extra[RECOVERY_PERFORMED_KEY] = True
        released_ok, home_ok = recover_session(
            self.session,
            # A false-negative contact inference can report False while a thin
            # or compliant object is still between the fingers. Release unless
            # a payload is positively confirmed and intentionally preserved.
            release=self.also_release_grip and not preserve_payload,
            home=not skip_home,
            log_prefix="RecoveryRail",
        )
        self._notify_recover(
            tool_name,
            home_ok=home_ok,
            released_ok=released_ok,
            holding_payload=holding_payload,
            payload_preserved=preserve_payload,
        )

    def _notify_recover(
        self,
        tool_name: str,
        *,
        home_ok: bool,
        released_ok: bool,
        holding_payload: bool | None,
        payload_preserved: bool,
    ) -> None:
        sink = self.trace_sink
        if sink is None:
            return
        try:
            sink.record_rail_event(
                rail_name="RecoveryRail",
                kind="recover",
                detail={
                    "tool_name": tool_name,
                    "home_ok": home_ok,
                    "released_ok": released_ok,
                    "holding_payload": holding_payload,
                    "payload_preserved": payload_preserved,
                },
                success=home_ok,
            )
        except (AttributeError, TypeError, ValueError):
            # tracing must never break recovery
            pass

    def _is_watched(self, tool_name: str, *, tool_args: Any = None) -> bool:
        """Check whether the given tool triggers recovery.

        When ``RobotControlTool`` is used, ``tool_name`` is ``"robot_control"``
        and the actual action lives in ``tool_args["action"]``.  We unwrap this
        so that motion / grasp / manipulation actions dispatched through the single
        entry point still trigger recovery.
        """
        effective_name = self._effective_tool_name(tool_name, tool_args=tool_args)
        return not self.watch_tags.isdisjoint(action_tags(self.session, effective_name))

    @staticmethod
    def _effective_tool_name(tool_name: str, *, tool_args: Any = None) -> str:
        """Return the adapter action name, unwrapping ``robot_control``.

        ``tool_args`` arrives as a JSON string at ``on_tool_exception`` time (the
        dict only exists inside the tool's ``invoke``), so it is coerced through
        the shared rail helper first — otherwise every ``robot_control`` failure
        looks unrouted and recovery never matches the real action.
        """
        if tool_name != "robot_control":
            return tool_name
        args = coerce_tool_args(tool_args)
        action = args.get("action", "")
        return str(action) if action else tool_name
