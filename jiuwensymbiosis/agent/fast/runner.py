# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Execute a validated fastagent plan without a per-step LLM call.

The runner handles:

  * how to call any ``@implements`` action by name (the same ``_build_action_index``
    the agent's ``robot_control`` uses), so whatever a robot/skill exposes runs;
  * how to evaluate a step's symbolic params against a variable environment
    (config constants + detection bindings) via ``sequence.resolve_params``;
  * ``track_detect``: the legacy eye-in-hand relative tracker, which falls back
    to a home pre-scan when the wrist camera is occluded;
  * ``track_grasp``: the eye-to-hand absolute two-stage approach/descend tracker.

The planner supplies the steps for both skill and action composition.
"""

from __future__ import annotations

import inspect
import logging
import math
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled, cancellable_call, sleep_cancellable
from jiuwensymbiosis.agent.execution_config import TrackingConfig as TrackingConfig
from jiuwensymbiosis.agent.fast.realtime.binding import ServoBinding
from jiuwensymbiosis.agent.fast.realtime.mask_tracking import MaskTargetFilter
from jiuwensymbiosis.agent.fast.realtime.servo import ServoConfig, ServoController, ServoResult
from jiuwensymbiosis.agent.fast.realtime.tracking import BackgroundTracker
from jiuwensymbiosis.agent.fast.sequence import (
    TRACK_DETECT,
    TRACK_GRASP,
    ActionStep,
    LoopStep,
    normalize_detection,
    referenced_binding_names,
    resolve_params,
)
from jiuwensymbiosis.api.decorators import ToolMeta
from jiuwensymbiosis.api.memory import ExecutionMemory
from jiuwensymbiosis.api.receipt_log import complete_call, confirm_call, invalidate_call, record_call, reserve_call
from jiuwensymbiosis.api.state import contradicted_requirements
from jiuwensymbiosis.api.world_state import WorldState, current_tokens
from jiuwensymbiosis.errors import (
    GRASP_UNCONFIRMED,
    DetectionError,
    GraspNotConfirmedError,
    InferenceServiceError,
    JiuwenSymbiosisError,
    error_code,
    find_skip_recovery_exception,
    is_inference_service_failure,
)
from jiuwensymbiosis.rails.recovery import HOME_ACTIONS, read_holding_payload, recover_session
from jiuwensymbiosis.tools.dispatch import invalidate_action, recovery_allowed
from jiuwensymbiosis.tools.robot_control_tool import (
    _build_action_index,
    action_scope,
    read_grasp_confirmation,
    record_action,
)

logger = logging.getLogger(__name__)

Pose = dict[str, float]

# Ops that toggle the "holding something / wrist camera occluded" state. Generic
# eye-in-hand heuristic: once the end effector grips, a wrist camera is likely
# blocked, so detection should read the home pre-scan rather than track live.
_GRIP_CLOSE_OPS = frozenset({"close_gripper", "activate_suction"})
_GRIP_OPEN_OPS = frozenset({"open_gripper", "deactivate_suction"})
# Internal safety policy: tracking never drives from an image older than this.
# Independent of user-facing timeout tuning so it cannot be widened by accident.
_MAX_TRACKING_IMAGE_AGE_S = 8.0


def _grasp_alignment_error_mm(cur: Mapping[str, Any], detection: Mapping[str, Any]) -> float:
    """Return absolute tip-to-grasp error in base-frame XYZ millimetres."""
    _validate_grasp_detection(detection)
    try:
        dx = float(cur["x"]) - float(detection["x"])
        dy = float(cur["y"]) - float(detection["y"])
        dz = float(cur["z"]) - float(detection["grasp_z"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("track_grasp alignment requires numeric tip x/y/z") from exc
    if not all(math.isfinite(value) for value in (dx, dy, dz)):
        raise ValueError("track_grasp alignment error must be finite")
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _validate_grasp_detection(gi: Mapping[str, Any]) -> None:
    """Validate raw detection fields required by absolute grasp servoing."""
    position = gi.get("position")
    if not isinstance(position, (list, tuple)) or len(position) < 2:
        raise ValueError("absolute grasp detection requires position[x,y]")
    try:
        values = (float(position[0]), float(position[1]), float(gi["grasp_z"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("absolute grasp detection requires numeric position and grasp_z") from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError("absolute grasp detection position/grasp_z must be finite")


@dataclass
class _TrackingMotion:
    """Evidence for one tracking attempt, across approach, descent and re-alignment."""

    dispatched: bool = False

    def send(self, binding: ServoBinding, pose: Pose) -> Any:
        # Keep evidence even if a later tick fails before the controller returns.
        sent = binding.servo_to(pose)
        if sent is not False:
            self.dispatched = True
        return sent


def _run_servo_phase(
    motion: _TrackingMotion,
    binding: ServoBinding,
    target_provider: Callable[[], Pose | None],
    *,
    config: ServoConfig,
    phase: str,
    target_is_live: Callable[[], bool],
    cancel_token: CancelToken | None = None,
) -> ServoResult:
    """Run one servo phase with the adapter's shared control policy.

    ``cancel_token`` (GUI-only) is polled once per control tick via
    ``should_continue``; a set token ends the loop within one tick and is turned
    into a clean ``RunCancelled`` here. We key the cancel on ``raise_if_set()``,
    NOT on ``result.reason == "stopped"`` — the latter also means a servo_to
    hardware failure, which must still fall through to the normal failed-step
    path (token stays unset there).
    """
    result = ServoController(
        binding.read_pose,
        lambda pose: motion.send(binding, pose),
        target_provider,
        config=config,
        on_tick=binding.make_tick_logger(phase),
        target_is_live=target_is_live,
        slew_from_last_command=binding.slew_from_last_command,
        reached_angular_keys=binding.reached_angular_keys,
        should_continue=(None if cancel_token is None else lambda: not cancel_token.is_set()),
    ).run()
    motion.dispatched |= result.dispatched
    if cancel_token is not None:
        cancel_token.raise_if_set()
    return result


@contextmanager
def _local_call(op: str, params: dict[str, Any], *, motion: _TrackingMotion | None = None) -> Iterator[int | None]:
    """Give each runner-owned call an identity, including failed and cancelled attempts."""
    call_id = reserve_call(op)
    try:
        yield call_id
    except Exception as exc:
        record_call(
            call_id,
            op,
            params,
            None,
            status="cancelled" if isinstance(exc, RunCancelled) else "raised",
            reason=type(exc).__name__,
            dispatched=True if motion and motion.dispatched else None,
        )
        raise
    finally:
        complete_call(call_id)


def _detect_once(
    api: Any, object_name: str, *, require_grasp: bool = False, call_id: int | None = None
) -> dict[str, Any] | None:
    """One detection → normalized binding dict, or ``None`` if not detected."""
    try:
        gi = api.get_grasp_info_simple(object_name)
    except (RunCancelled, InferenceServiceError):
        raise
    except Exception as exc:  # noqa: BLE001 - detection may raise; treat as miss
        if call_id is not None:
            record_call(
                call_id,
                "get_grasp_info_simple",
                {"object_name": object_name},
                None,
                status="raised",
                reason=type(exc).__name__,
            )
        logger.debug("[runner] detection raised for %r: %s", object_name, exc)
        return None
    if call_id is not None and (not isinstance(gi, dict) or not gi.get("ok")):
        record_call(call_id, "get_grasp_info_simple", {"object_name": object_name}, gi)
    _raise_detection_service_failure(gi)
    if not isinstance(gi, dict) or not gi.get("ok"):
        return None
    if require_grasp:
        try:
            _validate_grasp_detection(gi)
        except ValueError as exc:
            logger.warning("[runner] absolute grasp detection invalid for %r: %s", object_name, exc)
            return None
    return normalize_detection(gi)


def _detect_mask_tracking_once(
    provider: Callable[[str], dict[str, Any]],
    object_name: str,
    target_filter: MaskTargetFilter,
) -> dict[str, Any] | None:
    """One private adapter sample through the fixed-camera mask filter."""
    try:
        gi = provider(object_name)
    except (RunCancelled, InferenceServiceError):
        raise
    except Exception as exc:  # noqa: BLE001 - detection may raise; treat as miss
        logger.debug("[runner] mask tracking detection raised for %r: %s", object_name, exc)
        return target_filter.miss(type(exc).__name__)
    _raise_detection_service_failure(gi)
    if not isinstance(gi, dict) or not gi.get("ok"):
        reason = gi.get("reason", "not_detected") if isinstance(gi, dict) else "invalid_result"
        return target_filter.miss(str(reason))
    try:
        sample = normalize_detection(gi)
    except (TypeError, ValueError, IndexError) as exc:
        # Let the filter inspect the mask first.  A partial mask can establish
        # occlusion even when its newly projected geometry is unusable.
        logger.debug("[runner] mask tracking geometry invalid for %r: %s", object_name, exc)
        sample = dict(gi)
    return target_filter.update(sample)


def _raise_detection_service_failure(result: Any) -> None:
    if is_inference_service_failure(result):
        raise InferenceServiceError(
            "Detection service failed", service="vision", code=result.get("error_code") or "inference_unavailable"
        )


def _prescan(session: Any, steps: list[ActionStep | LoopStep]) -> dict[str, dict[str, Any]]:
    """At the home pose, detect every tracking target once and cache it.

    Eye-in-hand: a target grasped later occludes the wrist camera, so its
    position must be read now. Best-effort — a target not seen at home is simply
    absent (the live track will try again). Task-agnostic: just caches whatever
    objects the sequence names. Only ``track_detect`` reads this cache: the
    eye-to-hand ``track_grasp`` drives from absolute base-frame coordinates
    each tick and never consults a home-pose snapshot, so it is excluded here.

    These calls go straight to the api rather than through the executor, so they
    record into ``ExecutionMemory`` here: they home the body and sense positions like
    any other step, and a sensing the memory never hears about leaves it looking empty
    to ``_location_drift``, which reads emptiness as "everything was invalidated".
    Deliberately NOT recorded: the same detection run from a ``BackgroundTracker`` tick
    (``track_detect`` / ``track_grasp``), which fires at ``detect_hz`` — that is a
    control loop sampling, not a step the plan took, and folding it in would churn the
    memory at servo rate.
    """
    api = session.api
    names: list[str] = []
    for s in steps:
        if isinstance(s, ActionStep) and s.op == TRACK_DETECT:
            n = s.params.get("object_name")
            if isinstance(n, str) and n and n not in names:
                names.append(n)
    cache: dict[str, dict[str, Any]] = {}
    if not names:
        return cache
    token = getattr(session, "cancel_token", None)
    if token is not None:
        token.raise_if_set()
    try:
        # Through action_scope like any dispatch: a home that fails mid-motion may
        # already have moved the body, so the failure must invalidate too.
        with _local_call("home", {}) as call_id:
            with action_scope(api, api.home, {}):
                invalidate_action(call_id, "home", {})
                home_result = api.home()
            record_action(api, api.home, {}, home_result, call_id=call_id, action="home")
    except RunCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - pre-scan home() is best-effort
        logger.warning("[runner] pre-scan: home() failed: %s", exc)
    for n in names:
        if token is not None:
            token.raise_if_set()
        params = {"object_name": n}
        with _local_call("get_grasp_info_simple", params) as call_id:
            det = _detect_once(api, n, call_id=call_id)
            if det is not None:
                cache[n] = det
                record_action(
                    api, api.get_grasp_info_simple, params, det, call_id=call_id, action="get_grasp_info_simple"
                )
                logger.debug("[runner] pre-scan cached %r at home: pos=%s", n, det.get("position"))
            else:
                logger.warning("[runner] pre-scan: %r not detected at home (will retry live)", n)
    return cache


def _track_miss_error(session: Any, object_name: str) -> DetectionError:
    """Build the error for a track op that never saw its target.

    ``track_grasp`` / ``track_detect`` collapse "camera delivered no frame" and
    "object genuinely absent" into a ``None`` return, which would otherwise always
    read as a plain "not detected" — and mis-advise the user to check object
    placement/lighting when the real cause is a dead camera. Probe one detection so
    a no-frame condition surfaces as ``no_camera`` (the same reason the
    ``get_grasp_info`` path already reports), which the diagnostics table maps to
    the camera card.
    """
    reason = "no_detection"
    try:
        gi = session.api.get_grasp_info_simple(object_name)
        if isinstance(gi, dict) and gi.get("reason") == "no_camera":
            reason = "no_camera"
    except Exception as exc:  # best-effort probe; fall back to the generic reason
        logger.debug("[runner] track-miss probe raised for %r: %s", object_name, exc)
    if reason == "no_camera":
        return DetectionError(
            f"target {object_name!r} not detected (reason=no_camera): camera delivered no frame",
            code="no_camera",
        )
    return DetectionError(f"target {object_name!r} not detected", code=reason)


def _track_detect(
    session: Any,
    object_name: str,
    cfg: TrackingConfig,
    cache: Mapping[str, dict[str, Any]],
    *,
    occluded: bool,
    motion: _TrackingMotion,
) -> dict[str, Any] | None:
    """Real-time-track ``object_name`` until it settles; return its normalized
    detection binding (full field set), or the home pre-scan when occluded /
    never seen.

    When ``occluded`` (gripper holding something → wrist camera blocked), skip
    the live loop and use the cache directly. Otherwise the tip mirrors the
    object's XY displacement at the observe height so it stays framed while it
    moves; the loop settles when the object stops and the tip has caught up.
    """
    if occluded:
        cached = cache.get(object_name)
        if cached is not None:
            logger.info("[runner] track_detect %r: using home pre-scan (occluded)", object_name)
            return dict(cached)
        logger.warning("[runner] track_detect %r: occluded and not cached; trying live anyway", object_name)

    binding = ServoBinding(session)
    pose0 = binding.read_pose()
    # Use the readback's yaw key so slew limiting and reached checks compare
    # the same channel. Mixing target r with live rz loses the locked yaw.
    yaw_key = "rz" if "rz" in pose0 else "r"
    r0 = float(pose0.get(yaw_key, 0.0))
    obs_x, obs_y, obs_z = float(pose0["x"]), float(pose0["y"]), float(pose0["z"])

    api = session.api
    token = getattr(session, "cancel_token", None)
    tracker = BackgroundTracker(
        lambda: _detect_once(api, object_name),
        max_hz=cfg.detect_hz,
        staleness_s=_MAX_TRACKING_IMAGE_AGE_S,
        name=object_name,
        cancel_token=token,
    )
    tracker.start()
    failed = False
    try:
        if not tracker.wait_first(cfg.first_target_timeout_s, cancel_token=token):
            cached = cache.get(object_name)
            if cached is not None:
                logger.info("[runner] track_detect %r: live miss → home pre-scan", object_name)
                return dict(cached)
            return None
        first = tracker.latest_target()
        if first is None:
            raise RuntimeError("track_detect first detection was already stale")
        obj0x, obj0y = float(first["x"]), float(first["y"])

        def target_is_live() -> bool:
            return tracker.target_is_live(
                no_update_grace_s=cfg.servo.lost_target_grace_s,
                max_image_age_s=_MAX_TRACKING_IMAGE_AGE_S,
            )

        def track_target() -> Pose | None:
            latest = tracker.latest_target()
            if latest is None:
                return None
            return {
                "x": obs_x + (float(latest["x"]) - obj0x),
                "y": obs_y + (float(latest["y"]) - obj0y),
                "z": obs_z,
                yaw_key: r0,
            }

        res = _run_servo_phase(
            motion,
            binding,
            track_target,
            config=cfg.servo,
            phase="track_detect",
            target_is_live=target_is_live,
            cancel_token=token,
        )
        logger.info(
            "[runner] track_detect %r: %s in %d ticks / %.2fs%s",
            object_name,
            res.reason,
            res.ticks,
            res.elapsed_s,
            f" error={res.error}" if res.error else "",
        )
        if not res.ok:
            raise _servo_failure("track_detect", res, prior_motion=motion.dispatched)
        latest = tracker.latest_target()
        return dict(latest) if latest is not None else None
    except BaseException:
        # Keep the action's failure or interruption as the primary cause.
        failed = True
        raise
    finally:
        tracker.stop()
        if not failed:
            tracker.raise_if_failed()


def _track_grasp(
    session: Any,
    object_name: str,
    approach_mm: float,
    cfg: TrackingConfig,
    motion: _TrackingMotion,
) -> dict[str, Any] | None:
    """Eye-to-hand absolute approach + descend servo for a visual pick.

    A single live tracker feeds two sequential controllers.  Unlike the legacy
    ``track_detect`` operation, each target is an absolute base-frame pose from
    the latest ``get_grasp_info_simple`` result; no observation-pose-relative
    displacement is used.
    """
    binding = ServoBinding(session)
    pose0 = binding.read_pose()
    # Lock the entry yaw across approach, descend, and re-align. A future
    # non-top grasp must supply an explicit desired orientation instead of
    # adopting any actual-pose drift between phases.
    rz0 = float(pose0.get("rz", pose0.get("r", 0.0)))
    api = session.api
    token = getattr(session, "cancel_token", None)
    tracking_provider = getattr(api, "get_grasp_tracking_sample", None)
    mask_filter: MaskTargetFilter | None = None
    if callable(tracking_provider) and cfg.mask_tracking.enabled:
        mask_filter = MaskTargetFilter(cfg.mask_tracking, name=object_name)

        def detect_fn() -> dict[str, Any] | None:
            if mask_filter is None:  # closure over the enabled-gated branch above
                return None
            return _detect_mask_tracking_once(tracking_provider, object_name, mask_filter)

        logger.info("[runner] track_grasp %r: fixed-camera mask filtering enabled", object_name)
    else:

        def detect_fn() -> dict[str, Any] | None:
            return _detect_once(api, object_name, require_grasp=True)

    tracker = BackgroundTracker(
        detect_fn,
        max_hz=cfg.detect_hz,
        staleness_s=_MAX_TRACKING_IMAGE_AGE_S,
        name=f"grasp-{object_name}",
        cancel_token=token,
    )
    tracker.start()
    failed = False
    try:
        if not tracker.wait_first(cfg.first_target_timeout_s, cancel_token=token):
            return None

        def target_is_live() -> bool:
            return tracker.target_is_live(
                no_update_grace_s=cfg.servo.lost_target_grace_s,
                max_image_age_s=_MAX_TRACKING_IMAGE_AGE_S,
            )

        def approach_target() -> Pose | None:
            latest = tracker.latest_target()
            if latest is None:
                return None
            return {
                "x": float(latest["x"]),
                "y": float(latest["y"]),
                "z": float(latest["grasp_z"]) + float(approach_mm),
                "rz": rz0,
            }

        def descend_target() -> Pose | None:
            latest = tracker.latest_target()
            if latest is None:
                return None
            return {
                "x": float(latest["x"]),
                "y": float(latest["y"]),
                "z": float(latest["grasp_z"]),
                "rz": rz0,
            }

        approach = _run_servo_phase(
            motion,
            binding,
            approach_target,
            config=cfg.servo,
            phase="track_grasp.approach",
            target_is_live=target_is_live,
            cancel_token=token,
        )
        logger.info(
            "[runner] track_grasp %r approach: %s in %d ticks / %.2fs (detections=%d)%s",
            object_name,
            approach.reason,
            approach.ticks,
            approach.elapsed_s,
            tracker.detections,
            f" error={approach.error}" if approach.error else "",
        )
        if not approach.ok:
            raise _servo_failure("track_grasp approach", approach, prior_motion=motion.dispatched)
        descend = _run_servo_phase(
            motion,
            binding,
            descend_target,
            config=cfg.servo,
            phase="track_grasp.descend",
            target_is_live=target_is_live,
            cancel_token=token,
        )
        logger.info(
            "[runner] track_grasp %r descend: %s in %d ticks / %.2fs (detections=%d)%s",
            object_name,
            descend.reason,
            descend.ticks,
            descend.elapsed_s,
            tracker.detections,
            f" error={descend.error}" if descend.error else "",
        )
        if not descend.ok:
            raise _servo_failure("track_grasp descend", descend, prior_motion=motion.dispatched)

        # Require a detection whose IMAGE was grabbed after descend finished:
        # capture time (not inference completion) so a frame grabbed mid-descend
        # whose inference finishes late is not mistaken for a post-descend frame.
        descend_finished_t = time.monotonic()
        final = _wait_post_descend_target(
            tracker,
            descend_finished_t,
            timeout_s=cfg.first_target_timeout_s,
            cancel_token=token,
        )
        if final is None:
            raise RuntimeError("track_grasp descend reached but no fresh post-descend detection arrived")
        latest, _capture_t = final
        _validate_grasp_detection(latest)

        # Re-align if the post-descend target jumped beyond reach tolerance.
        for _ in range(max(0, cfg.max_re_align_iters)):
            cur = binding.read_pose()
            err = _grasp_alignment_error_mm(cur, latest)
            if err <= cfg.servo.pos_tol_mm * 1.5:
                break
            logger.info(
                "[runner] track_grasp %r post-descend target moved %.1f mm; re-aligning",
                object_name,
                err,
            )
            re_descend = _run_servo_phase(
                motion,
                binding,
                descend_target,
                config=cfg.servo,
                phase="track_grasp.re_descend",
                target_is_live=target_is_live,
                cancel_token=token,
            )
            if not re_descend.ok:
                raise _servo_failure("track_grasp post-descend re-align", re_descend, prior_motion=motion.dispatched)
            descend_finished_t = time.monotonic()
            final = _wait_post_descend_target(
                tracker,
                descend_finished_t,
                timeout_s=cfg.first_target_timeout_s,
                cancel_token=token,
            )
            if final is None:
                raise RuntimeError("track_grasp re-align reached but no fresh detection arrived")
            latest, _capture_t = final
            _validate_grasp_detection(latest)
        else:
            # Loop exhausted without break: tip still off the final target.
            cur = binding.read_pose()
            err = _grasp_alignment_error_mm(cur, latest)
            if err > cfg.servo.pos_tol_mm * 1.5:
                raise RuntimeError(
                    f"track_grasp tip {err:.1f} mm off final target after re-align; aborting before close"
                )

        logger.debug(
            "[runner] track_grasp %r final target: position=%s grasp_z=%s state=%s detections=%d",
            object_name,
            latest.get("position"),
            latest.get("grasp_z"),
            latest.get("_tracking_state", "unfiltered"),
            tracker.detections,
        )
        return dict(latest)
    except BaseException:
        # Keep the action's failure or interruption as the primary cause.
        failed = True
        raise
    finally:
        tracker.stop()
        if not failed:
            tracker.raise_if_failed()


def _wait_post_descend_target(
    tracker: BackgroundTracker,
    descend_finished_t: float,
    *,
    timeout_s: float,
    cancel_token: CancelToken | None = None,
) -> tuple[dict[str, Any], float] | None:
    """Wait for a post-descend detection whose image capture time is ``>= descend_finished_t``."""
    return tracker.wait_for_capture_after(descend_finished_t, timeout_s=timeout_s, cancel_token=cancel_token)


# An executor runs ONE primitive op through whatever dispatch path the caller
# chose, returning a structured ``{ok, result?, reason?}``. The fast path passes
# an ability-manager-backed executor so every op goes through the SAME rails the
# agent uses (Safety/VisualFeedback/Recovery); tests pass a direct one.
Executor = Callable[[str, dict[str, Any]], dict[str, Any]]

# Asked for a replacement remainder when the measured world has drifted away from
# what the plan assumed. Receives the measured state and why the plan no longer
# fits; returns the new steps, or ``None`` to leave the original plan alone.
Replanner = Callable[[WorldState, str], "list[ActionStep | LoopStep] | None"]


class _StepExecutionError(JiuwenSymbiosisError, RuntimeError):
    """Primitive-op failure with recovery ownership metadata."""

    def __init__(
        self, message: str, *, recovery_managed: bool = False, code: str | None = None, failed_op: str = ""
    ) -> None:
        super().__init__(message, code=code)
        self.recovery_managed = recovery_managed
        self.failed_op = failed_op


def _servo_failure(phase: str, res: ServoResult, *, prior_motion: bool = False) -> _StepExecutionError:
    """Turn a failed servo phase into a step failure that keeps the driver's own code.

    ``ServoResult.error_code`` already carries the typed rejection raised at dispatch
    (SafetyRail's ``safety_rejected``, a driver's ``cartesian_*``); re-raising a plain
    RuntimeError here would drop it one layer above the failure site.
    """
    message = f"{phase} failed: {res.reason}: {res.error}" if res.error else f"{phase} failed: {res.reason}"
    return _StepExecutionError(
        message, code=res.error_code or "", recovery_managed=res.skip_recovery or not (res.dispatched or prior_motion)
    )


def _action_needs_retreat(exc: Exception, *, detection_failed: bool, motion: _TrackingMotion | None) -> bool:
    """Return whether the runner owns recovery for this failed action."""
    if isinstance(exc, _StepExecutionError):
        return not exc.recovery_managed
    if motion is None:
        # A loop detector has no tracking dispatch or grasp to recover from.
        return False
    refusal = find_skip_recovery_exception(exc)
    if refusal is not None:
        return motion.dispatched and bool(getattr(refusal, "pre_dispatch_only", False))
    return motion.dispatched or detection_failed or isinstance(exc, GraspNotConfirmedError)


def _needs_retreat(response: Mapping[str, Any]) -> bool:
    result = response.get("result")
    if isinstance(result, Mapping) and "ok" in result:
        return result["ok"] is False and recovery_allowed(result, response)
    return response.get("ok") is False and recovery_allowed(response, result if isinstance(result, Mapping) else None)


def _executor_failed(response: Mapping[str, Any], *, check_result: bool = True) -> bool:
    """Legacy executors can report a successful call wrapping a failed action."""
    if not response.get("ok"):
        return True
    result = response.get("result")
    return check_result and isinstance(result, Mapping) and result.get("ok") is False


def _raise_executor_failure(
    response: Mapping[str, Any],
    fallback: str,
    *,
    op: str,
    context: str | None = None,
) -> None:
    """Raise a step failure while preserving whether rails already recovered."""
    result = response.get("result")
    inner = result if isinstance(result, Mapping) else {}
    message = str(response.get("reason") or inner.get("reason") or fallback)
    if context is not None:
        message = f"{context}: {message}"
    raise _StepExecutionError(
        message,
        recovery_managed=not _needs_retreat(response),
        failed_op=op,
        code=str(response.get("error_code") or inner.get("error_code", "")),
    )


def direct_executor(api_or_index: Any) -> Executor:
    """A no-rails executor that calls api methods directly (mock / tests).

    Accepts an api object or a prebuilt ``{op: method}`` index.

    No rails, but it still records into ``ExecutionMemory``: skipping that would make
    this the one dispatch path where a base move stales the planner's locations but not
    the api's sensing cache, so a mock run and a railed run would disagree about whether
    a location exists. The api comes off the bound method, since an index carries no
    reference back to it.
    """
    idx = api_or_index if isinstance(api_or_index, Mapping) else _build_action_index(api_or_index)

    def run(op: str, params: dict[str, Any]) -> dict[str, Any]:
        with _local_call(op, params) as call_id:
            response = execute(op, params, call_id)
        if call_id is not None:
            response["call_id"] = call_id
        return response

    def execute(op: str, params: dict[str, Any], call_id: int | None) -> dict[str, Any]:
        fn = idx.get(op)
        if fn is None:
            record_call(call_id, op, params, None, status="rejected", reason="unknown_action")
            return {"ok": False, "reason": f"op {op!r} not available on this robot"}
        api = getattr(fn, "__self__", None)
        bound = False
        dispatched = False
        try:
            inspect.signature(fn).bind(**params)
            bound = True
            with action_scope(api, fn, params):
                invalidate_action(call_id, op, params)
                dispatched = True
                result = fn(**params)
        except RunCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - convert op failure to structured result
            record_call(
                call_id,
                op,
                params,
                None,
                status="raised" if bound else "rejected",
                reason=type(exc).__name__,
                dispatched=None if dispatched else False,
            )
            return {
                "ok": False,
                "reason": f"{type(exc).__name__}: {exc}",
                "error_code": error_code(exc),
                "dispatched": dispatched and find_skip_recovery_exception(exc) is None,
            }
        record_action(api, fn, params, result, call_id=call_id, action=op)
        ok = result.get("ok", True) if isinstance(result, dict) else True
        response = {"ok": ok, "result": result}
        if not ok:
            response["dispatched"] = result.get("dispatched") is True
        return response

    return run


_LOOP_HARD_CAP = 1000  # safety cap; real termination is "detect returns no target"


@dataclass(frozen=True)
class _TrackedGraspContext:
    object_name: str
    approach_mm: float
    bind: str | None


def _grasp_confirmation(api: Any, result: Any, action: str | None = None, *, call_id: int | None = None) -> bool | None:
    """Return adapter-specific grasp confirmation, or ``None`` if unsupported."""
    confirmed = None
    try:
        confirmed = read_grasp_confirmation(api, result, action=action)
        return confirmed
    except RunCancelled:
        raise
    except Exception as exc:
        raise GraspNotConfirmedError(f"grasp confirmation failed: {type(exc).__name__}: {exc}") from exc
    finally:
        # This can reuse the original result. The check time is not a new measurement.
        confirm_call(call_id, "settled", confirmed)


def _run_tracking(
    session: Any,
    op: str,
    params: dict[str, Any],
    cfg: TrackingConfig,
    motion: _TrackingMotion,
    *,
    cache: dict[str, dict[str, Any]] | None = None,
    occluded: bool = False,
) -> dict[str, Any] | None:
    """Record a whole tracking attempt once, independent of servo ticks and re-alignment."""
    with _local_call(op, params, motion=motion) as call_id:
        invalidate_call(call_id)
        if op == TRACK_DETECT:
            det = _track_detect(
                session,
                params["object_name"],
                cfg,
                cache if cache is not None else {},
                occluded=occluded,
                motion=motion,
            )
        else:
            det = _track_grasp(session, params["object_name"], float(params["approach_mm"]), cfg, motion)
        record_call(
            call_id,
            op,
            params,
            {"ok": det is not None},
            dispatched=motion.dispatched,
            reason="no_detection" if det is None else None,
        )
        return det


def _retry_unconfirmed_grasp(
    session: Any,
    context: _TrackedGraspContext,
    cfg: TrackingConfig,
    run_op: Executor,
    motion: _TrackingMotion,
) -> tuple[dict[str, Any], Any, int, int | None]:
    """Home, re-detect, and repeat a grasp after an adapter reports no contact.

    Only a close that found nothing is retried. A retry close whose evidence does not tell ends
    the retries and fails with ``grasp_unconfirmed``, as a first close that does not tell: the
    object may be held, and opening for another attempt would drop it.
    """
    token = getattr(session, "cancel_token", None)
    for attempt in range(1, cfg.max_grasp_retries + 1):
        logger.warning(
            "[runner] grasp of %r was not confirmed; returning home for retry %d/%d",
            context.object_name,
            attempt,
            cfg.max_grasp_retries,
        )
        for op in ("open_gripper", "home"):
            res = run_op(op, {})
            if _executor_failed(res):
                _raise_executor_failure(
                    res,
                    "unknown failure",
                    op=op,
                    context=f"grasp retry {attempt} {op} failed",
                )
            if op == "open_gripper":
                sleep_cancellable(max(0.0, cfg.settle_grip_s), token)

        motion.dispatched = False  # Home succeeded, start a fresh attempt.
        detection = _run_tracking(
            session, TRACK_GRASP, {"object_name": context.object_name, "approach_mm": context.approach_mm}, cfg, motion
        )
        if detection is None:
            raise RuntimeError(f"grasp retry {attempt}: target {context.object_name!r} not detected from home")

        close_res = run_op("close_gripper", {})
        if _executor_failed(close_res):
            _raise_executor_failure(
                close_res,
                "unknown failure",
                op="close_gripper",
                context=f"grasp retry {attempt} close_gripper failed",
            )
        close_result = close_res.get("result")
        call_id = close_res.get("call_id")
        sleep_cancellable(max(0.0, cfg.settle_grip_s), token)
        confirmed = _grasp_confirmation(session.api, close_result, "close_gripper", call_id=call_id)
        if confirmed is True:
            logger.info("[runner] grasp retry %d/%d confirmed", attempt, cfg.max_grasp_retries)
            return detection, close_result, attempt, call_id
        if confirmed is None:
            raise GraspNotConfirmedError(
                f"grasp_confirmation_unknown: retry {attempt} close has no measured payload evidence",
                code=GRASP_UNCONFIRMED,
            )

    raise GraspNotConfirmedError(
        f"grasp_not_confirmed: no contact after initial attempt + {cfg.max_grasp_retries} retry"
    )


def _cancellable_executor(run_op: Executor, token: CancelToken) -> Executor:
    """Keep Core on its loop thread. Offload only ordinary blocking executors."""
    from jiuwensymbiosis.agent.fast.ability_exec import AbilityExecutor

    if isinstance(run_op, AbilityExecutor):
        return lambda op, params: run_op(op, params, token=token)

    def _run(op: str, params: dict[str, Any]) -> dict[str, Any]:
        token.raise_if_set()
        return cast("dict[str, Any]", cancellable_call(lambda: run_op(op, params), token))

    return _run


def _resolve_dict_bindings(op: str, params: dict, env: Mapping[str, Any], api: Any) -> dict:
    """Turn a param that names a whole detection binding into that binding dict.

    ``resolve_params`` handles scalars (``<bind>.field``); a whole-binding reference
    like ``box="white_crate"`` stays a literal string there. Here we upgrade it to the
    bound dict — but **only for params annotated as a dict** (``box`` / ``surface`` are
    ``Optional[dict]``), so a ``str`` param such as ``object_name`` that happens to
    equal a bind name stays a literal (no collision). This makes explicit detection
    references order-independent — no reliance on the cached last detection.
    """
    fn = getattr(api, op, None)
    if fn is None:  # e.g. TRACK_DETECT (not an api method) → nothing to upgrade
        return params
    try:
        annotations = {n: str(p.annotation) for n, p in inspect.signature(fn).parameters.items()}
    except (TypeError, ValueError):
        return params
    out = dict(params)
    for key, val in params.items():
        if isinstance(val, str) and "dict" in annotations.get(key, "").lower() and isinstance(env.get(val), Mapping):
            out[key] = env[val]
    return out


@dataclass
class _RunContext:
    """Everything a step needs besides the step itself — one object so the per-step
    helpers take (step, ctx) instead of eight positional arguments.

    ``env`` / ``out`` / ``state`` are mutated in place by the helpers (bindings, the
    step record, and the shared holding/index cursor), so they must stay the SAME
    objects ``run_sequence`` holds, never copies.
    """

    env: dict
    run_op: Executor
    session: Any
    cfg: TrackingConfig
    cache: dict
    out: list[dict]
    state: dict
    pending: list[ActionStep | LoopStep]
    metas: Mapping[str, ToolMeta]
    replan: Replanner | None
    max_replans: int
    attempts: int = 0
    recovery_enabled: bool = True

    def replace_if_drift(self, step: ActionStep) -> bool:
        """True means abandon this step and any enclosing loop for a new remainder."""
        token = getattr(self.session, "cancel_token", None)
        if token is not None:
            token.raise_if_set()
        if self.replan is None:
            return False
        why = _drift(step, self.metas, self.session, self.env)
        if why is None:
            return False
        if self.attempts >= self.max_replans:
            logger.warning("[runner] %s; re-plan budget (%d) spent — dispatching anyway", why, self.max_replans)
            return False
        self.attempts += 1
        world = WorldState.snapshot(self.session)
        fresh = _request_replan(self.replan, world, why, self.out, self.state)
        if fresh is None:
            return False
        self.pending = fresh
        # The replacement was validated standalone. No coordinates, pre-scan
        # fallback or retry target from the abandoned plan may drive it.
        self.env.clear()
        self.cache.clear()
        self.state["tracked_grasp"] = None
        # Use the planner's own snapshot for wrist-camera occlusion. An unknown
        # payload leaves the last confirmed grip or release in force.
        if "payload.held" in world.tokens:
            self.state["holding"] = True
        elif "payload.clear" in world.tokens:
            self.state["holding"] = False
        return True

    def recover_failure(
        self, exc: Exception, op: str, *, motion: _TrackingMotion | None = None, detection_failed: bool = False
    ) -> None:
        if self.recovery_enabled and _action_needs_retreat(exc, motion=motion, detection_failed=detection_failed):
            failed_op = exc.failed_op if isinstance(exc, _StepExecutionError) else op
            _safe_retreat(self.session, failed_op=failed_op)


def _run_action(step: ActionStep, ctx: _RunContext) -> bool:
    """Execute one ``ActionStep``; append its record to ``out``; return ok.

    This is the upstream single-step semantics refactored out of ``run_sequence``
    so the SAME executor drives both top-level steps and loop bodies. It preserves
    the two compound track ops, grasp confirmation + retry, and the rail-aware
    (``recovery_managed``) failure path, while reading/writing ``holding`` /
    ``tracked_grasp`` / ``i`` through the shared ``state`` dict. ``_resolve_dict_bindings``
    upgrades whole-binding params (``box`` / ``surface``) before dispatch.
    """
    env, run_op, session, cfg, cache, out, state = (
        ctx.env,
        ctx.run_op,
        ctx.session,
        ctx.cfg,
        ctx.cache,
        ctx.out,
        ctx.state,
    )
    i = state["i"]
    holding = state["holding"]
    tracked_grasp: _TrackedGraspContext | None = state["tracked_grasp"]
    # Cancellation (GUI-only): checked once per step here, and again inside every
    # blocking wait below. None for CLI/tests → every call degrades to the plain
    # synchronous path.
    token: CancelToken | None = getattr(session, "cancel_token", None)
    detection_failed = False
    motion = _TrackingMotion()
    try:
        if token is not None:
            token.raise_if_set()
        params = resolve_params(step.params, env)
        params = _resolve_dict_bindings(step.op, params, env, session.api)
        if step.op in (TRACK_DETECT, TRACK_GRASP):
            det = _run_tracking(session, step.op, params, cfg, motion, cache=cache, occluded=holding)
            if det is None:
                raise _track_miss_error(session, params["object_name"])
            if step.bind:
                env[step.bind] = det
            result: Any = {"detected": det.get("position")}
            if step.op == TRACK_GRASP:
                tracked_grasp = _TrackedGraspContext(
                    object_name=str(params["object_name"]),
                    approach_mm=float(params["approach_mm"]),
                    bind=step.bind,
                )
                result["grasp_z"] = det.get("grasp_z")
        else:
            res = run_op(step.op, params)
            # Bound detections retain their target-specific diagnostics below.
            if _executor_failed(res, check_result=not step.bind):
                _raise_executor_failure(res, f"{step.op} failed", op=step.op)
            result = res.get("result")
            _raise_detection_service_failure(result)
            if step.bind:
                # A bind step must yield a usable detection; a detection that
                # ran but returned ok=False (e.g. no valid depth at the target)
                # would otherwise silently skip the bind and let a later
                # "<bind>.field" reference reach a motion tool unresolved
                # (a cryptic "str + float" crash). Abort here with the real cause.
                if not (isinstance(result, dict) and result.get("ok")):
                    reason = result.get("reason", "unknown") if isinstance(result, dict) else "no result"
                    target = params.get("object_name", step.bind)
                    detection_failed = _needs_retreat(res)
                    raise DetectionError(
                        f"detection for {target!r} produced no usable result (reason={reason}); "
                        f"later steps read '{step.bind}.<field>' — aborting instead of crashing downstream",
                        code=str(reason),
                    )
                env[step.bind] = normalize_detection(result)
            if step.op in _GRIP_CLOSE_OPS:
                sleep_cancellable(max(0.0, cfg.settle_grip_s), token)
                confirmed = _grasp_confirmation(session.api, result, step.op, call_id=res.get("call_id"))
                if confirmed is None:
                    raise GraspNotConfirmedError(
                        "grasp_confirmation_unknown: no measured payload evidence", code=GRASP_UNCONFIRMED
                    )
                # An empty close is a failure however the approach was planned.
                # Only the RETRY needs a track_grasp context (it re-runs that op);
                # without one the step still has to fail closed rather than let
                # the sequence carry on placing an object it is not holding.
                if confirmed is False:
                    if tracked_grasp is not None and cfg.max_grasp_retries > 0:
                        retry_det, result, retry_count, retry_id = _retry_unconfirmed_grasp(
                            session,
                            tracked_grasp,
                            cfg,
                            run_op,
                            motion,
                        )
                        if tracked_grasp.bind:
                            env[tracked_grasp.bind] = retry_det
                        if isinstance(result, dict):
                            result = {**result, "grasp_retry_attempts": retry_count}
                        else:
                            result = {"result": result, "grasp_retry_attempts": retry_count}
                        confirmed = _grasp_confirmation(session.api, result, "close_gripper", call_id=retry_id)
                    else:
                        raise GraspNotConfirmedError("grasp_not_confirmed: gripper closed without object contact")
                holding = confirmed is True
                tracked_grasp = None
            elif step.op in _GRIP_OPEN_OPS:
                holding = False
                tracked_grasp = None
                sleep_cancellable(max(0.0, cfg.settle_grip_s), token)
        out.append({"i": i, "op": step.op, "ok": True, "result": result})
        logger.info("[runner] step %d ok: %s", i, step.op)
        logger.debug("[runner] step %d params: %s", i, params)
        state["i"] = i + 1
        state["holding"] = holding
        state["tracked_grasp"] = tracked_grasp
        return True
    except RunCancelled:
        # User cancellation: do NOT record a failed step or run _safe_retreat
        # (which would issue another home/release motion). Let it unwind to the
        # GUI, which finalizes the run as "已停止".
        raise
    except Exception as exc:  # noqa: BLE001 - surface as structured failure
        # A concurrent cancellation wins over action/cleanup failures: recovery
        # would otherwise issue fresh motion after the user requested a stop.
        if token is not None:
            token.raise_if_set()
        logger.warning("[runner] step %d failed: %s: %s", i, step.op, exc)
        logger.debug("[runner] step %d params: %s", i, step.params)
        ctx.recover_failure(exc, step.op, motion=motion, detection_failed=detection_failed)
        # ``reason`` is the human/LLM-facing text; ``error_code`` is the machine
        # one the GUI looks up directly instead of re-deriving it from that text.
        out.append(
            {
                "i": i,
                "op": step.op,
                "ok": False,
                "reason": f"{type(exc).__name__}: {exc}",
                "error_code": error_code(exc),
            }
        )
        state["i"] = i + 1
        return False


def _run_loop(loop: LoopStep, ctx: _RunContext) -> bool:
    """Perception-terminated loop: detect one target → run body → repeat until none.

    Iteration count = however many targets exist (2→2, 100→100, 0→0). Re-detects
    each pass (robust to objects moving); stops cleanly when detect finds no target.
    """
    env, run_op, session, out, state = ctx.env, ctx.run_op, ctx.session, ctx.out, ctx.state
    token = getattr(session, "cancel_token", None)
    cap = loop.max_iters if loop.max_iters else _LOOP_HARD_CAP
    detector = ActionStep(loop.detect_op, loop.detect_params, loop.bind)
    for _ in range(cap):
        if ctx.replace_if_drift(detector):
            return True
        i = state["i"]
        # Only a successful observation explicitly reporting no detection ends the loop.
        try:
            det_res = run_op(loop.detect_op, resolve_params(loop.detect_params, env))
        except RunCancelled:
            raise  # user cancellation: no failed step, no _safe_retreat (see _run_action)
        except Exception as exc:  # noqa: BLE001
            if token is not None:
                token.raise_if_set()
            ctx.recover_failure(exc, loop.detect_op)
            out.append(
                {
                    "i": i,
                    "op": f"loop:{loop.detect_op}",
                    "ok": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                    "error_code": error_code(exc),
                }
            )
            state["i"] = i + 1
            return False
        if token is not None:
            token.raise_if_set()
        det = det_res.get("result")
        if isinstance(det, dict) and not det.get("ok") and det.get("reason") == "no_detection":
            if not det.get("error_code") and not det_res.get("error_code") and not det_res.get("recovery_managed"):
                out.append(
                    {"i": i, "op": f"loop:{loop.detect_op}", "ok": True, "result": {"terminated": "no_more_target"}}
                )
                state["i"] = i + 1
                return True  # clean termination — the scene is clear
        if not det_res.get("ok") or not (isinstance(det, dict) and det.get("ok")):
            if ctx.recovery_enabled and _needs_retreat(det_res):
                _safe_retreat(session, failed_op=loop.detect_op)
            failure = det if isinstance(det, dict) else det_res
            out.append(
                {
                    "i": i,
                    "op": f"loop:{loop.detect_op}",
                    "ok": False,
                    "reason": failure.get("reason", "invalid_detection"),
                    "error_code": failure.get("error_code", ""),
                }
            )
            state["i"] = i + 1
            return False
        env[loop.bind] = normalize_detection(det)
        out.append(
            {
                "i": i,
                "op": f"loop:{loop.detect_op}",
                "ok": True,
                "result": {"target": det.get("position") or det.get("center_mm")},
            }
        )
        state["i"] = i + 1
        # 2. process this one target: run the body once
        for bstep in loop.body:
            if ctx.replace_if_drift(bstep):
                return True
            if not _run_action(bstep, ctx):
                return False
    logger.warning("[runner] loop hit max_iters cap %d; stopping", cap)
    return True


def _op_contracts(session: Any, action_index: Mapping[str, Callable[..., Any]] | None) -> dict[str, ToolMeta]:
    """``{op: ToolMeta}`` for this body's actions — the contracts the drift check reads."""
    try:
        index = action_index or _build_action_index(session.api, env=getattr(session, "env", None))
    except Exception as exc:
        logger.debug("[runner] no action index; drift checking disabled: %s", exc)
        return {}
    metas = {}
    for name, fn in index.items():
        meta = getattr(fn, "__tool_meta__", None)
        if isinstance(meta, ToolMeta):
            metas[name] = meta
    return metas


def _drift(step: ActionStep, metas: Mapping[str, ToolMeta], session: Any, env: Mapping[str, Any]) -> str | None:
    """Why the world contradicts this step's pre-conditions, or ``None``.

    Two independent pre-conditions, the same two the plan-time validator checks:
    robot self-state, and whether the sensed position the step acts on is still
    current. Only a *contradiction* counts in either — never a fact we merely do
    not know.
    """
    meta = metas.get(step.op)
    if meta is None:
        return None
    return _self_state_drift(step, meta, session) or _location_drift(step, meta, session, env)


def _self_state_drift(step: ActionStep, meta: ToolMeta, session: Any) -> str | None:
    """Why the measured self-state contradicts this step's ``requires``, or ``None``.

    Never fires on a token the body simply cannot report — see
    ``contradicted_requirements``. So this catches the world having really moved away
    from the plan's assumption (the payload was dropped, something was grasped out of
    band), not our not knowing.
    """
    if not meta.requires:
        return None
    tokens = current_tokens(session)
    unmet = contradicted_requirements(tokens, meta.requires, effector=step.params.get("effector"))
    if not unmet:
        return None
    return f"{step.op} requires {list(unmet)}, but the robot is measurably {sorted(tokens)}"


def _location_drift(step: ActionStep, meta: ToolMeta, session: Any, env: Mapping[str, Any]) -> str | None:
    """Why the sensing this step acts on is gone, or ``None``.

    The plan-time twin is ``sequence._check_location_need``: an action declaring
    ``consumes_location`` that names no source reads the api's sensing cache, so it
    needs *some* current sensing to act on. ``ExecutionMemory`` owns that cache's
    freshness (``api/memory.py``), and it is a ledger of what was dispatched rather
    than a reading off a body — an empty one is knowledge, not ignorance, so the step
    is certain to come back empty-handed. Plan time cannot see this: it validates the
    order as written, while an invalidating action can reach the robot here that the
    plan never contained (a re-plan's remainder, a recovery retreat, a body that
    drives itself into range).

    A step that NAMES its source is deliberately left alone: that value is already
    resolved in the runner's bindings, and a compound op which binds a result without
    a location-producing contract (``track_detect``) would make an empty memory look
    like staleness we cannot prove.
    """
    if not meta.consumes_location:
        return None
    memory = getattr(getattr(session, "api", None), "memory", None)
    if not isinstance(memory, ExecutionMemory) or memory.locations:
        return None
    for value in step.params.values():
        if referenced_binding_names(value) or (isinstance(value, str) and value in env):
            return None
    return f"{step.op} acts on a sensed position, but every earlier sensing has been invalidated"


def _request_replan(replan: Replanner, world: WorldState, why: str, out: list[dict], state: dict) -> list | None:
    """Ask for a replacement remainder and record the event; ``None`` = keep the plan.

    Falling back to the original plan when re-planning is unavailable or comes back
    empty is deliberate: the drift check reads a best-effort belief, not a safety
    interlock, so it may add a better plan but must never take away an execution
    that would otherwise have run.
    """
    logger.warning("[runner] the plan no longer fits the world: %s — re-planning", why)
    try:
        fresh = replan(world, why)
    except RunCancelled:
        raise
    except Exception as exc:
        logger.warning("[runner] re-planning failed, continuing with the original plan: %s", exc)
        return None
    if not fresh:
        logger.warning("[runner] re-planner returned no steps, continuing with the original plan")
        return None
    i = state["i"]
    out.append({"i": i, "op": "<replan>", "ok": True, "result": {"reason": why, "steps": len(fresh)}})
    state["i"] = i + 1
    return list(fresh)


def run_sequence(
    session: Any,
    steps: list[ActionStep | LoopStep],
    *,
    config: TrackingConfig | None = None,
    executor: Executor | None = None,
    action_index: Mapping[str, Callable[..., Any]] | None = None,
    replan: Replanner | None = None,
    max_replans: int = 2,
    recovery_enabled: bool = True,
) -> dict:
    """Execute an action sequence in order, with no per-step LLM.

    Args:
        session: the live ``RobotSession``.
        steps: validated action steps (see ``sequence.parse_sequence``).
        config: servo / detection / offset tuning. Defaults applied if omitted.
        executor: dispatches one primitive op (op, params) -> {ok, result?,
            reason?}. The fast path passes an ability-manager-backed executor so
            ops run through the agent's rails. Defaults to a direct executor
            (built from ``action_index`` or ``session.api``) for mock / tests.
        action_index: legacy — used only to build the default direct executor.
        replan: called when the world contradicts the next step's pre-conditions —
            its ``requires`` measurably false, or the sensing it acts on invalidated
            since the plan was written; returns a replacement remainder. Omit it and
            the drift check is skipped entirely (no cost, today's behaviour).
        max_replans: cap on attempts across all steps and loop iterations,
            including failed and empty replies. On exhaustion the step still runs.

    Returns:
        ``{ok, steps_done, steps:[{i, op, ok, result|reason}], env_keys}``.
        Stops at the first failing step and reports the structured reason
        (rails/RecoveryRail already handled any safe retreat for real runs). A
        re-plan appears as an ``op: "<replan>"`` record carrying its reason.
    """
    cfg = config or TrackingConfig()
    base_run_op: Executor = executor or direct_executor(action_index or session.api)
    # Use the same cancellation policy for ordinary steps, loops and retries.
    token: CancelToken | None = getattr(session, "cancel_token", None)
    run_op: Executor = base_run_op if token is None else _cancellable_executor(base_run_op, token)
    # The env holds only detection bindings (added as tracking/detection steps run).
    # No seeded constants: working heights come from grasp_z/place_z, and any
    # other offset a skill needs is a literal number in its compiled expression.
    env: dict[str, Any] = {}

    # Eye-in-hand pre-scan before any motion (task-agnostic).
    cache = _prescan(session, steps)

    out: list[dict] = []
    state: dict = {"holding": False, "i": 0, "tracked_grasp": None}  # shared across steps + loop bodies
    ctx = _RunContext(
        env=env,
        run_op=run_op,
        session=session,
        cfg=cfg,
        cache=cache,
        out=out,
        state=state,
        pending=list(steps),
        metas=_op_contracts(session, action_index) if replan is not None else {},
        replan=replan,
        max_replans=max_replans,
        recovery_enabled=recovery_enabled,
    )
    ok_all = True
    while ctx.pending:
        step = ctx.pending.pop(0)
        if isinstance(step, LoopStep):
            ok_all = _run_loop(step, ctx)
        elif ctx.replace_if_drift(step):
            continue
        else:
            ok_all = _run_action(step, ctx)
        if not ok_all:
            break

    if token is not None:
        token.raise_if_set()
    return {"ok": ok_all, "steps_done": len(out), "steps": out, "env_keys": sorted(env)}


def _safe_retreat(session: Any, *, failed_op: str = "") -> None:
    """Best-effort safe-state recovery after a failed step, respecting cancellation.

    Compound track ops bypass the rail-aware executor, so a track failure
    must reproduce RecoveryRail's fallback here. Confirmed payloads stay
    gripped; false or unavailable payload state keeps the conservative
    release-then-home behaviour.
    """
    token = getattr(session, "cancel_token", None)
    if token is not None and (token.is_set() or token.pending_work):
        return
    holding_payload = read_holding_payload(session)
    if holding_payload is True:
        logger.warning("[runner] safe retreat: preserving confirmed payload during recovery home")
    released_ok, home_ok = recover_session(
        session,
        release=holding_payload is not True,
        home=failed_op not in HOME_ACTIONS,
        log_prefix="[runner] safe retreat",
    )
    logger.info("[runner] safe retreat complete: released_ok=%s home_ok=%s", released_ok, home_ok)
