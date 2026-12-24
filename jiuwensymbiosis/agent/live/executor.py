# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The live mode's action tier: pick-and-place whose every motion can be preempted.

The only thread that commands motion. Every motion streams short-lookahead targets
through ``ServoController`` + ``ServoBinding`` (so each target passes
``SafetyRail.validate_pose``), and the target provider re-reads ``TaskBelief`` every
control tick. That is what turns a message into motion within one tick:

* pause  — the target becomes the predicted stopping point ``p + lead x v`` (stopping
  at the live pose overshoots and comes back); nothing more is sent until resume;
* target dropped before the grasp — leave the segment, rise to transit height, re-plan;
* another object asked for first (``next_up``) — the same before the grasp; with an
  object in hand, place it first, unless the message wants the other one before it
  (``before_held``): then put it back, as below;
* target dropped while held — put it back where it was taken from;
* cancel — the plan empties, so the same two paths apply, then back to the observation pose;
* end of conversation (``CancelToken``) — stop within one tick, no recovery motion.

Each move is a straight streamed line between waypoints at the transit height, so no
path planner, URDF or IK library is needed. Each motion, gripper command and look at
the table is also reported as a step (``step_started`` / ``step_finished``, the shape
``TaskEventRail`` emits on the stepagent path) so a conversation reads the same in both
modes. ``live_status`` carries the "doing now" line; ``note: True`` marks the statuses
worth keeping in the record.

Blocking long moves are avoided on purpose: on Piper a MOVE_P toward a far goal is not
preemptible above ~30 % speed (the earlier live-dialog bench runs).
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from functools import partial
from typing import Any, Literal

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled, bind_cancel_token
from jiuwensymbiosis.agent.execution_config import ServoConfig
from jiuwensymbiosis.agent.fast.realtime.binding import ServoBinding
from jiuwensymbiosis.agent.fast.realtime.servo import ServoController
from jiuwensymbiosis.agent.live.belief import BeliefState, SceneObject, TaskBelief
from jiuwensymbiosis.agent.live.body import LiveBody
from jiuwensymbiosis.agent.live.config import LiveConfig
from jiuwensymbiosis.errors import JiuwenSymbiosisError
from jiuwensymbiosis.perception.camera import FRAME_TIMEOUT_MS
from jiuwensymbiosis.rails.recovery import read_holding_payload, recover_session
from jiuwensymbiosis.tools.robot_control_tool import read_grasp_confirmation
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["LiveExecutor", "LiveMotionError"]

Pose = dict[str, float]

Emit = Callable[[str, Any], None]
_Opening = tuple[threading.Thread, list[BaseException]]
_POLL_S = 0.05
# The end of a run waits this long for a preview frame being grabbed: one camera read.
_PREVIEW_WAIT_S = FRAME_TIMEOUT_MS / 1000.0
_MAX_OUTPUT = 400
# Orientation differences below this (deg) are not a turn.
_TURN_EPS_DEG = 0.5
# A turning segment's target leads the lagging channel by at most this much rotation.
_SEGMENT_TURN_STEP_DEG = 6.0


class LiveMotionError(JiuwenSymbiosisError, RuntimeError):
    """A streamed motion ended without reaching its goal (stall, timeout, dispatch failure)."""

    code = "live_motion_failed"


class _Step:
    """One operator-visible step: ``step_started`` on creation, ``step_finished`` on leaving ``with``.

    Set :attr:`output` (and :attr:`interrupted` for a motion the plan abandoned) inside the
    block. An exception marks the step failed and propagates; ending the conversation marks
    it interrupted, since nothing went wrong with the action itself.
    """

    def __init__(self, emit: Emit, index: int, tool: str, params: dict[str, Any]) -> None:
        self._emit = emit
        self._base: dict[str, Any] = {"index": index, "tool": tool, "params": params}
        self._t0 = time.monotonic()
        self.output: Any = None
        self.interrupted = False
        emit("step_started", dict(self._base))

    def __enter__(self) -> _Step:
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        info = {**self._base, "duration_s": round(time.monotonic() - self._t0, 3)}
        if isinstance(exc, RunCancelled):
            info.update(ok=True, interrupted=True, output="对话已结束")
        elif exc is not None:
            info.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        else:
            info.update(ok=True, output=_summary(self.output))
            if self.interrupted:
                info["interrupted"] = True
        self._emit("step_finished", info)


def _ang_diff(a: float, b: float) -> float:
    """Shortest signed angle a - b, degrees."""
    return (a - b + 180.0) % 360.0 - 180.0


def _orientation(pose: Pose) -> Pose:
    return {axis: float(pose[axis]) for axis in ("rx", "ry", "rz") if pose.get(axis) is not None}


class _Segment:
    """One straight move whose orientation turns in step with its translation.

    Turning and translating at independent rates can put the arm where neither end pose is:
    rising before the tool has tilted back from vertical drives Piper's wrist (J5) into its
    limit (bench, 2026-11-04). So the target advances along the segment, position and angles
    by the same fraction, at most one step ahead of whichever channel lags.
    """

    def __init__(self, start: Pose, goal: Pose, lin_step_mm: float, ang_step_deg: float) -> None:
        self._start, self._goal = start, goal
        self._delta = [float(goal[k]) - float(start[k]) for k in ("x", "y", "z")]
        self._length = math.sqrt(sum(d * d for d in self._delta))
        self._turn = {
            k: _ang_diff(float(goal[k]), float(start[k]))
            for k in ("rx", "ry", "rz")
            if k in goal and k in start and abs(_ang_diff(float(goal[k]), float(start[k]))) > _TURN_EPS_DEG
        }
        steps = [ang_step_deg / max(abs(v) for v in self._turn.values())] if self._turn else []
        if self._length > 1e-6:
            steps.append(lin_step_mm / self._length)
        self._step = min(steps) if steps else 1.0

    def target(self, pose: Pose) -> Pose:
        if not self._turn:
            return self._goal
        done = [1.0 - abs(_ang_diff(float(self._goal[k]), float(pose[k]))) / abs(v) for k, v in self._turn.items()]
        if self._length > 1e-6:
            moved = sum(
                (float(pose[k]) - float(self._start[k])) * d for k, d in zip(("x", "y", "z"), self._delta, strict=True)
            )
            done.append(moved / self._length**2)
        fraction = min(1.0, max(0.0, min(done)) + self._step)
        if fraction >= 1.0:
            return self._goal
        out = dict(self._goal)
        for k, d in zip(("x", "y", "z"), self._delta, strict=True):
            out[k] = float(self._start[k]) + d * fraction
        for k, v in self._turn.items():
            out[k] = float(self._start[k]) + v * fraction
        return out


class LiveExecutor:
    """Runs the pick-place loop against ``TaskBelief`` until the conversation ends."""

    def __init__(
        self,
        session: Any,
        belief: TaskBelief,
        config: LiveConfig,
        *,
        body: LiveBody,
        emit: Emit,
        perceive: Callable[[], None],
        token: CancelToken | None = None,
    ) -> None:
        """``body`` is ``require_live_support(session)``; ``perceive`` replaces the scene from one look.

        ``token`` ends the run (``RunCancelled``); the helper threads that touch hardware (the
        gripper opening on the way, the operator's preview frame) register with it as work.
        """
        self._session = session
        self._api = session.api
        self._body = body
        self._binding = ServoBinding(session)
        self._belief = belief
        self._cfg = config
        self._emit = emit
        self._perceive = perceive
        self._token = token
        self._gripper_open: bool | None = None
        self._samples: list[tuple[float, Pose]] = []
        self._home: Pose = {}
        self._worked = False
        self._steps = 0
        self._preview: threading.Thread | None = None  # the operator's frame being grabbed (``_frame``)
        self._ended = False  # ``run`` returned with a preview grab still running: its frame is not shown
        # (task message, objects done) at the last failed pick: a second failure there gives the plan up.
        self._failed_at: tuple[int, frozenset[str]] | None = None
        self.busy = False

    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        """Serve the plan until the cancel token trips (raises ``RunCancelled``)."""
        self.busy = True
        try:
            with bind_cancel_token(self._token):
                self._serve()
        finally:
            try:
                self._end_preview()
            finally:
                self.busy = False

    def _serve(self) -> None:
        self._check_token()
        holding = read_holding_payload(self._session)
        if holding is None:
            read_startup = getattr(self._api, "read_startup_holding_payload", None)
            if callable(read_startup):
                holding = read_startup()
                self._check_token()
        if holding is not False:
            raise LiveMotionError("无法确认夹爪空载，请处理夹爪并确认反馈正常后再开始实时对话")
        home = self._api.get_home_pose()
        self._home = {**{axis: float(home[axis]) for axis in ("x", "y", "z")}, **_orientation(home)}
        if not self._belief.view.scene:
            # Go to the observation pose and look before the first message, so it is decided
            # at once instead of waiting for both (~3.4 s on the bench). Run by the loop, so a
            # failed move recovers like any other.
            self._belief.update(perception_needed=True)
        while True:
            self._check_token()
            state = self._belief.view
            try:
                self._serve_once(state)
            except RunCancelled:
                raise
            except Exception as exc:  # one failed pick must not end the conversation
                self._recover(exc)

    def _serve_once(self, state: BeliefState) -> None:
        """One turn of the loop: look, wait, or pick and place the next target."""
        if state.perception_needed and state.holding is None:
            self._observe(move=True)
            return
        if state.paused:
            if not self._worked and not _has_work(state):
                self.busy = False
            self._wait(lambda s: not s.paused or s.perception_needed)
            return
        target = self._next_target(state)
        if target is None:
            if state.awaiting_review:
                self._wait(lambda s: not s.awaiting_review or s.paused)
            elif self._worked:
                self._finish_task()
            else:
                self.busy = False
                self._wait(partial(_version_changed, state.version))
            return
        dest = self._destination(state)
        if dest is None or dest.cut_edges:
            self._no_place()
            return
        self.busy = self._worked = True
        self._pick_place(target, dest)

    # ------------------------------------------------------------------ one object
    def _pick_place(self, obj: SceneObject, dest: SceneObject) -> None:
        if obj.grasp is None or dest.place is None:
            raise LiveMotionError(f"{obj.id} or the destination has no located position")
        gx, gy, gz = obj.grasp
        bx, by, pz = dest.place
        # Travel at the release height: the body's place geometry defines it as the height
        # at which a held object clears the container's rim, so no other margin is assumed.
        zt = max(pz, gz)
        here = self._binding.read_pose()
        approach = [self._pose(gx, gy, zt), self._pose(gx, gy, gz)]
        if float(here["z"]) < zt - self._cfg.blend_tol_mm:
            approach.insert(0, self._pose(float(here["x"]), float(here["y"]), zt))
        carry = [self._pose(gx, gy, zt), self._pose(bx, by, zt)]
        if pz < zt:
            carry.append(self._pose(bx, by, pz))
        if not self._reachable(obj, [*approach, *carry]):
            return

        def abandon_pick(state: BeliefState) -> bool:
            return state.destination != dest.id or _superseded(obj.id, state)

        def return_payload(state: BeliefState) -> bool:
            return state.destination != dest.id or _put_aside(obj.id, state)

        self._belief.update(current=obj.id)
        self._emit("live_status", {"text": f"去拿 {obj.description}"})
        # Open while travelling: a gripper command blocks for its settle time (0.8 s on Piper),
        # and only the descent needs the fingers open. Drivers serialise commands behind
        # their own lock, so the gripper and the streamed motion may be commanded together.
        opening = self._open_async()
        try:
            for i, goal in enumerate(approach):
                last = i == len(approach) - 1
                if last:
                    self._join_open(opening)
                if self._move(goal, precise=last, leave=abandon_pick) == "left":
                    self._retreat(zt, obj)
                    return
        finally:
            self._join_open(opening)
        if not self._closing(obj, abandon_pick):
            self._retreat(zt, obj)
            return
        result = self._grip("close_gripper", frame=True)
        self._gripper_open = False
        held = read_grasp_confirmation(self._api, result, action="close_gripper")
        if held is not True:
            self._not_held(obj, measured=held is False)
            self._belief.apply(lambda s: {"failed": s.failed | {obj.id}, "current": None, "closing_on": None})
            self._ensure_open()
            self._lift(zt)
            return
        self._belief.update(holding=obj.id, closing_on=None)
        self._emit("live_status", {"text": f"夹住了 {obj.description}，放进 {dest.description}"})
        for i, goal in enumerate(carry):
            if self._move(goal, precise=i == len(carry) - 1, leave=return_payload) == "left":
                self._return_held(obj, zt)
                return
        if return_payload(self._belief.view):
            self._return_held(obj, zt)
            return
        self._grip("open_gripper", frame=True)
        self._gripper_open = True
        self._belief.apply(lambda s: {"done": s.done | {obj.id}, "holding": None, "current": None})
        self._emit_plan()

    def _not_held(self, obj: SceneObject, *, measured: bool) -> None:
        """Report a grasp not confirmed held; the object is skipped either way.

        ``measured``: the body says the fingers hold nothing. Otherwise it gave no evidence at all
        (no ``is_grasp_confirmed`` verdict, no ``grasp_confirmed`` / ``holding_payload`` / ``contact``
        in the close result), which the public contract reads as not held: carrying what may be
        nothing to the destination is the failure to avoid. That case is a warning for each object
        it skips, so a body that never reports evidence is told apart from grasps that missed.
        """
        if measured:
            text = f"没夹住 {obj.description}，跳过它"
        else:
            logger.warning(
                "[live] %s (%s) skipped: close_gripper gave no grasp evidence (no is_grasp_confirmed verdict, "
                "no grasp_confirmed/holding_payload/contact in its result); an unconfirmed grasp counts as not held",
                obj.id,
                obj.description,
            )
            text = f"无法确认是否夹住 {obj.description}（本体没有报告夹取结果），按没夹住处理，跳过它"
        self._emit("live_status", {"text": text, "note": True})

    def _closing(self, obj: SceneObject, abandon_pick: Callable[[BeliefState], bool]) -> bool:
        """Mark ``obj`` as being closed on, unless another object was asked for first since the last check.

        One atomic step with that check, so a message committed before it still turns the
        arm away, and one decided before it but committed after is decided again with
        ``obj`` in hand (the dialog's commit compares ``TaskBelief.in_hand``).
        """
        return self._belief.apply(lambda s: None if abandon_pick(s) else {"closing_on": obj.id}) is not None

    def _lift(self, zt: float) -> None:
        """Straight back up to the transit height from wherever the arm stopped."""
        here = self._binding.read_pose()
        if float(here["z"]) < zt - self._cfg.blend_tol_mm:
            self._move(self._pose(float(here["x"]), float(here["y"]), zt), precise=False)

    def _reachable(self, obj: SceneObject, path: list[Pose]) -> bool:
        """Check a path before moving; one with a pose provably out of reach skips the object with a note."""
        unreachable = self._unreachable(path)
        if not unreachable:
            return True
        self._emit(
            "live_status", {"text": f"{obj.description} 超出机械臂可达范围（{unreachable}），跳过它", "note": True}
        )
        self._belief.apply(lambda s: {"failed": s.failed | {obj.id}, "current": None})
        return False

    def _unreachable(self, path: list[Pose]) -> str:
        """Describe the waypoints the body judges out of reach ("" when none is, or it cannot judge).

        Judged in streaming order: the judge may seed each waypoint from the one before, and a
        grasp posture can sit next to a wrist singularity, so jumping from it straight to the
        destination (skipping the lift) reports a reachable destination as unreachable. Only a
        ``False`` verdict skips: an unknown one goes ahead, and a pose the arm then refuses
        ends in the stall timeout and recovery.
        """
        judge = self._body.reach
        if judge is None:
            return ""
        verdicts = judge.tip_reachable(path)
        if verdicts is None:
            return ""
        failed = dict.fromkeys(_fmt(p) for p, ok in zip(path, verdicts, strict=True) if ok is False)
        return "、".join(failed)

    def _retreat(self, zt: float, obj: SceneObject) -> None:
        """The target left the plan before it was grasped: rise straight up and re-plan."""
        self._emit("live_status", {"text": f"不拿 {obj.description} 了"})
        self._belief.update(current=None)
        self._lift(zt)

    def _return_held(self, obj: SceneObject, zt: float) -> None:
        """The held object left the plan, or another goes first: put it back where it was taken from."""
        if obj.grasp is None:
            raise LiveMotionError(f"{obj.id} has no located position to return it to")
        gx, gy, gz = obj.grasp
        self._emit("live_status", {"text": f"把 {obj.description} 放回原处"})
        self._move(self._pose(gx, gy, zt), precise=False)
        self._move(self._pose(gx, gy, gz), precise=True)
        self._grip("open_gripper")
        self._gripper_open = True
        self._belief.update(holding=None, current=None)
        self._lift(zt)

    def _finish_task(self) -> None:
        """Plan exhausted: back to the observation pose and refresh the inventory (VLM after the task).

        A task given on the way, even while paused, supersedes this: the arm turns to it at
        once. Looking anyway would discard it — the new inventory renumbers the objects its
        plan names.
        """
        self._emit("live_status", {"text": "完成，回到观察位"})
        if not self._observe(move=True, unless=_has_work):
            return  # a newer plan preempted the look, or the observation failed
        if _located_remaining(self._belief.view):
            return  # the look found objects that failed before: they are tried once more first
        self._worked = False
        self.busy = False
        self._emit("live_done", {})

    def _observe(self, *, move: bool, unless: Callable[[BeliefState], bool] | None = None) -> bool:
        """Look at the table (from the observation pose when ``move``); False if abandoned or unsuccessful.

        ``looking`` is raised in the same atomic step as the last ``unless`` check, so a plan
        is either committed before the look (and ``unless`` sees it) or decided after it.
        """
        self.busy = True
        try:
            if move and not self._at_home():
                if self._move(dict(self._home), precise=True, leave=unless, tool="servo_home") == "left":
                    return False
            if self._belief.view.holding is None:
                # Open fingers reduce occlusion and stereo shadows in the wrist camera.
                self._ensure_open()
        except RunCancelled:
            raise
        except Exception:
            self._invalidate_observation()
            raise  # the caller still applies shared motion recovery

        def start(state: BeliefState) -> dict[str, Any] | None:
            if unless is not None and unless(state):
                return None
            return {"looking": True, "scene_stale": False, "observation_id": state.observation_id + 1}

        if self._belief.apply(start) is None:
            return False
        self._emit("live_status", {"text": "正在看桌面…"})
        try:
            with self._begin("locate_inventory", {}) as step:
                # The look takes its own frame: a preview frame still being grabbed goes first.
                self._wait_preview()
                self._perceive()
                step.output = self._seen()
        except RunCancelled:
            raise
        except Exception as exc:  # a failed look is reported; the next request retries it
            logger.warning("[live] scene inventory failed: %s: %s", type(exc).__name__, exc)
            self._invalidate_observation()
            self._emit("live_error", {"error": f"看桌面失败：{type(exc).__name__}: {exc}"})
            return False
        finally:
            self._belief.update(looking=False)
        if self._belief.view.scene_stale:
            self._worked = False  # cancellation discarded the look, so an old task cannot trigger another
            return False
        return True

    def _invalidate_observation(self) -> None:
        self._belief.invalidate_scene()
        self._worked = False

    def _no_place(self) -> None:
        """Before a pick, with no destination located and seen whole: say why and clear the plan.

        Placing at a cut destination's measurement drops the object at the edge of what was
        seen (bench: a pen released there hit the near wall and fell outside, 86 mm off); a
        destination the look could not locate has no place at all. Not picking is better than
        picking and dropping it beside the box.
        """
        state = self._belief.view
        known = next((item for item in state.scene if item.id == state.destination), None)
        if known is None:
            text = "桌上没找到可以放东西的容器，等待新的指令"
        else:
            text = f"{known.description} 没有完整看到，放不准，先不拿：请把它往画面中间挪一点"
        self._emit("live_status", {"text": text, "note": True})
        self._belief.update(targets=(), current=None)

    def _seen(self) -> dict[str, Any]:
        state = self._belief.view
        dest = self._destination(state)
        return {
            "objects": [item.description for item in state.scene],
            "destination": dest.description if dest else None,
        }

    # ------------------------------------------------------------------ steps
    def _begin(self, tool: str, params: dict[str, Any]) -> _Step:
        self._steps += 1
        return _Step(self._emit, self._steps, tool, params)

    def _grip(self, action: Literal["open_gripper", "close_gripper"], *, frame: bool = False) -> Any:
        """One gripper command as a step; ``frame`` then shows the operator the result (``_frame``)."""
        with self._begin(action, {}) as step:
            step.output = self._command_gripper(action)
            if frame:
                self._frame()
        return step.output

    def _command_gripper(self, action: Literal["open_gripper", "close_gripper"]) -> Any:
        self._check_token()
        with bind_cancel_token(self._token):
            result = getattr(self._api, action)()
        self._check_token()
        if isinstance(result, dict):
            if result.get("ok") is False:
                raise LiveMotionError(f"{action}: {result.get('reason') or 'command failed'}")
            if action == "open_gripper" and (result.get("settled") is False or result.get("holding_payload") is True):
                raise LiveMotionError("夹爪打开未确认，暂停本次动作")
        return result

    def _frame(self) -> None:
        """Show the operator the result of a grasp or a release (best-effort), grabbed on another thread.

        The arm does not wait for it: a camera that lost its stream may be opened again inside
        the grab, and on the bench (2026-12-03) that held the arm 6 s with a pen pressed on the
        table while nothing else kept it there. A frame still being grabbed makes this one
        superfluous. ``run`` waits for a grab under way before it ends (``_end_preview``), and a
        look waits for it before taking its own frame, so the executor never has two grabs in flight.
        """
        observe = getattr(self._session.env, "get_observation", None)
        if not callable(observe) or (self._preview is not None and self._preview.is_alive()):
            return
        finish = self._register("live.preview_frame")

        def grab() -> None:
            try:
                rgb = observe().rgb
                if rgb is not None and not self._ended:
                    self._emit("frame", rgb)
            except Exception as exc:  # a missing preview frame must not fail the pick
                logger.debug("[live] frame grab failed: %s", exc)
            finally:
                finish()

        self._preview = self._start_thread(grab, "live-preview", finish)

    def _wait_preview(self) -> None:
        """Wait for a preview frame being grabbed; ending the conversation stops the wait."""
        preview = self._preview
        while preview is not None and preview.is_alive():
            preview.join(_POLL_S)
            self._check_token()

    def _end_preview(self) -> None:
        """Let a preview frame being grabbed end with the run, waiting at most one camera read.

        The camera is the session's: a grab still running after that (a camera being opened again)
        stays registered as work (``_frame``), which the session's cleanup waits for. Its frame,
        if it comes, is not shown: the run that would show it has ended.
        """
        preview = self._preview
        if preview is None:
            return
        preview.join(_PREVIEW_WAIT_S)
        if preview.is_alive():
            self._ended = True
            logger.warning(
                "[live] preview frame grab still running %.1fs after the run ended; left to session cleanup",
                _PREVIEW_WAIT_S,
            )

    def _register(self, label: str) -> Callable[[], None]:
        """Register hardware work done off this thread with the token, so session cleanup waits for it."""
        return self._token.register_work(label) if self._token is not None else _no_work

    @staticmethod
    def _start_thread(work: Callable[[], None], name: str, finish: Callable[[], None]) -> threading.Thread:
        thread = threading.Thread(target=work, name=name, daemon=True)
        try:
            thread.start()
        except BaseException:
            finish()  # a thread that never started cannot finish its registration
            raise
        return thread

    # ------------------------------------------------------------------ motion
    def _move(
        self,
        goal: Pose,
        *,
        precise: bool,
        leave: Callable[[BeliefState], bool] | None = None,
        tool: str = "servo_to",
    ) -> Literal["reached", "left"]:
        """One streamed motion as a step; see :meth:`_stream`."""
        params: dict[str, Any] = {k: round(float(v), 1) for k, v in goal.items()}
        params["precise"] = precise
        with self._begin(tool, params) as step:
            outcome = self._stream(goal, precise=precise, leave=leave)
            step.interrupted = outcome == "left"
            step.output = "计划变了，中途离开" if step.interrupted else "已到达"
        return outcome

    def _stream(
        self, goal: Pose, *, precise: bool, leave: Callable[[BeliefState], bool] | None
    ) -> Literal["reached", "left"]:
        """Stream toward ``goal``; pauses hold and resume in place.

        Returns ``"left"`` when ``leave(state)`` turns true on the way (checked every tick).
        """
        while True:
            outcome = self._servo(goal, precise=precise, leave=leave)
            if outcome != "paused":
                return outcome
            self._emit("live_status", {"text": "已暂停"})
            self._wait(lambda s: not s.paused)
            if leave is not None and leave(self._belief.view):
                return "left"
            self._emit("live_status", {"text": "继续"})

    def _leads(self, precise: bool) -> tuple[float, float]:
        """How far ahead of the arm a streamed target stays (mm, deg).

        The controller calls a target reached within its tolerance, so an intermediate target
        must lead the arm by more than that or the turn "arrives" on its first tick.
        """
        config = self._servo_config(precise)
        lead_mm = max(self._cfg.lookahead_mm, config.pos_tol_mm + 1.0)
        return lead_mm, max(_SEGMENT_TURN_STEP_DEG, config.ang_tol_deg + 1.0)

    def _servo(
        self, goal: Pose, *, precise: bool, leave: Callable[[BeliefState], bool] | None
    ) -> Literal["reached", "left", "paused"]:
        hold: Pose | None = None
        left = False

        start = self._binding.read_pose()
        self._samples.clear()
        config = self._servo_config(precise)
        segment = _Segment(start, goal, *self._leads(precise))

        def provider() -> Pose:
            nonlocal hold
            if self._belief.view.paused:
                if hold is None:
                    hold = self._stop_point(goal)
                return hold
            hold = None
            return segment.target(self._samples[-1][1] if self._samples else start)

        def should_continue() -> bool:
            nonlocal left
            if self._token is not None and self._token.is_set():
                return False
            if leave is not None and leave(self._belief.view):
                left = True
                return False
            return True

        self._samples.clear()
        result = ServoController(
            self._binding.read_pose,
            self._binding.servo_to,
            provider,
            config=config,
            on_tick=self._track,
            should_continue=should_continue,
            slew_from_last_command=self._binding.slew_from_last_command,
            reached_angular_keys=self._binding.reached_angular_keys,
        ).run()
        self._check_token()
        if left:
            return "left"
        if result.ok:
            return "paused" if hold is not None else "reached"
        if result.error_code == "servo_no_progress_timeout":
            raise LiveMotionError(
                f"机械臂 {self._cfg.stall_timeout_s:g}s 内没有朝 {_fmt(goal)} 移动，目标可能超出可达范围"
            )
        raise LiveMotionError(f"motion toward {_fmt(goal)} ended: {result.reason} {result.error or ''}".strip())

    def _servo_config(self, precise: bool) -> ServoConfig:
        cfg = self._cfg
        return ServoConfig(
            control_hz=cfg.control_hz,
            max_lin_step_mm=cfg.lookahead_mm,
            max_ang_step_deg=10.0,
            pos_tol_mm=cfg.precise_tol_mm if precise else cfg.blend_tol_mm,
            ang_tol_deg=3.0 if precise else 10.0,
            settle_ticks=2 if precise else 1,
            timeout_s=cfg.stall_timeout_s,
            absolute_timeout_s=60.0,
            lost_target_grace_s=1.0,
        )

    def _track(self, info: dict) -> None:
        pose = info.get("pose")
        if isinstance(pose, dict):
            self._samples.append((time.monotonic(), pose))
            del self._samples[:-6]

    def _stop_point(self, goal: Pose) -> Pose:
        """Where the arm would come to rest from its current velocity, never past ``goal``.

        Held in the orientation the arm is in: a pause mid-turn stops the turn too.
        """
        if len(self._samples) < 2:
            pose = self._binding.read_pose()
            return self._pose(float(pose["x"]), float(pose["y"]), float(pose["z"]), _orientation(pose))
        (t0, p0), (t1, p1) = self._samples[0], self._samples[-1]
        dt = max(t1 - t0, 1e-3)
        lead = self._cfg.pause_lead_s
        delta = [(float(p1[k]) - float(p0[k])) / dt * lead for k in ("x", "y", "z")]
        remaining = [float(goal[k]) - float(p1[k]) for k in ("x", "y", "z")]
        ahead, left = math.sqrt(sum(d * d for d in delta)), math.sqrt(sum(r * r for r in remaining))
        if ahead > left:
            delta = remaining
        x, y, z = (float(p1[k]) + d for k, d in zip(("x", "y", "z"), delta, strict=True))
        return self._pose(x, y, z, _orientation(p1))

    def _pose(self, x: float, y: float, z: float, orient: Pose | None = None) -> Pose:
        """A TIP target with the observation pose's orientation unless one is supplied."""
        return {"x": float(x), "y": float(y), "z": float(z), **(_orientation(self._home) if orient is None else orient)}

    def _at_home(self) -> bool:
        pose = self._binding.read_pose()
        return math.dist([float(pose[k]) for k in ("x", "y", "z")], [self._home[k] for k in ("x", "y", "z")]) <= (
            self._cfg.observe_tol_mm
        ) and all(
            axis in pose and abs(_ang_diff(pose[axis], angle)) <= 3.0
            for axis, angle in _orientation(self._home).items()
        )

    def _open_async(self) -> _Opening | None:
        """Start opening the gripper in the background; None if it is already open."""
        if self._gripper_open is True:
            return None
        errors: list[BaseException] = []
        step = self._begin("open_gripper", {})
        finish = self._register("live.open_gripper")

        def work() -> None:
            try:
                with step:
                    step.output = self._command_gripper("open_gripper")
            except BaseException as exc:  # re-raised on the executor thread by _join_open
                errors.append(exc)
            finally:
                finish()

        return self._start_thread(work, "live-gripper", finish), errors

    def _join_open(self, opening: _Opening | None) -> None:
        """Wait for a background open; its failure becomes this thread's failure."""
        if opening is None:
            return
        thread, errors = opening
        while thread.is_alive():
            thread.join(_POLL_S)
            self._check_token()
        if errors:
            raise errors[0]
        self._gripper_open = True

    def _ensure_open(self) -> None:
        if self._gripper_open is not True:
            self._grip("open_gripper")
            self._gripper_open = True

    # ------------------------------------------------------------------ plan reading
    def _next_target(self, state: BeliefState) -> SceneObject | None:
        objects = {item.id: item for item in state.scene}
        remaining = [objects[i] for i in TaskBelief.remaining(state) if i in objects]
        unlocated = [item for item in remaining if item.grasp is None or item.cut_edges]
        if unlocated:
            names = "、".join(item.description for item in unlocated)
            self._emit("live_status", {"text": f"有目标没能定位到三维位置，跳过：{names}", "note": True})
            self._belief.apply(lambda s: {"failed": s.failed | {item.id for item in unlocated}})
        located = [(item, item.grasp) for item in remaining if item.grasp is not None and not item.cut_edges]
        if not located:
            return None
        by_id = {item.id: item for item, _grasp in located}
        for preferred in (state.next_up, state.current):
            if preferred in by_id:
                return by_id[preferred]
        if state.ordered:  # the user gave an order: keep it, even past nearer objects
            return located[0][0]
        here = self._binding.read_pose()
        xy = (float(here["x"]), float(here["y"]))
        return min(located, key=lambda item: math.dist(xy, item[1][:2]))[0]

    @staticmethod
    def _destination(state: BeliefState) -> SceneObject | None:
        return next((item for item in state.scene if item.id == state.destination and item.place is not None), None)

    def _emit_plan(self) -> None:
        state = self._belief.view
        names = {item.id: item.description for item in state.scene}
        self._emit(
            "live_plan",
            {
                "targets": [names.get(t, t) for t in TaskBelief.remaining(state)],
                "done": [names.get(t, t) for t in sorted(state.done)],
                "pending_review": state.awaiting_review,
            },
        )

    # ------------------------------------------------------------------ waiting / failure
    def _wait(self, predicate: Callable[[BeliefState], bool]) -> None:
        while not self._belief.wait_for(predicate, timeout=_POLL_S):
            self._check_token()
        self._check_token()

    def _check_token(self) -> None:
        if self._token is not None:
            self._token.raise_if_set()

    def _recover(self, exc: Exception) -> None:
        """A pick failed: report, go on with the rest of the plan, and return to a safe pose without dropping a payload.

        One failure does not end the task: the object being worked on fails, to be tried once more
        if the look after the task shows it again, as one found out of reach is, and the other
        targets stay planned (bench 2026-12-03: an error on the way home after a release gave up
        a pen not yet touched). A second failure of the same task with nothing done between gives
        the plan up like a cancel's: what fails again for no object's reason would only fail again.
        """
        self.busy = True
        self._check_token()
        logger.warning("[live] pick-place failed: %s: %s", type(exc).__name__, exc)
        state = self._belief.view
        # A failed hardware call can leave the fingers holding something before belief is updated.
        # Only a confirmed empty hand may be opened or homed during recovery.
        possibly_holding = read_holding_payload(self._session) is not False
        self._emit("live_status", {"text": f"执行出错：{exc}"})
        mark = (state.message_seq, state.done)
        again, self._failed_at = self._failed_at == mark, mark
        # A look that failed on the way to the observation pose is not retried on its own
        # (that would repeat the failing move); the next task message asks again.
        if again:
            self._worked = False
            self._belief.apply(
                lambda s: {
                    "targets": (),
                    "current": None,
                    "closing_on": None,
                    "awaiting_review": False,
                    "perception_needed": False,
                    "given_up": s.given_up | s.failed,
                }
            )
        else:
            self._belief.apply(
                lambda s: {
                    "failed": s.failed | ({s.current} if s.current is not None and s.current not in s.done else set()),
                    "current": None,
                    "closing_on": None,
                    "perception_needed": False,
                }
            )
        released, homed = recover_session(
            self._session, release=not possibly_holding, home=not possibly_holding, log_prefix="[live] recover"
        )
        self._gripper_open = None  # recovery is best-effort and does not prove that the jaws settled
        if released:
            self._belief.update(holding=None)
        self._emit("live_error", {"error": f"{type(exc).__name__}: {exc}", "homed": homed, "released": released})
        if possibly_holding or read_holding_payload(self._session) is True:
            raise LiveMotionError("恢复后夹爪仍可能夹持物体，请处理后再开始实时对话") from exc


def _no_work() -> None:
    """Completion callback of work that was not registered (no token)."""


def _version_changed(seen: int, state: BeliefState) -> bool:
    return state.version != seen


def _located_remaining(state: BeliefState) -> set[str]:
    located = {item.id for item in state.scene if item.grasp is not None and not item.cut_edges}
    return {t for t in TaskBelief.remaining(state) if t in located}


def _has_work(state: BeliefState) -> bool:
    """Whether the plan gives the arm something to do: a located target left, or a review to come."""
    return state.awaiting_review or bool(_located_remaining(state))


def _dropped(obj_id: str, state: BeliefState) -> bool:
    """The object left the plan (or failed)."""
    return obj_id not in state.targets or obj_id in state.failed


def _superseded(obj_id: str, state: BeliefState) -> bool:
    """Before the grasp: the object left the plan, or the latest message asked for another one first."""
    if _dropped(obj_id, state):
        return True
    return state.next_up not in (None, obj_id) and state.next_up in _located_remaining(state)


def _put_aside(obj_id: str, state: BeliefState) -> bool:
    """In hand: the object left the plan, or the latest message wants another one before it."""
    return _superseded(obj_id, state) if state.before_held else _dropped(obj_id, state)


def _summary(output: Any) -> str:
    """A bounded text form of a step's result, like the stepagent path's ``summarize_output``."""
    text = output if isinstance(output, str) else repr(output)
    return text if len(text) <= _MAX_OUTPUT else text[:_MAX_OUTPUT] + "…"


def _fmt(pose: Pose) -> str:
    return "(" + ", ".join(f"{pose[k]:.0f}" for k in ("x", "y", "z") if k in pose) + ")"
