# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""``LiveDialog`` — orchestration of the live mode on one connected session.

Threads and who owns what (``design/live-dialog.md``):

* the caller's thread runs :class:`LiveExecutor` — the only thread touching hardware;
* the arbiter thread turns each message into a ``TaskBelief`` change on the critical
  path (local decision server, tens of ms);
* a small pool runs cloud work off the critical path (full target set, short replies) and
  merges a review only if no newer message has arrived;
* a heartbeat keeps the decision GPU out of its idle clocks.

The session's connection and cleanup stay with the caller (``ChatEngine``).
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.config import ModelSpec
from jiuwensymbiosis.agent.live.belief import BeliefState, SceneObject, TaskBelief, scene_from_located
from jiuwensymbiosis.agent.live.body import require_live_support
from jiuwensymbiosis.agent.live.cloud import CloudModel
from jiuwensymbiosis.agent.live.config import LiveConfig
from jiuwensymbiosis.agent.live.decide import TASK_OPS, Decider
from jiuwensymbiosis.agent.live.executor import LiveExecutor
from jiuwensymbiosis.agent.live.jev import JevClient
from jiuwensymbiosis.agent.live.review import Reviewer
from jiuwensymbiosis.errors import InferenceServiceError
from jiuwensymbiosis.perception.inventory import ROBOT_FINGER
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["LiveDialog"]

Emit = Callable[[str, Any], None]
_OBSERVATION_WAIT_MARGIN_S = 15.0


@dataclass
class _TaskRequest:
    received: float
    text: str
    op: str
    retried: bool
    seq: int | None = None
    waiting_since: float | None = None


class LiveDialog:
    """Accepts messages at any time and keeps the arm doing what the latest messages mean."""

    def __init__(
        self,
        session: Any,
        config: LiveConfig,
        model_spec: ModelSpec,
        *,
        emit: Emit,
        token: CancelToken | None = None,
        jev: JevClient | None = None,
        cloud: CloudModel | None = None,
    ) -> None:
        body = require_live_support(session)
        self._locator = body.locator
        self._token = token or CancelToken()
        self._cfg = config
        self._emit = emit
        self._jev = jev or JevClient(
            config.decision_url, config.decision_model, timeout_s=config.decision_timeout_s, cancel_token=self._token
        )
        try:
            self._cloud = cloud or CloudModel(
                api_base=model_spec.api_base,
                api_key=model_spec.api_key,
                model_name=model_spec.model_name,
                timeout_s=config.reviewer_timeout_s,
                image_timeout_s=config.vlm_timeout_s,
                verify_ssl=model_spec.verify_ssl,
                request_extra=config.cloud_request_extra,
                cancel_token=self._token,
            )
        except BaseException:
            self._jev.close()
            raise
        self.belief = TaskBelief()
        self._decider = Decider(self._jev)
        self._reviewer = Reviewer(self._cloud)
        # Arrival time, text, and the original task sequence if this is an automatic retry.
        self._inbox: queue.Queue[tuple[float, str, int | None]] = queue.Queue()
        self._inbox_changed = threading.Condition()
        self._tasks: deque[_TaskRequest] = deque()
        self._last_pause = 0.0
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="live-cloud")
        self._stop = threading.Event()
        self._pending: tuple[int, str] | None = None
        self._executor = LiveExecutor(
            session, self.belief, config, body=body, emit=emit, perceive=self._perceive, token=self._token
        )

    # ------------------------------------------------------------------ public
    def submit(self, text: str) -> None:
        """Queue one user message (any thread, any time)."""
        with self._inbox_changed:
            self._inbox.put((time.perf_counter(), text, None))

    @property
    def busy(self) -> bool:
        """Whether the arm is working on a plan (or messages are still being decided)."""
        state = self.belief.view
        return (
            self._executor.busy
            or bool(self._inbox.unfinished_tasks)
            or bool(self._tasks)
            or state.awaiting_review
            or state.looking
            or state.perception_needed
        )

    def run(self, *, on_ready: Callable[[], None]) -> None:
        """Check the decision service, then serve until the conversation stops."""
        workers = []
        try:
            self._check_decision_server()
            self._token.raise_if_set()
            for target in (self._arbiter, self._heartbeat):
                worker = threading.Thread(target=target, name=f"live{target.__name__}", daemon=True)
                worker.start()
                workers.append(worker)
            on_ready()
            self._executor.run()
        finally:
            self._stop.set()
            self._token.set()
            self.belief.wake()
            for worker in workers:
                worker.join(timeout=0.2)
            self._pool.shutdown(wait=False, cancel_futures=True)
            try:
                self._jev.close()
            finally:
                self._cloud.close()

    def _arbiter(self) -> None:
        while not self._stop.is_set():
            try:
                request = self._inbox.get(timeout=0.02 if self._tasks else 0.1)
            except queue.Empty:
                request = None
            try:
                self._token.raise_if_set()
                if request is None:
                    self._advance_task()
                else:
                    t_in, text, retry_of = request
                    if retry_of is None or retry_of == self.belief.view.message_seq:
                        self._handle(t_in, text, retried=retry_of is not None)
            except RunCancelled:
                logger.debug("[live] decision cancelled as the conversation ended")
                return
            except Exception as exc:
                logger.warning("[live] message not handled: %s: %s", type(exc).__name__, exc)
                self._emit("live_error", {"error": f"没能理解这句话：{type(exc).__name__}: {exc}"})
            finally:
                if request is not None:
                    with self._inbox_changed:
                        self._inbox.task_done()
                        self._inbox_changed.notify_all()

    def _handle(self, t_in: float, text: str, *, retried: bool = False) -> None:
        if not retried:
            self._emit("user_said", {"text": text})
        op = self._decider.classify(text)
        if op == "pause":
            self._last_pause = t_in
            self.belief.update(paused=True)
            self._decided(t_in, text, op, "暂停")
        elif op == "resume":
            self.belief.update(paused=False)
            self._decided(t_in, text, op, "继续")
        elif op == "cancel":
            self.belief.apply(
                lambda s: {
                    "message_seq": s.message_seq + 1,
                    "scene_stale": s.scene_stale or s.looking,
                    "targets": (),
                    "paused": False,
                    "awaiting_review": False,
                    "given_up": s.given_up | s.failed,
                }
            )
            self._tasks.clear()
            self._decided(t_in, text, op, "取消任务")
        elif op in TASK_OPS:
            seq = None if self._tasks else self.belief.next_message()
            self._tasks.append(_TaskRequest(t_in, text, op, retried, seq=seq))
            if self._inbox.empty():
                self._advance_task()
        else:
            self._decided(t_in, text, op, "任务不变")
            self._pool.submit(self._answer, text)

    def _advance_task(self) -> None:
        """Let a scene-dependent task wait while the arbiter continues handling input."""
        if not self._tasks:
            return
        task = self._tasks[0]
        if task.seq is None:
            task.seq = self.belief.next_message()
        state = self.belief.view
        now = time.perf_counter()
        if state.scene_ready:
            try:
                done = self._task(task, task.seq, state)
            except Exception:
                self._tasks.popleft()
                self.belief.update(awaiting_review=False)
                raise
            if done:
                self._tasks.popleft()
            return
        if task.waiting_since is None:
            task.waiting_since = now
            requested = self.belief.apply(
                lambda current: (
                    {"perception_needed": True}
                    if not (current.scene_ready or current.looking or current.perception_needed)
                    else None
                )
            )
            if requested is not None:
                self._emit("live_status", {"text": "先看一下桌面…"})
            return
        waiting = state.looking or state.perception_needed
        if not waiting or now - task.waiting_since >= self._cfg.vlm_timeout_s + _OBSERVATION_WAIT_MARGIN_S:
            self._tasks.popleft()
            self.belief.update(awaiting_review=False)
            self._emit("live_error", {"error": "没能看清桌面，无法执行这条指令"})

    def _task(self, task: _TaskRequest, seq: int, state: BeliefState) -> bool:
        t_in, text, op, retried = task.received, task.text, task.op, task.retried
        waited_s = 0.0 if task.waiting_since is None else time.perf_counter() - task.waiting_since
        if op != "remove":
            if not state.destination_confirmed or len(state.containers) > 1:
                # First task in this scene: the container comes from the user's words, before
                # it is excluded from the candidates (~30 ms, once).
                try:
                    named = self._decider.destination_for(list(state.scene), set(state.containers), text)
                except InferenceServiceError as exc:  # keep the perception-time guess; ask again next time
                    logger.warning("[live] destination check failed, keeping %s: %s", state.destination, exc)
                else:
                    self._set_destination(named, state)
                    latest = self.belief.view
                    if not latest.scene_ready or latest.observation_id != state.observation_id:
                        return False
                    state = latest
        candidates = TaskBelief.table_objects(state)
        ids = {item.id for item in candidates}
        current = state.holding or state.current
        current = current if current in ids else None
        before = tuple(TaskBelief.remaining(state))
        plan: dict[str, Any]
        relook = False
        if op == "remove":
            drop = current is not None and current in before and self._decider.drops_current(candidates, current, text)
            plan = {"targets": tuple(t for t in before if not (drop and t == current))}
            action = f"不再拿 {_desc(candidates, current)}" if drop else "当前物体不变"
            # A failed object is no candidate any more, but the task still wants it (to look for
            # it again after the next look): the remove may name it. Rare, so asked here (~25 ms each).
            failed = TaskBelief.to_retry(state)
            if failed:
                table = [item for item in state.scene if item.id != state.destination and item.id not in state.done]
                let_go = frozenset(
                    item.id for item in failed if self._decider.drops(table, item.id, text, handling=current)
                )
                plan["given_up"] = state.given_up | let_go
        else:
            first = self._decider.first_target(candidates, current, text, op)
            hand = TaskBelief.in_hand(state)
            held = hand if hand in ids else None
            # An add keeps the object in hand; ask whether the new one goes before it (~25 ms,
            # only then). A replace drops it, so it is put back anyway.
            switching = first.kind == "go" and held is not None and first.target not in (None, held)
            before_held = (
                switching and op == "add" and self._decider.before_held(candidates, str(held), str(first.target), text)
            )
            chosen: list[str | None]
            if first.kind == "keep":
                chosen = [current] if op == "replace" else list(before)
                action = f"继续拿 {_desc(candidates, current)}"
            elif first.kind == "go":
                chosen = [first.target] if op == "replace" else [first.target, *before]
                action = f"去拿 {_desc(candidates, first.target)}"
                if switching:
                    in_hand = _desc(candidates, held)
                    if op == "add" and not before_held:
                        action = f"放好 {in_hand} 再{action}"
                    else:
                        action = f"把 {in_hand} 放回原处，{action}"
            else:
                # "Nothing on the table matches" is often a misheard word the cloud review can
                # still read; the table is looked at again only if the review finds nothing either.
                relook = self._decider.none_is_confident(first) and not retried
                chosen = [] if op == "replace" else list(before)
                action = "桌上没找到符合描述的物体，等待复核" if self._decider.none_is_confident(first) else "等待复核"
            # "go" means what the decision says, also for an add: that object is fetched next.
            plan = {
                "targets": tuple(dict.fromkeys(t for t in chosen if t)),
                "next_up": first.target if first.kind == "go" else None,
                "before_held": before_held,
                "ordered": False,  # until the review says the message gave an order
            }
        paused = state.paused and self._last_pause > t_in
        if not self._commit(state, new_task=op == "replace", **plan, paused=paused, awaiting_review=True):
            # A look or grasp changed what this task was decided on. Let queued input
            # run first, then decide again on a fresh snapshot.
            return False
        self._decided(t_in, text, op, action, waited_s)
        self._pool.submit(self._review, seq, t_in, state, candidates, current, before, text, relook)
        return True

    def _commit(self, decided_on: BeliefState, *, new_task: bool = False, **changes: Any) -> bool:
        """Apply a plan decided on ``decided_on``'s scene and hand, unless a look or a grasp changed them since.

        The hand matters because the executor stops giving up an object for another one at
        the moment it starts closing on it (``closing_on``, set atomically with its last such
        check): a plan committed before that turns the arm away, one decided with the hand
        empty but committed after would let the object it now holds wait for nothing.
        ``new_task`` lets go of every object failed so far, also one that failed meanwhile.
        """
        hand = TaskBelief.in_hand(decided_on)

        def unless_changed(s: BeliefState) -> dict[str, Any] | None:
            same_scene = s.observation_id == decided_on.observation_id and s.scene == decided_on.scene
            if not s.scene_ready or not same_scene or TaskBelief.in_hand(s) != hand:
                return None
            return {**changes, "given_up": s.given_up | s.failed} if new_task else changes

        return self.belief.apply(unless_changed) is not None

    def _decided(self, t_in: float, text: str, op: str, action: str, waited_s: float = 0.0) -> None:
        self._emit(
            "live_decision",
            {
                "text": text,
                "op": op,
                "action": action,
                "ms": round((time.perf_counter() - t_in) * 1000.0, 1),
                # Part of ``ms`` spent waiting for a look at the table, not deciding.
                "wait_ms": round(waited_s * 1000.0, 1),
            },
        )

    # ------------------------------------------------------------------ cloud work
    def _review(
        self,
        seq: int,
        t_in: float,
        decided_on: BeliefState,
        candidates: list[SceneObject],
        current: str | None,
        before: tuple[str, ...],
        text: str,
        relook: bool = False,
    ) -> None:
        """Merge the cloud's full target set; with ``relook``, look again if it finds nothing new either."""

        def current_review(state: BeliefState) -> bool:
            same_scene = state.observation_id == decided_on.observation_id and state.scene == decided_on.scene
            return state.scene_ready and same_scene and state.message_seq == seq

        def look_again() -> dict[str, Any]:
            self._pending = (seq, text)  # decided anew on the new inventory, once (``retried``)
            return {"perception_needed": True}

        try:
            found = self._reviewer.full_set(candidates, current, before, text)
            ids = found.ids
        except RunCancelled:
            logger.debug("[live] target review cancelled as the conversation ended")
            return
        except Exception as exc:  # review is an improvement; the first decision stands
            logger.warning("[live] review failed: %s: %s", type(exc).__name__, exc)
            self.belief.apply(
                lambda s: {"awaiting_review": False, **(look_again() if relook else {})} if current_review(s) else None
            )
            self._emit("live_status", {"text": "复核没有结果，按初步判断执行", "note": True})
            return

        def merge(state: BeliefState) -> dict[str, Any] | None:
            if not current_review(state):
                return None  # a newer message owns the plan now
            if found.ordered:  # the user's order ("先把笔…": both pens, then the rest)
                targets = tuple(ids)
            else:
                targets = tuple(sorted(ids, key=lambda i: (i != state.current, i != state.next_up)))
            changes: dict[str, Any] = {"targets": targets, "awaiting_review": False, "ordered": found.ordered}
            hand = TaskBelief.in_hand(state)
            if found.ordered and hand in targets and targets[0] != hand:
                # The user's order puts another object before the one in hand, which the
                # decision model can read as "also" ("先把笔…" while holding the banana).
                changes.update(next_up=targets[0], before_held=True)
            if relook and not set(ids) - set(before):
                changes.update(look_again())
            return changes

        if self.belief.apply(merge) is None:
            return
        names = {item.id: item.description for item in candidates}
        self._emit(
            "live_plan",
            {
                "targets": [names.get(i, i) for i in ids],
                "done": [],
                "pending_review": False,
                "review_ms": round((time.perf_counter() - t_in) * 1000.0),
            },
        )

    def _set_destination(self, dest_id: str | None, state: BeliefState) -> bool:
        """Adopt the destination the user named (``None`` keeps the current guess); True if it changed."""
        dest = next((item for item in state.scene if item.id == dest_id and item.id in state.containers), None)
        if dest is None:
            self.belief.apply(
                lambda s: (
                    {"destination_confirmed": True}
                    if s.scene_ready and s.observation_id == state.observation_id and s.scene == state.scene
                    else None
                )
            )
            return False
        inside = frozenset(item.id for item in state.scene if item.id != dest.id and _inside(item.box, dest.box))
        changed = dest.id != state.destination
        applied = self.belief.apply(
            lambda s: (
                {
                    "destination": dest.id,
                    "destination_confirmed": True,
                    "done": (s.done - {dest.id}) | inside,
                    "targets": tuple(t for t in s.targets if t != dest.id),
                }
                if s.scene_ready and s.observation_id == state.observation_id and s.scene == state.scene
                else None
            )
        )
        if applied is None:
            return False
        self._decider.destination_text = self._reviewer.destination_text = dest.name
        if changed:
            self._emit("live_status", {"text": f"目的地：{dest.description}"})
        return changed

    def _answer(self, text: str) -> None:
        state = self.belief.view
        names = {item.id: item.description for item in state.scene}
        status = (
            "paused"
            if state.paused
            else f"holding {names.get(state.holding, state.holding)}"
            if state.holding
            else f"heading for {names.get(state.current, state.current)}"
            if state.current
            else "idle"
        )
        try:
            self._emit("assistant", self._reviewer.answer(list(state.scene), status, text))
        except RunCancelled:
            logger.debug("[live] reply cancelled as the conversation ended")
        except Exception as exc:  # a missed chat reply is not a task failure
            logger.info("[live] reply failed: %s", exc)

    # ------------------------------------------------------------------ perception (executor thread)
    def _perceive(self) -> None:
        t0 = time.perf_counter()
        earlier = self.belief.view

        def describe(rgb: Any) -> Any:
            self._emit("frame", rgb)
            # The inventory names the robot's own fingers (see INVENTORY_PROMPT): never located, never objects.
            return [h for h in self._reviewer.inventory(rgb) if ROBOT_FINGER not in h["name"].lower()]

        located = self._locator.locate_inventory(describe)
        scene = scene_from_located(located)
        own = self._decider.robot_parts(scene) if scene else set()
        scene = [item for item in scene if item.id not in own]
        # Only an object the detector confirmed can be the destination: the VLM once listed the
        # shadowed inside of the one box on the table as a second "black box", which became the
        # destination, was looked at, and took the real box's measurement.
        confirmed = {item.id for item in scene if item.source == "detector" and item.place is not None}
        containers = (self._decider.containers(scene) & confirmed) if scene else set()
        # Objects the task still wants that failed on the last look: tried once more if this
        # look shows them again, into the container the task named.
        retry = TaskBelief.to_retry(earlier) if self.belief.view.message_seq == earlier.message_seq else []
        destination = self._same_destination(earlier, scene, containers) if retry else None
        lost = ""
        if retry and destination is None:
            lost = "、".join(item.description for item in retry)
            retry = []
        carried = destination is not None
        if not carried:
            destination = self._decider.destination(scene, containers)
        dest = next((item for item in scene if item.id == destination), None)
        inside = frozenset(
            item.id for item in scene if dest is not None and item.id != dest.id and _inside(item.box, dest.box)
        )
        table = [item for item in scene if item.id != destination and item.id not in inside]
        found = [(item, self._decider.same_object(table, item)) for item in retry]
        targets = tuple(dict.fromkeys(i for _, i in found if i is not None))
        retry_targets: tuple[str, ...] = ()
        installed = False

        def install(state: BeliefState) -> dict[str, Any]:
            nonlocal retry_targets, installed
            if state.scene_stale:
                # The previous scene's IDs still own its task state. Preserve those
                # fields and require a fresh look before another task can use coordinates.
                return {"scene_stale": True, "perception_needed": bool(self._tasks)}
            installed = True
            if state.message_seq == earlier.message_seq:
                retry_targets = targets
            return {
                "scene": tuple(scene),
                "destination": destination,
                "containers": frozenset(containers),
                "done": inside,
                "failed": frozenset(),
                "given_up": frozenset(),
                "retried": frozenset(retry_targets),
                "targets": retry_targets,
                "current": None,
                "next_up": None,
                "before_held": False,
                "ordered": False,
                "perception_needed": False,
                "awaiting_review": False,
                "destination_confirmed": carried,
            }

        with self._inbox_changed:
            # Classify messages received during the look before publishing its result.
            while self._inbox.unfinished_tasks:
                self._token.raise_if_set()
                self._inbox_changed.wait(timeout=0.1)
            self._token.raise_if_set()
            self.belief.apply(install)
            if not installed:
                self._pending = None
                return
        if dest is not None:
            self._decider.destination_text = self._reviewer.destination_text = dest.name
        self._emit(
            "live_scene",
            {
                "objects": [
                    {
                        "id": item.id,
                        "name": item.description,
                        "position": item.position,
                        "located": item.grasp is not None,
                    }
                    for item in scene
                ],
                "destination": dest.description if dest else None,
                "in_destination": sorted(inside),
                "ignored_robot_parts": sorted(own),
                "ms": round((time.perf_counter() - t0) * 1000.0),
            },
        )
        names = {item.id: item.description for item in scene}
        if lost:
            self._emit("live_status", {"text": f"重新观察后没认出原来的目的地，不再尝试：{lost}", "note": True})
        if retry_targets:
            retry_names = [names[item_id] for item_id in retry_targets]
            again = "、".join(retry_names)
            self._emit("live_status", {"text": f"重新观察后再试一次：{again}", "note": True})
            self._emit("live_plan", {"targets": retry_names, "done": [], "pending_review": False})
        missing = "、".join(item.description for item, i in found if i is None)
        if missing:
            self._emit("live_status", {"text": f"重新观察后没在桌上认出 {missing}，不再尝试", "note": True})
        with self._inbox_changed:
            pending, self._pending = self._pending, None
            if pending and self.belief.view.message_seq == pending[0] and not self._inbox.unfinished_tasks:
                self._inbox.put((time.perf_counter(), pending[1], pending[0]))

    def _same_destination(self, earlier: BeliefState, scene: list[SceneObject], containers: set[str]) -> str | None:
        """The container the earlier task named, in a new look (the only one there, or recognised)."""
        old = next((item for item in earlier.scene if item.id == earlier.destination), None)
        eligible = [item for item in scene if item.id in containers]
        if old is None or not eligible:
            return None
        if len(eligible) == 1:
            return eligible[0].id
        return self._decider.same_object(eligible, old)

    # ------------------------------------------------------------------ decision server
    def _check_decision_server(self) -> None:
        try:
            for _ in range(3):  # also warms the GPU out of its idle clocks
                self._jev.noul("ping", "Is this a ping?")
        except InferenceServiceError as exc:
            raise InferenceServiceError(f"决策服务不可用：{exc}", service="decision", code=exc.code) from exc

    def _heartbeat(self) -> None:
        while not self._stop.wait(self._cfg.heartbeat_s):
            self._jev.ping(self._cfg.heartbeat_s)


def _desc(scene: list[SceneObject], obj_id: str | None) -> str:
    return next((item.description for item in scene if item.id == obj_id), obj_id or "")


def _inside(box: tuple[float, ...] | None, outer: tuple[float, ...] | None) -> bool:
    """Whether a box's centre lies within ``outer`` (image space): already in the container."""
    if box is None or outer is None:
        return False
    if len(box) < 4 or len(outer) < 4:
        return False
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]
