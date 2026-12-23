# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""LiveExecutor against a speed-limited simulated arm: preemption, put-back, safety, cancel, recovery."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from jiuwensymbiosis.agent.cancel import CancelToken, RunCancelled
from jiuwensymbiosis.agent.live import LiveExecutor, SceneObject, TaskBelief, require_live_support
from jiuwensymbiosis.perception.camera import FRAME_TIMEOUT_MS

from .fakes import GEOMETRY, HOME, make_session, wait_until

SCENE = tuple(
    SceneObject(f"o{i}", name, "c", "p", grasp=GEOMETRY[name][0], place=GEOMETRY[name][1])
    for i, name in enumerate(("banana", "strawberry", "tape", "box"), start=1)
)
BOX_PLACE = GEOMETRY["box"][1]


class Harness:
    def __init__(self, config, *, targets=(), z_min_safe=0.0, speed=2500.0, reach_z=None, scene=SCENE, hooks=None):
        self.session = make_session(z_min_safe=z_min_safe, speed=speed, reach_z=reach_z)
        for name, hook in (hooks or {}).items():
            setattr(self.session.api, name, hook)
        self.belief = TaskBelief()
        self.belief.update(scene=scene, destination="o4", targets=tuple(targets))
        self.events: list[tuple[str, dict]] = []
        self.on_event = None  # called on the emitting thread with every event, after it is recorded
        self.perceived = 0
        self.token = CancelToken()
        self.executor = LiveExecutor(
            self.session,
            self.belief,
            config,
            body=require_live_support(self.session),
            emit=self._emit,
            perceive=self._perceive,
            token=self.token,
        )
        self.outcome: list[object] = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _emit(self, tag, payload):
        self.events.append((tag, payload))
        if self.on_event is not None:
            self.on_event(tag, payload)

    def _perceive(self):
        self.perceived += 1
        self.belief.update(perception_needed=False)

    def _run(self):
        try:
            self.executor.run()
        except RunCancelled:
            self.outcome.append("cancelled")
        except Exception as exc:  # surfaced through the assertion in stop()
            self.outcome.append(exc)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.token.set()
        self.thread.join(2.0)
        assert not self.thread.is_alive()
        assert self.outcome == ["cancelled"]

    @property
    def api(self):
        return self.session.api

    def grip_events(self, kind):
        return [pos for k, pos in self.api.events if k == kind]

    def tagged(self, tag):
        return [payload for t, payload in self.events if t == tag]


def _near(pos, xyz, tol=4.0):
    return math.dist(pos, xyz) <= tol


def _steps(h):
    started = {p["index"]: p for tag, p in h.events if tag == "step_started"}
    finished = {p["index"]: p for tag, p in h.events if tag == "step_finished"}
    return started, finished


def test_every_target_is_picked_and_released_over_the_destination(live_config):
    h = Harness(live_config, targets=("o1", "o2")).start()
    assert wait_until(lambda: h.belief.view.done >= {"o1", "o2"} and h.perceived, timeout=10)
    h.stop()
    closes = h.grip_events("close")
    assert any(_near(p, GEOMETRY["banana"][0]) for p in closes)
    assert any(_near(p, GEOMETRY["strawberry"][0]) for p in closes)
    assert len([p for p in h.grip_events("open") if _near(p, BOX_PLACE)]) == 2
    assert ("live_done", {}) in h.events  # back at the observation pose, inventory refreshed
    assert _near(h.session.arm.pos, HOME)


def test_every_motion_and_gripper_command_is_reported_as_a_finished_step(live_config):
    h = Harness(live_config, targets=("o1",)).start()
    assert wait_until(lambda: any(tag == "live_done" for tag, _ in h.events), timeout=10)
    h.stop()
    started, finished = _steps(h)
    assert started and started.keys() == finished.keys()  # every step that starts also finishes
    tools = [started[i]["tool"] for i in sorted(started)]
    assert {"open_gripper", "close_gripper", "servo_to", "servo_home", "locate_inventory"} <= set(tools)
    assert tools.index("close_gripper") < len(tools) - 1 - tools[::-1].index("open_gripper")  # release after grasp
    assert all(finished[i]["ok"] and finished[i]["duration_s"] >= 0.0 for i in finished)
    descents = [
        started[i]["params"] for i in started if started[i]["tool"] == "servo_to" and started[i]["params"]["precise"]
    ]
    assert any(_near((d["x"], d["y"], d["z"]), GEOMETRY["banana"][0]) for d in descents)


def test_the_arm_does_not_wait_for_the_operators_preview_frame(live_config):
    # Bench 2026-12-03: the wrist camera dropped as the fingers closed on a pen; it was opened again
    # inside the preview grab, and the arm stood 6 s with the pen pressed on the table.
    h = Harness(live_config, targets=("o1",))
    camera_back = threading.Event()
    grabs: list[float] = []

    def reopening():
        grabs.append(time.monotonic())
        camera_back.wait(10.0)
        return SimpleNamespace(rgb="frame")

    h.session.env.get_observation = reopening
    h.start()
    try:
        # Carried and put down while the grasp's frame is still being grabbed; the release's is not queued.
        assert wait_until(lambda: "o1" in h.belief.view.done, timeout=5)
        assert len(grabs) == 1 and not h.tagged("frame")
        # The grab is hardware work the session's cleanup must wait for.
        assert "live.preview_frame" in h.token.pending_work
    finally:
        camera_back.set()
    assert wait_until(lambda: h.tagged("frame"))
    h.stop()
    assert not h.token.pending_work


def test_the_end_of_a_run_waits_for_a_stuck_preview_frame_at_most_one_camera_read(live_config, caplog):
    # A camera opened again inside the grab can take far longer than a read; the session's cleanup waits for that.
    caplog.set_level(logging.WARNING, logger="jiuwensymbiosis")
    h = Harness(live_config, targets=("o1",))
    camera_back = threading.Event()

    def reopening():
        camera_back.wait(30.0)
        return SimpleNamespace(rgb="frame")

    h.session.env.get_observation = reopening
    h.start()
    try:
        assert wait_until(lambda: "o1" in h.belief.view.done, timeout=5)  # the grasp's frame is still being grabbed
        h.token.set()
        h.thread.join(FRAME_TIMEOUT_MS / 1000.0 + 1.0)
        assert not h.thread.is_alive() and h.outcome == ["cancelled"]
        assert "live.preview_frame" in h.token.pending_work  # left to the session's cleanup
        assert any("preview frame grab still running" in r.getMessage() for r in caplog.records)
    finally:
        camera_back.set()
    assert h.token.wait_for_idle(2.0)
    assert not h.tagged("frame")  # the run that would have shown it has ended


def test_a_motion_abandoned_by_a_changed_plan_is_an_interrupted_step_not_a_failure(live_config):
    h = Harness(live_config, targets=("o3",), speed=600.0).start()
    assert wait_until(lambda: h.belief.view.current == "o3" and len(h.session.arm.commands) > 3)
    h.belief.update(targets=("o1",))
    assert wait_until(lambda: "o1" in h.belief.view.done, timeout=10)
    h.stop()
    _started, finished = _steps(h)
    # Ending the conversation may also cut the last motion short; only the plan change is checked here.
    diverted = [p for p in finished.values() if p.get("interrupted") and p["output"] != "对话已结束"]
    assert diverted and all(p["ok"] and p["tool"] == "servo_to" for p in diverted)
    assert not any(not p["ok"] for p in finished.values())


def test_pause_stops_ahead_without_coming_back_and_resume_finishes(live_config):
    h = Harness(live_config, targets=("o3",), speed=600.0).start()
    assert wait_until(lambda: len(h.session.arm.commands) > 3)
    h.belief.update(paused=True)
    paused_at = time.monotonic()
    time.sleep(0.4)
    arm = h.session.arm
    held = list(arm.pos)
    sent = len(arm.commands)
    time.sleep(0.2)
    assert arm.pos == held and len(arm.commands) == sent  # nothing moves or is sent while paused
    after = [p for t, p in arm.trace if t >= paused_at]
    dist = [math.dist(after[0], p) for p in after]
    assert all(b >= a - 1e-6 for a, b in zip(dist, dist[1:], strict=False))  # never reverses toward the start
    h.belief.update(paused=False)
    assert wait_until(lambda: "o3" in h.belief.view.done, timeout=10)
    h.stop()


def test_dropping_the_target_before_the_grasp_retreats_and_goes_for_the_new_one(live_config):
    h = Harness(live_config, targets=("o3",), speed=600.0).start()
    assert wait_until(lambda: h.belief.view.current == "o3" and len(h.session.arm.commands) > 3)
    h.belief.update(targets=("o1",))
    assert wait_until(lambda: "o1" in h.belief.view.done, timeout=10)
    h.stop()
    closes = h.grip_events("close")
    assert not any(_near(p, GEOMETRY["tape"][0]) for p in closes)
    assert any(_near(p, GEOMETRY["banana"][0]) for p in closes)


def test_dropping_the_held_object_puts_it_back_where_it_was(live_config):
    h = Harness(live_config, targets=("o3",), speed=600.0).start()
    assert wait_until(lambda: h.belief.view.holding == "o3")
    h.belief.update(targets=())
    assert wait_until(lambda: h.belief.view.holding is None and h.perceived, timeout=10)
    h.stop()
    opens_after_close = h.grip_events("open")[-1:]
    assert opens_after_close and _near(opens_after_close[0], GEOMETRY["tape"][0])
    assert "o3" not in h.belief.view.done


def test_an_unconfirmed_grasp_is_skipped_not_carried(live_config):
    h = Harness(live_config, targets=("o1",))
    h.api.grasp_ok = False
    h.start()
    assert wait_until(lambda: "o1" in h.belief.view.failed, timeout=10)
    h.stop()
    assert not any(_near(p, BOX_PLACE) for p in h.grip_events("open"))


def test_a_close_without_grasp_evidence_counts_as_not_held(live_config, caplog):
    # A successful close says nothing about a payload: carrying nothing to the destination is the failure.
    caplog.set_level(logging.WARNING, logger="jiuwensymbiosis")
    h = Harness(live_config, targets=("o1", "o2"), hooks={"is_grasp_confirmed": None})  # {"ok": True} and no hook
    h.start()
    assert wait_until(lambda: h.belief.view.failed >= {"o1", "o2"}, timeout=10)
    h.stop()
    assert h.belief.view.holding is None and not h.belief.view.done
    assert not any(_near(p, BOX_PLACE) for p in h.grip_events("open"))
    # Told apart from a missed grasp, once per object: a body that never reports evidence skips everything.
    warned = [r.getMessage() for r in caplog.records if "no grasp evidence" in r.getMessage()]
    assert sorted(m.split()[1] for m in warned) == ["o1", "o2"]
    notes = [p["text"] for p in h.tagged("live_status") if p.get("note")]
    assert len(notes) == 2 and all(t.startswith("无法确认是否夹住") for t in notes)


@pytest.mark.parametrize("holding_payload", [True, None])
def test_recovery_ends_the_dialog_when_the_failed_close_may_have_grasped(live_config, holding_payload):
    # The fingers moved before the bus reported failure. The object may be held.
    h = Harness(live_config, targets=("o1",))
    close = h.api.close_gripper

    def close_then_bus_error():
        close()
        h.session.env.holding_payload = holding_payload
        raise RuntimeError("bus timeout after the close")

    h.api.close_gripper = close_then_bus_error
    h.start()
    assert wait_until(lambda: h.tagged("live_error"), timeout=10)
    h.thread.join(2)
    assert not h.thread.is_alive()
    assert len(h.outcome) == 1 and "夹持物体" in str(h.outcome[0])
    assert h.tagged("live_error")[0]["released"] is False
    kinds = [k for k, _ in h.api.events]
    close_index = kinds.index("close")
    assert kinds[close_index:] == ["close"]  # hold position and preserve the payload


def test_recovery_releases_when_the_body_reports_no_payload_though_one_was_confirmed(live_config):
    # The banana slipped out on the way to the box, and the carry failed: nothing is left to keep.
    def servo_to_tip(pose):
        if h.belief.view.holding is not None:
            h.session.env.holding_payload = False
            raise RuntimeError("bus off")
        h.session.arm.command(pose)

    h = Harness(live_config, targets=("o1",), hooks={"servo_to_tip": servo_to_tip})
    h.start()
    assert wait_until(lambda: h.tagged("live_error"), timeout=10)
    h.stop()
    assert h.tagged("live_error")[0]["released"] is True
    kinds = [k for k, _ in h.api.events]
    assert kinds[kinds.index("home") - 1] == "open"


def test_every_streamed_target_passes_the_safety_rail(live_config):
    # A floor above the grasp height: the descent is refused before dispatch, then recovery runs.
    h = Harness(live_config, targets=("o1",), z_min_safe=60.0).start()
    assert wait_until(lambda: h.tagged("live_error"), timeout=10)
    h.stop()
    assert all(goal[2] >= 60.0 - 1e-6 for _, goal in h.session.arm.commands)
    assert any(kind == "home" for kind, _ in h.api.events)
    assert "o1" in h.belief.view.failed and TaskBelief.remaining(h.belief.view) == []  # not tried again at once


def test_ending_the_conversation_stops_within_a_tick_without_recovery_motion(live_config):
    h = Harness(live_config, targets=("o3",), speed=300.0).start()
    assert wait_until(lambda: len(h.session.arm.commands) > 3)
    t0 = time.monotonic()
    h.token.set()
    h.thread.join(1.0)
    assert time.monotonic() - t0 < 0.1
    assert h.outcome == ["cancelled"]
    assert not any(kind in ("home", "close") for kind, _ in h.api.events)


def test_travel_starts_before_the_gripper_has_finished_opening(live_config):
    h = Harness(live_config, targets=("o3",), speed=600.0)
    h.api.open_delay_s = 0.5
    t0 = time.monotonic()
    h.start()
    assert wait_until(lambda: len(h.session.arm.commands) > 0)
    assert time.monotonic() - t0 < 0.3  # moving while the fingers are still opening
    assert "live.open_gripper" in h.token.pending_work  # the session's cleanup waits for the gripper
    assert wait_until(lambda: "o3" in h.belief.view.done, timeout=10)
    h.stop()
    opened = [p for k, p in h.api.events if k == "open"][0]
    closed = [p for k, p in h.api.events if k == "close"][0]
    assert opened[2] > closed[2]  # the fingers were open before the descent reached the object


def test_an_unreachable_target_fails_fast_with_a_clear_reason(live_config):
    # The transit height (the release height, 190) is above what this arm can reach: the firmware ignores it.
    h = Harness(live_config, targets=("o1",), reach_z=100.0)
    h.session.arm.pos = [250.0, 0.0, 90.0]
    h.session.arm.goal = [250.0, 0.0, 90.0]
    t0 = time.monotonic()
    h.start()
    assert wait_until(lambda: h.tagged("live_error"), timeout=6)
    assert time.monotonic() - t0 < live_config.stall_timeout_s + 1.5
    h.stop()
    assert "可达范围" in h.tagged("live_error")[0]["error"]


def _limit_y(limit):
    """A reach judge standing in for joint limits: y beyond ``limit`` is provably out of reach."""
    return lambda poses: [float(p["y"]) <= limit for p in poses]


def test_an_object_beyond_the_arm_limits_is_skipped_without_moving(live_config):
    # The banana at y=60 is out of reach, the strawberry at y=-40 is not.
    h = Harness(live_config, targets=("o1", "o2"), hooks={"tip_reachable": _limit_y(50.0)}).start()
    assert wait_until(lambda: "o2" in h.belief.view.done, timeout=10)
    h.stop()
    assert "o1" in h.belief.view.failed
    assert not any(abs(goal[1] - 60.0) < 1.0 for _, goal in h.session.arm.commands)
    skipped = [p for p in h.tagged("live_status") if "超出机械臂可达范围" in p.get("text", "")]
    assert skipped and skipped[0].get("note") is True  # kept in the conversation record, not only the status line


def test_a_pose_the_body_cannot_judge_does_not_skip_the_object(live_config):
    # Unknown is not unreachable: the arm goes, and a pose it then refuses ends in the stall timeout.
    h = Harness(live_config, targets=("o1",), hooks={"tip_reachable": lambda poses: [None] * len(poses)}).start()
    assert wait_until(lambda: "o1" in h.belief.view.done, timeout=10)
    h.stop()
    assert "o1" not in h.belief.view.failed


def test_reachability_is_judged_along_the_streamed_path(live_config):
    # The judge seeds each waypoint from the previous one, so it must see the lift after the
    # grasp: from a near-singular grasp posture the destination alone solved as unreachable.
    asked: list[tuple[float, float, float]] = []

    def judge(poses):
        asked.extend((p["x"], p["y"], p["z"]) for p in poses)
        return [True] * len(poses)

    h = Harness(live_config, targets=("o1",), hooks={"tip_reachable": judge}).start()
    assert wait_until(lambda: "o1" in h.belief.view.done, timeout=10)
    h.stop()
    gx, gy, gz = GEOMETRY["banana"][0]
    bx, by, zt = BOX_PLACE
    assert asked == [(gx, gy, zt), (gx, gy, gz), (gx, gy, zt), (bx, by, zt)]


def test_travel_happens_at_the_release_height(live_config):
    h = Harness(live_config, targets=("o1",)).start()
    assert wait_until(lambda: "o1" in h.belief.view.done, timeout=10)
    h.stop()
    carried = [goal for _, goal in h.session.arm.commands if goal[2] > GEOMETRY["banana"][0][2] + 1.0]
    assert max(goal[2] for goal in carried) <= max(BOX_PLACE[2], HOME[2]) + 1e-6  # never above start or release


def test_the_object_in_hand_is_placed_before_the_one_asked_for_first(live_config):
    h = Harness(live_config, targets=("o3",), speed=600.0).start()
    assert wait_until(lambda: h.belief.view.holding == "o3")
    h.belief.update(targets=("o1", "o3"), next_up="o1")
    assert wait_until(lambda: h.belief.view.done >= {"o1", "o3"}, timeout=10)
    h.stop()
    kinds = [(k, p) for k, p in h.api.events if k in ("open", "close")]
    first_release = next(i for i, (k, p) in enumerate(kinds) if k == "open" and _near(p, BOX_PLACE))
    banana_grasp = next(i for i, (k, p) in enumerate(kinds) if k == "close" and _near(p, GEOMETRY["banana"][0]))
    assert first_release < banana_grasp  # the tape went into the box first, never back to the table
    assert not any(k == "open" and _near(p, GEOMETRY["tape"][0]) for k, p in kinds)


def test_another_object_asked_for_first_as_the_descent_ends_is_fetched_before_closing(live_config):
    # The plan changes after the descent's last look at it, before the fingers close: the arm
    # still turns away, as it would on the way down, instead of closing on the tape unasked.
    h = Harness(live_config, targets=("o3",), speed=600.0)

    def at_the_tape(tag, payload):
        if tag == "step_finished" and _near(h.session.arm.pos, GEOMETRY["tape"][0]) and h.belief.view.next_up is None:
            h.belief.update(targets=("o1", "o3"), next_up="o1")

    h.on_event = at_the_tape
    h.start()
    assert wait_until(lambda: h.belief.view.done >= {"o1", "o3"}, timeout=15)
    h.stop()
    closes = h.grip_events("close")
    assert _near(closes[0], GEOMETRY["banana"][0]) and len(closes) == 2


def test_the_object_in_hand_is_put_back_when_another_must_go_before_it(live_config):
    h = Harness(live_config, targets=("o3",), speed=600.0).start()
    assert wait_until(lambda: h.belief.view.holding == "o3")
    h.belief.update(targets=("o1", "o3"), next_up="o1", before_held=True)
    assert wait_until(lambda: h.belief.view.done >= {"o1", "o3"}, timeout=15)
    h.stop()
    kinds = [(k, p) for k, p in h.api.events if k in ("open", "close")]
    put_back = next(i for i, (k, p) in enumerate(kinds) if k == "open" and _near(p, GEOMETRY["tape"][0]))
    banana_grasp = next(i for i, (k, p) in enumerate(kinds) if k == "close" and _near(p, GEOMETRY["banana"][0]))
    assert put_back < banana_grasp
    assert sum(k == "close" and _near(p, GEOMETRY["tape"][0]) for k, p in kinds) == 2  # fetched again afterwards


@pytest.mark.parametrize("holding", [True, None])
def test_first_observation_requires_confirmed_empty_gripper(live_config, holding):
    h = Harness(live_config, scene=())
    h.session.env.holding_payload = holding
    h.session.arm.pos = [300.0, 80.0, 200.0]

    h.start()
    h.thread.join(2)
    try:
        assert not h.thread.is_alive()
        assert len(h.outcome) == 1 and "无法确认夹爪空载" in str(h.outcome[0])
    finally:
        h.token.set()
        h.thread.join(2)

    assert not h.api.events
    assert not h.session.arm.commands
    assert not h.perceived and not h.executor.busy


def test_a_session_started_away_from_the_observation_pose_goes_there_and_looks(live_config):
    h = Harness(live_config, scene=())
    h.session.env.holding_payload = None
    h.api.read_startup_holding_payload = lambda: False
    h.session.arm.pos, h.session.arm.goal = [300.0, 80.0, 200.0], [300.0, 80.0, 200.0]
    h.start()
    assert wait_until(lambda: h.perceived == 1)
    h.stop()
    started, _finished = _steps(h)
    tools = [started[i]["tool"] for i in sorted(started)]
    # From the observation pose, with the fingers out of the camera's view (closed, they hide objects).
    assert tools[:3] == ["servo_home", "open_gripper", "locate_inventory"]
    assert _near(h.session.arm.pos, HOME)


def test_a_failed_move_to_the_observation_pose_is_not_retried_on_its_own(live_config):
    # The observation pose sits above this floor, so every streamed step toward it is refused.
    h = Harness(live_config, scene=(), z_min_safe=260.0)
    h.session.arm.pos, h.session.arm.goal = [300.0, 80.0, 270.0], [300.0, 80.0, 270.0]
    h.start()
    assert wait_until(lambda: h.tagged("live_error"), timeout=10)
    time.sleep(0.5)
    h.stop()
    assert len(h.tagged("live_error")) == 1
    assert h.perceived == 0 and not h.belief.view.perception_needed


def test_post_task_home_failure_stays_busy_until_recovery_ends(live_config):
    h = Harness(live_config, targets=("o1",))
    attempts = []
    recovering, release = threading.Event(), threading.Event()
    move = h.executor._move

    def fail_home(goal, **kwargs):
        if kwargs.get("tool") == "servo_home":
            attempts.append(goal)
            time.sleep(0.005)
            raise RuntimeError("observation pose refused")
        return move(goal, **kwargs)

    def fail_recovery_home():
        recovering.set()
        if not release.wait(5):
            raise RuntimeError("test did not release recovery")
        raise RuntimeError("recovery home refused")

    h.executor._move = fail_home
    h.api.home = fail_recovery_home
    h.start()
    try:
        assert recovering.wait(5)
        assert h.executor.busy and not h.belief.view.perception_needed
        release.set()
        assert wait_until(lambda: h.tagged("live_error") and not h.executor.busy)
        assert len(h.grip_events("close")) == 1
        assert not h.belief.view.scene and not h.tagged("live_done")
        assert len(attempts) == 1
    finally:
        release.set()
        h.stop()


def test_no_pick_when_the_destination_is_not_seen_whole(live_config):
    # Placed at the edge of what was seen, a pen hit the near wall and fell outside (86 mm off).
    cut = tuple(replace(o, cut_edges=frozenset({"right"})) if o.id == "o4" else o for o in SCENE)
    h = Harness(live_config, targets=("o1",), scene=cut).start()
    assert wait_until(lambda: any(p.get("note") for p in h.tagged("live_status")), timeout=10)
    assert wait_until(lambda: h.belief.view.targets == ())
    h.stop()
    assert not h.grip_events("close")


def test_an_order_the_user_gave_is_kept_over_the_nearest_object(live_config):
    # Bench: "先把笔捡到盒子里吧" with two pens, the review put both pens first, yet the arm took
    # the nearer banana before the second pen.
    h = Harness(live_config, targets=("o3", "o2", "o1"))
    h.belief.update(ordered=True)
    h.start()
    assert wait_until(lambda: h.belief.view.done >= {"o1", "o2", "o3"}, timeout=15)
    h.stop()
    names = ("tape", "strawberry", "banana")
    closed = [next(n for n in names if _near(p, GEOMETRY[n][0])) for p in h.grip_events("close")]
    assert closed == list(names)


def _failing_close(api, times):
    """``api.close_gripper`` raising a bus error ``times`` times (None: always), then closing normally."""
    close, failures = api.close_gripper, []

    def bus_off():
        if times is None or len(failures) < times:
            failures.append(1)
            api.env.holding_payload = False  # failure before closing; the body knows the jaws are empty
            raise RuntimeError("bus off")
        return close()

    return bus_off


def test_one_failed_pick_does_not_end_the_task(live_config):
    # Bench 2026-12-03: an error after a release cleared the plan, and the pen the arm had not yet
    # touched stayed on the table.
    h = Harness(live_config, targets=("o2", "o3"), speed=600.0)
    h.api.close_gripper = _failing_close(h.api, 1)
    h.start()
    assert wait_until(lambda: len(h.belief.view.done | h.belief.view.failed) == 2, timeout=10)
    h.stop()
    view = h.belief.view
    assert len(view.failed) == 1 and len(view.done) == 1  # the other object was still taken
    assert len(h.tagged("live_error")) == 1


def test_a_second_failure_with_nothing_done_between_gives_the_plan_up(live_config):
    # Like a cancel: the plan is cleared and the next look does not bring back what failed under it.
    h = Harness(live_config, targets=("o3", "o2"), speed=600.0)
    h.belief.update(failed=frozenset({"o1"}))
    h.api.close_gripper = _failing_close(h.api, None)
    h.start()
    assert wait_until(lambda: len(h.tagged("live_error")) == 2, timeout=10)
    assert wait_until(lambda: h.belief.view.targets == ())
    h.stop()
    view = h.belief.view
    assert view.given_up >= {"o1"} | view.failed and len(view.failed) == 2  # o1 and the first failure's object
