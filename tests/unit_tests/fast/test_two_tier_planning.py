# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Planning must survive an empty skill library, and a plan must survive the world moving.

Three properties, one loop. First: the skill library is a shortcut, not a
prerequisite — strip every SKILL.md and the planner still has to derive a working
sequence from the action contracts alone, because that is the only way a body can
do something nobody wrote a skill for. Second: having a second tier must not cost
anything when the first one works — a task the library covers is **one** LLM call,
so the fallback is paid for only when it is used. Third: the sequence was planned
against a belief, so when the measured state contradicts the next step the runner
must re-plan from what is actually true rather than drive on or give up.

The LLM (``planner._chat``) is monkeypatched, so what is under test is the routing
between the tiers and the runner's drift handling — never the model.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from jiuwensymbiosis.agent.fast import planner, runner
from jiuwensymbiosis.agent.fast.runner import direct_executor, run_sequence
from jiuwensymbiosis.agent.fast.sequence import ActionStep, LoopStep, SequenceError, parse_sequence
from jiuwensymbiosis.api.actions import CLOSE_GRIPPER, OPEN_GRIPPER, ActionSpec, implements
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.env.base import BaseRobotEnv, RobotObservation
from jiuwensymbiosis.tools.robot_control_tool import _build_action_index

_CAPS = {"vision.detection", "grasp.parallel", "motion.base"}


class _Env(BaseRobotEnv):
    capabilities = frozenset(_CAPS)
    name = "fake"

    def __init__(self) -> None:
        self.holding_payload: bool | None = None

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def home(self) -> None: ...

    def get_observation(self) -> RobotObservation:
        return RobotObservation(pose={"x": 0.0, "y": 0.0, "z": 0.0}, joints=[0.0])


class _Api(BaseRobotApi):
    capability = set(_CAPS)

    @implements(
        ActionSpec(name="locate", description="find an object", produces_location=True, capability="vision.detection")
    )
    def locate(self, object_name: str, reference: str | None = None, relation: str = "on") -> dict:
        return {"ok": True, "position": [100.0, 0.0, 50.0]}

    @implements(
        ActionSpec(
            name="approach",
            description="drive up to the sensed object",
            consumes_location=True,
            capability="motion.base",
            tags=("motion",),
        )
    )
    def approach(self, target: Any = None) -> dict:
        return {"ok": True}

    @implements(
        ActionSpec(
            name="drive",
            description="drive the base somewhere else",
            invalidates_locations=True,
            capability="motion.base",
            tags=("motion",),
        )
    )
    def drive(self) -> dict:
        return {"ok": True}

    @implements(
        ActionSpec(
            name="grip",
            description="close the gripper",
            requires=("payload.clear",),
            provides=("payload.held",),
            capability="grasp.parallel",
            tags=("grasp",),
        )
    )
    def grip(self) -> dict:
        return {"ok": True}

    @implements(
        ActionSpec(
            name="release",
            description="open the gripper",
            provides=("payload.clear",),
            capability="grasp.parallel",
            tags=("grasp",),
        )
    )
    def release(self) -> dict:
        return {"ok": True}


class _Session:
    def __init__(self) -> None:
        self.env = _Env()
        self.api = _Api(self.env)


def _index() -> dict[str, Any]:
    s = _Session()
    return _build_action_index(s.api, env=s.env)


_PICK_MD = {
    "name": "visual_pick",
    "description": "视觉引导抓取",
    "capabilities": ["grasp.parallel"],
    "requires": ["payload.clear"],
    "provides": ["payload.held"],
    "markdown": "# visual_pick\n\n| 步骤 | 动作 |\n|---|---|\n| 1 | locate |\n| 2 | approach |\n| 3 | grip |",
}
_PICK_SEQ = [
    {"op": "locate", "params": {"object_name": "crate"}, "bind": "crate"},
    {"op": "approach"},
    {"op": "grip"},
]


def _patch_chat(monkeypatch, *, compiled=None, composed=None):
    """Route each tier's call by its system prompt; ``None`` = that tier is offline.

    Every entry in ``calls`` is one LLM round trip, so the list length is what the
    "one call when the library covers it" assertions read.
    """
    calls: list[tuple[str, str]] = []

    def fake_chat(system, user, **kwargs):
        if system is planner._COMPILER_SYSTEM:  # noqa: SLF001 - asserting on tier routing
            tier, reply = "compiler", compiled
        else:
            tier, reply = "composer", composed
        calls.append((tier, user))
        if reply is None:
            raise RuntimeError(f"{tier} offline")
        return json.dumps(reply)

    monkeypatch.setattr(planner, "_chat", fake_chat)
    return calls


def _plan(**overrides):
    index = _index()
    kwargs: dict[str, Any] = {
        "query": "把箱子抓起来",
        "skills_md": [_PICK_MD],
        "action_index": index,
        "allowed_ops": index,  # the index, so the contract checks are live (see parse_sequence)
        "api_base": "http://x",
        "model_name": "m",
        "api_capabilities": sorted(_CAPS),
        "world_tokens": ["payload.clear"],
        "attempts": 1,
    }
    kwargs.update(overrides)
    return planner.plan_task(**kwargs)


# --------------------------------------------------------------------------- #
# Tier 2: no skill library at all
# --------------------------------------------------------------------------- #
def test_an_empty_library_still_yields_an_executable_sequence(monkeypatch):
    calls = _patch_chat(monkeypatch, composed=_PICK_SEQ)
    result = _plan(skills_md=[])
    assert result.tier == "action"
    assert [t for t, _ in calls] == ["composer"]  # no library to consult at all
    assert [s["op"] for s in result.sequence] == ["locate", "approach", "grip"]


def test_tier_2_plans_from_the_contracts_with_no_skill_text(monkeypatch):
    # An empty array from tier 1 is its way of saying "nothing here fits" — the one
    # decidable signal that hands the task down, and it costs no extra round trip.
    calls = _patch_chat(monkeypatch, compiled=[], composed=_PICK_SEQ)
    scene = {"count": 1, "objects": [{"object": "amber crate", "distance_mm": 613, "center_mm": [500, 40, 352]}]}
    result = _plan(scene=scene)
    assert result.tier == "action" and "visual_pick" in result.reason
    assert [t for t, _ in calls] == ["compiler", "composer"]
    for tier, prompt in calls:
        assert ", ".join(sorted(_CAPS)) in prompt, tier
        assert "amber crate" in prompt and "613mm" in prompt, tier
    prompt = calls[-1][1]
    assert "视觉引导抓取" not in prompt  # the library is out of the picture entirely
    assert "locate" in prompt and "payload.clear" in prompt  # contracts are all it gets


def test_a_skill_whose_preconditions_cannot_hold_routes_to_tier_2(monkeypatch):
    # Already holding something, so grip's requires=[payload.clear] cannot hold and
    # the expansion is rejected by the state machine, not by anyone's opinion.
    calls = _patch_chat(
        monkeypatch,
        compiled=_PICK_SEQ,
        composed=[{"op": "release"}, *_PICK_SEQ],  # tier 2 is free to empty the gripper first
    )
    result = _plan(world_tokens=["payload.held"], attempts=2)
    assert result.tier == "action" and "payload.clear" in result.reason
    assert [t for t, _ in calls] == ["compiler", "compiler", "composer"]  # 2 attempts, then down


def test_a_skill_that_cannot_be_expanded_routes_to_tier_2(monkeypatch):
    calls = _patch_chat(
        monkeypatch,
        compiled=[{"op": "teleport"}],  # not an action this body has
        composed=_PICK_SEQ,
    )
    result = _plan()
    assert result.tier == "action" and "visual_pick" in result.reason
    assert [t for t, _ in calls] == ["compiler", "composer"]


# --------------------------------------------------------------------------- #
# Tier 1: the library covers it — and having a tier 2 costs nothing
# --------------------------------------------------------------------------- #
def test_a_covering_library_stops_at_tier_1_in_one_call(monkeypatch):
    calls = _patch_chat(
        monkeypatch,
        compiled=_PICK_SEQ,
        composed=None,  # entering tier 2 would raise, which is the assertion
    )
    result = _plan()
    assert result.tier == "skill" and result.skills == ("visual_pick",)
    assert [t for t, _ in calls] == ["compiler"]  # picking and expanding are one inference
    prompt = calls[0][1]
    assert "视觉引导抓取" in prompt and "locate" in prompt  # library and contracts, together


# --------------------------------------------------------------------------- #
# Runtime: the world drifts away from what the plan assumed
# --------------------------------------------------------------------------- #
def _executor_for(session: _Session, log: list[str]):
    """Dispatch ops, and let ``locate`` be where the world turns out to be wrong."""

    def run(op: str, params: dict) -> dict:
        log.append(op)
        if op == "locate":
            session.env.holding_payload = True  # something is already in the gripper
            return {"ok": True, "result": {"ok": True, "position": [100.0, 0.0, 50.0]}}
        if op == "release":
            session.env.holding_payload = False
            return {"ok": True, "result": {"ok": True}}
        return {"ok": True, "result": {"ok": True}}

    return run


def _drifting_run(replan, *, max_replans: int = 2):
    session = _Session()
    log: list[str] = []
    steps = parse_sequence(
        [{"op": "locate", "params": {"object_name": "crate"}, "bind": "crate"}, {"op": "grip"}],
        allowed_ops=_index(),
    )
    res = run_sequence(
        session,
        steps,
        executor=_executor_for(session, log),
        action_index=_index(),
        replan=replan,
        max_replans=max_replans,
    )
    return res, log


def test_drift_replans_instead_of_running_the_stale_step():
    seen: list[str] = []

    def replan(world, why):
        seen.append(why)
        assert "payload.held" in world.tokens
        return parse_sequence([{"op": "release"}, {"op": "grip"}], allowed_ops=_index())

    res, log = _drifting_run(replan)
    assert res["ok"] is True
    assert log == ["locate", "release", "grip"]  # the gripper was emptied before grasping
    assert len(seen) == 1 and "payload.clear" in seen[0]
    replanned = [s for s in res["steps"] if s["op"] == "<replan>"]
    assert len(replanned) == 1 and "grip" in replanned[0]["result"]["reason"]


def test_without_a_replanner_the_step_still_dispatches():
    # The drift check reads a best-effort belief, not a safety interlock: with no
    # better plan available it must not take away a run that would have happened.
    res, log = _drifting_run(None)
    assert res["ok"] is True and log == ["locate", "grip"]
    assert all(s["op"] != "<replan>" for s in res["steps"])


def test_replanning_is_capped():
    attempts: list[str] = []

    def replan(world, why):
        attempts.append(why)
        return parse_sequence([{"op": "grip"}], allowed_ops=_index())  # still drifting

    res, log = _drifting_run(replan, max_replans=2)
    assert len(attempts) == 2  # then it stops asking and runs what it has
    assert res["ok"] is True and log == ["locate", "grip"]


def test_a_failing_replanner_leaves_the_original_plan_alone():
    def replan(world, why):
        raise RuntimeError("planner offline")

    res, log = _drifting_run(replan)
    assert res["ok"] is True and log == ["locate", "grip"]


def _loop(*body, limit=None):
    detect = {"op": "locate", "params": {"object_name": "crate"}}
    return {"loop": {"detect": detect, "body": list(body), "max_iters": limit}}


def test_loop_requires_a_clear_gripper_on_every_possible_pass():
    grip = {"op": "grip"}
    release = {"op": "release"}
    index = _index()
    once = _loop(grip, limit=1)
    for steps in ([grip, once], [_loop(grip)], [once, grip]):
        with pytest.raises(SequenceError, match="payload.clear"):
            parse_sequence(steps, allowed_ops=index, initial_state={"payload.clear"})
    # Start with a held object, then release before the loop. Each iteration
    # restores the required state, even if another iteration follows.
    parse_sequence([release, _loop(grip, release), once], allowed_ops=index, initial_state={"payload.held"})
    # The loop might never run, so it cannot supply a required fact to its tail.
    with pytest.raises(SequenceError, match="payload.clear"):
        parse_sequence([_loop(release), grip], allowed_ops=index, initial_state={"payload.held"})


@pytest.mark.parametrize(("targets", "limit", "at_home"), [(0, 1, False), (1, 2, False), (1, 1, True)])
def test_loop_exit_cannot_assume_home_after_a_final_scan(targets, limit, at_home):
    detections = iter([{"ok": True, "position": [100.0, 0.0, 50.0]}] * targets)

    class SearchApi(_Api):
        @implements(
            ActionSpec(name="scan", description="look around", produces_location=True, invalidates=("body.home",))
        )
        def scan(self):
            return next(detections, {"ok": False, "reason": "no_detection"})

        @implements(ActionSpec(name="dock", description="dock from home", requires=("body.home",)))
        def dock(self): ...

    session = _Session()
    session.api = SearchApi(session.env)
    index = _build_action_index(session.api, env=session.env)
    initial = session.api.memory.self_state = frozenset({"body.home"})
    loop = {"loop": {"detect": {"op": "scan"}, "body": [{"op": "home"}], "max_iters": limit}}
    steps = parse_sequence([loop], allowed_ops=index, initial_state=initial)
    result = run_sequence(session, steps, action_index=index)
    assert result["ok"]
    assert sum(step["op"] == "home" for step in result["steps"]) == targets
    assert ("body.home" in session.api.memory.self_state) is at_home

    # Reaching the cap leaves the body home, but the planner cannot exclude an earlier miss.
    with pytest.raises(SequenceError, match="body.home"):
        parse_sequence([loop, {"op": "dock"}], allowed_ops=index, initial_state=initial)
    parse_sequence([loop, {"op": "home"}, {"op": "dock"}], allowed_ops=index, initial_state=initial)


@pytest.mark.parametrize("detector", ["open_gripper", "close_gripper"])
def test_loop_miss_invalidates_only_the_selected_effector_without_granting_success(detector):
    # The parser accepts any allowed action as detect. These contracts cover
    # explicit invalidation (open) and implicit loss of payload evidence (close).
    @implements(OPEN_GRIPPER)
    def release(width_mm=None, effector=None): ...

    @implements(CLOSE_GRIPPER)
    def grip(force_n=None, effector=None): ...

    index = {"open_gripper": release, "close_gripper": grip}
    left = {"effector": "left"}
    loop = {"loop": {"detect": {"op": detector, "params": left}, "body": [{"op": "open_gripper", "params": left}]}}
    initial = {"payload.clear:left", "payload.clear:right"}
    tail = {"op": "close_gripper", "params": left}
    with pytest.raises(SequenceError, match="payload.clear:left"):
        parse_sequence([loop, tail], allowed_ops=index, initial_state=initial)
    parse_sequence(
        [loop, {"op": "close_gripper", "params": {"effector": "right"}}], allowed_ops=index, initial_state=initial
    )
    parse_sequence([loop, tail], allowed_ops=index, initial_state=None)


def test_loop_body_keeps_the_tasks_spatial_qualifier():
    grounding = {"carton": {"reference": "drawer", "relation": "in"}}
    params = {"object_name": "carton"}
    step = _loop({"op": "locate", "params": params})
    with pytest.raises(SequenceError, match="reference='drawer'"):
        parse_sequence([step], allowed_ops=_index(), grounding=grounding)
    params.update(grounding["carton"])
    parse_sequence([step], allowed_ops=_index(), grounding=grounding)


@pytest.mark.parametrize(
    ("detect_params", "body", "message"),
    [
        ({"object_name": "box", "reference": "drawer", "relation": ["in"]}, {"op": "grip"}, "relation"),
        (False, {"op": "grip"}, "loop.detect.params"),
        ([], {"op": "grip"}, "loop.detect.params"),
        (None, {"op": ["grip"]}, "invalid 'op'"),
        (None, {"op": "grip", "params": []}, "params"),
        (None, {"op": "close_gripper", "params": {"effector": 1}}, "effector"),
    ],
)
def test_invalid_loop_input_raises_sequence_error_for_planner_retries(detect_params, body, message):
    @implements(CLOSE_GRIPPER)
    def grip(force_n=None, effector=None): ...

    step = _loop(body, limit=1)
    step["loop"]["detect"]["params"] = detect_params
    with pytest.raises(SequenceError, match=message):
        parse_sequence([step], allowed_ops={**_index(), "close_gripper": grip}, initial_state={"payload.clear"})


def test_loop_refreshes_its_target_but_invalidates_outer_bindings_across_passes_and_on_exit():
    outer = {"op": "locate", "params": {"object_name": "table"}, "bind": "table"}
    move = {"op": "drive"}
    use_table = {"op": "approach", "params": {"target": "table"}}
    use_target = {"op": "approach", "params": {"target": "target"}}
    index = _index()
    parse_sequence([outer, _loop(use_table, move, limit=1)], allowed_ops=index)
    parse_sequence([_loop(use_target, move), outer, use_table], allowed_ops=index)
    for steps in ([outer, _loop(use_table, move)], [outer, _loop(move), use_table]):
        with pytest.raises(SequenceError, match="stale"):
            parse_sequence(steps, allowed_ops=index)


@pytest.mark.parametrize("at_detector", [False, True])
def test_loop_replan_replaces_the_whole_remainder(at_detector):
    session, log = _Session(), []
    # The detector needs a current sensing when using approach. Otherwise
    # locate succeeds but discovers a held payload just before grip.
    detector = "approach" if at_detector else "locate"
    loop = LoopStep(detector, body=[ActionStep("grip"), ActionStep("drive")], max_iters=2)
    result = run_sequence(
        session,
        [loop, ActionStep("drive")],
        executor=_executor_for(session, log),
        action_index=_index(),
        replan=lambda *_: [ActionStep("release")],
    )
    assert log == (["release"] if at_detector else ["locate", "release"])
    assert result["ok"] and not result["env_keys"]
    assert [s["op"] for s in result["steps"]][-2:] == ["<replan>", "release"]


@pytest.mark.parametrize(("budget", "reply"), [(0, None), (1, []), (1, RuntimeError("offline"))])
def test_empty_and_failed_attempts_share_a_budget_across_iterations_and_the_tail(budget, reply):
    session, log, calls = _Session(), [], []

    def replan(world, why):
        calls.append(why)
        if isinstance(reply, Exception):
            raise reply
        return reply

    steps = parse_sequence([_loop({"op": "grip"}, limit=2), {"op": "grip"}], allowed_ops=_index())
    result = run_sequence(
        session, steps, executor=_executor_for(session, log), action_index=_index(), replan=replan, max_replans=budget
    )
    assert len(calls) == budget
    assert result["ok"] and log == ["locate", "grip", "locate", "grip", "grip"]


def test_replan_drops_abandoned_prescan_without_homing_again(monkeypatch):
    prescans, caches = [], []

    def prescan(*_):
        prescans.append(True)
        return {"crate": {"position": [0, 0, 50]}}

    def track(session, name, cfg, cache, **kwargs):
        caches.append(dict(cache))
        return {"position": [1, 2, 3]}

    monkeypatch.setattr(runner, "_prescan", prescan)
    monkeypatch.setattr(runner, "_track_detect", track)
    session = _Session()
    session.env.holding_payload = True
    detect = ActionStep("track_detect", {"object_name": "crate"}, "crate")
    result = run_sequence(session, [ActionStep("grip"), detect], action_index=_index(), replan=lambda *_: [detect])
    assert result["ok"] and caches == [{}] and len(prescans) == 1


@pytest.mark.parametrize(
    ("gripped", "observed", "expected"),
    [(True, False, False), (False, True, True), (True, None, True), (False, None, False)],
)
def test_replanned_tracking_uses_payload_from_the_planning_snapshot(monkeypatch, gripped, observed, expected):
    session = _Session()
    session.env.holding_payload = observed
    occlusions = []

    def replan(world, why):
        # The location is stale. A second payload read would no longer match this snapshot.
        session.env.holding_payload = not expected
        return [ActionStep("track_detect", {"object_name": "crate"}, "crate")]

    def track(*args, occluded, **kwargs):
        occlusions.append(occluded)
        return {"position": [1, 2, 3]}

    monkeypatch.setattr(runner, "_track_detect", track)
    steps = [ActionStep("close_gripper")] if gripped else []
    steps.append(ActionStep("approach"))  # Empty location memory triggers replanning even if payload is unknown.
    result = run_sequence(
        session,
        steps,
        action_index=_index(),
        executor=lambda *_: {"ok": True, "result": {"grasp_confirmed": True}},
        config=runner.TrackingConfig(settle_grip_s=0.0),
        replan=replan,
    )
    assert result["ok"] and occlusions == [expected]


# --------------------------------------------------------------------------- #
# Runtime: the sensing the next step acts on was invalidated after the plan was written
# --------------------------------------------------------------------------- #
def _sensing_run(replan, *, moved_out_of_band: bool, acting_step: dict | None = None):
    """Sense, then act on that sensing — optionally with the body moving in between.

    The move happens INSIDE the locate call rather than as a step, because a move the
    plan contains is caught at plan time. What only the runner can see is one it does
    not contain: a body that drives itself into range, a recovery retreat, a re-planned
    remainder. The executor dispatches through ``direct_executor`` so the real
    ``ExecutionMemory`` bookkeeping runs. It moves ONCE, so a re-plan can converge.
    """
    session = _Session()
    log: list[str] = []
    idx = _index()
    direct = direct_executor(session.api)
    moves_left = [1] if moved_out_of_band else [0]

    def run(op: str, params: dict) -> dict:
        log.append(op)
        result = direct(op, params)
        if op == "locate" and moves_left[0]:
            moves_left[0] -= 1
            direct("drive", {})
        return result

    steps = parse_sequence(
        [
            {"op": "locate", "params": {"object_name": "crate"}, "bind": "crate"},
            acting_step or {"op": "approach"},
        ],
        allowed_ops=idx,
    )
    res = run_sequence(session, steps, executor=run, action_index=idx, replan=replan)
    return res, log


def test_an_out_of_band_move_replans_before_acting_on_the_stale_sensing():
    # Plan time signed this sequence off — and was right to: nothing in it moves the
    # body. Only the runner can see that something did.
    seen: list[str] = []

    def replan(world, why):
        seen.append(why)
        return parse_sequence(
            [{"op": "locate", "params": {"object_name": "crate"}}, {"op": "approach"}],
            allowed_ops=_index(),
        )

    res, log = _sensing_run(replan, moved_out_of_band=True)
    assert res["ok"] is True
    assert log == ["locate", "locate", "approach"]  # re-sensed from where it now stands
    assert len(seen) == 1 and "approach" in seen[0]


def test_sensing_that_still_stands_is_left_alone():
    def replan(world, why):
        raise AssertionError(f"re-planned with a valid sensing in hand: {why}")

    res, log = _sensing_run(replan, moved_out_of_band=False)
    assert res["ok"] is True and log == ["locate", "approach"]


def test_a_step_naming_its_own_source_is_not_checked():
    # Its value is already resolved in the runner's bindings, and an op that binds a
    # result without a location-producing contract would make an empty memory look
    # like staleness we cannot prove. Deliberately out of scope for the runtime check.
    def replan(world, why):
        raise AssertionError(f"re-planned a step that names its source: {why}")

    res, log = _sensing_run(
        replan,
        moved_out_of_band=True,
        acting_step={"op": "approach", "params": {"target": "crate.position"}},
    )
    assert res["ok"] is True and log == ["locate", "approach"]
