# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Sequence validation of declared state, action, location and access contracts."""

from __future__ import annotations

import pytest

from jiuwensymbiosis.agent.fast.sequence import SequenceError, parse_sequence, qualifiers_for
from jiuwensymbiosis.agent.run import _blocked_access
from jiuwensymbiosis.api.actions import ActionSpec, implements
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.env.base import BaseRobotEnv, RobotObservation
from jiuwensymbiosis.tools.robot_control_tool import _build_action_index


class _Body:
    """A body exposing one action per contract shape the validator reasons about."""

    @implements(ActionSpec(name="detect", description="sense where something is", produces_location=True))
    def detect(self, object_name: str) -> dict: ...

    @implements(
        ActionSpec(
            name="approach",
            description="drive up to the sensed thing",
            consumes_location=True,
            produces_location=True,
            invalidates_locations=True,
        )
    )
    def approach(self) -> dict: ...

    @implements(ActionSpec(name="drive", description="drive the base", invalidates_locations=True))
    def drive(self, dx_m: float) -> dict: ...

    @implements(
        ActionSpec(
            name="grip",
            description="grip",
            requires=("payload.clear",),
            provides=("payload.held",),
        )
    )
    def grip(self) -> dict: ...

    @implements(ActionSpec(name="release", description="release", provides=("payload.clear",)))
    def release(self) -> dict: ...

    @implements(ActionSpec(name="goto", description="go to coordinates", invalidates=("body.home",)))
    def goto(self, x: float, y: float, z: float) -> dict: ...

    # Takes the sensed thing by name, the way dual_arm_grasp(target) does — a body that
    # declares no param cannot legally be handed one (see TestDeclaredParamsOnly).
    @implements(ActionSpec(name="press", description="press it", consumes_location=True))
    def press(self, target: str | None = None) -> dict: ...

    @implements(
        ActionSpec(
            name="detect_typed",
            description="sense with a declared result shape",
            produces_location=True,
            result={"type": "object", "properties": {"position": {"type": "array"}, "grasp_z": {"type": "number"}}},
        )
    )
    def detect_typed(self, object_name: str) -> dict: ...

    # Reports a DIRECTION, not a position: readable data, but nothing a
    # consumes_location step may act on.
    @implements(
        ActionSpec(
            name="bearing",
            description="report which way something lies",
            result={"type": "object", "properties": {"bearing_rad": {"type": "number"}}},
        )
    )
    def bearing(self, object_name: str) -> dict: ...

    @implements(ActionSpec(name="turn", description="turn by an angle", invalidates_locations=True))
    def turn(self, dyaw_rad: float) -> dict: ...


def _index() -> dict:
    body = _Body()
    return {
        name: getattr(body, name)
        for name in (
            "detect",
            "approach",
            "drive",
            "grip",
            "release",
            "goto",
            "press",
            "detect_typed",
            "bearing",
            "turn",
        )
    }


def _parse(steps, **kw):
    return parse_sequence(steps, allowed_ops=_index(), **kw)


CLEAR = frozenset({"payload.clear"})


# --------------------------------------------------------------------------- #
# The invariant: validation must not become prescription
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "order",
    [
        # sense, drive up, grip
        [{"op": "detect", "params": {"object_name": "x"}}, {"op": "approach"}, {"op": "grip"}],
        # release first (already clear — harmless), then the same work
        [{"op": "release"}, {"op": "detect", "params": {"object_name": "x"}}, {"op": "approach"}, {"op": "grip"}],
        # an unrelated move interleaved before sensing
        [
            {"op": "drive", "params": {"dx_m": 1}},
            {"op": "detect", "params": {"object_name": "x"}},
            {"op": "approach"},
            {"op": "grip"},
        ],
        # sense twice — wasteful, not wrong
        [
            {"op": "detect", "params": {"object_name": "x"}},
            {"op": "detect", "params": {"object_name": "x"}},
            {"op": "approach"},
            {"op": "grip"},
        ],
    ],
)
def test_every_equivalent_order_is_accepted(order):
    assert len(_parse(order, initial_state=CLEAR)) == len(order)


# --------------------------------------------------------------------------- #
# Robot self-state
# --------------------------------------------------------------------------- #
def test_unmet_requirement_names_an_action_that_would_fix_it():
    with pytest.raises(SequenceError) as exc:
        _parse([{"op": "grip"}, {"op": "grip"}], initial_state=CLEAR)
    msg = str(exc.value)
    assert "payload.clear" in msg
    assert "release" in msg  # the repair hint, not just a complaint


def test_self_state_check_is_off_when_the_state_is_unknown():
    # No initial_state: asserting pre-conditions against a guessed state would
    # reject valid plans, so the check must not run at all.
    _parse([{"op": "grip"}, {"op": "grip"}])


def test_release_makes_a_second_grip_legal():
    _parse([{"op": "grip"}, {"op": "release"}, {"op": "grip"}], initial_state=CLEAR)


# --------------------------------------------------------------------------- #
# Location freshness
# --------------------------------------------------------------------------- #
def test_coordinates_sensed_before_a_base_move_are_rejected():
    with pytest.raises(SequenceError, match="stale"):
        _parse(
            [
                {"op": "detect", "params": {"object_name": "x"}, "bind": "obj"},
                {"op": "drive", "params": {"dx_m": 1.0}},
                {"op": "goto", "params": {"x": "obj.x", "y": "obj.y", "z": "obj.z"}},
            ]
        )


def test_re_sensing_after_the_move_makes_them_usable_again():
    _parse(
        [
            {"op": "detect", "params": {"object_name": "x"}, "bind": "obj"},
            {"op": "drive", "params": {"dx_m": 1.0}},
            {"op": "detect", "params": {"object_name": "x"}, "bind": "obj"},
            {"op": "goto", "params": {"x": "obj.x", "y": "obj.y", "z": "obj.z"}},
        ]
    )


def test_cache_consuming_action_needs_something_sensed():
    with pytest.raises(SequenceError) as exc:
        _parse([{"op": "press"}])
    assert "detect" in str(exc.value)


def test_a_sensing_step_without_a_bind_still_feeds_the_cache():
    # approach re-senses into the api cache; press consumes it implicitly.
    _parse([{"op": "detect", "params": {"object_name": "x"}}, {"op": "approach"}, {"op": "press"}])


# --------------------------------------------------------------------------- #
# Result fields
# --------------------------------------------------------------------------- #
def test_reading_a_field_the_action_does_not_return_is_rejected():
    with pytest.raises(SequenceError, match="does not return"):
        _parse(
            [
                {"op": "detect_typed", "params": {"object_name": "x"}, "bind": "obj"},
                {"op": "goto", "params": {"x": "obj.nonexistent", "y": 0, "z": 0}},
            ]
        )


def test_declared_and_synthetic_fields_are_both_readable():
    _parse(
        [
            {"op": "detect_typed", "params": {"object_name": "x"}, "bind": "obj"},
            {"op": "goto", "params": {"x": "obj.position[0]", "y": "obj.y", "z": "obj.grasp_z + 40"}},
        ]
    )


def test_unknown_result_shape_skips_field_checking():
    # `detect` publishes no returns schema — unknown shape must degrade to no
    # checking rather than reject every field.
    _parse(
        [
            {"op": "detect", "params": {"object_name": "x"}, "bind": "obj"},
            {"op": "goto", "params": {"x": "obj.whatever", "y": 0, "z": 0}},
        ]
    )


# --------------------------------------------------------------------------- #
# Task-shape neutrality
# --------------------------------------------------------------------------- #
def test_a_task_with_no_payload_and_no_destination_validates():
    # "press the doorbell": one referent, nothing grasped, nowhere to put anything.
    steps = _parse(
        [
            {"op": "detect", "params": {"object_name": "doorbell"}, "bind": "doorbell"},
            {"op": "approach"},
            {"op": "press"},
        ],
        initial_state=CLEAR,
    )
    assert [s.op for s in steps] == ["detect", "approach", "press"]


def test_pressing_with_a_move_in_between_is_rejected_as_stale():
    with pytest.raises(SequenceError):
        _parse(
            [
                {"op": "detect", "params": {"object_name": "doorbell"}, "bind": "doorbell"},
                {"op": "drive", "params": {"dx_m": 2.0}},
                {"op": "press"},
            ],
            initial_state=CLEAR,
        )


# --------------------------------------------------------------------------- #
# Degradation
# --------------------------------------------------------------------------- #
def test_a_bare_name_vocabulary_carries_no_contract():
    # Callers that pass names only (no bound methods) get vocabulary checking alone.
    parse_sequence([{"op": "grip"}, {"op": "grip"}], allowed_ops={"grip"}, initial_state=CLEAR)


# --------------------------------------------------------------------------- #
# Staleness is about SENSED POSITIONS, not about every value a step returns
# --------------------------------------------------------------------------- #
class TestWhatStalenessCovers:
    def test_a_non_location_reading_is_ordinary_data(self):
        """A bearing (or a pose read) can be consumed by the next step.

        Staleness exists because a coordinate measured from a standpoint the body has
        left is dangerous. A value that is not a position has no such hazard, and
        treating it as permanently stale would mean it could never be read at all.
        """
        _parse(
            [
                {"op": "bearing", "params": {"object_name": "crate"}, "bind": "s"},
                {"op": "turn", "params": {"dyaw_rad": "s.bearing_rad"}},
            ]
        )

    def test_a_bearing_does_not_satisfy_a_step_that_needs_a_position(self):
        """Knowing WHICH WAY something lies is not knowing WHERE it is.

        If a direction counted as a location, ``bearing`` → ``press`` would compile and
        then fail on the robot when the consuming step found an empty cache.
        """
        with pytest.raises(SequenceError, match="none is current"):
            _parse(
                [
                    {"op": "bearing", "params": {"object_name": "crate"}},
                    {"op": "press", "params": {}},
                ]
            )

    def test_a_sensed_position_is_still_staled_by_motion(self):
        with pytest.raises(SequenceError, match="stale"):
            _parse(
                [
                    {"op": "detect_typed", "params": {"object_name": "crate"}, "bind": "c"},
                    {"op": "drive", "params": {"dx_m": 0.5}},
                    {"op": "goto", "params": {"x": "c.position[0]", "y": 0, "z": 0}},
                ]
            )


class TestWholeBindingPassedByName:
    """Passing the whole binding (``target="crate"``) must be freshness-checked too.

    ``referenced_binding_names`` deliberately ignores a bare name so an
    ``object_name="box"`` is never mistaken for a binding — which used to let a
    whole-binding reference slip past BOTH checks. "Drive somewhere, then act on the
    coordinate measured before the move" is the single most dangerous plan shape, and
    it compiled cleanly.
    """

    def test_stale_whole_binding_is_rejected(self):
        with pytest.raises(SequenceError, match="stale"):
            _parse(
                [
                    {"op": "detect", "params": {"object_name": "crate"}, "bind": "crate"},
                    {"op": "drive", "params": {"dx_m": 0.5}},
                    {"op": "press", "params": {"target": "crate"}},
                ]
            )

    def test_fresh_whole_binding_is_accepted(self):
        _parse(
            [
                {"op": "detect", "params": {"object_name": "crate"}, "bind": "crate"},
                {"op": "press", "params": {"target": "crate"}},
            ]
        )

    def test_a_literal_that_merely_looks_like_a_bind_name_is_not_judged(self):
        """``object_name`` is a free string; it must not be read as a binding reference."""
        _parse(
            [
                {"op": "detect", "params": {"object_name": "crate"}, "bind": "crate"},
                {"op": "press", "params": {}},
            ]
        )


# --------------------------------------------------------------------------- #
# Check 5 — a param the action does not declare
# --------------------------------------------------------------------------- #
class TestDeclaredParamsOnly:
    """An invented param used to survive every check and fail at dispatch.

    That is the worst place for it: a ``TypeError`` mid-run aborts the sequence with the
    body half-way through a task, and the planner never learns what it should have written.
    Caught at compile time it is a message the correction loop can act on — the same
    argument as for checking op names rather than trusting them.
    """

    def test_an_undeclared_param_is_rejected(self):
        with pytest.raises(SequenceError, match=r"unknown param\(s\) \['beside'\]"):
            _parse([{"op": "detect", "params": {"object_name": "box", "beside": "hat"}}])

    def test_the_error_names_what_the_action_does_take(self):
        with pytest.raises(SequenceError, match=r"it takes \['object_name'\]"):
            _parse([{"op": "detect", "params": {"object_name": "box", "on": "table"}}])

    def test_an_action_declaring_nothing_accepts_nothing(self):
        with pytest.raises(SequenceError, match="takes no params"):
            _parse([{"op": "release", "params": {"width_mm": 80}}])

    def test_declared_params_pass(self):
        _parse([{"op": "drive", "params": {"dx_m": 0.5}}, {"op": "goto", "params": {"x": 1, "y": 2, "z": 3}}])

    def test_a_loop_detect_step_is_checked_too(self):
        with pytest.raises(SequenceError, match=r"unknown param\(s\) \['near'\]"):
            _parse(
                [
                    {
                        "loop": {
                            "detect": {"op": "detect", "params": {"object_name": "box", "near": "hat"}},
                            "bind": "t",
                            "body": [{"op": "grip"}],
                        }
                    }
                ]
            )

    def test_no_contract_means_no_check(self):
        """A bare name set carries no schema, so this check must degrade to a no-op."""
        parse_sequence([{"op": "detect", "params": {"whatever": 1}}], allowed_ops={"detect"})


class TestQualifierEnforced:
    """The task's own spatial qualifier must survive into the call that uses it."""

    @staticmethod
    def _index():
        class Fake:
            @implements(
                ActionSpec(
                    name="locate_for_grasp", description="d", capability="vision.detection", produces_location=True
                )
            )
            def locate_for_grasp(self, object_name: str = "box", reference: str = "", relation: str = "on") -> dict:
                return {}

            @implements(ActionSpec(name="analyze_scene", description="d", capability="vision.detection"))
            def analyze_scene(self, object_name: str = "box") -> dict:
                return {}

        f = Fake()
        return {"locate_for_grasp": f.locate_for_grasp, "analyze_scene": f.analyze_scene}

    _G = {"apple": {"reference": "drawer", "relation": "in"}}

    def _step(self, params):
        return [{"op": "locate_for_grasp", "params": params, "bind": "a"}]

    def test_rejects_the_bare_call(self):
        # The failure this prevents is silent: a bare call grasps whichever apple ranks
        # first, reports ok, and nothing downstream can tell it was the wrong one.
        with pytest.raises(SequenceError, match="reference='drawer'"):
            parse_sequence(self._step({"object_name": "apple"}), allowed_ops=self._index(), grounding=self._G)

    def test_rejects_a_contradicting_qualifier(self):
        with pytest.raises(SequenceError, match="relation='in'"):
            parse_sequence(
                self._step({"object_name": "apple", "reference": "table", "relation": "on"}),
                allowed_ops=self._index(),
                grounding=self._G,
            )

    def test_accepts_the_stated_qualifier(self):
        parse_sequence(
            self._step({"object_name": "apple", "reference": "drawer", "relation": "in"}),
            allowed_ops=self._index(),
            grounding=self._G,
        )

    def test_ignores_objects_the_task_did_not_qualify(self):
        parse_sequence(self._step({"object_name": "plate"}), allowed_ops=self._index(), grounding=self._G)

    def test_ignores_actions_that_cannot_carry_a_qualifier(self):
        # analyze_scene takes no reference/relation — demanding one would reject a valid plan.
        parse_sequence(
            [{"op": "analyze_scene", "params": {"object_name": "apple"}}], allowed_ops=self._index(), grounding=self._G
        )

    def test_no_grounding_changes_nothing(self):
        parse_sequence(self._step({"object_name": "apple"}), allowed_ops=self._index())


class _Env(BaseRobotEnv):
    capabilities = frozenset({"vision.detection", "grasp.parallel", "motion.base"})
    name = "fake"

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def home(self) -> None: ...

    def get_observation(self) -> RobotObservation:
        return RobotObservation(pose={}, joints=[])


class _Api(BaseRobotApi):
    """A body that can look, drive, grasp, place — and open things."""

    capability = {"vision.detection", "grasp.parallel", "motion.base"}

    @implements(
        ActionSpec(name="locate", description="measure a thing", capability="vision.detection", produces_location=True)
    )
    def locate(self, object_name: str, reference: str | None = None, relation: str = "on") -> dict:
        return {"ok": True, "position": [0.0, 0.0, 0.0]}

    @implements(
        ActionSpec(
            name="approach", description="drive up to a thing", capability="motion.base", invalidates_locations=True
        )
    )
    def approach(self, object_name: str, reference: str | None = None, relation: str = "on") -> dict:
        return {"ok": True}

    @implements(
        ActionSpec(
            name="grasp",
            description="take hold of it",
            capability="grasp.parallel",
            requires=("payload.clear",),
            provides=("payload.held",),
        )
    )
    def grasp(self) -> dict:
        return {"ok": True}

    @implements(
        ActionSpec(
            name="place",
            description="put it down",
            capability="grasp.parallel",
            requires=("payload.held",),
            provides=("payload.clear",),
        )
    )
    def place(self) -> dict:
        return {"ok": True}

    @implements(
        ActionSpec(
            name="pull",
            description="pull it open",
            capability="motion.base",
            requires=("payload.clear",),
            opens_access=True,
        )
    )
    def pull(self, object_name: str) -> dict:
        return {"ok": True}

    @implements(
        ActionSpec(
            name="push",
            description="push it shut",
            capability="motion.base",
            requires=("payload.clear",),
            closes_access=True,
        )
    )
    def push(self, object_name: str) -> dict:
        return {"ok": True}


@pytest.fixture
def index():
    return _build_action_index(_Api(_Env()), planner_only=True)


@pytest.fixture
def index_no_opener(index):
    return {k: v for k, v in index.items() if k not in ("pull", "push")}


@pytest.fixture
def qualifier_index(index):
    return {name: index[name] for name in ("locate", "grasp", "place")}


def _parse_access(seq, index, **kw):
    return parse_sequence(seq, allowed_ops=index, initial_state=["payload.clear"], **kw)


# --------------------------------------------------------------------------- #
# The plan's own testimony — no world knowledge needed
# --------------------------------------------------------------------------- #
def test_reaching_into_something_this_plan_only_opens_later_is_rejected(index):
    with pytest.raises(SequenceError, match="only clears"):
        _parse_access(
            [
                {"op": "approach", "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"}},
                {"op": "grasp"},
                {"op": "pull", "params": {"object_name": "cabinet"}},
            ],
            index,
        )


def test_placing_at_something_this_plan_only_opens_later_is_rejected(index):
    """The C6 shape: put a box *into* the cabinet, then open the cabinet."""
    with pytest.raises(SequenceError, match="only clears"):
        _parse_access(
            [
                {"op": "approach", "params": {"object_name": "crate"}},
                {"op": "grasp"},
                {"op": "approach", "params": {"object_name": "cabinet"}},
                {"op": "place"},
                {"op": "pull", "params": {"object_name": "cabinet"}},
            ],
            index,
        )


def test_opening_first_is_accepted(index):
    steps = _parse_access(
        [
            {"op": "pull", "params": {"object_name": "cabinet"}},
            {"op": "approach", "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"}},
            {"op": "grasp"},
        ],
        index,
    )
    assert [s.op for s in steps] == ["pull", "approach", "grasp"]


def test_a_barrier_named_at_a_different_grain_still_matches(index):
    """``pull("cabinet door")`` is what clears ``"cabinet"`` — nobody says it twice the same way."""
    with pytest.raises(SequenceError, match="only clears"):
        _parse_access(
            [
                {"op": "approach", "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"}},
                {"op": "grasp"},
                {"op": "pull", "params": {"object_name": "cabinet door"}},
            ],
            index,
        )


def test_reaching_through_something_the_plan_shut_again_is_rejected(index):
    with pytest.raises(SequenceError, match="closed again"):
        _parse_access(
            [
                {"op": "pull", "params": {"object_name": "cabinet"}},
                {"op": "push", "params": {"object_name": "cabinet"}},
                {"op": "approach", "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"}},
                {"op": "grasp"},
            ],
            index,
        )


def test_closing_up_after_the_work_is_done_is_accepted(index):
    steps = _parse_access(
        [
            {"op": "pull", "params": {"object_name": "cabinet"}},
            {"op": "approach", "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"}},
            {"op": "grasp"},
            {"op": "approach", "params": {"object_name": "table"}},
            {"op": "place"},
            {"op": "push", "params": {"object_name": "cabinet"}},
        ],
        index,
    )
    assert [s.op for s in steps][-1] == "push"


# --------------------------------------------------------------------------- #
# What perception saw
# --------------------------------------------------------------------------- #
def test_a_barrier_only_the_camera_knows_about_blocks_the_reach(index):
    """Nobody said the crate was on the box — the task never mentions it. The camera did."""
    with pytest.raises(SequenceError, match="in the way"):
        _parse_access(
            [
                {"op": "approach", "params": {"object_name": "carton"}},
                {"op": "grasp"},
            ],
            index,
            blocked_access={"carton": "crate"},
        )


def test_moving_the_obstacle_away_counts_as_clearing_it(index):
    """There is nothing to *open* on a crate sitting on top — you pick it up and move it.

    Requiring an ``opens_access`` action here would reject the only sensible plan.
    """
    steps = _parse_access(
        [
            {"op": "approach", "params": {"object_name": "crate"}},
            {"op": "grasp"},
            {"op": "approach", "params": {"object_name": "floor"}},
            {"op": "place"},
            {"op": "approach", "params": {"object_name": "carton"}},
            {"op": "grasp"},
        ],
        index,
        blocked_access={"carton": "crate"},
    )
    assert len(steps) == 6


def test_looking_at_and_driving_up_to_a_blocked_thing_is_fine(index):
    """Sensing a shut cabinet is how you find out it is shut. Only reaching in is an error."""
    steps = _parse_access(
        [
            {"op": "locate", "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"}},
            {"op": "approach", "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"}},
        ],
        index,
        blocked_access={"carton": "cabinet"},
    )
    assert len(steps) == 2


def test_a_body_that_cannot_open_anything_is_not_blocked_by_the_inference(index_no_opener):
    """ "Not seen" is weak evidence. A body with an opener loses one step to a false
    positive; a body without one would lose the only plan it had — so it is not asked."""
    steps = parse_sequence(
        [
            {"op": "approach", "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"}},
            {"op": "grasp"},
        ],
        allowed_ops=index_no_opener,
        initial_state=["payload.clear"],
        blocked_access={"carton": "cabinet"},
    )
    assert len(steps) == 2


def test_an_unobserved_barrier_is_never_invented(index):
    """No evidence and no self-contradiction → nothing to reject. Unknown is not false."""
    steps = _parse_access(
        [
            {"op": "approach", "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"}},
            {"op": "grasp"},
        ],
        index,
    )
    assert len(steps) == 2


def test_locating_relations_that_enclose_nothing_do_not_block(index):
    """ "the box ON the table" / "beside the hat" name no barrier, so nothing is required."""
    for relation in ("on", "beside", "near"):
        steps = _parse_access(
            [
                {"op": "approach", "params": {"object_name": "carton", "reference": "table", "relation": relation}},
                {"op": "grasp"},
                {"op": "place"},
                {"op": "pull", "params": {"object_name": "table"}},
            ],
            index,
        )
        assert len(steps) == 4, relation


# --------------------------------------------------------------------------- #
# A loop is not a way out
# --------------------------------------------------------------------------- #
def _loop(body):
    return {"loop": {"detect": {"op": "locate", "params": {"object_name": "carton"}}, "bind": "target", "body": body}}


def test_wrapping_the_reach_in_a_loop_does_not_open_the_barrier_any_earlier(index):
    """A loop body is validated on its own — so access state has to cross the boundary.

    Left alone, this is the escape hatch: put the reach inside a loop, leave the opening
    outside and after it, and neither half sees the contradiction.
    """
    with pytest.raises(SequenceError, match="only clears AFTER this loop"):
        _parse_access(
            [
                _loop(
                    [
                        {
                            "op": "approach",
                            "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"},
                        },
                        {"op": "grasp"},
                        {"op": "place"},
                    ]
                ),
                {"op": "pull", "params": {"object_name": "cabinet"}},
            ],
            index,
        )


def test_a_loop_after_the_barrier_is_open_is_accepted(index):
    steps = _parse_access(
        [
            {"op": "pull", "params": {"object_name": "cabinet"}},
            _loop(
                [
                    {"op": "approach", "params": {"object_name": "carton", "reference": "cabinet", "relation": "in"}},
                    {"op": "grasp"},
                    {"op": "place"},
                ]
            ),
        ],
        index,
    )
    assert len(steps) == 2


def test_perception_evidence_reaches_inside_a_loop_body(index):
    with pytest.raises(SequenceError, match="in the way"):
        _parse_access(
            [
                _loop(
                    [
                        {"op": "approach", "params": {"object_name": "carton"}},
                        {"op": "grasp"},
                        {"op": "place"},
                    ]
                ),
            ],
            index,
            blocked_access={"carton": "crate"},
        )


# --------------------------------------------------------------------------- #
# Deriving the evidence from the pre-plan look
# --------------------------------------------------------------------------- #
def _box(name, cx, cy, cz, w=200.0, d=200.0, h=200.0):
    return {
        "object": name,
        "center_mm": [cx, cy, cz],
        "front_x_mm": cx - d / 2,
        "back_x_mm": cx + d / 2,
        "width_mm": w,
        "height_mm": h,
        "top_z_mm": cz + h / 2,
        "distance_mm": (cx**2 + cy**2) ** 0.5,
        "forward_mm": cx,
        "n_points": 500,
    }


def test_evidence_from_the_task_qualifier():
    scene = {"count": 0, "objects": [], "references": [_box("cabinet", 1500, 0, 600)], "missing": ["carton"]}
    grounding = {"carton": {"reference": "cabinet", "relation": "in"}}
    assert _blocked_access(scene, grounding) == {"carton": "cabinet"}


def test_no_evidence_when_the_container_was_not_seen_either():
    scene = {"count": 0, "objects": [], "missing": ["carton", "cabinet"]}
    grounding = {"carton": {"reference": "cabinet", "relation": "in"}}
    assert _blocked_access(scene, grounding) == {}


def test_evidence_from_geometry_alone_with_no_qualifier():
    """A crate measured sitting on the box. The task said nothing about it."""
    scene = {"count": 2, "objects": [_box("carton", 800, 0, 300), _box("crate", 800, 0, 500)]}
    assert _blocked_access(scene, {}) == {"carton": "crate"}


def test_things_standing_side_by_side_block_nothing():
    scene = {"count": 2, "objects": [_box("carton", 800, 0, 300), _box("crate", 800, 400, 300)]}
    assert _blocked_access(scene, {}) == {}


_TWO = {"carton": [{"reference": "banana", "relation": "beside"}, {"reference": "cabinet", "relation": "in"}]}


def _step(**params):
    return {"op": "locate", "params": {"object_name": "carton", **params}}


def test_both_qualified_instances_are_kept():
    assert qualifiers_for(_TWO, "carton") == (
        {"reference": "banana", "relation": "beside"},
        {"reference": "cabinet", "relation": "in"},
    )


def test_either_qualifier_is_accepted(qualifier_index):
    """The task said which boxes exist, not which order to take them in."""
    steps = parse_sequence(
        [
            _step(reference="banana", relation="beside"),
            {"op": "grasp"},
            {"op": "place"},
            _step(reference="cabinet", relation="in"),
            {"op": "grasp"},
            {"op": "place"},
        ],
        allowed_ops=qualifier_index,
        initial_state=["payload.clear"],
        grounding=_TWO,
    )
    assert len(steps) == 6


def test_a_qualifier_the_task_never_stated_is_still_rejected(qualifier_index):
    with pytest.raises(SequenceError, match="beside 'banana' / in 'cabinet'"):
        parse_sequence(
            [_step(reference="hat", relation="on")],
            allowed_ops=qualifier_index,
            initial_state=["payload.clear"],
            grounding=_TWO,
        )


def test_dropping_the_qualifier_entirely_is_still_rejected(qualifier_index):
    with pytest.raises(SequenceError, match="but it passes neither"):
        parse_sequence([_step()], allowed_ops=qualifier_index, initial_state=["payload.clear"], grounding=_TWO)


def test_the_single_qualifier_shorthand_still_works(qualifier_index):
    one = {"carton": {"reference": "cabinet", "relation": "in"}}
    assert qualifiers_for(one, "carton") == ({"reference": "cabinet", "relation": "in"},)
    with pytest.raises(SequenceError):
        parse_sequence(
            [_step(reference="banana", relation="beside")],
            allowed_ops=qualifier_index,
            initial_state=["payload.clear"],
            grounding=one,
        )


def test_blocked_access_reads_every_qualifier():
    """Only the cabinet one is a containment relation, and only that box was unseen."""
    scene = {
        "count": 0,
        "objects": [],
        "references": [
            {
                "object": "cabinet",
                "center_mm": [1500, 0, 600],
                "front_x_mm": 1400,
                "back_x_mm": 1600,
                "width_mm": 800,
                "height_mm": 1200,
                "top_z_mm": 1200,
                "n_points": 500,
            }
        ],
        "missing": ["carton"],
    }
    assert _blocked_access(scene, _TWO) == {"carton": "cabinet"}
