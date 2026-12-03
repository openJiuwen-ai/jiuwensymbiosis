# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Shared action contracts, per-body capabilities and planner vocabulary."""

from __future__ import annotations

import importlib
import inspect
import itertools
import re

import pytest

from jiuwensymbiosis.api import defaults
from jiuwensymbiosis.api.actions import (
    ACTIONS,
    LOCATE_FOR_GRASP,
    ActionSpec,
    ContractViolation,
    UnknownCapability,
    _register,
    implements,
    planner_vocabulary,
)
from jiuwensymbiosis.api.base import BaseRobotApi
from jiuwensymbiosis.api.decorators import schema_from_typeddict
from jiuwensymbiosis.api.state import KNOWN_STATE_TOKENS
from jiuwensymbiosis.env.base import KNOWN_CAPABILITIES
from jiuwensymbiosis.env.mock import MockArmEnv
from jiuwensymbiosis.introspect import build_session
from jiuwensymbiosis.tools.builder import list_tool_meta
from jiuwensymbiosis.tools.robot_control_tool import _build_action_index


class TestVocabularyWellFormed:
    def test_every_name_matches_its_key(self):
        for key, spec in ACTIONS.items():
            assert key == spec.name

    @pytest.mark.parametrize("spec", ACTIONS.values(), ids=lambda s: s.name)
    def test_capability_is_in_the_closed_set(self, spec):
        assert spec.capability is None or spec.capability in KNOWN_CAPABILITIES

    @pytest.mark.parametrize("spec", ACTIONS.values(), ids=lambda s: s.name)
    def test_state_tokens_are_in_the_closed_set(self, spec):
        for token in (*spec.requires, *spec.provides, *spec.invalidates):
            assert token in KNOWN_STATE_TOKENS

    @pytest.mark.parametrize("spec", ACTIONS.values(), ids=lambda s: s.name)
    def test_required_params_are_declared_params(self, spec):
        assert set(spec.required_params) <= set(spec.params)

    @pytest.mark.parametrize("spec", [s for s in ACTIONS.values() if s.produces_location], ids=lambda s: s.name)
    def test_location_producers_declare_a_result_shape(self, spec):
        """A step that senses something must say what fields it returns.

        Without it a plan cannot write ``<bind>.field`` at all, and — worse —
        ``parse_sequence``'s field check degrades to a no-op, so an invented field
        reaches the robot instead of being rejected at compile time. This is the
        regression that made every cruzr sensing action unusable for data flow.

        Checks the DERIVED schema, not just ``result is not None``: a non-TypedDict
        (``result=dict``) satisfies the weaker form while still yielding no fields.
        """
        from jiuwensymbiosis.api.decorators import schema_from_typeddict

        assert schema_from_typeddict(spec.result).get("properties")


class TestDescriptionsAreOneLanguage:
    """Descriptions are prompt data, and the vocabulary is one document — keep it in one
    language. It started out mixed (24 English + 6 Chinese) purely because the texts were
    transcribed verbatim from wherever each action used to be declared; that is exactly the
    kind of drift this layer exists to stop.
    """

    @pytest.mark.parametrize("spec", ACTIONS.values(), ids=lambda s: s.name)
    def test_description_is_english(self, spec):
        cjk = [ch for ch in spec.description if "\u4e00" <= ch <= "\u9fff"]
        assert not cjk, f"{spec.name} description mixes Chinese into the English vocabulary: {cjk[:8]}"


class TestSingleSourceOfContract:
    """The invariant this whole layer exists for: one action, one contract."""

    def test_no_action_name_is_declared_twice(self):
        # ACTIONS is built by _register, which rejects duplicates outright; assert the
        # property directly so the guarantee is visible where a reader looks for it.
        assert len(ACTIONS) == len({spec.name for spec in ACTIONS.values()})

    def test_specs_are_immutable(self):
        spec = next(iter(ACTIONS.values()))
        with pytest.raises(AttributeError):  # frozen dataclass
            spec.name = "something else"  # type: ignore[misc]


class TestSpecValidation:
    def test_unknown_capability_is_rejected(self):
        with pytest.raises(UnknownCapability):
            ActionSpec(name="x", description="d", capability="myvendor.special")

    def test_unknown_state_token_is_rejected(self):
        with pytest.raises(ValueError):
            ActionSpec(name="x", description="d", provides=("payload.levitating",))

    def test_required_param_outside_params_is_rejected(self):
        with pytest.raises(ValueError):
            ActionSpec(name="x", description="d", params=("a",), required_params=("b",))

    def test_sensing_without_a_result_shape_cannot_enter_the_vocabulary(self):
        # Checked on registration, not construction: a one-off spec declared inline next
        # to its single implementation is nobody else's contract to read.
        with pytest.raises(ValueError, match="produces a location"):
            _register(ActionSpec(name="x", description="d", params=(), produces_location=True))

    def test_a_shapeless_result_type_is_rejected_too(self):
        # ``dict`` is not None but yields no fields — the loophole that let
        # pixel_to_base_xyz claim a location it could not be read from.
        with pytest.raises(ValueError, match="no readable result shape"):
            _register(ActionSpec(name="x", description="d", params=(), produces_location=True, result=dict))

    def test_a_vocabulary_entry_must_state_its_params(self):
        with pytest.raises(ValueError, match="does not state its params"):
            _register(ActionSpec(name="x", description="d"))


class TestImplements:
    SPEC = ActionSpec(
        name="_demo_action",
        description="demo",
        capability="motion.base",
        params=("a", "b"),
        required_params=("a",),
        tags=("motion",),
        invalidates_locations=True,
    )

    def test_contract_comes_from_the_spec_not_the_method(self):
        class Body:
            @implements(self.SPEC)
            def _demo_action(self, a: float, b: int = 0) -> dict: ...

        meta = Body._demo_action.__tool_meta__
        assert meta.name == "_demo_action"
        assert meta.capability == "motion.base"
        assert meta.description == "demo"
        assert meta.invalidates_locations is True
        assert meta.tags == ["motion"]

    def test_a_signature_that_cannot_take_a_contract_param_fails_at_import(self):
        # The whole point of checking here: a mismatch that only shows up when the
        # planner emits that param would surface as a TypeError mid-motion.
        with pytest.raises(ContractViolation, match=r"does not accept \['b'\]"):

            class Body:
                @implements(self.SPEC)
                def _demo_action(self, a: float) -> dict: ...

    def test_kwargs_satisfies_any_contract_param(self):
        class Body:
            @implements(self.SPEC)
            def _demo_action(self, **kw) -> dict: ...

        assert Body._demo_action.__tool_meta__.name == "_demo_action"

    def test_body_extras_are_not_advertised(self):
        """A param only this body has stays callable but unadvertised.

        Otherwise a plan would come to depend on something the next body lacks.
        """

        class Body:
            @implements(self.SPEC)
            def _demo_action(self, a: float, b: int = 0, vendor_knob: float = 1.0) -> dict: ...

        props = Body._demo_action.__tool_meta__.input_params["properties"]
        assert set(props) == {"a", "b"}
        assert "vendor_knob" in inspect.signature(Body._demo_action).parameters

    def test_a_body_cannot_add_prose_of_its_own(self):
        """Every word a planner reads comes from the spec — an implementation has no channel
        for saying something about itself. A fact that changes a plan and holds on only one
        robot means the action is not the same action there, which is a contract problem;
        a fact that holds everywhere belongs in the spec and every body gets it free."""
        with pytest.raises(TypeError):
            implements(self.SPEC, body_note="wheels only")  # type: ignore[call-arg]

        class Body:
            @implements(self.SPEC)
            def _demo_action(self, a: float, b: int = 0) -> dict: ...

        meta = Body._demo_action.__tool_meta__
        assert meta.description == "demo"
        assert meta.full_description() == "demo"


class TestPlannerVocabulary:
    def test_gated_by_capability(self):
        vocab = planner_vocabulary({"motion.base"})
        assert "navigate_relative" in vocab
        assert "dual_arm_grasp" not in vocab

    def test_ungated_actions_are_always_present(self):
        assert "home" in planner_vocabulary(set())

    def test_debug_actions_are_excluded(self):
        vocab = planner_vocabulary(KNOWN_CAPABILITIES)
        for name in ("drive_arc", "get_image", "pixel_to_base_xyz", "move_named_joint"):
            assert name in ACTIONS
            assert name not in vocab, f"{name} is bring-up/diagnostic; it must not compete for planner attention"

    def test_a_bearing_is_not_a_location(self):
        """search_target reports a DIRECTION, so it must not claim to produce a location.

        Claiming one would let the validator accept ``search_target`` → a step that
        consumes a location: the plan compiles, then the consuming step reads an empty
        cache and fails on the robot.
        """
        from jiuwensymbiosis.api.actions import SEARCH_TARGET

        assert SEARCH_TARGET.produces_location is False
        assert SEARCH_TARGET.invalidates_locations is False  # reading a frame moves nothing
        assert "bearing_rad" in schema_from_typeddict(SEARCH_TARGET.result)["properties"]


# Capabilities whose actions can change where the base STANDS. Module level, not a class
# attribute: a comprehension in a class body cannot see the class namespace.
# Deliberately excludes motion.waist / motion.lift — they move the arms relative to the
# base, not the base, so a base-frame coordinate survives them.
_MOVES_THE_BASE = frozenset({"motion.base", "motion.base_servo", "motion.goal"})


class TestMovingTheBaseStalesSensing:
    """A base-frame coordinate only means anything from the standpoint it was measured at.

    An action that can drive the base must SAY so, because that one declaration is what
    every layer keys off: ``parse_sequence`` at plan time, ``runner._location_drift`` at
    run time, and ``BaseRobotApi.invalidate_sensing_cache`` for the api's own sensing
    cache. An action that drives without declaring it hands the next grasp coordinates
    measured somewhere else — and nothing anywhere would notice.
    """

    @pytest.mark.parametrize(
        "spec", [s for s in ACTIONS.values() if s.capability in _MOVES_THE_BASE], ids=lambda s: s.name
    )
    def test_a_base_moving_action_stales_earlier_sensing(self, spec):
        assert spec.invalidates_locations, (
            f"{spec.name} is gated on {spec.capability}, so it can move where the base stands, "
            f"but it does not stale earlier sensing. Set invalidates_locations=True."
        )

    def test_the_gate_still_names_real_capabilities(self):
        # The check above is vacuous if a capability gets renamed out from under it.
        assert _MOVES_THE_BASE <= KNOWN_CAPABILITIES
        assert [s for s in ACTIONS.values() if s.capability in _MOVES_THE_BASE]

    # NOT asserted here: that only these capabilities invalidate. `home` is ungated
    # (capability=None) and a body whose home drives back to a dock WOULD move the base —
    # so the reverse direction is a judgement about one body, not a property of the
    # vocabulary. If such a body arrives, that is the moment to split HOME.


class TestGraspPlaceLanesAreSymmetric:
    """The vocabulary splits on "what are you about to do", not "what is that thing".

    That axis only helps if it is applied consistently: a `_for_grasp` action with no
    `_for_place` twin (or the reverse) puts the planner back to guessing, because one
    lane would silently be the only option for a task that belongs in the other.
    """

    def test_every_lane_action_has_its_twin(self):
        lanes = {n for n in ACTIONS if n.endswith(("_for_grasp", "_for_place"))}
        assert lanes, "the lane suffix vanished — did a rename drop it?"
        for name in sorted(lanes):
            stem, _, side = name.rpartition("_for_")
            twin = f"{stem}_for_{'place' if side == 'grasp' else 'grasp'}"
            assert twin in ACTIONS, f"{name} has no {twin}: one lane would be the only option"

    def test_twins_agree_on_everything_but_the_side(self):
        for name in sorted(n for n in ACTIONS if n.endswith("_for_grasp")):
            grasp, place = ACTIONS[name], ACTIONS[name.replace("_for_grasp", "_for_place")]
            assert grasp.capability == place.capability
            assert grasp.params == place.params
            assert grasp.produces_location == place.produces_location
            assert grasp.invalidates_locations == place.invalidates_locations

    def test_each_description_points_at_its_twin(self):
        """A name alone is a hint. The description must NAME the other lane, so a planner
        reading one is told the alternative exists at the moment it is choosing — the
        failure this prevents is classifying the OBJECT instead of the TASK."""
        for name in sorted(n for n in ACTIONS if n.endswith(("_for_grasp", "_for_place"))):
            stem, _, side = name.rpartition("_for_")
            twin = f"{stem}_for_{'place' if side == 'grasp' else 'grasp'}"
            assert twin in ACTIONS[name].description, f"{name} never mentions {twin}"


class TestGotoXyzrOrientationIsBodyDeclared:
    """``goto_xyzr`` used to promise "the tool points down" in the shared description while
    so101 resolved orientation from its own config (default ``preserve``, i.e. whatever tilt
    the arm was already in) and piper commanded a calibrated 30-degree tilt. The promise was
    prose, so nothing checked it, and a planner could not see or set the real policy. These
    tests keep the contract honest."""

    def test_the_shared_description_promises_no_orientation(self):
        from jiuwensymbiosis.api.actions import GOTO_XYZR

        assert "orientation_policy" in GOTO_XYZR.description
        assert "the tool points down" not in GOTO_XYZR.description

    def test_orientation_policy_is_a_contract_param_so_every_body_must_accept_it(self):
        from jiuwensymbiosis.api.actions import GOTO_XYZR

        assert "orientation_policy" in (GOTO_XYZR.params or ())
        assert "orientation_policy" not in GOTO_XYZR.required_params

    def test_each_body_advertises_its_own_values_not_a_shared_union(self):
        """The enum comes from the body's own ``Literal``, so the planner reads THIS robot.
        Pinning the exact lists would freeze today's capability — piper is expected to widen
        beyond top_down — so what is asserted is the invariant: every body advertises a
        non-empty enum, and the bodies are allowed to differ."""
        from jiuwensymbiosis.adapters.piper.api import PiperApi
        from jiuwensymbiosis.adapters.so101.api import So101Api

        def enum_of(cls):
            return cls.goto_xyzr.__tool_meta__.input_params["properties"]["orientation_policy"]["enum"]

        known = {"preserve", "top_down", "grasp"}
        for cls in (PiperApi, So101Api):
            values = enum_of(cls)
            assert values, f"{cls.__name__} advertises no orientation_policy at all"
            assert set(values) <= known, f"{cls.__name__} invents a policy outside the shared set"
        assert enum_of(PiperApi) != enum_of(So101Api), "a shared union would defeat the point"

    def test_a_body_default_is_one_of_the_values_it_advertises(self):
        """Otherwise omitting the parameter would do something the planner was never offered."""
        import importlib

        from jiuwensymbiosis.adapters.piper.api import PiperApi
        from jiuwensymbiosis.adapters.so101.api import So101Api

        for name, cls in (("piper", PiperApi), ("so101", So101Api)):
            session = getattr(
                importlib.import_module(f"jiuwensymbiosis.adapters.{name}"), f"build_{name}_session"
            ).from_yaml(f"configs/{name}/{name}.yaml")
            values = cls.goto_xyzr.__tool_meta__.input_params["properties"]["orientation_policy"]["enum"]
            assert session.env.default_orientation_policy in values, name

    def test_a_body_refuses_a_value_outside_its_own_enum(self):
        """Refused by NOT being in this body's enum — not by being any particular word, so
        widening piper to accept 'preserve' later leaves this test measuring the same thing."""
        from types import SimpleNamespace

        from jiuwensymbiosis.adapters.piper.api import PiperApi

        api = PiperApi.__new__(PiperApi)
        api.env = SimpleNamespace()
        with pytest.raises(ValueError):
            api.goto_xyzr(200.0, 0.0, 250.0, orientation_policy="not_a_policy")


class OneActionBody(BaseRobotApi):
    """A body that wants the 3-D measurement and nothing else."""

    @implements(LOCATE_FOR_GRASP)
    def locate_for_grasp(self, object_name: str = "box", reference: str | None = None, relation: str = "on") -> dict:
        return defaults.locate_for_grasp(self, object_name, reference, relation)


def test_one_action_body_only_exposes_its_declared_action_and_home():
    api = OneActionBody(MockArmEnv())
    assert {meta["name"] for meta in list_tool_meta(api)} == {"locate_for_grasp", "home"}
    inherited = {
        name
        for cls in OneActionBody.__mro__[1:]
        for name, value in vars(cls).items()
        if hasattr(value, "__tool_meta__")
    }
    assert inherited == {"home"}


def test_capability_follows_the_action_not_the_component():
    """Reaching the shared pipeline is not evidence of a detector — implementing an action is."""
    api = OneActionBody(MockArmEnv())
    assert api.capabilities == frozenset({"vision.detection"})

    class HoldsButDeclaresNothing(BaseRobotApi):
        def __init__(self, env):
            super().__init__(env)

    assert HoldsButDeclaresNothing(MockArmEnv()).capabilities == frozenset()


class TestSharedImplementationsDeclareNoContract:
    """A shared implementation is REACHED, never inherited, so it is not in any Api's MRO and
    ``build_robot_tools`` never sees it. An ``@implements`` down there was therefore a second
    copy of the contract that nothing read — the same "declared twice" problem the ActionSpec
    vocabulary exists to remove, surviving in the last place.

    The contract is declared once, on the adapter method that forwards to ``api.defaults``."""

    def test_no_shared_implementation_carries_a_tool_meta(self):
        from jiuwensymbiosis.api import defaults
        from jiuwensymbiosis.motion import approach
        from jiuwensymbiosis.perception import scene3d

        offenders = [
            f"{mod.__name__}.{name}"
            for mod in (defaults, approach, scene3d)
            for name, value in vars(mod).items()
            if getattr(value, "__tool_meta__", None) is not None
        ]
        assert not offenders, (
            f"{offenders} declare a contract they cannot expose. Move the @implements onto "
            "the adapter method that forwards here."
        )

    def test_the_holder_declares_every_action_it_forwards(self):
        """What the component would have advertised must still be advertised — by the body."""
        from jiuwensymbiosis.adapters.cruzr.api import CruzrApi

        declared = {
            meta.name
            for value in vars(CruzrApi).values()
            if (meta := getattr(value, "__tool_meta__", None)) is not None
        }
        forwarded = {
            "locate_for_grasp",
            "locate_for_place",
            "analyze_scene",
            "search_target",
            "approach_for_grasp",
            "approach_for_place",
        }
        assert forwarded <= declared


# The shipped bodies. A new adapter belongs here the day it ships.
_BODIES = (("piper", "PiperApi", "PiperEnv"), ("so101", "So101Api", "So101Env"), ("cruzr", "CruzrApi", "CruzrEnv"))

# Known forks, each with the decision that has been made about it. Kept as an explicit
# waiver list rather than a silent skip: the entry is where the reasoning lives, and
# deleting it is what "we fixed it" looks like.
_ACCEPTED_FORKS: dict[str, str] = {
    "vision.detection": (
        "get_grasp_info_simple (piper/so101) vs locate_for_grasp/locate_for_place (cruzr). "
        "The contracts genuinely differ — one returns a ready-to-descend grasp_z for a single "
        "gripper, the other returns face normals and a landing footprint for a body that must "
        "square up and clamp. Under review: this may be a gate too coarse (the cruzr pair only "
        "makes sense with motion.base + grasp.dual_arm) rather than a naming fork."
    ),
}


def _bodies() -> dict[str, tuple[frozenset[str], set[str]]]:
    """``{body: (declared capabilities, implemented action names)}``."""
    out: dict[str, tuple[frozenset[str], set[str]]] = {}
    for name, api_cls, env_cls in _BODIES:
        api = getattr(importlib.import_module(f"jiuwensymbiosis.adapters.{name}.api"), api_cls)
        env = getattr(importlib.import_module(f"jiuwensymbiosis.adapters.{name}.env"), env_cls)
        implemented = {
            meta.name
            for cls in api.__mro__
            for value in vars(cls).values()
            if (meta := getattr(value, "__tool_meta__", None)) is not None
        }
        out[name] = (frozenset(env.capabilities), implemented)
    return out


def _capabilities_under_test() -> list[str]:
    """Capabilities at least two shipped bodies declare — only there can a fork exist."""
    bodies = _bodies()
    declared = {s.capability for s in ACTIONS.values() if s.capability}
    return sorted(cap for cap in declared if sum(1 for caps, _ in bodies.values() if cap in caps) >= 2)


@pytest.mark.parametrize("capability", _capabilities_under_test())
def test_no_body_specific_action_names_under_a_shared_capability(capability: str) -> None:
    bodies = _bodies()
    holders = {name: impl for name, (caps, impl) in bodies.items() if capability in caps}
    under_cap = {
        name: {a for a in impl if ACTIONS[a].capability == capability if a in ACTIONS} for name, impl in holders.items()
    }

    forks = [
        (a, b, sorted(under_cap[a] - under_cap[b]), sorted(under_cap[b] - under_cap[a]))
        for a, b in itertools.combinations(sorted(under_cap), 2)
        if not (under_cap[a] <= under_cap[b] or under_cap[b] <= under_cap[a])
    ]
    if not forks:
        assert capability not in _ACCEPTED_FORKS, (
            f"'{capability}' is on the accepted-forks list but no longer forks — delete the entry."
        )
        return

    detail = "; ".join(
        f"{a} has {only_a} that {b} lacks, {b} has {only_b} that {a} lacks" for a, b, only_a, only_b in forks
    )
    if capability in _ACCEPTED_FORKS:
        pytest.xfail(f"known fork under '{capability}': {_ACCEPTED_FORKS[capability]} ({detail})")
    pytest.fail(
        f"the vocabulary forks under '{capability}': {detail}.\n"
        "Two names for one concept, chosen by which robot you are standing in front of. Either "
        "converge them onto one action name (body difference belongs in the parameter values), or "
        "split the capability so the gate — not the name — carries the difference. If they really "
        "are two different actions, record why in _ACCEPTED_FORKS."
    )


CONFIGS = ["configs/piper/piper.yaml", "configs/so101/so101.yaml", "configs/cruzr/cruzr.yaml"]


def _ids(path: str) -> str:
    return path.split("/")[1]


@pytest.mark.parametrize("config", CONFIGS, ids=_ids)
def test_planner_only_actions_all_come_from_the_shared_vocabulary(config):
    session = build_session(config)
    visible = _build_action_index(session.api, env=session.env, planner_only=True)
    stray = sorted(set(visible) - set(ACTIONS))
    assert not stray, (
        f"{_ids(config)} exposes {stray} to the planner but they are not in the shared "
        f"vocabulary. A body-specific tool must stay planner-invisible, or be promoted "
        f"to an ActionSpec so every body means the same thing by it."
    )


@pytest.mark.parametrize("config", CONFIGS, ids=_ids)
def test_dispatch_index_still_carries_the_body_specific_tools(config):
    """Invisible ≠ unavailable: robot_control and scripts must still reach them."""
    session = build_session(config)
    dispatchable = _build_action_index(session.api, env=session.env)
    visible = _build_action_index(session.api, env=session.env, planner_only=True)
    assert set(visible) < set(dispatchable)


def test_builtin_skills_only_name_actions_the_vocabulary_defines():
    """Every ``action`` a SKILL.md prescribes must exist as a shared action.

    A name that has drifted (renamed, merged away, demoted to a private method)
    makes ``parse_sequence`` reject the whole expansion with ``unknown op`` — at
    run time, on the robot. Catch it here instead.
    """
    from jiuwensymbiosis.agent.fast import DEFAULT_REGISTRY
    from jiuwensymbiosis.agent.fast.sequence import KNOWN_SPECIAL_OPS

    known = set(ACTIONS) | set(KNOWN_SPECIAL_OPS)
    offenders: dict[str, set[str]] = {}
    for skill in DEFAULT_REGISTRY.skills_markdown():
        # Action names appear as `backticked_identifier` in the workflow tables.
        named = set(re.findall(r"`([a-z_][a-z0-9_]*)`", skill["markdown"]))
        # Only judge names that look like actions we might have moved: anything the
        # vocabulary once had. Free prose (`robot_control`, `motion.base`, …) is not
        # an action and must not be flagged.
        suspects = {n for n in named if n in known or n in _RETIRED_ACTION_NAMES}
        gone = {n for n in suspects if n not in known}
        if gone:
            offenders[skill["name"]] = gone
    assert not offenders, f"SKILL.md names actions that no longer exist: {offenders}"


# Names that used to be actions and were deliberately retired. Listing them keeps the
# check above honest: a SKILL.md still mentioning one is a real bug, not free prose.
_RETIRED_ACTION_NAMES = {"face_object", "face_surface"}
