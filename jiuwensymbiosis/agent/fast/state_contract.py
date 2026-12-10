# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""State contract shared by distillation and the canary.

Both simulate a sequence with ``api.state``. The walk lives here so the two
cannot drift. Capability overlap (requires-all ∩ excludes, or a requires-any
set covered by excludes) stays with the caller: a hand-written skill must not
have to raise the distill error.

A loop can end three ways, matching the runner: the first detect already sees
no target, a later detect ends it when another iteration is allowed, or
``max_iters`` / the hard cap stops after the body. ``max_iters`` of 1 has no
later detect. The raw walk counts a boolean ``max_iters`` as one iteration,
the same count ``range(True)`` runs. ``parse_sequence`` still rejects a boolean.

``aligned`` is the state ``parse_sequence`` would still be holding. A loop is
not folded into it, and neither is a special op. Later steps therefore do not
treat a loop body as having satisfied or consumed a precondition. Worlds used
for ``provides`` / ``invalidates`` do see those effects, including special-op
motion: ``track_detect`` pre-scans ``body.home`` and then drops it,
``track_grasp`` drops ``body.home`` only when it was already held, and both
stale locations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from jiuwensymbiosis.agent.fast.sequence import (
    SPECIAL_OP_CAPS,
    TRACK_GRASP,
    TRACK_GRASP_ANY_CAPABILITIES,
)
from jiuwensymbiosis.api.decorators import ToolMeta
from jiuwensymbiosis.api.state import apply_effects, missing_requirements, validate_tokens


@dataclass(frozen=True)
class StateContract:
    """Root contract plus the scoped requires used for a follow-up re-check."""

    requires: tuple[str, ...]
    may_require: tuple[str, ...]
    provides: tuple[str, ...]
    invalidates: tuple[str, ...]
    invalidates_locations: bool
    capabilities: tuple[str, ...]
    requires_capabilities: tuple[str, ...]
    excludes_capabilities: tuple[str, ...]
    scoped_requires: tuple[str, ...]


@dataclass(frozen=True)
class _Held:
    """One possible self-state, plus every root token that state has held."""

    state: frozenset[str] = field(default_factory=frozenset)
    ever: frozenset[str] = field(default_factory=frozenset)


@dataclass
class _Facts:
    """Skill-level contract accumulated while the executions are simulated."""

    requires: list[str] = field(default_factory=list)
    seen_requires: set[str] = field(default_factory=set)
    may_require: list[str] = field(default_factory=list)
    seen_may: set[str] = field(default_factory=set)
    scoped: list[str] = field(default_factory=list)
    seen_scoped: set[str] = field(default_factory=set)
    requires_capabilities: list[str] = field(default_factory=list)
    seen_caps: set[str] = field(default_factory=set)
    excludes_capabilities: list[str] = field(default_factory=list)
    seen_excludes: set[str] = field(default_factory=set)
    uses_track_grasp: bool = False
    invalidates_locations: bool = False

    def note(self, meta: ToolMeta | None) -> None:
        if meta is None:
            return
        cap = meta.capability
        if cap and cap not in self.seen_caps:
            self.seen_caps.add(cap)
            self.requires_capabilities.append(cap)
        if meta.invalidates_locations:
            self.invalidates_locations = True

    def note_op(self, op: str, meta: ToolMeta | None) -> None:
        self.note(meta)
        if op == TRACK_GRASP:
            self.uses_track_grasp = True
        rule = SPECIAL_OP_CAPS.get(op)
        if rule is None:
            return
        if rule.moves_body:
            self.invalidates_locations = True
        for cap in sorted(rule.all_of):
            if cap and cap not in self.seen_caps:
                self.seen_caps.add(cap)
                self.requires_capabilities.append(cap)
        for cap in sorted(rule.none_of):
            if cap and cap not in self.seen_excludes:
                self.seen_excludes.add(cap)
                self.excludes_capabilities.append(cap)

    def record(self, token: str) -> None:
        """Remember one unmet precondition: root for frontmatter, raw token for the re-check."""
        root = _root_token(token)
        if root not in self.seen_requires:
            self.seen_requires.add(root)
            self.requires.append(root)
        if token not in self.seen_scoped:
            self.seen_scoped.add(token)
            self.scoped.append(token)

    def record_may(self, token: str) -> None:
        """Remember a body or later-detect precondition the opening state did not hold.

        This is not a skill-level ``requires``. Zero iterations can still succeed
        without it, and a root already published as an unconditional require is
        not repeated.
        """
        root = _root_token(token)
        if root in self.seen_requires or root in self.seen_may:
            return
        self.seen_may.add(root)
        self.may_require.append(root)


def _root_token(token: str) -> str:
    """Strip an optional ``:effector`` qualifier so frontmatter stays in the closed vocabulary."""
    return token.split(":", 1)[0]


def _meta_for(op: str, ops: Mapping[str, Any]) -> ToolMeta | None:
    fn = ops.get(op)
    meta = getattr(fn, "__tool_meta__", None)
    return meta if isinstance(meta, ToolMeta) else None


def _next_state(state: frozenset[str], meta: ToolMeta, effector: Any) -> tuple[frozenset[str], tuple[str, ...]]:
    unmet = missing_requirements(state, meta.requires, effector=effector)
    assumed = frozenset(set(state) | set(unmet))
    nxt = apply_effects(assumed, provides=meta.provides, invalidates=meta.invalidates, effector=effector)
    return nxt, unmet


def _apply_held(held: _Held, meta: ToolMeta, effector: Any) -> _Held:
    nxt, unmet = _next_state(held.state, meta, effector)
    assumed = frozenset(set(held.state) | set(unmet))
    ever = set(held.ever)
    ever.update(_root_token(token) for token in assumed)
    ever.update(_root_token(token) for token in nxt)
    return _Held(nxt, frozenset(ever))


def _apply_special_motion(held: _Held, op: str, facts: _Facts) -> _Held:
    """Apply a runner special op to one world. ``aligned`` is left alone.

    ``track_detect`` holds each pre-scan token, then the servo drops
    ``body.home``. ``track_grasp`` has no pre-scan, so ``body.home`` is dropped
    only when this world already held it. Both set ``invalidates_locations``.
    An unknown op leaves the world unchanged.
    """
    rule = SPECIAL_OP_CAPS.get(op)
    if rule is None:
        return held
    if not rule.moves_body:
        return held
    facts.invalidates_locations = True
    state = set(held.state)
    ever = set(held.ever)
    for token in rule.prescan_tokens:
        root = _root_token(token)
        state.add(root)
        ever.add(root)
    if "body.home" in state:
        ever.add("body.home")
        state.discard("body.home")
    return _Held(frozenset(state), frozenset(ever))


def _step_call(item: Mapping[str, Any]) -> tuple[str, dict[str, Any]] | None:
    op = item.get("op")
    if not isinstance(op, str) or not op:
        return None
    params = item.get("params")
    return op, params if isinstance(params, dict) else {}


@dataclass(frozen=True)
class _LoopParts:
    """One loop, including the cap the runner actually stops on."""

    detect_op: str | None
    detect_params: dict[str, Any]
    body: list[Any]
    max_iters: int | None


def _explicit_max_iters(raw_cap: Any) -> int | None:
    """Cap the raw walk uses. A boolean counts as one iteration.

    ``parse_sequence`` still rejects a boolean. ``True`` matches ``range(True)``.
    ``False`` is also one iteration, not ``range(False)``: a raw flag must not
    fall through to "no explicit cap" and invent a later detect. ``0`` and
    other non-positive values stay "no explicit cap", which is the runner's
    hard-cap ending, not a one-iteration loop.
    """
    if isinstance(raw_cap, bool):
        return 1
    if isinstance(raw_cap, int) and raw_cap > 0:
        return raw_cap
    return None


def _loop_parts(item: Mapping[str, Any]) -> _LoopParts | None:
    loop = item.get("loop")
    if not isinstance(loop, dict):
        return None
    detect = loop.get("detect")
    if not isinstance(detect, dict):
        detect = {}
    op = detect.get("op")
    params = detect.get("params")
    body = loop.get("body")
    return _LoopParts(
        detect_op=op if isinstance(op, str) and op else None,
        detect_params=params if isinstance(params, dict) else {},
        body=body if isinstance(body, list) else [],
        max_iters=_explicit_max_iters(loop.get("max_iters")),
    )


def _walk(
    raw: Sequence[Any],
    worlds: list[_Held],
    aligned: frozenset[str],
    ops: Mapping[str, Any],
    facts: _Facts,
    *,
    optional: bool,
) -> tuple[list[_Held], frozenset[str]]:
    """Advance ``worlds``. ``aligned`` matches ``parse_sequence`` and ignores loops.

    A loop's endings, and a special op's motion, update ``worlds`` only. They
    are not copied into ``aligned``. That is intentional and matches
    ``parse_sequence``: a later step's ``requires`` is not satisfied or
    consumed by something that happened inside the loop. Folding the body back
    into ``aligned`` would invent requires the validator does not check.

    ``optional`` is a loop body: it may not run. Unmet requires of that branch
    are ``may_require`` when the state the body actually starts from does not
    already hold them.
    """
    for item in raw:
        if not isinstance(item, dict):
            continue
        if "loop" in item:
            worlds = _branch_loop(item, worlds, aligned, ops, facts, record_detect=not optional)
            continue
        step = _step_call(item)
        if step is None:
            continue
        op, params = step
        meta = _meta_for(op, ops)
        facts.note_op(op, meta)
        if meta is None:
            worlds = [_apply_special_motion(world, op, facts) for world in worlds]
            continue
        effector = params.get("effector")
        aligned, unmet = _next_state(aligned, meta, effector)
        for token in unmet:
            if optional:
                facts.record_may(token)
            else:
                facts.record(token)
        worlds = [_apply_held(world, meta, effector) for world in worlds]
    return worlds, aligned


def _merge_worlds(worlds: list[_Held]) -> list[_Held]:
    """Collapse branches that end in the same state.

    ``provides`` is the intersection of end states and ``invalidates`` is the
    union of tokens a branch held and then dropped. Worlds that share a state
    can therefore share one ``ever`` set (the union) without changing either
    answer. Without this, each loop triples the branch list.
    """
    order: list[frozenset[str]] = []
    ever_by_state: dict[frozenset[str], set[str]] = {}
    for held in worlds:
        bucket = ever_by_state.get(held.state)
        if bucket is None:
            order.append(held.state)
            ever_by_state[held.state] = set(held.ever)
        else:
            bucket.update(held.ever)
    return [_Held(state, frozenset(ever_by_state[state])) for state in order]


def _apply_later_detect(
    held: _Held,
    meta: ToolMeta | None,
    effector: Any,
    op: str,
    facts: _Facts,
) -> _Held:
    """Re-apply detect after the body. A normal op may need a token the body dropped."""
    if meta is None:
        return _apply_special_motion(held, op, facts)
    unmet = missing_requirements(held.state, meta.requires, effector=effector)
    for token in unmet:
        facts.record_may(token)
    return _apply_held(held, meta, effector)


def _branch_loop(
    item: Mapping[str, Any],
    worlds: list[_Held],
    aligned: frozenset[str],
    ops: Mapping[str, Any],
    facts: _Facts,
    *,
    record_detect: bool,
) -> list[_Held]:
    """Split each world into the endings the runner can actually return.

    Detect effects are not copied into ``aligned``. The body is checked
    against the post-detect world, which is the state it really starts from.
    A later detect, when another iteration is allowed, is checked against the
    post-body world. ``max_iters`` of 1 has no later detect.
    """
    parts = _loop_parts(item)
    if parts is None:
        return worlds
    meta: ToolMeta | None = None
    effector: Any = None
    if parts.detect_op is not None:
        meta = _meta_for(parts.detect_op, ops)
        facts.note_op(parts.detect_op, meta)
        effector = parts.detect_params.get("effector")
        if meta is not None:
            unmet = missing_requirements(aligned, meta.requires, effector=effector)
            for token in unmet:
                if record_detect:
                    facts.record(token)
                else:
                    facts.record_may(token)
            worlds = [_apply_held(world, meta, effector) for world in worlds]
        else:
            worlds = [_apply_special_motion(world, parts.detect_op, facts) for world in worlds]
    # None != 1, so an omitted cap still has a later detect. 1 does not.
    later_detect = parts.detect_op is not None and parts.max_iters != 1
    branched: list[_Held] = []
    for world in worlds:
        branched.append(world)
        if not parts.body:
            continue
        run, _ignored = _walk(parts.body, [world], world.state, ops, facts, optional=True)
        branched.extend(run)
        if later_detect:
            for held in run:
                branched.append(_apply_later_detect(held, meta, effector, parts.detect_op or "", facts))
    return _merge_worlds(branched)


def _derive_contract(raw: list[Any], ops: Mapping[str, Any]) -> StateContract:
    """Derive frontmatter roots and the scoped initial state for re-check."""
    facts = _Facts()
    worlds, _aligned = _walk(raw, [_Held()], frozenset(), ops, facts, optional=False)
    finals = [{_root_token(token) for token in held.state} for held in worlds]
    guaranteed = set.intersection(*finals) if finals else set()
    dropped: set[str] = set()
    for held, final in zip(worlds, finals, strict=True):
        dropped.update(held.ever - final)
    requires = validate_tokens(facts.requires, field="requires", owner="distilled")
    required = set(requires)
    conditional = [token for token in facts.may_require if token not in required]
    may_require = validate_tokens(conditional, field="may_require", owner="distilled")
    provides = validate_tokens(sorted(guaranteed - required), field="provides", owner="distilled")
    invalidates = validate_tokens(sorted(dropped), field="invalidates", owner="distilled")
    capabilities = TRACK_GRASP_ANY_CAPABILITIES if facts.uses_track_grasp else ()
    return StateContract(
        requires=requires,
        may_require=may_require,
        provides=provides,
        invalidates=invalidates,
        invalidates_locations=facts.invalidates_locations,
        capabilities=capabilities,
        requires_capabilities=tuple(facts.requires_capabilities),
        excludes_capabilities=tuple(facts.excludes_capabilities),
        scoped_requires=tuple(facts.scoped),
    )


def derive_state_contract(sequence: Sequence[Any], ops: Mapping[str, Any]) -> StateContract:
    """Root state contract, including every successful ending of a loop.

    ``may_require`` is not part of the canary's four-field comparison: zero
    iterations can still succeed without it. A boolean ``max_iters`` is one
    iteration on this raw walk. ``parse_sequence`` still rejects a boolean.
    ``distill_sequence`` parses before it calls here. The canary still walks a
    sequence the parser refused, and that walk uses the same one-iteration cap.
    """
    return _derive_contract(list(sequence), ops)


__all__ = ["StateContract", "derive_state_contract"]
