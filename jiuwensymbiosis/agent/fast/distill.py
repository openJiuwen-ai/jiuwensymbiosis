# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Turn a validated action sequence into a SKILL.md the registry can load.

A successful Tier 2 plan is already a compound action: the same ``requires`` /
``provides`` / ``invalidates`` / ``invalidates_locations`` a hand-authored skill
declares can be derived by simulating the sequence with ``api.state`` (the same
effects ``parse_sequence`` uses). This module does that derivation and writes a
SKILL.md. It never calls an LLM, and the fast-path success handler does not call
it — writing is opt-in through ``write_skill`` or ``jiuwensymbiosis-distill``.

Frontmatter tokens are roots (``payload.held``), never effector-qualified.
The follow-up ``parse_sequence(initial_state=...)`` receives the scoped
preconditions, because that is what the validator looks up.

A loop can end three ways: the first detect already sees no target (the body
never runs), a later detect ends it, or ``max_iters`` / the runner hard cap
stops it after the body without another detect. ``provides`` keeps tokens held
at the end of every such execution; ``invalidates`` keeps tokens any execution
drops. A body precondition the detect does not establish is ``may_require``:
the body might run, and zero iterations can still succeed without it, so it is
not added to ``requires``. Later steps are checked the way ``parse_sequence``
checks them: a loop does not publish those effects outward.

A distilled skill is one fixed sequence, so it publishes
``requires_capabilities`` (the robot needs every one). Runner ops take that
list from ``SPECIAL_OP_CAPS[op].all_of``. ``none_of`` is published as
``excludes_capabilities``: if the robot has any listed capability, the skill
is dropped. ``track_detect`` therefore requires ``motion.servo`` and
``vision.detection``, and excludes ``vision.eye_to_hand``. ``vision.eye_in_hand``
is a wrist-camera marker and is not part of that gate. ``track_grasp`` has no
``none_of``, so the field is omitted. The skill leaves ``capabilities`` empty,
except when the sequence uses ``track_grasp``: that op also needs
``grasp.parallel`` or ``grasp.suction``, and the OR is published on
``capabilities`` (requires-any), not in ``requires_capabilities``. On a
hand-written skill that field is requires-any for whatever the author listed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import yaml

from jiuwensymbiosis.api.actions import ACTIONS
from jiuwensymbiosis.api.decorators import ActionSpec, ToolMeta
from jiuwensymbiosis.api.state import apply_effects, missing_requirements, validate_tokens
from jiuwensymbiosis.skills import SKILLS_DIR

logger = logging.getLogger(__name__)

# Built-in catalogue names. Distillation may not reuse them, even in a user directory.
BUILTIN_SKILL_NAMES: frozenset[str] = frozenset({"visual_pick", "visual_place", "transport"})

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class DistillError(ValueError):
    """The sequence, query, or write target cannot become a skill."""


def _reject_capability_overlap(
    name: str,
    requires_capabilities: Sequence[str],
    excludes_capabilities: Sequence[str],
) -> None:
    """Refuse a skill that both requires and excludes the same capability."""
    overlap = sorted(set(requires_capabilities) & set(excludes_capabilities))
    if overlap:
        raise DistillError(
            f"skill {name} requires_capabilities and excludes_capabilities "
            f"both list {overlap}"
        )


@dataclass(frozen=True)
class DistilledSkill:
    """A derived skill: planning contract plus the sequence it was distilled from."""

    name: str
    description: str
    sequence: list[dict[str, Any]]
    requires: tuple[str, ...] = ()
    may_require: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    invalidates: tuple[str, ...] = ()
    invalidates_locations: bool = False
    # Hand-written skills use ``capabilities`` as requires-any. A fixed sequence
    # leaves it empty, except ``track_grasp``: that grasp gate is OR, so the
    # skill publishes ``("grasp.parallel", "grasp.suction")`` here instead of
    # putting either name into ``requires_capabilities``.
    capabilities: tuple[str, ...] = ()
    requires_capabilities: tuple[str, ...] = ()
    # Any one of these on the robot drops the skill. Empty means no exclusion.
    # Omitted from frontmatter when empty. ``track_detect`` lists
    # ``vision.eye_to_hand``; ``track_grasp`` has no ``none_of``.
    excludes_capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _reject_capability_overlap(
            self.name, self.requires_capabilities, self.excludes_capabilities
        )

    def markdown(self) -> str:
        """SKILL.md text the registry loader can parse (frontmatter + workflow)."""
        return f"{_render_frontmatter(self)}\n\n{_render_body(self)}\n"

    def as_dict(self) -> dict[str, Any]:
        """JSON-able view, including the rendered markdown."""
        return {
            "name": self.name,
            "description": self.description,
            "requires": list(self.requires),
            "may_require": list(self.may_require),
            "provides": list(self.provides),
            "invalidates": list(self.invalidates),
            "invalidates_locations": self.invalidates_locations,
            "capabilities": list(self.capabilities),
            "requires_capabilities": list(self.requires_capabilities),
            "excludes_capabilities": list(self.excludes_capabilities),
            "sequence": self.sequence,
            "markdown": self.markdown(),
        }


def distill_sequence(
    query: str,
    sequence: Any,
    *,
    name: str | None = None,
    allowed_ops: Mapping[str, Any] | Iterable[str] | None = None,
    special_ops: frozenset[str] | set[str] | None = None,
) -> DistilledSkill:
    """Derive a skill contract from ``query`` and a validated action sequence.

    Args:
        query: the task the sequence solved; becomes the skill description and
            the default name slug.
        sequence: a raw action sequence (``list[dict]``), already in the shape
            ``parse_sequence`` accepts. Empty / malformed / illegal sequences
            raise ``DistillError``.
        name: optional skill directory name. A lowercase identifier, not a path
            (no ``..``, separator, or absolute path), and not a built-in skill.
        allowed_ops: action index (``{name: bound_method}``) or a set of names.
            ``None`` uses the shared ``ACTIONS`` vocabulary, so distillation
            needs no robot. A mapping or iterable is an allow-list: only those
            names are accepted. A callable keeps its own contract; otherwise the
            shared spec for that name is used.
        special_ops: extra compound ops to authorize. ``None`` authorizes every
            known special op that actually appears in ``sequence``.

    Returns:
        A ``DistilledSkill`` whose frontmatter the skill loader can parse.

    Raises:
        DistillError: empty query, empty/illegal sequence, or a reserved name.
    """
    from jiuwensymbiosis.agent.fast.sequence import KNOWN_SPECIAL_OPS, SequenceError, parse_sequence

    description = _one_line(query)
    if not description:
        raise DistillError("query must be a non-empty string")
    raw = _copy_sequence(sequence)
    if not raw:
        raise DistillError("sequence must be a non-empty list")

    ops = _ops_with_contracts(allowed_ops)
    present = _collect_ops(raw)
    authorized = frozenset(special_ops) if special_ops is not None else (present & KNOWN_SPECIAL_OPS)
    try:
        parse_sequence(raw, allowed_ops=ops, special_ops=authorized)
    except SequenceError as exc:
        raise DistillError(str(exc)) from exc

    contract = _derive_contract(raw, ops)
    # Frontmatter publishes root tokens. The validator looks effector-scoped
    # payload tokens up, so the re-check has to see those scoped preconditions.
    # ``may_require`` stays out of this state: zero loop iterations never need
    # those tokens, and ``parse_sequence`` does not check inside a loop body.
    try:
        parse_sequence(raw, allowed_ops=ops, special_ops=authorized, initial_state=contract.scoped_requires)
    except SequenceError as exc:
        raise DistillError(str(exc)) from exc

    skill_name = _validated_name(name or slugify_skill_name(description))
    return DistilledSkill(
        name=skill_name,
        description=description,
        sequence=raw,
        requires=contract.requires,
        may_require=contract.may_require,
        provides=contract.provides,
        invalidates=contract.invalidates,
        invalidates_locations=contract.invalidates_locations,
        capabilities=contract.capabilities,
        requires_capabilities=contract.requires_capabilities,
        excludes_capabilities=contract.excludes_capabilities,
    )


def write_skill(skill: DistilledSkill, directory: Path | str, *, overwrite: bool = False) -> Path:
    """Write ``directory/<name>/SKILL.md``. Returns the markdown path.

    Refuses the built-in names and any path inside the packaged ``skills/``
    directory. Existing user files are refused unless ``overwrite=True``.
    A ``SKILL.md`` symlink is refused too, including a dangling one: ``write_text``
    would follow it and create or overwrite a file outside the catalogue.
    A new file is mode ``0o644``. Overwrite keeps the mode already on the file,
    so a private catalogue is not opened up and a shared one is not narrowed.
    """
    _reject_capability_overlap(
        skill.name, skill.requires_capabilities, skill.excludes_capabilities
    )
    catalogue = Path(directory)
    skill_dir = _protected_skill_dir(catalogue, skill.name)
    md_path = skill_dir / "SKILL.md"
    _refuse_markdown_escape(catalogue, md_path)
    if md_path.exists() and not overwrite:
        raise DistillError(f"skill {skill.name!r} already exists at {md_path}")
    catalogue.mkdir(parents=True, exist_ok=True)
    skill_dir.mkdir(parents=True, exist_ok=True)
    _refuse_markdown_escape(catalogue, md_path)
    if md_path.exists() and not overwrite:
        raise DistillError(f"skill {skill.name!r} already exists at {md_path}")
    _replace_text(md_path, skill.markdown())
    return md_path


def slugify_skill_name(query: str) -> str:
    """Map a query to a portable skill directory name."""
    slug = _SLUG_RE.sub("_", query.lower()).strip("_")
    slug = re.sub(r"_+", "_", slug)
    if slug and slug[0].isdigit():
        slug = f"skill_{slug}"
    slug = slug[:63].rstrip("_")
    if _NAME_RE.match(slug or ""):
        return slug
    digest = hashlib.sha256(query.encode("utf-8")).hexdigest()[:8]
    return f"distilled_{digest}"


def main(argv: list[str] | None = None) -> int:
    """Console-script body for ``jiuwensymbiosis-distill``."""
    args = _parse_args(argv)
    from jiuwensymbiosis.cli import _machine_output

    with _machine_output(args.json) as out:
        try:
            return _run_cli(args, out)
        except DistillError as exc:
            logger.error("%s", exc)
            return 1
        except (OSError, json.JSONDecodeError, UnicodeError) as exc:
            logger.error("%s", exc)
            return 1


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="jiuwensymbiosis-distill",
        description=(
            "Distill a validated action sequence into a SKILL.md (no LLM). "
            "Exit 0 on success, 1 when the query, sequence, or write fails, "
            "2 when the arguments cannot be parsed."
        ),
    )
    parser.add_argument(
        "sequence",
        help="JSON file of a sequence (a list, or an object with a 'sequence' key). '-' reads stdin.",
    )
    parser.add_argument(
        "--query",
        help="Task the sequence solved. Optional when the JSON object already has 'query'.",
    )
    parser.add_argument("--name", help="Skill directory name (lowercase identifier, not a path).")
    parser.add_argument(
        "--write",
        metavar="DIR",
        help="Write DIR/<name>/SKILL.md (a catalogue directory for register_skill_dir).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of markdown.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing user SKILL.md at the write path.",
    )
    return parser.parse_args(argv)


def _run_cli(args: argparse.Namespace, out: TextIO) -> int:
    payload_query, sequence = load_sequence_file(args.sequence)
    query = args.query or payload_query
    if not query:
        raise DistillError("query is required (--query, or a 'query' field in the JSON object)")
    skill = distill_sequence(query, sequence, name=args.name)
    written: Path | None = None
    if args.write:
        written = write_skill(skill, args.write, overwrite=args.overwrite)
    if args.json:
        payload = skill.as_dict()
        if written is not None:
            payload["path"] = str(written)
        json.dump(payload, out, ensure_ascii=False, indent=2)
        out.write("\n")
        return 0
    if written is not None:
        out.write(f"{written}\n")
        return 0
    out.write(skill.markdown())
    if not skill.markdown().endswith("\n"):
        out.write("\n")
    return 0


def load_sequence_file(path: str) -> tuple[str | None, list[Any]]:
    """Read a sequence JSON file (or stdin). Returns ``(query_or_None, sequence)``."""
    if path == "-":
        raw_text = sys.stdin.read()
    else:
        raw_text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DistillError(f"invalid sequence JSON: {exc}") from exc
    return _split_payload(data)


def _split_payload(data: Any) -> tuple[str | None, list[Any]]:
    if isinstance(data, list):
        return None, data
    if isinstance(data, dict):
        sequence = data.get("sequence")
        if not isinstance(sequence, list):
            raise DistillError("JSON object must contain a list 'sequence'")
        query = data.get("query")
        return query if isinstance(query, str) else None, sequence
    raise DistillError(f"sequence JSON must be a list or an object, got {type(data).__name__}")


# --------------------------------------------------------------------------- #
# Contract derivation
# --------------------------------------------------------------------------- #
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
        from jiuwensymbiosis.agent.fast.sequence import SPECIAL_OP_CAPS, TRACK_GRASP

        self.note(meta)
        if op == TRACK_GRASP:
            self.uses_track_grasp = True
        rule = SPECIAL_OP_CAPS.get(op)
        if rule is None:
            return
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
        """Remember a body precondition the detect did not establish.

        This is not a skill-level ``requires``: the body may never run. Roots
        already published as unconditional requires are not repeated.
        """
        root = _root_token(token)
        if root in self.seen_requires or root in self.seen_may:
            return
        self.seen_may.add(root)
        self.may_require.append(root)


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
    raw_cap = loop.get("max_iters")
    # ``bool`` is an ``int``; a flag is not a cap. ``parse_sequence`` already
    # rejects a non-positive cap, so anything else here means "no explicit cap".
    max_iters = raw_cap if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and raw_cap > 0 else None
    return _LoopParts(
        detect_op=op if isinstance(op, str) and op else None,
        detect_params=params if isinstance(params, dict) else {},
        body=body if isinstance(body, list) else [],
        max_iters=max_iters,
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
    """Advance ``worlds``. ``aligned`` matches ``parse_sequence`` and ignores loop effects.

    ``optional`` is a loop body: it may not run. Unmet requires of that branch
    are ``may_require`` when the state the body actually starts from does not
    already hold them. They are not skill-level ``requires``.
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

    Three successful endings exist. The first detect can already report no
    target, so the body never runs. When another iteration is allowed, a later
    detect can end the loop after the body. ``max_iters`` (and, when it is
    omitted, the runner hard cap) stops after the body and does not detect
    again. ``max_iters`` of 1 has no later detect: the only body path is the cap.

    Detect effects are not copied into ``aligned``, because ``parse_sequence``
    does not fold a loop into the outer state either. The body is checked
    against the post-detect world, which is the state it really starts from.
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
    # A second iteration is what runs the terminating detect. One explicit
    # iteration ends after the body. An omitted cap still uses the runner's
    # hard cap, so both the later detect and the cap ending stay possible.
    later_detect = meta is not None and (parts.max_iters is None or parts.max_iters > 1)
    branched: list[_Held] = []
    for world in worlds:
        branched.append(world)
        if not parts.body:
            continue
        run, _ignored = _walk(parts.body, [world], world.state, ops, facts, optional=True)
        branched.extend(run)
        if later_detect and meta is not None:
            for held in run:
                branched.append(_apply_held(held, meta, effector))
    return _merge_worlds(branched)


@dataclass(frozen=True)
class _DerivedContract:
    """Root contract plus the scoped requires used for the follow-up re-check."""

    requires: tuple[str, ...]
    may_require: tuple[str, ...]
    provides: tuple[str, ...]
    invalidates: tuple[str, ...]
    invalidates_locations: bool
    capabilities: tuple[str, ...]
    requires_capabilities: tuple[str, ...]
    excludes_capabilities: tuple[str, ...]
    scoped_requires: tuple[str, ...]


def _derive_contract(raw: list[Any], ops: Mapping[str, Any]) -> _DerivedContract:
    """Derive frontmatter roots and the scoped initial state for re-check.

    ``provides`` is the roots held at the end of every branch, minus the roots
    the skill asks for up front. ``invalidates`` is the union of roots some
    branch held and did not keep. ``may_require`` is a body precondition no
    unconditional require already covers. ``scoped_requires`` is the re-check
    initial state.
    """
    from jiuwensymbiosis.agent.fast.sequence import TRACK_GRASP_ANY_CAPABILITIES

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
    overlap = sorted(set(facts.requires_capabilities) & set(facts.excludes_capabilities))
    if overlap:
        raise DistillError(
            "requires_capabilities and excludes_capabilities both list "
            + ", ".join(overlap)
        )
    return _DerivedContract(
        requires=requires,
        may_require=may_require,
        provides=provides,
        invalidates=invalidates,
        invalidates_locations=facts.invalidates_locations,
        capabilities=TRACK_GRASP_ANY_CAPABILITIES if facts.uses_track_grasp else (),
        requires_capabilities=tuple(facts.requires_capabilities),
        excludes_capabilities=tuple(facts.excludes_capabilities),
        scoped_requires=tuple(facts.scoped),
    )


def derive_state_contract(sequence: Sequence[Any], ops: Mapping[str, Any]) -> _DerivedContract:
    """Root state contract, including every successful ending of a loop.

    ``distill_sequence`` writes this contract into frontmatter. The canary
    compares ``requires``, ``provides``, ``invalidates``, and
    ``invalidates_locations`` against the same result, so a distilled loop
    skill passes that gate. ``may_require`` is not part of the comparison:
    zero iterations can still succeed without it.
    """
    return _derive_contract(list(sequence), ops)


def _iter_ops(raw: Sequence[Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    """Yield ``(op, params)`` for every action named in the sequence, including loop bodies.

    One structural walk, used to see which special ops appear. It is not an
    execution trace: contract derivation handles loops separately.
    """
    for item in raw:
        if not isinstance(item, dict):
            continue
        if "loop" in item:
            loop = item.get("loop")
            if not isinstance(loop, dict):
                continue
            detect = loop.get("detect") or {}
            detect_op = detect.get("op") if isinstance(detect, dict) else None
            if isinstance(detect_op, str):
                params = detect.get("params") if isinstance(detect.get("params"), dict) else {}
                yield detect_op, params
            body = loop.get("body")
            if isinstance(body, list):
                yield from _iter_ops(body)
            continue
        op = item.get("op")
        if isinstance(op, str) and op:
            params = item.get("params") if isinstance(item.get("params"), dict) else {}
            yield op, params


def _collect_ops(raw: Sequence[Any]) -> set[str]:
    return {op for op, _params in _iter_ops(raw)}


def _root_token(token: str) -> str:
    """Strip an optional ``:effector`` qualifier so frontmatter stays in the closed vocabulary."""
    return token.split(":", 1)[0]


# --------------------------------------------------------------------------- #
# Action contracts without a robot
# --------------------------------------------------------------------------- #
def _ops_with_contracts(allowed_ops: Mapping[str, Any] | Iterable[str] | None) -> dict[str, Any]:
    """Allow-list of action callables, with contracts filled from ``ACTIONS``.

    ``None`` is the shared vocabulary. A mapping or iterable restricts the names
    ``parse_sequence`` will accept and does not add the rest of ``ACTIONS``.
    A supplied callable keeps its own ``ToolMeta`` when it has one; otherwise
    the shared spec for that same name is used.
    """
    vocabulary = {name: _callable_for(spec) for name, spec in ACTIONS.items()}
    if allowed_ops is None:
        return vocabulary
    selected: dict[str, Any] = {}
    pairs: Iterable[tuple[Any, Any]]
    if isinstance(allowed_ops, Mapping):
        pairs = allowed_ops.items()
    else:
        pairs = ((name, None) for name in allowed_ops)
    for name, fn in pairs:
        if not isinstance(name, str) or not name:
            continue
        meta = getattr(fn, "__tool_meta__", None) if fn is not None else None
        if isinstance(meta, ToolMeta):
            selected[name] = fn
        elif name in vocabulary:
            selected[name] = vocabulary[name]
        elif fn is not None:
            selected[name] = fn
        else:
            selected[name] = _bare_op(name)
    return selected


def _callable_for(spec: ActionSpec) -> Any:
    def fn(**_kwargs: Any) -> None:
        return None

    props = {p: {} for p in (spec.params or ())}
    input_params: dict[str, Any] = {"type": "object", "properties": props}
    if spec.required_params:
        input_params["required"] = list(spec.required_params)
    fn.__tool_meta__ = ToolMeta(spec=spec, input_params=input_params)  # type: ignore[attr-defined]
    return fn


def _bare_op(name: str) -> Any:
    def fn(**_kwargs: Any) -> None:
        return None

    fn.__name__ = name
    return fn


def _meta_for(op: str, ops: Mapping[str, Any]) -> ToolMeta | None:
    fn = ops.get(op)
    meta = getattr(fn, "__tool_meta__", None)
    return meta if isinstance(meta, ToolMeta) else None


# --------------------------------------------------------------------------- #
# Names, paths, rendering
# --------------------------------------------------------------------------- #
def _is_path_name(name: str) -> bool:
    """True when ``name`` contains ``..``, a separator, or is absolute."""
    if "/" in name or "\\" in name or ".." in name:
        return True
    return Path(name).is_absolute()


def _validated_name(name: str) -> str:
    candidate = name.strip()
    if _is_path_name(candidate):
        raise DistillError(f"skill name {name!r} must match {_NAME_RE.pattern} (lowercase identifier, not a path)")
    if not _NAME_RE.match(candidate):
        raise DistillError(f"skill name {name!r} must match {_NAME_RE.pattern} (lowercase identifier)")
    if candidate in BUILTIN_SKILL_NAMES:
        raise DistillError(f"refusing to overwrite built-in skill {candidate!r}")
    return candidate


def _protected_skill_dir(catalogue: Path, name: str) -> Path:
    safe = _validated_name(name)
    packaged = SKILLS_DIR.resolve()
    skill_dir = (catalogue / safe).resolve()
    if skill_dir.parent == packaged or packaged == skill_dir or packaged in skill_dir.parents:
        raise DistillError(f"refusing to write into the packaged skills directory ({packaged})")
    if safe in BUILTIN_SKILL_NAMES:
        raise DistillError(f"refusing to overwrite built-in skill {safe!r}")
    if not skill_dir.is_relative_to(catalogue.resolve()):
        raise DistillError(f"skill name {name!r} escapes the catalogue directory")
    return catalogue / safe


def _refuse_markdown_escape(catalogue: Path, md_path: Path) -> None:
    """Refuse a ``SKILL.md`` that is a symlink or resolves outside ``catalogue``.

    ``Path.exists`` is false for a dangling symlink, and ``write_text`` follows
    the link, so the check has to look at the directory entry itself.
    """
    if md_path.is_symlink():
        raise DistillError(
            f"refusing to follow symlink at {md_path}; SKILL.md must be a regular file inside the catalogue"
        )
    root = catalogue.resolve()
    resolved = md_path.resolve()
    if not resolved.is_relative_to(root):
        raise DistillError(f"refusing to write {resolved} outside the catalogue ({root})")


def _replace_text(path: Path, text: str) -> None:
    """Write ``text`` by replacing ``path`` with a sibling temp file.

    ``os.replace`` swaps the directory entry. It does not follow a symlink that
    appears at ``path``, so a raced link is replaced instead of written through.
    The sibling is unlinked if replace does not take it, so a failed write does
    not leave a temp file behind.

    ``mkstemp`` creates the sibling as mode ``0o600``. A new ``SKILL.md`` is
    chmod'd to ``0o644`` before the swap. An existing regular file keeps its
    mode, so ``--overwrite`` does not narrow it.
    """
    mode = 0o644
    if not path.is_symlink() and path.exists():
        mode = path.stat().st_mode & 0o777
    fd, tmp_name = tempfile.mkstemp(prefix=".SKILL.md.", dir=path.parent)
    tmp_path = Path(tmp_name)
    replaced = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write(text)
            handle.flush()
            os.fchmod(handle.fileno(), mode)
        os.replace(tmp_path, path)
        replaced = True
    finally:
        if fd >= 0:
            os.close(fd)
        if not replaced:
            tmp_path.unlink(missing_ok=True)


def _one_line(query: str) -> str:
    if not isinstance(query, str):
        return ""
    return " ".join(query.split())


def _copy_sequence(sequence: Any) -> list[Any]:
    if not isinstance(sequence, list):
        raise DistillError(f"sequence must be a list, got {type(sequence).__name__}")
    try:
        copied = json.loads(json.dumps(sequence))
    except (TypeError, ValueError) as exc:
        raise DistillError(f"sequence is not JSON-serializable: {exc}") from exc
    if not isinstance(copied, list):
        raise DistillError("sequence must be a list")
    return copied


def _yaml_scalar(value: str) -> str:
    """Render one YAML scalar without a document-end marker.

    PyYAML may still append a bare ``...`` line. Only that trailing line is a
    document end; a literal ``...`` inside the scalar has to stay.
    """
    dumped = yaml.safe_dump(value, allow_unicode=True, default_style=None, explicit_end=False)
    lines = dumped.splitlines()
    if lines and lines[-1] == "...":
        lines.pop()
    return "\n".join(lines).strip()


def _flow_list(items: Sequence[str]) -> str:
    return "[" + ", ".join(items) + "]"


def _render_frontmatter(skill: DistilledSkill) -> str:
    lines = [
        "---",
        f"name: {skill.name}",
        f"description: {_yaml_scalar(skill.description)}",
    ]
    if skill.capabilities:
        lines.append(f"capabilities: {_flow_list(skill.capabilities)}")
    if skill.requires_capabilities:
        lines.append(f"requires_capabilities: {_flow_list(skill.requires_capabilities)}")
    if skill.excludes_capabilities:
        lines.append(f"excludes_capabilities: {_flow_list(skill.excludes_capabilities)}")
    if skill.requires:
        lines.append(f"requires: {_flow_list(skill.requires)}")
    if skill.may_require:
        lines.append(f"may_require: {_flow_list(skill.may_require)}")
    if skill.provides:
        lines.append(f"provides: {_flow_list(skill.provides)}")
    if skill.invalidates:
        lines.append(f"invalidates: {_flow_list(skill.invalidates)}")
    if skill.invalidates_locations:
        lines.append("invalidates_locations: true")
    lines.append("---")
    return "\n".join(lines)


def _render_body(skill: DistilledSkill) -> str:
    workflow = json.dumps(skill.sequence, ensure_ascii=False, indent=2)
    return (
        f"# {skill.name}\n\n"
        "Distilled from a successful action sequence.\n\n"
        f"{skill.description}\n\n"
        "## Workflow\n\n"
        f"```json\n{workflow}\n```"
    )
