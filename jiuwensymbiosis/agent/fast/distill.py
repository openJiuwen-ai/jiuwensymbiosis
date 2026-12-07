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

A finished loop ends on its detect step. The body in between may never run
(the first detect can already report no target). ``provides`` keeps tokens
held at the end of every such execution; ``invalidates`` keeps tokens any
execution drops. Later steps are checked the way ``parse_sequence`` checks
them: a loop does not publish those effects outward.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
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


@dataclass(frozen=True)
class DistilledSkill:
    """A derived skill: planning contract plus the sequence it was distilled from."""

    name: str
    description: str
    sequence: list[dict[str, Any]]
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    invalidates: tuple[str, ...] = ()
    invalidates_locations: bool = False
    capabilities: tuple[str, ...] = ()

    def markdown(self) -> str:
        """SKILL.md text the registry loader can parse (frontmatter + workflow)."""
        return f"{_render_frontmatter(self)}\n\n{_render_body(self)}\n"

    def as_dict(self) -> dict[str, Any]:
        """JSON-able view, including the rendered markdown."""
        return {
            "name": self.name,
            "description": self.description,
            "requires": list(self.requires),
            "provides": list(self.provides),
            "invalidates": list(self.invalidates),
            "invalidates_locations": self.invalidates_locations,
            "capabilities": list(self.capabilities),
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
            needs no robot.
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
    try:
        parse_sequence(raw, allowed_ops=ops, special_ops=authorized, initial_state=contract.scoped)
    except SequenceError as exc:
        raise DistillError(str(exc)) from exc

    skill_name = _validated_name(name or slugify_skill_name(description))
    return DistilledSkill(
        name=skill_name,
        description=description,
        sequence=raw,
        requires=contract.requires,
        provides=contract.provides,
        invalidates=contract.invalidates,
        invalidates_locations=contract.invalidates_locations,
        capabilities=contract.capabilities,
    )


def write_skill(skill: DistilledSkill, directory: Path | str, *, overwrite: bool = False) -> Path:
    """Write ``directory/<name>/SKILL.md``. Returns the markdown path.

    Refuses the built-in names and any path inside the packaged ``skills/``
    directory. Existing user files are refused unless ``overwrite=True``.
    """
    catalogue = Path(directory)
    skill_dir = _protected_skill_dir(catalogue, skill.name)
    md_path = skill_dir / "SKILL.md"
    if md_path.exists() and not overwrite:
        raise DistillError(f"skill {skill.name!r} already exists at {md_path}")
    catalogue.mkdir(parents=True, exist_ok=True)
    skill_dir.mkdir(parents=True, exist_ok=True)
    md_path.write_text(skill.markdown(), encoding="utf-8")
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
        description="Distill a validated action sequence into a SKILL.md (no LLM).",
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
    scoped: list[str] = field(default_factory=list)
    seen_scoped: set[str] = field(default_factory=set)
    capabilities: list[str] = field(default_factory=list)
    seen_caps: set[str] = field(default_factory=set)
    invalidates_locations: bool = False

    def note(self, meta: ToolMeta | None) -> None:
        if meta is None:
            return
        cap = meta.capability
        if cap and cap not in self.seen_caps:
            self.seen_caps.add(cap)
            self.capabilities.append(cap)
        if meta.invalidates_locations:
            self.invalidates_locations = True

    def record(self, token: str) -> None:
        """Remember one unmet precondition: root for frontmatter, raw token for the re-check."""
        root = _root_token(token)
        if root not in self.seen_requires:
            self.seen_requires.add(root)
            self.requires.append(root)
        if token not in self.seen_scoped:
            self.seen_scoped.add(token)
            self.scoped.append(token)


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


def _loop_parts(item: Mapping[str, Any]) -> tuple[str | None, dict[str, Any], list[Any]]:
    loop = item.get("loop")
    if not isinstance(loop, dict):
        return None, {}, []
    detect = loop.get("detect")
    if not isinstance(detect, dict):
        detect = {}
    op = detect.get("op")
    params = detect.get("params")
    body = loop.get("body")
    detect_op = op if isinstance(op, str) and op else None
    detect_params = params if isinstance(params, dict) else {}
    steps = body if isinstance(body, list) else []
    return detect_op, detect_params, steps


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

    ``optional`` is a loop body: it may not run, so unmet requires stay local to
    that branch and are not published on the skill.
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
        facts.note(meta)
        if meta is None:
            continue
        effector = params.get("effector")
        if not optional:
            aligned, unmet = _next_state(aligned, meta, effector)
            for token in unmet:
                facts.record(token)
        worlds = [_apply_held(world, meta, effector) for world in worlds]
    return worlds, aligned


def _branch_loop(
    item: Mapping[str, Any],
    worlds: list[_Held],
    aligned: frozenset[str],
    ops: Mapping[str, Any],
    facts: _Facts,
    *,
    record_detect: bool,
) -> list[_Held]:
    """Split each world into "body skipped" and "body ran once".

    A successful loop always finishes on detect: zero targets means that one
    detect, and a target means detect, the body, then the terminating detect.
    The body is the optional part. Detect effects are not copied into
    ``aligned``, because ``parse_sequence`` does not fold a loop into the
    outer state either.
    """
    detect_op, detect_params, body = _loop_parts(item)
    meta: ToolMeta | None = None
    effector: Any = None
    if detect_op is not None:
        meta = _meta_for(detect_op, ops)
        facts.note(meta)
        effector = detect_params.get("effector")
        if meta is not None:
            if record_detect:
                unmet = missing_requirements(aligned, meta.requires, effector=effector)
                for token in unmet:
                    facts.record(token)
            worlds = [_apply_held(world, meta, effector) for world in worlds]
    branched: list[_Held] = []
    for world in worlds:
        branched.append(world)
        if not body:
            continue
        run, _ignored = _walk(body, [world], world.state, ops, facts, optional=True)
        if meta is not None:
            run = [_apply_held(held, meta, effector) for held in run]
        branched.extend(run)
    return branched


@dataclass(frozen=True)
class _DerivedContract:
    """Root contract plus the scoped requires used for the follow-up re-check."""

    requires: tuple[str, ...]
    provides: tuple[str, ...]
    invalidates: tuple[str, ...]
    invalidates_locations: bool
    capabilities: tuple[str, ...]
    scoped: tuple[str, ...]


def _derive_contract(raw: list[Any], ops: Mapping[str, Any]) -> _DerivedContract:
    """Derive frontmatter roots and the scoped initial state for re-check.

    ``provides`` is the roots held at the end of every branch, minus the roots
    the skill asks for up front. ``invalidates`` is the union of roots some
    branch held and did not keep. ``scoped`` is the re-check initial state.
    """
    facts = _Facts()
    worlds, _aligned = _walk(raw, [_Held()], frozenset(), ops, facts, optional=False)
    finals = [{_root_token(token) for token in held.state} for held in worlds]
    guaranteed = set.intersection(*finals) if finals else set()
    dropped: set[str] = set()
    for held, final in zip(worlds, finals, strict=True):
        dropped.update(held.ever - final)
    requires = validate_tokens(facts.requires, field="requires", owner="distilled")
    provides = validate_tokens(sorted(guaranteed - set(requires)), field="provides", owner="distilled")
    invalidates = validate_tokens(sorted(dropped), field="invalidates", owner="distilled")
    return _DerivedContract(
        requires=requires,
        provides=provides,
        invalidates=invalidates,
        invalidates_locations=facts.invalidates_locations,
        capabilities=tuple(facts.capabilities),
        scoped=tuple(facts.scoped),
    )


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
    """Vocabulary callables, overlaid with a caller-supplied action index when given."""
    ops = {name: _callable_for(spec) for name, spec in ACTIONS.items()}
    if allowed_ops is None:
        return ops
    if isinstance(allowed_ops, Mapping):
        ops.update(allowed_ops)
        return ops
    for name in allowed_ops:
        if name not in ops:
            ops[name] = _bare_op(name)
    return ops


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
    if _is_path_name(candidate) or not _NAME_RE.match(candidate):
        raise DistillError(
            f"skill name {name!r} must match {_NAME_RE.pattern} "
            f"(lowercase identifier, not a path)"
        )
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
    """Render one YAML scalar without a document-end marker."""
    dumped = yaml.safe_dump(value, allow_unicode=True, default_style=None, explicit_end=False)
    # PyYAML may still append document-end markers; strip them so frontmatter stays one document.
    dumped = dumped.replace("...\n", "\n").removesuffix("...").strip()
    return dumped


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
    if skill.requires:
        lines.append(f"requires: {_flow_list(skill.requires)}")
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
