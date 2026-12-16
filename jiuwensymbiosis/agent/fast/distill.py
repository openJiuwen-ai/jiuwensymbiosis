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
A non-empty ``capabilities`` set that sits entirely inside
``excludes_capabilities`` is rejected: every robot that could pass the OR
gate is dropped.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import yaml

from jiuwensymbiosis.agent.fast.state_contract import derive_state_contract
from jiuwensymbiosis.api.actions import ACTIONS
from jiuwensymbiosis.api.decorators import ActionSpec, ToolMeta
from jiuwensymbiosis.skills import BUILTIN_SKILL_NAMES, SKILLS_DIR

logger = logging.getLogger(__name__)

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


def _reject_capabilities_covered(
    name: str,
    capabilities: Sequence[str],
    excludes_capabilities: Sequence[str],
) -> None:
    """Refuse a requires-any gate that excludes every capability it lists."""
    caps = set(capabilities)
    if not caps:
        return
    if not caps <= set(excludes_capabilities):
        return
    raise DistillError(
        f"skill {name} capabilities {sorted(caps)} are covered by excludes_capabilities"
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
        _reject_capabilities_covered(self.name, self.capabilities, self.excludes_capabilities)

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

    contract = derive_state_contract(raw, ops)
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
    A skill directory that is itself a symlink is refused, so an alias cannot
    replace another skill's ``SKILL.md``.
    A new file is mode ``0o644``. Overwrite keeps the mode already on the file,
    so a private catalogue is not opened up and a shared one is not narrowed.
    ``overwrite=False`` links the temp file into place, so a file that appears
    after the exists-check is left untouched.
    """
    _reject_capability_overlap(
        skill.name, skill.requires_capabilities, skill.excludes_capabilities
    )
    _reject_capabilities_covered(skill.name, skill.capabilities, skill.excludes_capabilities)
    catalogue = Path(directory)
    skill_dir = _protected_skill_dir(catalogue, skill.name)
    md_path = skill_dir / "SKILL.md"
    _refuse_directory_symlink(skill_dir)
    _refuse_markdown_escape(catalogue, md_path)
    if md_path.exists() and not overwrite:
        raise DistillError(f"skill {skill.name!r} already exists at {md_path}")
    catalogue.mkdir(parents=True, exist_ok=True)
    _refuse_directory_symlink(skill_dir)
    skill_dir.mkdir(parents=True, exist_ok=True)
    _refuse_directory_symlink(skill_dir)
    _refuse_markdown_escape(catalogue, md_path)
    if md_path.exists() and not overwrite:
        raise DistillError(f"skill {skill.name!r} already exists at {md_path}")
    _replace_text(md_path, skill.markdown(), overwrite=overwrite)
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
    from jiuwensymbiosis.utils.machine_output import _machine_output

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
    if args.overwrite and not args.write:
        raise DistillError("--overwrite requires --write")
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


# --------------------------------------------------------------------------- #
# Action contracts without a robot
# --------------------------------------------------------------------------- #
def _ops_with_contracts(allowed_ops: Mapping[str, Any] | Iterable[str] | None) -> dict[str, Any]:
    """Allow-list of action callables, with contracts filled from ``ACTIONS``.

    ``None`` is the shared vocabulary. A mapping or iterable restricts the names
    ``parse_sequence`` will accept and does not add the rest of ``ACTIONS``.
    A supplied callable keeps its own ``ToolMeta`` when it has one; otherwise
    the shared spec for that same name is used. A name that is neither a known
    action nor a callable carrying ``ToolMeta`` is rejected. Special ops are
    authorized separately and are absent from this allow-list when it is ``None``.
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
            continue
        if name in vocabulary:
            selected[name] = vocabulary[name]
            continue
        raise DistillError(f"op {name!r} has no ToolMeta and is not a known action")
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


def _refuse_directory_symlink(skill_dir: Path) -> None:
    """Refuse a skill directory that is a symlink to another directory."""
    if skill_dir.is_symlink():
        raise DistillError(
            f"refusing to write through directory symlink at {skill_dir}"
        )


def _chmod_temp(handle: TextIO, tmp_path: Path, mode: int) -> None:
    """Apply ``mode`` to a temp file. ``os.fchmod`` is missing on Windows."""
    fchmod = getattr(os, "fchmod", None)
    if fchmod is not None:
        fchmod(handle.fileno(), mode)
        return
    os.chmod(tmp_path, mode)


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


def _replace_text(path: Path, text: str, *, overwrite: bool) -> None:
    """Write ``text`` by publishing a sibling temp file at ``path``.

    ``overwrite=True`` uses ``os.replace``, which swaps the directory entry and
    does not follow a symlink. ``overwrite=False`` uses ``os.link`` in the same
    directory, so a file that appears after the exists-check raises
    ``FileExistsError`` instead of being replaced. The sibling is unlinked if
    publish does not finish.

    ``mkstemp`` creates the sibling as mode ``0o600``. A new ``SKILL.md`` is
    chmod'd to ``0o644`` before it is published. An existing regular file keeps
    its mode, so ``--overwrite`` does not narrow it. When ``os.fchmod`` is
    missing, ``os.chmod`` is used on the temp path so the file is not left
    at ``0o600``.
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
            _chmod_temp(handle, tmp_path, mode)
        if overwrite:
            os.replace(tmp_path, path)
            replaced = True
            return
        try:
            os.link(tmp_path, path)
        except FileExistsError as exc:
            raise DistillError(f"skill file already exists at {path}") from exc
        tmp_path.unlink()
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
