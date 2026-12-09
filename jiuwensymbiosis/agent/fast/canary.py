# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Deterministic promotion gate for a skill directory or a SKILL.md draft.

OpenETA-style promotion is load, then a contract that matches the workflow,
then the same sequence parsing again under the declared pre-conditions.
This module does those checks without a model and without a distill writer:
a skill already on disk, or a markdown string plus an optional sequence, is enough.

The contract is simulated with :func:`jiuwensymbiosis.api.state.apply_effects`,
the same effects :func:`jiuwensymbiosis.agent.fast.sequence.parse_sequence` uses.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from jiuwensymbiosis.agent.fast.distill import derive_state_contract
from jiuwensymbiosis.agent.fast.registry import (
    SkillSpec,
    _frontmatter_capability_set,
    _frontmatter_may_require,
    _frontmatter_tokens,
    _parse_frontmatter,
)
from jiuwensymbiosis.agent.fast.sequence import (
    KNOWN_SPECIAL_OPS,
    SPECIAL_OP_CAPS,
    ActionStep,
    LoopStep,
    SequenceError,
    parse_sequence,
    reject_conflicting_camera_mounts,
)
from jiuwensymbiosis.api.actions import ACTIONS
from jiuwensymbiosis.api.decorators import ActionSpec, ToolMeta
from jiuwensymbiosis.api.state import (
    PAYLOAD_TOKENS,
    apply_effects,
    missing_requirements,
    scoped_payload,
    validate_tokens,
)
from jiuwensymbiosis.skills import SKILLS_DIR
from jiuwensymbiosis.utils.logging import get_logger

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_FAILED = 2

# Catalogue names shipped under ``jiuwensymbiosis/skills``. A user skill may not take one
# unless the caller opts in, or the directory is the packaged original.
BUILTIN_SKILL_NAMES: frozenset[str] = frozenset({"visual_pick", "visual_place", "transport"})
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_CHECK_ORDER = ("load", "contract_consistency", "reparse", "capability_gate", "name_safe")


class _UsageError(Exception):
    """CLI arguments are missing or inconsistent."""


class _ContentError(Exception):
    """Skill bytes are not valid text. This fails the load gate, not usage."""


class _Parser(argparse.ArgumentParser):
    """Argument errors raise :class:`_UsageError` instead of exiting the process."""

    def __init__(self, *args: Any, err_stream: TextIO, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._err_stream = err_stream

    def error(self, message: str) -> None:
        self.print_usage(self._err_stream)
        raise _UsageError(message)


@dataclass
class CanaryResult:
    """One canary run. ``ok`` is true only when every check passed."""

    ok: bool
    checks: list[dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        """JSON-able view. Each check is ``{name, ok, detail}``."""
        return {"ok": self.ok, "checks": [dict(item) for item in self.checks]}


def run_canary(
    skill_dir: Path | str | None = None,
    *,
    markdown: str | None = None,
    sequence: Any = None,
    capabilities: Iterable[str] | None = None,
    allow_builtin: bool = False,
    initial_tokens: Iterable[str] | None = None,
    allowed_ops: Mapping[str, Any] | Iterable[str] | None = None,
    special_ops: Iterable[str] | None = None,
) -> CanaryResult:
    """Run the promotion gate on a skill directory or a markdown draft.

    Pass exactly one of ``skill_dir`` or ``markdown``. ``sequence`` overrides a
    fenced JSON list embedded in the markdown. ``capabilities`` is the robot's
    capability set; omit it (or pass an empty set) and the registry rule applies:
    no robot filter. Declared frontmatter capabilities are requires-any and stay
    in force when a workflow is present. A workflow adds an all-of gate on the
    capabilities of its actions, so an empty frontmatter list does not hide
    ``close_gripper``.

    ``initial_tokens`` defaults to the skill's declared ``requires``. Payload
    tokens in that default are also seeded as ``payload.*:effector`` for each
    effector the workflow names, because ``parse_sequence`` looks them up that
    way. An explicit ``initial_tokens`` is used as given.

    ``allowed_ops`` keeps only those names. It is not merged onto the full
    action catalogue. Omit it to use the catalogue.

    ``special_ops`` authorizes known special ops (``track_detect``,
    ``track_grasp``) for this run. A name outside that set raises ``ValueError``
    before any gate runs, even when the workflow does not call it. Omit the
    argument and a workflow that uses them fails contract and reparse. When every
    special op is authorized and the workflow has no ordinary step, the four-field
    contract comparison is skipped and reparse schema-checks the sequence through
    ``parse_sequence``. Ordinary steps in a mixed workflow are still compared.
    Those ops also join the capability gate, using ``SPECIAL_OP_CAPS`` (the same
    rule as ``special_ops_for_capabilities``). ``track_detect`` contributes
    ``motion.servo`` and ``vision.detection``, and is unavailable when the robot
    has ``vision.eye_to_hand``. Eye-to-hand caps authorize ``track_grasp`` only.
    ``track_grasp`` contributes ``motion.servo``, ``vision.detection``, and
    ``vision.eye_to_hand``, and requires either ``grasp.parallel`` or
    ``grasp.suction``. Frontmatter ``excludes_capabilities`` is that same
    exclusion when the skill has no workflow, and any extra name the workflow
    did not already report. A capability the workflow exclusion already failed
    is not reported again. The caps check is necessary only: servo binding and the
    tracking switch cannot be inferred from capabilities.

    Checks do not raise for a failed gate. A missing or non-string frontmatter
    ``name``, a directory name that does not match that ``name`` after
    ``strip()``, a non-list token or capability field, a non-bool
    ``invalidates_locations``, invalid UTF-8, and ``ValueError`` /
    ``TypeError`` / ``AttributeError`` / ``KeyError`` while simulating the
    sequence all fail a gate instead of escaping. Relative ``SKILL.md`` and
    ``.`` are resolved before the directory name is compared.
    """
    if (skill_dir is None) == (markdown is None):
        raise ValueError("pass exactly one of skill_dir or markdown")

    robot_caps = frozenset(str(cap) for cap in capabilities) if capabilities is not None else frozenset()
    authorized_special_ops = _authorized_special_ops(special_ops)
    ops = _ops_with_contracts(allowed_ops)
    loaded = _load(skill_dir, markdown)
    workflow, workflow_error = _resolve_sequence(loaded.text, sequence)

    checks: list[dict[str, Any]] = []
    checks.append(_check("load", loaded.error is None, loaded.error or loaded.detail))
    if loaded.spec is None:
        why = loaded.error or "skill did not load"
        for name in _CHECK_ORDER[1:]:
            checks.append(_check(name, False, f"not run: {why}"))
        return CanaryResult(ok=False, checks=checks)

    contract_checks, workflow_caps, workflow_any, workflow_none = _contract_and_reparse(
        loaded.spec, workflow, workflow_error, ops, initial_tokens, authorized_special_ops
    )
    checks.extend(contract_checks)
    checks.append(_capability_gate(loaded.spec, robot_caps, workflow_caps, workflow_any, workflow_none))
    checks.append(_name_gate(loaded.spec.name, allow_builtin=allow_builtin or loaded.packaged))
    return CanaryResult(ok=all(item["ok"] for item in checks), checks=checks)


def canary_main(argv: list[str] | None = None, out: TextIO | None = None) -> int:
    """Console-script entry: ``jiuwensymbiosis-canary``.

    Exit ``0`` when every gate passes, ``2`` when one fails, ``1`` on usage errors.
    ``out`` receives usage diagnostics (stderr when omitted). The gate report,
    including ``--json``, is written to stdout.
    """
    if out is None:
        out = sys.stderr
    parser = _Parser(
        prog="jiuwensymbiosis-canary",
        description="Load a skill and check its contract, sequence, capabilities, and name. No model.",
        err_stream=out,
    )
    parser.add_argument("skill", help="Skill directory or SKILL.md path.")
    parser.add_argument(
        "--capabilities",
        help="Comma-separated robot capabilities. Empty or omitted applies no capability filter.",
    )
    parser.add_argument(
        "--allow-builtin",
        action="store_true",
        help="Allow a skill outside the packaged catalogue to use visual_pick, visual_place, or transport.",
    )
    parser.add_argument(
        "--special-ops",
        help=(
            "Comma-separated special ops to authorize (track_detect, track_grasp). "
            "A workflow of only those ops skips the four-field contract and is schema-checked. "
            "Ordinary steps in a mixed workflow are still contract-checked. "
            "Unknown names are a usage error. Omit to leave special ops unauthorized."
        ),
    )
    parser.add_argument("--json", action="store_true", help="Emit CanaryResult as JSON.")
    try:
        args = parser.parse_args(argv)
    except _UsageError as exc:
        out.write(f"error: {exc}\n")
        return EXIT_USAGE

    path = Path(args.skill)
    if not path.exists():
        out.write(f"error: not found: {path}\n")
        return EXIT_USAGE

    from jiuwensymbiosis.cli import _machine_output

    with _machine_output(args.json) as report_out:
        try:
            skill_dir, markdown = _source_from_path(path)
            caps = _split_capabilities(args.capabilities)
            result = run_canary(
                skill_dir,
                markdown=markdown,
                capabilities=caps,
                allow_builtin=args.allow_builtin,
                special_ops=_split_capabilities(args.special_ops),
            )
        except _ContentError as exc:
            _emit(_blocked_report(str(exc)), as_json=args.json, out=report_out)
            return EXIT_FAILED
        except (OSError, ValueError) as exc:
            out.write(f"error: {exc}\n")
            return EXIT_USAGE
        _emit(result, as_json=args.json, out=report_out)
        return EXIT_OK if result.ok else EXIT_FAILED


def _blocked_report(why: str) -> CanaryResult:
    """Five gates, load failed, the rest not run. Same shape as ``run_canary``."""
    checks = [_check("load", False, why)]
    for name in _CHECK_ORDER[1:]:
        checks.append(_check(name, False, f"not run: {why}"))
    return CanaryResult(ok=False, checks=checks)


def _emit(result: CanaryResult, *, as_json: bool, out: TextIO) -> None:
    if as_json:
        json.dump(result.as_dict(), out, ensure_ascii=False, indent=2)
        out.write("\n")
        return
    out.write("PASS\n" if result.ok else "FAIL\n")
    for item in result.checks:
        mark = "pass" if item["ok"] else "FAIL"
        out.write(f"  [{mark}] {item['name']}: {item['detail']}\n")


def _split_capabilities(raw: str | None) -> frozenset[str] | None:
    if raw is None:
        return None
    return frozenset(part.strip() for part in raw.split(",") if part.strip())


def _authorized_special_ops(special_ops: Iterable[str] | None) -> frozenset[str]:
    """Names the caller authorized. Unknown names are usage, not a failed reparse."""
    if not special_ops:
        return frozenset()
    authorized = frozenset(str(op) for op in special_ops)
    unknown = authorized - KNOWN_SPECIAL_OPS
    if unknown:
        raise ValueError(f"unknown special ops: {sorted(unknown)}")
    return authorized


def _source_from_path(path: Path) -> tuple[Path | None, str | None]:
    """Return ``(skill_dir, markdown)`` with exactly one of them set.

    A directory and a ``SKILL.md`` path both load as that directory, so the file
    is read once inside the loader. Invalid UTF-8 in a draft is a content error
    (gate exit 2), same as a directory whose ``SKILL.md`` is not UTF-8.
    """
    if path.is_dir() or path.name == "SKILL.md":
        return (path if path.is_dir() else path.parent), None
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise _ContentError(f"UnicodeDecodeError: {exc}") from exc
    return None, text


@dataclass
class _Loaded:
    spec: SkillSpec | None
    text: str
    packaged: bool
    detail: str
    error: str | None


def _load(skill_dir: Path | str | None, markdown: str | None) -> _Loaded:
    if skill_dir is not None:
        return _load_dir(_directory_for_load(skill_dir))
    if markdown is None:
        raise ValueError("pass exactly one of skill_dir or markdown")
    return _load_markdown(markdown)


def _directory_for_load(skill_dir: Path | str) -> Path:
    """Resolved skill directory, so ``.`` and ``SKILL.md`` keep a real name.

    ``Path(".").name`` and ``Path("SKILL.md").parent.name`` are empty until the
    path is resolved. Identity compares the stripped frontmatter name to this
    directory's name.
    """
    path = Path(skill_dir)
    if not path.is_dir() and path.name == "SKILL.md":
        path = path.parent
    return path.resolve()


def _require_named_frontmatter(markdown: str) -> tuple[dict[str, Any] | None, str, str | None]:
    """Return ``(meta, name, error)``.

    ``_parse_frontmatter`` is best-effort and returns ``{}`` when the fences or
    YAML are broken. Both loaders require a name, so that empty dict is a load
    failure instead of an empty contract.
    """
    try:
        meta = _parse_frontmatter(markdown)
    except Exception as exc:  # frontmatter parse is best-effort; this is a backstop
        return None, "", f"{type(exc).__name__}: {exc}"
    raw_name = meta.get("name")
    if isinstance(raw_name, str):
        name = raw_name.strip()
        if not name:
            return None, "", "frontmatter name is missing"
        return meta, name, None
    if raw_name is None:
        return None, "", "frontmatter name is missing"
    return None, "", "frontmatter name must be a string"


def _load_dir(path: Path) -> _Loaded:
    packaged = _is_packaged(path)
    md_path = path / "SKILL.md"
    if not md_path.is_file():
        return _Loaded(None, "", packaged, "", f"no SKILL.md in {path}")
    try:
        text = md_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return _Loaded(None, "", packaged, "", f"UnicodeDecodeError: {exc}")
    except OSError as exc:
        return _Loaded(None, "", packaged, "", f"OSError: {exc}")
    meta, name, error = _require_named_frontmatter(text)
    if error is not None or meta is None or not name:
        return _Loaded(None, text, packaged, "", error or "frontmatter name is missing")
    if name != path.name:
        return _Loaded(
            None,
            text,
            packaged,
            "",
            f"frontmatter name {name!r} does not match directory {path.name!r}",
        )
    try:
        spec = _spec_from_meta(meta, name=path.name, md_path=md_path)
    except (OSError, ValueError) as exc:
        return _Loaded(None, text, packaged, "", f"{type(exc).__name__}: {exc}")
    return _Loaded(spec, text, packaged, f"loaded {spec.name}", None)


def _load_markdown(markdown: str) -> _Loaded:
    meta, name, error = _require_named_frontmatter(markdown)
    if error is not None or meta is None:
        return _Loaded(None, markdown, False, "", error or "frontmatter name is missing")
    try:
        spec = _spec_from_meta(meta, name=name, md_path=Path("<memory>"))
    except (OSError, ValueError) as exc:
        return _Loaded(None, markdown, False, "", f"{type(exc).__name__}: {exc}")
    return _Loaded(spec, markdown, False, f"loaded {spec.name} from markdown", None)


def _reject_frontmatter_shape(meta: Mapping[str, Any]) -> None:
    """Reject scalar token lists and a string ``invalidates_locations``.

    ``requires: payload.clear`` and ``capabilities: grasp.parallel`` would
    otherwise become an empty contract. ``invalidates_locations: "false"`` is a
    non-empty string, and ``bool("false")`` is ``True``.
    """
    for key in ("requires", "provides", "invalidates"):
        if key in meta and not isinstance(meta[key], list):
            raise ValueError(f"frontmatter {key} must be a list")
    if "capabilities" in meta and not isinstance(meta["capabilities"], list):
        raise ValueError("frontmatter capabilities must be a list")
    if "invalidates_locations" in meta and not isinstance(meta["invalidates_locations"], bool):
        raise ValueError("frontmatter invalidates_locations must be a bool")


def _spec_from_meta(meta: Mapping[str, Any], *, name: str, md_path: Path) -> SkillSpec:
    _reject_frontmatter_shape(meta)
    caps = meta.get("capabilities") or []
    return SkillSpec(
        name=name,
        description=str(meta.get("description", "")),
        md_path=md_path,
        capabilities=frozenset(str(cap) for cap in caps),
        requires_capabilities=_frontmatter_capability_set(meta, "requires_capabilities", owner=name),
        excludes_capabilities=_frontmatter_capability_set(meta, "excludes_capabilities", owner=name),
        requires=_frontmatter_tokens(dict(meta), "requires", owner=name),
        may_require=_frontmatter_may_require(meta, owner=name),
        provides=_frontmatter_tokens(dict(meta), "provides", owner=name),
        invalidates=_frontmatter_tokens(dict(meta), "invalidates", owner=name),
        invalidates_locations=bool(meta.get("invalidates_locations", False)),
    )


def _is_packaged(skill_dir: Path) -> bool:
    try:
        resolved = skill_dir.resolve()
        root = SKILLS_DIR.resolve()
    except OSError:
        return False
    return resolved == root or root in resolved.parents


def _resolve_sequence(text: str, sequence: Any) -> tuple[Any, str | None]:
    """Return ``(sequence_or_None, error)``. An explicit sequence wins over markdown fences."""
    if sequence is not None:
        if not isinstance(sequence, list):
            return sequence, f"sequence must be a list, got {type(sequence).__name__}"
        return sequence, None
    return _sequence_from_markdown(text)


def _sequence_from_markdown(markdown: str) -> tuple[list[Any] | None, str | None]:
    """Pull the first JSON list fence. Example objects in prose are not a workflow."""
    saw_broken = False
    for match in _FENCE_RE.finditer(markdown):
        raw = match.group(1).strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            saw_broken = True
            continue
        if isinstance(data, list):
            return data, None
        if isinstance(data, dict) and isinstance(data.get("sequence"), list):
            return list(data["sequence"]), None
    if saw_broken:
        return None, "workflow JSON fence did not parse"
    return None, None


def _contract_and_reparse(
    spec: SkillSpec,
    workflow: Any,
    workflow_error: str | None,
    ops: Mapping[str, Any],
    initial_tokens: Iterable[str] | None,
    special_ops: frozenset[str],
) -> tuple[
    list[dict[str, Any]],
    frozenset[str] | None,
    tuple[tuple[str, ...], ...],
    tuple[tuple[str, tuple[str, ...]], ...],
]:
    """Return contract/reparse checks plus the workflow's capability rule.

    The last three values are all-of caps, any-of groups, and ``(op, excluded caps)``
    pairs. ``None`` for the capability set means there was no workflow to derive
    from. An empty set means the workflow's actions advertise no capability.
    Declared capabilities stay a separate requires-any gate either way.
    Special-op all-of caps are already inside the capability set. Any-of groups
    and exclusions are empty when there is no workflow.
    """
    if not isinstance(workflow, list):
        if workflow is None and workflow_error is None:
            return (
                [
                    _check("contract_consistency", True, "no workflow sequence; contract not simulated"),
                    _check("reparse", True, "no workflow sequence; reparse not applied"),
                ],
                None,
                (),
                (),
            )
        detail = workflow_error or f"workflow must be a list, got {type(workflow).__name__}"
        return (
            [
                _check("contract_consistency", False, detail),
                _check("reparse", False, detail),
            ],
            None,
            (),
            (),
        )
    try:
        derived = _derive_contract(workflow, ops, special_ops)
        contract_ok, contract_detail = _compare_contract(spec, derived, special_ops)
        reparse_ok, reparse_detail = _reparse(spec, workflow, ops, initial_tokens, special_ops)
    except ValueError as exc:
        # A bad effector (or any other simulation error) is a failed gate, not usage.
        return _simulation_failure(exc), None, (), ()
    except (AttributeError, TypeError, KeyError) as exc:
        # Same mapping for crashes parse_sequence would otherwise traceback.
        return _simulation_failure(exc), None, (), ()
    return (
        [
            _check("contract_consistency", contract_ok, contract_detail),
            _check("reparse", reparse_ok, reparse_detail),
        ],
        frozenset(derived.capabilities),
        derived.any_of,
        derived.none_of,
    )


def _simulation_failure(exc: BaseException) -> list[dict[str, Any]]:
    detail = f"{type(exc).__name__}: {exc}"
    return [
        _check("contract_consistency", False, detail),
        _check("reparse", False, detail),
    ]


def _compare_contract(spec: SkillSpec, derived: _Derived, special_ops: frozenset[str]) -> tuple[bool, str]:
    if derived.special_ops:
        shown = ", ".join(derived.special_ops)
        unauthorized = [op for op in derived.special_ops if op not in special_ops]
        if unauthorized:
            return False, f"special ops [{shown}] have no action contract and are not skipped"
        if not derived.has_ordinary:
            # A pure special workflow has no four-field contract. Authorization is schema only.
            return True, f"special ops [{shown}] authorized; contract skipped, schema only"
        # Mixed workflow: special steps stay out of the four fields. The derived
        # contract is the ordinary steps, and it must still match the declaration.
    declared = {
        "requires": set(spec.requires),
        "provides": set(spec.provides),
        "invalidates": set(spec.invalidates),
        "invalidates_locations": bool(spec.invalidates_locations),
    }
    simulated = {
        "requires": set(derived.requires),
        "provides": set(derived.provides),
        "invalidates": set(derived.invalidates),
        "invalidates_locations": derived.invalidates_locations,
    }
    mismatches: list[str] = []
    for key in ("requires", "provides", "invalidates", "invalidates_locations"):
        declared_value = declared.get(key)
        simulated_value = simulated.get(key)
        if declared_value == simulated_value:
            continue
        declared_shown = sorted(declared_value) if isinstance(declared_value, set) else declared_value
        simulated_shown = sorted(simulated_value) if isinstance(simulated_value, set) else simulated_value
        mismatches.append(f"{key} {declared_shown} != {simulated_shown}")
    if mismatches:
        return False, "contract does not match the simulated sequence: " + "; ".join(mismatches)
    return True, "contract matches the simulated sequence"


def _reparse(
    spec: SkillSpec,
    workflow: list[Any],
    ops: Mapping[str, Any],
    initial_tokens: Iterable[str] | None,
    special_ops: frozenset[str],
) -> tuple[bool, str]:
    if initial_tokens is not None:
        initial = tuple(initial_tokens)
    else:
        initial = _scoped_initial(spec.requires, workflow)
    try:
        # Only the caller's special_ops are authorized. An empty set keeps
        # track_detect / track_grasp failing schema instead of passing quietly.
        parse_sequence(workflow, allowed_ops=ops, special_ops=special_ops, initial_state=initial)
    except SequenceError as exc:
        return False, str(exc)
    return True, f"parse_sequence passed from {sorted(initial) or ['—']}"


def _scoped_initial(requires: Iterable[str], workflow: Sequence[Any]) -> tuple[str, ...]:
    """Declared requires, with payload tokens also qualified by each effector.

    Frontmatter stays in the unscoped vocabulary. ``parse_sequence`` looks a
    payload token up as ``token:effector`` when the step names an effector, so
    seeding only the bare token makes a self-consistent ``effector="left"``
    skill fail reparse.
    """
    effectors = _workflow_effectors(workflow)
    initial: list[str] = []
    seen: set[str] = set()
    for token in requires:
        _remember(initial, seen, token)
        if token not in PAYLOAD_TOKENS:
            continue
        for effector in effectors:
            for scoped in scoped_payload((token,), effector):
                _remember(initial, seen, scoped)
    return tuple(initial)


def _workflow_effectors(raw: Sequence[Any]) -> tuple[str, ...]:
    found: list[str] = []
    seen: set[str] = set()
    for _op, params in _iter_ops(raw):
        effector = params.get("effector")
        if isinstance(effector, str) and effector and effector not in seen:
            seen.add(effector)
            found.append(effector)
    return tuple(found)


def _remember(items: list[str], seen: set[str], token: str) -> None:
    if token in seen:
        return
    seen.add(token)
    items.append(token)


def _capability_gate(
    spec: SkillSpec,
    robot_caps: frozenset[str],
    workflow_caps: frozenset[str] | None,
    workflow_any: tuple[tuple[str, ...], ...] = (),
    workflow_none: tuple[tuple[str, tuple[str, ...]], ...] = (),
) -> dict[str, Any]:
    """Declared capabilities are requires-any. A workflow adds an all-of gate.

    The declared set is never replaced by the workflow. Empty declared
    capabilities fit every robot. With a workflow, every action capability must
    be on the robot (``workflow_caps <= robot_caps``); the detail lists what is
    missing. Special ops contribute their all-of set to ``workflow_caps``.
    ``workflow_any`` holds grasp groups: the robot needs one member of each.
    ``workflow_none`` names caps a special op cannot run beside. ``track_detect``
    excludes ``vision.eye_to_hand``; that mount authorizes ``track_grasp`` only.
    Frontmatter ``excludes_capabilities`` is the same kind of exclusion. A name
    ``workflow_none`` already failed is not repeated. The frontmatter list still
    applies when there is no workflow. The caps gate is necessary only. Servo
    binding and the tracking switch cannot be inferred from capabilities.
    An empty declared list does not admit ``close_gripper``. Every rule must pass.

    An empty robot set does not filter, matching ``_filter_skills_md_by_capability``
    when no capabilities were supplied. The eye-to-hand exclusion is part of that
    filter and does not run when no robot capabilities were supplied.
    """
    if not robot_caps:
        return _check("capability_gate", True, "no robot capabilities supplied; registry does not filter")

    try:
        reject_conflicting_camera_mounts(robot_caps)
    except ValueError as exc:
        return _check("capability_gate", False, str(exc))

    problems: list[str] = []
    declared = spec.capabilities
    if declared and declared.isdisjoint(robot_caps):
        problems.append(f"declared requires any of {sorted(declared)}; robot has {sorted(robot_caps)}")
    if spec.requires_capabilities:
        missing_required = sorted(spec.requires_capabilities - robot_caps)
        if missing_required:
            problems.append(
                f"requires_capabilities needs all of {sorted(spec.requires_capabilities)}; "
                f"missing {missing_required}; robot has {sorted(robot_caps)}"
            )
    if workflow_caps:
        missing = sorted(workflow_caps - robot_caps)
        if missing:
            problems.append(
                f"workflow requires all of {sorted(workflow_caps)}; missing {missing}; robot has {sorted(robot_caps)}"
            )
    for group in workflow_any:
        needed = frozenset(group)
        if needed.isdisjoint(robot_caps):
            problems.append(f"workflow requires any of {sorted(needed)}; robot has {sorted(robot_caps)}")
    reported_excluded: set[str] = set()
    for op, forbidden in workflow_none:
        blocked = sorted(frozenset(forbidden) & robot_caps)
        if blocked:
            reported_excluded.update(blocked)
            problems.append(
                f"{op} excludes {blocked}; eye-to-hand caps authorize track_grasp only; robot has {sorted(robot_caps)}"
            )
    if spec.excludes_capabilities:
        # Skip names the workflow exclusion already named, so one missing mount
        # is not written twice. Names only the frontmatter lists still fail.
        fresh = sorted((spec.excludes_capabilities & robot_caps) - reported_excluded)
        if fresh:
            problems.append(
                f"excludes_capabilities forbids {sorted(spec.excludes_capabilities)}; "
                f"present {fresh}; robot has {sorted(robot_caps)}"
            )
    if problems:
        return _check("capability_gate", False, "; ".join(problems))

    if not declared and not workflow_caps:
        if not workflow_any and not spec.requires_capabilities and not spec.excludes_capabilities:
            return _check("capability_gate", True, "skill capabilities empty; applies to any robot")
    no_workflow_requirement = workflow_caps is None and not workflow_any
    no_skill_requirement = not spec.requires_capabilities and not spec.excludes_capabilities
    if no_workflow_requirement and no_skill_requirement:
        return _check("capability_gate", True, f"overlap {sorted(declared & robot_caps)}")

    parts: list[str] = []
    if declared:
        parts.append(f"declared overlap {sorted(declared & robot_caps)}")
    else:
        parts.append("declared capabilities empty")
    if spec.requires_capabilities:
        parts.append(f"requires_capabilities {sorted(spec.requires_capabilities)} all present")
    if spec.excludes_capabilities:
        parts.append(f"excludes_capabilities {sorted(spec.excludes_capabilities)} absent")
    if workflow_caps:
        parts.append(f"workflow caps {sorted(workflow_caps)} all present")
    elif workflow_caps is not None:
        parts.append("workflow capabilities empty")
    for group in workflow_any:
        present = sorted(frozenset(group) & robot_caps)
        parts.append(f"workflow any of {sorted(group)} satisfied by {present}")
    return _check("capability_gate", True, "; ".join(parts))


def _name_gate(name: str, *, allow_builtin: bool) -> dict[str, Any]:
    if not _NAME_RE.match(name or ""):
        return _check("name_safe", False, f"name {name!r} must match {_NAME_RE.pattern}")
    if name in BUILTIN_SKILL_NAMES and not allow_builtin:
        return _check(
            "name_safe",
            False,
            f"name {name!r} is reserved; pass allow_builtin to canary it outside the packaged catalogue",
        )
    if name in BUILTIN_SKILL_NAMES:
        return _check("name_safe", True, f"built-in name {name} allowed")
    return _check("name_safe", True, f"name {name} is available")


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": ok, "detail": detail}


@dataclass(frozen=True)
class _Derived:
    requires: tuple[str, ...]
    provides: tuple[str, ...]
    invalidates: tuple[str, ...]
    invalidates_locations: bool
    capabilities: tuple[str, ...]
    any_of: tuple[tuple[str, ...], ...] = ()
    none_of: tuple[tuple[str, tuple[str, ...]], ...] = ()
    special_ops: tuple[str, ...] = ()
    has_ordinary: bool = False


def _derive_contract(raw: Sequence[Any], ops: Mapping[str, Any], special_ops: frozenset[str]) -> _Derived:
    """Simulate the sequence with the same effects ``parse_sequence`` applies.

    State fields come from :func:`derive_state_contract`, including every
    successful ending of a loop: the first detect can stop before the body, a
    later detect can end after the body, and the iteration cap can stop after
    the body without another detect. ``provides`` is the tokens every ending
    still holds. A sequence with no loop has one ending, so those fields stay
    what a straight simulation already produced.

    Capability rules still walk one pass of each loop, body included. When the
    workflow parses, that walk uses the steps ``parse_sequence`` returned. A
    sequence that fails that parse is still walked from the raw ops so an
    illegal parameter can fail reparse without hiding a contract mismatch.
    Known special ops are recorded and are not treated as an empty contract.
    Their capability rule is ``SPECIAL_OP_CAPS``: all-of caps join the workflow
    gate, grasp stays an any-of group, and ``track_detect`` excludes
    ``vision.eye_to_hand``. They do not contribute the four contract fields.
    """
    parsed = _parsed_steps(raw, ops, special_ops)
    pairs = _steps_as_pairs(parsed) if parsed is not None else _iter_ops(raw)
    derived = _accumulate(pairs, ops)
    state = derive_state_contract(raw, ops)
    return _Derived(
        requires=state.requires,
        provides=state.provides,
        invalidates=state.invalidates,
        invalidates_locations=state.invalidates_locations,
        capabilities=derived.capabilities,
        any_of=derived.any_of,
        none_of=derived.none_of,
        special_ops=derived.special_ops,
        has_ordinary=derived.has_ordinary,
    )


def _parsed_steps(
    raw: Sequence[Any], ops: Mapping[str, Any], special_ops: frozenset[str]
) -> list[ActionStep | LoopStep] | None:
    """Steps ``parse_sequence`` accepts with state checking left off, or ``None``."""
    try:
        return parse_sequence(raw, allowed_ops=ops, special_ops=special_ops, initial_state=None)
    except SequenceError:
        return None


def _steps_as_pairs(steps: Sequence[Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    for step in steps:
        if isinstance(step, LoopStep):
            yield step.detect_op, dict(step.detect_params)
            yield from _steps_as_pairs(step.body)
            continue
        if isinstance(step, ActionStep):
            yield step.op, dict(step.params)


def _accumulate(pairs: Iterable[tuple[str, dict[str, Any]]], ops: Mapping[str, Any]) -> _Derived:
    state: frozenset[str] = frozenset()
    requires: list[str] = []
    seen_requires: set[str] = set()
    ever: set[str] = set()
    invalidates_locations = False
    capabilities: list[str] = []
    seen_caps: set[str] = set()
    any_groups: list[frozenset[str]] = []
    seen_any: set[frozenset[str]] = set()
    excluded: list[tuple[str, tuple[str, ...]]] = []
    specials: list[str] = []
    seen_specials: set[str] = set()
    has_ordinary = False

    for op, params in pairs:
        meta = _meta_for(op, ops)
        if meta is None:
            if op in KNOWN_SPECIAL_OPS and op not in seen_specials:
                seen_specials.add(op)
                specials.append(op)
                rule = SPECIAL_OP_CAPS[op]
                for cap in sorted(rule.all_of):
                    if cap not in seen_caps:
                        seen_caps.add(cap)
                        capabilities.append(cap)
                if rule.any_of and rule.any_of not in seen_any:
                    seen_any.add(rule.any_of)
                    any_groups.append(rule.any_of)
                if rule.none_of:
                    excluded.append((op, tuple(sorted(rule.none_of))))
            continue
        has_ordinary = True
        cap = meta.capability
        if cap and cap not in seen_caps:
            seen_caps.add(cap)
            capabilities.append(cap)
        if meta.invalidates_locations:
            invalidates_locations = True
        effector = params.get("effector")
        unmet = missing_requirements(state, meta.requires, effector=effector)
        for token in unmet:
            root = _root_token(token)
            if root not in seen_requires:
                seen_requires.add(root)
                requires.append(root)
            state = frozenset(set(state) | {token})
            ever.add(root)
        ever.update(_root_token(token) for token in state)
        state = apply_effects(state, provides=meta.provides, invalidates=meta.invalidates, effector=effector)
        ever.update(_root_token(token) for token in state)

    initial = frozenset(requires)
    final_roots = frozenset(_root_token(token) for token in state)
    provides = tuple(sorted(final_roots - initial))
    invalidates = tuple(sorted(ever - final_roots))
    return _Derived(
        requires=validate_tokens(requires, field="requires", owner="canary"),
        provides=validate_tokens(provides, field="provides", owner="canary"),
        invalidates=validate_tokens(invalidates, field="invalidates", owner="canary"),
        invalidates_locations=invalidates_locations,
        capabilities=tuple(capabilities),
        any_of=tuple(tuple(sorted(group)) for group in any_groups),
        none_of=tuple(excluded),
        special_ops=tuple(specials),
        has_ordinary=has_ordinary,
    )


def _iter_ops(raw: Sequence[Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    """Yield ``(op, params)`` for every action, walking one pass of each loop."""
    for item in raw:
        if not isinstance(item, dict):
            continue
        if "loop" in item:
            loop = item.get("loop")
            if not isinstance(loop, dict):
                continue
            detect = loop.get("detect") or {}
            if isinstance(detect, dict) and isinstance(detect.get("op"), str):
                params = detect.get("params") if isinstance(detect.get("params"), dict) else {}
                yield detect["op"], params
            body = loop.get("body")
            if isinstance(body, list):
                yield from _iter_ops(body)
            continue
        op = item.get("op")
        if isinstance(op, str) and op:
            params = item.get("params") if isinstance(item.get("params"), dict) else {}
            yield op, params


def _root_token(token: str) -> str:
    """Strip an optional ``:effector`` suffix so frontmatter stays in the closed vocabulary."""
    return token.split(":", 1)[0]


def _ops_with_contracts(allowed_ops: Mapping[str, Any] | Iterable[str] | None) -> dict[str, Any]:
    """Vocabulary callables carrying ``ToolMeta``.

    ``None`` is the shared catalogue. A mapping or a list of names keeps only
    those names; it does not overlay them onto every other action.
    """
    catalogue = {name: _callable_for(spec) for name, spec in ACTIONS.items()}
    if allowed_ops is None:
        return catalogue
    if isinstance(allowed_ops, Mapping):
        return {str(name): fn for name, fn in allowed_ops.items()}
    selected: dict[str, Any] = {}
    for name in allowed_ops:
        key = str(name)
        selected[key] = catalogue.get(key, _bare_op(key))
    return selected


def _callable_for(spec: ActionSpec) -> Any:
    def fn(**_kwargs: Any) -> None:
        return None

    props = {param: {} for param in (spec.params or ())}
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
    meta = getattr(ops.get(op), "__tool_meta__", None)
    return meta if isinstance(meta, ToolMeta) else None


__all__ = [
    "BUILTIN_SKILL_NAMES",
    "EXIT_FAILED",
    "EXIT_OK",
    "EXIT_USAGE",
    "CanaryResult",
    "canary_main",
    "run_canary",
]
