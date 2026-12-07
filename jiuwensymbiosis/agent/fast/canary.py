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

from jiuwensymbiosis.agent.fast.registry import (
    SkillSpec,
    _frontmatter_tokens,
    _load_skill,
    _parse_frontmatter,
)
from jiuwensymbiosis.api.actions import ACTIONS
from jiuwensymbiosis.api.decorators import ActionSpec, ToolMeta
from jiuwensymbiosis.api.state import apply_effects, missing_requirements, validate_tokens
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


class _Parser(argparse.ArgumentParser):
    """Argument errors raise :class:`_UsageError` instead of exiting the process."""

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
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
) -> CanaryResult:
    """Run the promotion gate on a skill directory or a markdown draft.

    Pass exactly one of ``skill_dir`` or ``markdown``. ``sequence`` overrides a
    `` ```json `` `` list embedded in the markdown. ``capabilities`` is the robot's
    capability set; omit it (or pass an empty set) and the registry rule applies:
    no robot filter, and a skill with empty ``capabilities`` is universal.

    ``initial_tokens`` defaults to the skill's declared ``requires``, which is
    what "re-parse the same task" means. Checks do not raise for a failed gate:
    a directory whose frontmatter does not parse, or has no ``name``, fails load
    the same way a markdown draft does, and a ``ValueError`` while simulating the
    sequence fails the contract and reparse checks.
    """
    if (skill_dir is None) == (markdown is None):
        raise ValueError("pass exactly one of skill_dir or markdown")

    robot_caps = frozenset(str(cap) for cap in capabilities) if capabilities is not None else frozenset()
    ops = _ops_with_contracts(allowed_ops)
    loaded = _load(skill_dir, markdown)
    workflow, workflow_error = _resolve_sequence(loaded.text, sequence)

    checks: list[dict[str, Any]] = []
    checks.append(_check("load", loaded.error is None, loaded.error or loaded.detail))
    if loaded.spec is None:
        why = loaded.error or "skill did not load"
        for name in ("contract_consistency", "reparse", "capability_gate", "name_safe"):
            checks.append(_check(name, False, f"not run: {why}"))
        return CanaryResult(ok=False, checks=checks)

    checks.extend(_contract_and_reparse(loaded.spec, workflow, workflow_error, ops, initial_tokens))
    checks.append(_capability_gate(loaded.spec, robot_caps))
    checks.append(_name_gate(loaded.spec.name, allow_builtin=allow_builtin or loaded.packaged))
    return CanaryResult(ok=all(item["ok"] for item in checks), checks=checks)


def canary_main(argv: list[str] | None = None, out: TextIO | None = None) -> int:
    """Console-script entry: ``jiuwensymbiosis-canary``.

    Exit ``0`` when every gate passes, ``2`` when one fails, ``1`` on usage errors.
    """
    if out is None:
        out = sys.stderr
    parser = _Parser(
        prog="jiuwensymbiosis-canary",
        description="Load a skill and check its contract, sequence, capabilities, and name. No model.",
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
            )
        except (OSError, ValueError) as exc:
            out.write(f"error: {exc}\n")
            return EXIT_USAGE
        _emit(result, as_json=args.json, out=report_out)
        return EXIT_OK if result.ok else EXIT_FAILED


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


def _source_from_path(path: Path) -> tuple[Path | None, str | None]:
    """Return ``(skill_dir, markdown)`` with exactly one of them set."""
    if path.is_dir():
        return path, None
    text = path.read_text(encoding="utf-8")
    if path.name == "SKILL.md":
        return path.parent, None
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
        return _load_dir(Path(skill_dir))
    if markdown is None:
        raise ValueError("pass exactly one of skill_dir or markdown")
    return _load_markdown(markdown)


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
    name = str(raw_name).strip() if raw_name is not None else ""
    if not name:
        return None, "", "frontmatter name is missing"
    return meta, name, None


def _load_dir(path: Path) -> _Loaded:
    packaged = _is_packaged(path)
    try:
        spec = _load_skill(path)
    except (OSError, ValueError) as exc:
        return _Loaded(None, "", packaged, "", f"{type(exc).__name__}: {exc}")
    if spec is None:
        return _Loaded(None, "", packaged, "", f"no SKILL.md in {path}")
    try:
        text = spec.markdown()
    except OSError as exc:
        return _Loaded(None, "", packaged, "", f"OSError: {exc}")
    meta, name, error = _require_named_frontmatter(text)
    if error is not None or meta is None or not name:
        return _Loaded(None, text, packaged, "", error or "frontmatter name is missing")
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


def _spec_from_meta(meta: Mapping[str, Any], *, name: str, md_path: Path) -> SkillSpec:
    caps = meta.get("capabilities") or []
    return SkillSpec(
        name=name,
        description=str(meta.get("description", "")),
        md_path=md_path,
        capabilities=frozenset(str(cap) for cap in caps) if isinstance(caps, list) else frozenset(),
        requires=_frontmatter_tokens(dict(meta), "requires", owner=name),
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
) -> list[dict[str, Any]]:
    if workflow_error is not None and not isinstance(workflow, list):
        return [
            _check("contract_consistency", False, workflow_error),
            _check("reparse", False, workflow_error),
        ]
    if workflow is None:
        return [
            _check("contract_consistency", True, "no workflow sequence; contract not simulated"),
            _check("reparse", True, "no workflow sequence; reparse not applied"),
        ]
    if not isinstance(workflow, list):
        raise TypeError(f"workflow must be a list, got {type(workflow).__name__}")
    try:
        derived = _derive_contract(workflow, ops)
        contract_ok, contract_detail = _compare_contract(spec, derived)
        reparse_ok, reparse_detail = _reparse(spec, workflow, ops, initial_tokens)
    except ValueError as exc:
        # A bad effector (or any other simulation error) is a failed gate, not usage.
        detail = f"{type(exc).__name__}: {exc}"
        return [
            _check("contract_consistency", False, detail),
            _check("reparse", False, detail),
        ]
    return [
        _check("contract_consistency", contract_ok, contract_detail),
        _check("reparse", reparse_ok, reparse_detail),
    ]


def _compare_contract(spec: SkillSpec, derived: _Derived) -> tuple[bool, str]:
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
) -> tuple[bool, str]:
    from jiuwensymbiosis.agent.fast.sequence import KNOWN_SPECIAL_OPS, SequenceError, parse_sequence

    initial = tuple(initial_tokens) if initial_tokens is not None else tuple(spec.requires)
    present = _collect_ops(workflow)
    special = present & KNOWN_SPECIAL_OPS
    try:
        parse_sequence(workflow, allowed_ops=ops, special_ops=special, initial_state=initial)
    except SequenceError as exc:
        return False, str(exc)
    return True, f"parse_sequence passed from {sorted(initial) or ['—']}"


def _capability_gate(spec: SkillSpec, robot_caps: frozenset[str]) -> dict[str, Any]:
    """Same requires-any rule as the skill registry: empty skill caps fit every robot.

    An empty robot set does not filter, matching ``_filter_skills_md_by_capability``
    when no capabilities were supplied.
    """
    if not spec.capabilities:
        return _check("capability_gate", True, "skill capabilities empty; applies to any robot")
    if not robot_caps:
        return _check("capability_gate", True, "no robot capabilities supplied; registry does not filter")
    if spec.capabilities.isdisjoint(robot_caps):
        return _check(
            "capability_gate",
            False,
            f"skill requires any of {sorted(spec.capabilities)}; robot has {sorted(robot_caps)}",
        )
    overlap = sorted(spec.capabilities & robot_caps)
    return _check("capability_gate", True, f"overlap {overlap}")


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


def _derive_contract(raw: Sequence[Any], ops: Mapping[str, Any]) -> _Derived:
    """Simulate the sequence. Same requires/provides/invalidates idea as distillation.

    Pre-conditions are tokens no earlier step established. Provides are tokens the
    end state gained. Invalidates are tokens that were true at some point and are
    not true at the end. ``invalidates_locations`` is true if any step moves the body.
    """
    state: frozenset[str] = frozenset()
    requires: list[str] = []
    seen_requires: set[str] = set()
    ever: set[str] = set()
    invalidates_locations = False
    capabilities: list[str] = []
    seen_caps: set[str] = set()

    for op, params in _iter_ops(raw):
        meta = _meta_for(op, ops)
        cap = meta.capability if meta is not None else None
        if cap and cap not in seen_caps:
            seen_caps.add(cap)
            capabilities.append(cap)
        if meta is not None and meta.invalidates_locations:
            invalidates_locations = True
        if meta is None:
            continue
        unmet = missing_requirements(state, meta.requires, effector=params.get("effector"))
        for token in unmet:
            root = _root_token(token)
            if root not in seen_requires:
                seen_requires.add(root)
                requires.append(root)
            state = frozenset(set(state) | {token})
            ever.add(root)
        ever.update(_root_token(token) for token in state)
        state = apply_effects(
            state, provides=meta.provides, invalidates=meta.invalidates, effector=params.get("effector")
        )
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


def _collect_ops(raw: Sequence[Any]) -> set[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return set()
    return {op for op, _params in _iter_ops(raw)}


def _root_token(token: str) -> str:
    """Strip an optional ``:effector`` suffix so frontmatter stays in the closed vocabulary."""
    return token.split(":", 1)[0]


def _ops_with_contracts(allowed_ops: Mapping[str, Any] | Iterable[str] | None) -> dict[str, Any]:
    """Vocabulary callables carrying ``ToolMeta``, overlaid with a caller index when given."""
    ops = {name: _callable_for(spec) for name, spec in ACTIONS.items()}
    if allowed_ops is None:
        return ops
    if isinstance(allowed_ops, Mapping):
        ops.update(allowed_ops)
        return ops
    for name in allowed_ops:
        if name not in ops:
            ops[name] = _bare_op(str(name))
    return ops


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
